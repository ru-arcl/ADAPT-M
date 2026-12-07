"""DDP SFT trainer: frozen Qwen3-VL-2B + CVAE prior action head, 5-task RoboTwin."""

import argparse
import json
import os
import sys
import time
import math
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoProcessor, get_cosine_schedule_with_warmup

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[1]  # ADAPT-M-main/ -> makes `models`, `datasets`, `rl` importable as top-level packages
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from models.qwenvl_act_model import QwenVLActSFTModel
from models.qwenvl_diffusion_model import QwenVLDiffusionSFTModel
from models.qwenvl_flowmatch_model import QwenVLFlowMatchSFTModel
from models.qwenvl_nf_model import QwenVLNFSFTModel
from datasets.dataset_multitask import (
    RoboTwin5TaskDataset, build_collate_fn, TASK_SPEC,
)
from datasets.dataset_libero_spatial import (
    LiberoSpatialMultiTaskDataset, LIBERO_SPATIAL_TASKS, compute_libero_spatial_stats,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--qwen_path", default="/path/to/Code/ckpt_dir/Qwen3-VL-2B-Instruct")
    p.add_argument("--data_root", default="/path/to/Code/Dataset/robotwin_internvl_data_D405_filterd")
    p.add_argument("--stats_path", default="/path/to/Code/Dataset/robotwin_internvl_data_D405_filterd/dataset_stats_all_task.pkl")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--view_mode", choices=["1view", "3view"], default="1view")
    p.add_argument("--chunk_size", type=int, default=10)
    p.add_argument("--action_dim", type=int, default=14)
    p.add_argument("--state_dim", type=int, default=14)
    p.add_argument("--head_image_size", type=int, default=224)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--num_tasks", type=int, default=5)
    p.add_argument("--task_dirs", type=str, default=None,
                   help="comma-separated list of task directory names under data_root; if set, filters dataset to those tasks and remaps task_id to contiguous 0..N-1. Make sure --num_tasks matches the list length.")
    p.add_argument("--clean_prompt", type=int, default=0,
                   help="1: replace pkl ts['query'] (long scoring template) with the short natural-language instruction from D405_TASK_INSTRUCTIONS (LIBERO-spatial-style clean prompt).")
    p.add_argument("--task_subset", type=str, default=None,
                   help="(libero_spatial only) comma-separated LIBERO task ids to train on, e.g. '0,1,2'; default = all 10. task_id stays the real LIBERO id (set --num_tasks to cover the max id, e.g. 10).")
    p.add_argument("--task_emb_dim", type=int, default=384)

    p.add_argument("--image_encoder", choices=["dinov2", "resnet18"], default="dinov2")
    p.add_argument("--dino_path", default="/path/to/Code/ckpt_dir/dinov2-small")
    p.add_argument("--attn_implementation", default="flash_attention_2",
                   choices=["flash_attention_2", "sdpa", "eager"],
                   help="Qwen backbone attention kernel. Default keeps historical behaviour; envs without flash_attn can pass 'sdpa'.")
    # ---- VLM backbone selection (models/backbones registry) -------------------
    # Default "qwen3vl" reproduces the historical hard-coded path exactly.
    p.add_argument("--vlm_backbone", default="qwen3vl", choices=["qwen3vl", "internvl8b"],
                   help="Frozen VLM backbone (models/backbones registry). NOTE: only 'qwen3vl' can be "
                        "TRAINED here today -- this trainer's collate builds Qwen AutoProcessor batches. "
                        "See release/adaptm_libero_repro/BACKBONES.md.")
    p.add_argument("--vlm_path", default=None,
                   help="Checkpoint dir for --vlm_backbone. Defaults to --qwen_path (kept for backward compat).")
    p.add_argument("--use_task_prior", type=int, default=1,
                   help="1: learnable task-conditional prior; 0: prior=N(0,I)")
    p.add_argument("--prior_mode", choices=["transformer", "table", "state_cond", "mog"], default="transformer",
                   help="transformer: encoder over [cls,task_emb]; table: per-task embedding lookup; state_cond: MLP(vlm_z+qpos+task_emb); mog: per-task K-mixture")
    p.add_argument("--mog_K", type=int, default=4, help="Mixture-of-Gaussians prior: components per task (B5)")
    p.add_argument("--mog_entropy_weight", type=float, default=0.05,
                   help="entropy regularizer on π to prevent component collapse")
    p.add_argument("--kl_weight", type=float, default=10.0,
                   help="ACT head's KL term weight; original code hardcodes 10.0; recommend 1.0 with table prior")
    p.add_argument("--task_cls_weight", type=float, default=0.0,
                   help="auxiliary CE loss weight on posterior μ_q (forces task signal into latent); 1.0 recommended")
    p.add_argument("--task_infonce_weight", type=float, default=0.0,
                   help="SupCon InfoNCE on posterior μ_q (soft same-task clustering, no hard classifier)")
    p.add_argument("--infonce_temp", type=float, default=0.1, help="InfoNCE temperature τ")
    p.add_argument("--state_cond_hidden", type=int, default=256,
                   help="hidden dim for state-conditional prior MLP")
    p.add_argument("--state_cond_no_task", type=int, default=0,
                   help="(prior_mode=state_cond only) if 1, drop task_emb from prior input → p(z|o) only; default 0 → p(z|o,t)")
    p.add_argument("--head_type", choices=["cvae", "diffusion", "flowmatch", "nf"], default="cvae",
                   help="cvae | diffusion (DDPM) | flowmatch (π0-style FM) | nf (normalizing flow)")
    p.add_argument("--diffusion_steps", type=int, default=100, help="DDPM training noise steps")
    p.add_argument("--diffusion_infer_steps", type=int, default=20, help="DDPM inference DDIM-like steps")
    p.add_argument("--fm_infer_steps", type=int, default=10, help="FM inference Euler ODE steps")
    # Normalizing-flow head. Sampling is a single inverse pass, so there is deliberately
    # no --nf_infer_steps: the NF row has no step budget to tune.
    p.add_argument("--nf_depth", type=int, default=8, help="NF: number of coupling layers")
    p.add_argument("--nf_width", type=int, default=512, help="NF: conditioner MLP width")
    p.add_argument("--nf_num_res_blocks", type=int, default=2, help="NF: res blocks per conditioner")
    p.add_argument("--nf_mask_type", choices=["alternating", "permutation"], default="alternating",
                   help="NF: how each coupling layer splits active/passive dims")
    p.add_argument("--nf_coupling_type", choices=["affine", "rqs"], default="affine",
                   help="NF: affine coupling, or rational-quadratic spline coupling")
    p.add_argument("--nf_s_bound", type=float, default=2.0, help="NF: affine log-scale bound")
    p.add_argument("--nf_noise_sigma", type=float, default=0.02,
                   help="NF: Gaussian target smoothing during TRAINING only (0 disables)")
    p.add_argument("--nf_learned_base_scale", type=int, default=0,
                   help="NF: 1 = learn a per-dim base-distribution scale")
    p.add_argument("--dataset", choices=["robotwin", "libero_spatial"], default="robotwin",
                   help="robotwin: 5-task RoboTwin pkl loader; libero_spatial: 10-task LIBERO HDF5 loader")
    p.add_argument("--prior_sep_weight", type=float, default=0.0,
                   help="contrastive separation weight pushing apart table prior μ; 0.1 recommended (only used with prior_mode=table)")
    p.add_argument("--task_emb_init_std", type=float, default=0.02,
                   help="task_embed init std; 1.0 to give stronger task signal")
    p.add_argument("--no_task_emb", type=int, default=0,
                   help="A0: zero out task_emb fed to action_head (force decoder off easy task lookup; task info only via VLM prompt)")
    p.add_argument("--free_bits", type=float, default=0.0,
                   help="A0: per-dim KL floor in nats. KL contribution to loss = sum(max(0, KL_d - β)). Typical β=0.5")
    p.add_argument("--kl_anneal_steps", type=int, default=0,
                   help="A0: linearly ramp kl_weight from 0 to target over N steps (0 = disabled)")
    p.add_argument("--z_film", type=int, default=0,
                   help="1: FiLM-modulate decoder hidden by z (structural z-authority boost)")
    p.add_argument("--cond_dropout_p", type=float, default=0.0,
                   help="CD: per-sample dropout prob for Qwen cls_token at train time (force decoder to lean on z)")
    p.add_argument("--use_res_z", type=int, default=0,
                   help="R0: decoder z-blind + z→residual MLP head (gives z exclusive output channel)")
    p.add_argument("--res_hidden", type=int, default=256,
                   help="R0: hidden width of z→residual MLP")
    p.add_argument("--use_vq", type=int, default=0,
                   help="VQ: replace continuous Gaussian latent with discrete codebook (categorical, immune to Gaussian collapse)")
    p.add_argument("--vq_K", type=int, default=64,
                   help="VQ: codebook size (number of discrete latent codes)")
    p.add_argument("--vq_commit_weight", type=float, default=0.25,
                   help="VQ: commitment loss weight β in (commit + β*codebook)")
    p.add_argument("--prior_mu_init_std", type=float, default=1.0,
                   help="per-task prior μ table init std (only used with prior_mode=table)")
    p.add_argument("--metrics_every", type=int, default=1000,
                   help="dump posterior-μ / prior-(μ,logvar) / per-task-L1 every N steps")
    p.add_argument("--per_device_batch_size", type=int, default=8)
    p.add_argument("--val_split_ratio", type=float, default=0.05,
                   help="hold out X fraction of samples as val for best-ckpt selection (rank-0 only)")
    p.add_argument("--val_eval_every", type=int, default=2000,
                   help="eval val L1 every N steps (rank 0 only); 0 = disabled")
    p.add_argument("--val_max_samples", type=int, default=2000,
                   help="cap val samples scanned per eval (faster than full val pass)")
    p.add_argument("--max_step_ckpts", type=int, default=6,
                   help="keep only the last N step ckpts on disk (rolling). 0 = keep all")
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--max_steps", type=int, default=40000)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--save_every", type=int, default=2000)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke_test", action="store_true",
                   help="single GPU, 5 steps, batch=2 for sanity check")
    return p.parse_args()


def setup_dist():
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return local_rank, dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(0)
    return 0, 0, 1


def is_main(rank):
    return rank == 0


def save_trainable(model, optimizer, scheduler, step, out_dir, max_step_ckpts: int = 6):
    """Atomic save. Also keeps only the last `max_step_ckpts` step ckpts (rolling)."""
    sd = {}
    raw = model.module if isinstance(model, DDP) else model
    for name, p in raw.named_parameters():
        if p.requires_grad:
            sd[name] = p.detach().cpu()
    payload = {
        "step": step,
        "trainable_state": sd,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }
    out_dir = Path(out_dir)
    out = out_dir / f"ckpt_step_{step:07d}.pt"
    # Atomic write to avoid "unexpected pos vs" corruption on NFS interruptions.
    tmp = out.with_suffix(out.suffix + f".tmp.{int(time.time()*1e6)}")
    torch.save(payload, str(tmp))
    os.replace(str(tmp), str(out))

    latest = out_dir / "ckpt_latest.pt"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    try:
        latest.symlink_to(out.name)
    except OSError:
        torch.save(payload, str(latest))

    # Rolling ckpts: keep only newest max_step_ckpts
    if max_step_ckpts and max_step_ckpts > 0:
        all_step_ckpts = sorted(out_dir.glob("ckpt_step_*.pt"),
                                key=lambda p: int(p.stem.split("_")[-1]))
        # NB: excess MUST be guarded >0 — a negative value here is a Python slice
        # from the FRONT (lst[:-k]), which silently deleted EARLY ckpts whenever
        # 2*len > max_step_ckpts (bug found 2026-07-04; ate steps 2k-8k of curve runs).
        excess = max(0, len(all_step_ckpts) - max_step_ckpts)
        for old in all_step_ckpts[:excess]:
            try:
                old.unlink()
            except OSError:
                pass


def save_best_trainable(model, val_l1: float, step: int, out_dir):
    """Save a 'best' snapshot keyed by val L1 (only trainable + step + metric, no optimizer)."""
    raw = model.module if isinstance(model, DDP) else model
    sd = {name: p.detach().cpu() for name, p in raw.named_parameters() if p.requires_grad}
    payload = {"step": int(step), "val_l1": float(val_l1), "trainable_state": sd}
    out = Path(out_dir) / "ckpt_best.pt"
    tmp = out.with_suffix(out.suffix + f".tmp.{int(time.time()*1e6)}")
    torch.save(payload, str(tmp))
    os.replace(str(tmp), str(out))
    meta = Path(out_dir) / "ckpt_best.meta.json"
    meta.write_text(json.dumps({"step": int(step), "val_l1": float(val_l1)}, indent=2))


@torch.no_grad()
def evaluate_val_l1(model, val_loader, device, num_tasks: int, max_samples: int = 2000):
    """Return (avg_l1, per_task_l1_array). Rank 0 only — no DDP sync."""
    raw = model.module if hasattr(model, "module") else model
    raw.eval()
    raw.qwen.eval()
    per_l1_sum = torch.zeros(num_tasks)
    per_n = torch.zeros(num_tasks)
    scanned = 0
    for batch in val_loader:
        if scanned >= max_samples:
            break
        batch_gpu = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
        for k in ("head_image", "qpos", "action_chunk"):
            batch_gpu[k] = batch_gpu[k].to(dtype=torch.float32)
        a_hat, _ = raw(
            pixel_values=batch_gpu["pixel_values"].to(dtype=torch.bfloat16),
            input_ids=batch_gpu["input_ids"],
            attention_mask=batch_gpu["attention_mask"],
            image_grid_thw=batch_gpu["image_grid_thw"],
            head_image=batch_gpu["head_image"],
            qpos=batch_gpu["qpos"],
            action_chunk=batch_gpu["action_chunk"],
            action_is_pad=batch_gpu["action_is_pad"],
            task_id=batch_gpu["task_id"],
        )
        valid = (~batch_gpu["action_is_pad"]).float().unsqueeze(-1)
        per_sample = (torch.abs(a_hat.float() - batch_gpu["action_chunk"].float()) * valid).sum(dim=(1, 2)) \
                     / (valid.sum(dim=(1, 2)).clamp_min(1.0) * a_hat.size(-1))
        per_sample = per_sample.detach().cpu()
        tid_cpu = batch_gpu["task_id"].cpu()
        for tid in range(num_tasks):
            mask = (tid_cpu == tid)
            if mask.any():
                per_l1_sum[tid] += per_sample[mask].sum().item()
                per_n[tid] += mask.sum().item()
        scanned += a_hat.size(0)
    raw.train()
    raw.qwen.eval()
    per_l1 = (per_l1_sum / per_n.clamp_min(1.0)).numpy()
    avg = float(per_l1[per_n.numpy() > 0].mean()) if (per_n > 0).any() else float("nan")
    return avg, per_l1, scanned


def main():
    args = parse_args()
    local_rank, rank, world = setup_dist()
    torch.manual_seed(args.seed + rank)

    if is_main(rank):
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "args.json"), "w") as f:
            json.dump(vars(args), f, indent=2)

    # ---------- Model ----------
    # The data pipeline below is Qwen-specific: build_collate_fn(AutoProcessor) emits
    # pixel_values / input_ids / attention_mask / image_grid_thw. Other backbones need
    # their own collate (InternVL wants 448x448 tiles + prompts + num_patches_list), so
    # refuse early and loudly instead of failing deep inside the first forward pass.
    if args.vlm_backbone != "qwen3vl":
        raise NotImplementedError(
            f"--vlm_backbone {args.vlm_backbone}: the model wrappers support it "
            f"(models/backbones/), but sft/train_sft.py's collate builds Qwen3-VL "
            f"AutoProcessor batches only. TODO: add a backbone-specific "
            f"collate before training a non-Qwen backbone. See "
            f"release/adaptm_libero_repro/BACKBONES.md section 7."
        )
    vlm_path = args.vlm_path or args.qwen_path

    if args.dataset == "libero_spatial":
        camera_names = ["agentview", "eye_in_hand"]
    elif args.view_mode == "1view":
        camera_names = ["head_camera"]
    else:
        camera_names = ["head_camera", "left_hand_camera", "right_hand_camera"]

    if args.head_type == "flowmatch":
        model = QwenVLFlowMatchSFTModel(
            qwen_path=args.qwen_path,
            camera_names=camera_names,
            chunk_size=args.chunk_size,
            action_dim=args.action_dim,
            state_dim=args.state_dim,
            hidden_dim=args.hidden_dim,
            num_tasks=args.num_tasks,
            task_emb_dim=args.task_emb_dim,
            image_encoder=args.image_encoder,
            dino_path=args.dino_path,
            infer_steps=int(args.fm_infer_steps),
            stats_path=args.stats_path,
            attn_implementation=args.attn_implementation,
            vlm_backbone=args.vlm_backbone,
            vlm_path=vlm_path,
        ).cuda()
    elif args.head_type == "nf":
        model = QwenVLNFSFTModel(
            qwen_path=args.qwen_path,
            camera_names=camera_names,
            chunk_size=args.chunk_size,
            action_dim=args.action_dim,
            state_dim=args.state_dim,
            hidden_dim=args.hidden_dim,
            num_tasks=args.num_tasks,
            task_emb_dim=args.task_emb_dim,
            image_encoder=args.image_encoder,
            dino_path=args.dino_path,
            nf_depth=int(args.nf_depth),
            nf_width=int(args.nf_width),
            nf_num_res_blocks=int(args.nf_num_res_blocks),
            nf_mask_type=args.nf_mask_type,
            nf_coupling_type=args.nf_coupling_type,
            nf_s_bound=float(args.nf_s_bound),
            nf_noise_sigma=float(args.nf_noise_sigma),
            nf_learned_base_scale=bool(args.nf_learned_base_scale),
            stats_path=args.stats_path,
            attn_implementation=args.attn_implementation,
            vlm_backbone=args.vlm_backbone,
            vlm_path=vlm_path,
        ).cuda()
    elif args.head_type == "diffusion":
        model = QwenVLDiffusionSFTModel(
            qwen_path=args.qwen_path,
            camera_names=camera_names,
            chunk_size=args.chunk_size,
            action_dim=args.action_dim,
            state_dim=args.state_dim,
            hidden_dim=args.hidden_dim,
            num_tasks=args.num_tasks,
            task_emb_dim=args.task_emb_dim,
            image_encoder=args.image_encoder,
            dino_path=args.dino_path,
            train_steps=int(args.diffusion_steps),
            infer_steps=int(args.diffusion_infer_steps),
            stats_path=args.stats_path,
            attn_implementation=args.attn_implementation,
            vlm_backbone=args.vlm_backbone,
            vlm_path=vlm_path,
        ).cuda()
    else:
        model = QwenVLActSFTModel(
            qwen_path=args.qwen_path,
            camera_names=camera_names,
            chunk_size=args.chunk_size,
            action_dim=args.action_dim,
            state_dim=args.state_dim,
            hidden_dim=args.hidden_dim,
            num_tasks=args.num_tasks,
            task_emb_dim=args.task_emb_dim,
            image_encoder=args.image_encoder,
            dino_path=args.dino_path,
            use_task_prior=bool(args.use_task_prior),
            prior_mode=args.prior_mode,
            kl_weight=float(args.kl_weight),
            task_cls_weight=float(args.task_cls_weight),
            task_infonce_weight=float(args.task_infonce_weight),
            infonce_temp=float(args.infonce_temp),
            prior_sep_weight=float(args.prior_sep_weight),
            task_emb_init_std=float(args.task_emb_init_std),
            prior_mu_init_std=float(args.prior_mu_init_std),
            state_cond_hidden=int(args.state_cond_hidden),
            state_cond_no_task=bool(int(args.state_cond_no_task)),
            mog_K=int(args.mog_K),
            mog_entropy_weight=float(args.mog_entropy_weight),
            no_task_emb=bool(args.no_task_emb),
            free_bits=float(args.free_bits),
            cond_dropout_p=float(args.cond_dropout_p),
            use_res_z=bool(args.use_res_z),
            res_hidden=int(args.res_hidden),
            use_vq=bool(args.use_vq),
            vq_K=int(args.vq_K),
            vq_commit_weight=float(args.vq_commit_weight),
            z_film=bool(args.z_film),
            attn_implementation=args.attn_implementation,
            vlm_backbone=args.vlm_backbone,
            vlm_path=vlm_path,
        ).cuda()

    if is_main(rank):
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        print(f"[Model] total={n_total/1e6:.1f}M trainable={n_train/1e6:.1f}M (frozen={100*(1-n_train/n_total):.1f}%)")

    if world > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # ---------- Data ----------
    processor = AutoProcessor.from_pretrained(args.qwen_path)
    if args.dataset == "libero_spatial":
        libero_kwargs = dict(
            data_root=args.data_root,
            stats_path=args.stats_path,
            chunk_size=args.chunk_size,
            action_dim=args.action_dim,
            state_dim=args.state_dim,
            head_image_size=args.head_image_size,
        )
        if args.task_subset:
            libero_kwargs["task_subset"] = tuple(
                int(s) for s in args.task_subset.split(",") if s.strip() != "")
        full_dataset = LiberoSpatialMultiTaskDataset(**libero_kwargs)
    else:
        task_dirs = [s.strip() for s in args.task_dirs.split(",") if s.strip()] if args.task_dirs else None
        full_dataset = RoboTwin5TaskDataset(
            data_root=args.data_root,
            stats_path=args.stats_path,
            view_mode=args.view_mode,
            chunk_size=args.chunk_size,
            action_dim=args.action_dim,
            state_dim=args.state_dim,
            head_image_size=args.head_image_size,
            task_dirs=task_dirs,
            clean_prompt=bool(args.clean_prompt),
        )

    # Train / val split. Reproducible via seed (independent of rank/world).
    val_ratio = float(getattr(args, "val_split_ratio", 0.0) or 0.0)
    if val_ratio > 0:
        n_total = len(full_dataset)
        n_val = max(1, int(n_total * val_ratio))
        n_train = n_total - n_val
        gen = torch.Generator().manual_seed(int(args.seed))
        train_subset, val_subset = torch.utils.data.random_split(full_dataset, [n_train, n_val], generator=gen)
        dataset = train_subset
        if is_main(rank):
            print(f"[Data] train/val split = {n_train}/{n_val} (val_ratio={val_ratio:.2%})")
    else:
        dataset = full_dataset
        val_subset = None

    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, drop_last=True) if world > 1 else None
    loader = DataLoader(
        dataset,
        batch_size=2 if args.smoke_test else args.per_device_batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=0 if args.smoke_test else args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=build_collate_fn(processor),
    )

    # rank 0 only: small val loader for periodic best-ckpt selection
    val_loader = None
    if is_main(rank) and val_subset is not None and int(getattr(args, "val_eval_every", 0) or 0) > 0:
        val_loader = DataLoader(
            val_subset,
            batch_size=args.per_device_batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
            collate_fn=build_collate_fn(processor),
        )
    best_val_l1 = float("inf")

    # ---------- Optim ----------
    raw = model.module if isinstance(model, DDP) else model
    params = [p for p in raw.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    max_steps = 5 if args.smoke_test else args.max_steps
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=max_steps)

    # ---------- Train ----------
    model.train()
    raw.qwen.eval()  # keep backbone in eval

    step = 0
    log_buf = {"l1": 0.0, "kl": 0.0, "loss": 0.0, "n": 0}
    last_t = time.time()

    # ---------- Resume from ckpt_latest.pt if present (preemption-safe) ----------
    resume_path = Path(args.output_dir) / "ckpt_latest.pt"
    if not args.smoke_test and resume_path.exists():
        try:
            blob = torch.load(str(resume_path), map_location="cpu")
            sd = blob.get("trainable_state", blob.get("state_dict", {}))
            raw.load_state_dict(sd, strict=False)
            if "optimizer" in blob:
                optimizer.load_state_dict(blob["optimizer"])
            if "scheduler" in blob:
                scheduler.load_state_dict(blob["scheduler"])
            step = int(blob.get("step", 0))
            if is_main(rank):
                print(f"[resume] loaded ckpt_latest.pt at step {step}", flush=True)
        except Exception as e:
            if is_main(rank):
                print(f"[resume] WARN failed to load {resume_path}: {e}", flush=True)
            step = 0

    # ---------- Metrics buffers ----------
    metrics_dir = Path(args.output_dir) / "metrics"
    metrics_dir.mkdir(exist_ok=True, parents=True)

    # accumulators reset every metrics_every steps
    post_mu_buf = []      # list of (B, latent_dim) tensors
    post_tid_buf = []     # list of (B,) tensors
    per_task_l1_sum = torch.zeros(args.num_tasks)
    per_task_count = torch.zeros(args.num_tasks)

    def _compute_per_task_l1(a_hat, actions, is_pad, task_ids):
        # a_hat, actions: (B, T, A); is_pad: (B, T); task_ids: (B,)
        valid = (~is_pad).float().unsqueeze(-1)
        per_sample = (torch.abs(a_hat.float() - actions.float()) * valid).sum(dim=(1, 2)) \
                     / (valid.sum(dim=(1, 2)).clamp_min(1.0) * a_hat.size(-1))
        per_sample = per_sample.detach().cpu()
        return per_sample

    # KL anneal target (final) and ramp setup
    kl_target = float(args.kl_weight)
    kl_anneal_steps = int(args.kl_anneal_steps or 0)

    while step < max_steps:
        if sampler is not None:
            sampler.set_epoch(step // max(1, len(loader)))
        for batch in loader:
            # KL annealing: linearly ramp kl_weight 0 → kl_target over kl_anneal_steps
            if kl_anneal_steps > 0 and args.head_type == "cvae":
                kl_eff = kl_target * min(1.0, step / max(1, kl_anneal_steps))
                raw.action_head.kl_weight = float(kl_eff)
            batch_gpu = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}

            # action head expects head_image as float bfloat16 (matches its conv weights' dtype after model.cuda())
            batch_gpu["head_image"] = batch_gpu["head_image"].to(dtype=torch.float32)
            batch_gpu["qpos"] = batch_gpu["qpos"].to(dtype=torch.float32)
            batch_gpu["action_chunk"] = batch_gpu["action_chunk"].to(dtype=torch.float32)

            a_hat, loss_dict = model(
                pixel_values=batch_gpu["pixel_values"].to(dtype=torch.bfloat16),
                input_ids=batch_gpu["input_ids"],
                attention_mask=batch_gpu["attention_mask"],
                image_grid_thw=batch_gpu["image_grid_thw"],
                head_image=batch_gpu["head_image"],
                qpos=batch_gpu["qpos"],
                action_chunk=batch_gpu["action_chunk"],
                action_is_pad=batch_gpu["action_is_pad"],
                task_id=batch_gpu["task_id"],
            )
            loss = loss_dict["loss"] / args.grad_accum_steps
            loss.backward()

            # --- collect per-task metrics (rank 0 only to keep IO light) ---
            if is_main(rank):
                mu_q, _ = raw.get_last_posterior()
                if mu_q is not None:
                    post_mu_buf.append(mu_q.clone())
                    post_tid_buf.append(batch_gpu["task_id"].detach().cpu().clone())
                per_l1 = _compute_per_task_l1(a_hat, batch_gpu["action_chunk"],
                                              batch_gpu["action_is_pad"], batch_gpu["task_id"])
                for tid in range(args.num_tasks):
                    mask = (batch_gpu["task_id"].cpu() == tid)
                    if mask.any():
                        per_task_l1_sum[tid] += per_l1[mask].sum().item()
                        per_task_count[tid] += mask.sum().item()

            if (step + 1) % args.grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            log_buf["l1"] += loss_dict["l1"].item()
            log_buf["kl"] += loss_dict["kl"].item()
            log_buf["loss"] += loss_dict["loss"].item()
            if "task_cls_loss" in loss_dict:
                log_buf.setdefault("cls", 0.0)
                log_buf["cls"] += float(loss_dict["task_cls_loss"].item())
            if "prior_sep_loss" in loss_dict:
                log_buf.setdefault("sep", 0.0)
                log_buf["sep"] += float(loss_dict["prior_sep_loss"].item())
            if "kl_raw" in loss_dict:
                log_buf.setdefault("kl_raw", 0.0)
                log_buf["kl_raw"] += float(loss_dict["kl_raw"].item())
            if "kl_active_dims" in loss_dict:
                log_buf.setdefault("act_d", 0.0)
                log_buf["act_d"] += float(loss_dict["kl_active_dims"].item())
            if "fb_kl" in loss_dict:
                log_buf.setdefault("fb_kl", 0.0)
                log_buf["fb_kl"] += float(loss_dict["fb_kl"].item())
            if "vq_loss" in loss_dict:
                log_buf.setdefault("vq", 0.0)
                log_buf["vq"] += float(loss_dict["vq_loss"].item())
            if "vq_perp" in loss_dict:
                log_buf.setdefault("vq_perp", 0.0)
                log_buf["vq_perp"] += float(loss_dict["vq_perp"].item())
            if "res_scale" in loss_dict:
                log_buf.setdefault("res_s", 0.0)
                log_buf["res_s"] += float(loss_dict["res_scale"].item())
            log_buf["n"] += 1
            step += 1

            if is_main(rank) and (step % args.log_every == 0 or step == 1):
                dt = time.time() - last_t
                last_t = time.time()
                n = max(1, log_buf["n"])
                extra_str = ""
                if "cls" in log_buf:
                    extra_str += f" cls={log_buf['cls']/n:.4f}"
                if "sep" in log_buf:
                    extra_str += f" sep={log_buf['sep']/n:.4f}"
                if "fb_kl" in log_buf:
                    extra_str += (f" fb_kl={log_buf['fb_kl']/n:.4f}"
                                  f" kl_raw={log_buf.get('kl_raw',0)/n:.4f}"
                                  f" act_d={log_buf.get('act_d',0)/n:.2f}"
                                  f" kl_w={raw.action_head.kl_weight:.3f}")
                if "vq" in log_buf:
                    extra_str += (f" vq={log_buf['vq']/n:.4f}"
                                  f" vq_perp={log_buf.get('vq_perp',0)/n:.1f}")
                if "res_s" in log_buf:
                    extra_str += f" res_s={log_buf['res_s']/n:.3f}"
                print(f"[step {step:>6d}/{max_steps}] "
                      f"loss={log_buf['loss']/n:.4f} l1={log_buf['l1']/n:.4f} kl={log_buf['kl']/n:.4f}"
                      f"{extra_str} "
                      f"lr={scheduler.get_last_lr()[0]:.2e}  "
                      f"{args.log_every/dt:.2f} it/s",
                      flush=True)
                log_buf = {"l1": 0.0, "kl": 0.0, "loss": 0.0, "n": 0}  # extras keys rebuilt by setdefault

            if is_main(rank) and step % args.metrics_every == 0 and not args.smoke_test:
                # dump per-task latent posteriors
                if post_mu_buf:
                    mu_all = torch.cat(post_mu_buf, dim=0).numpy()
                    tid_all = torch.cat(post_tid_buf, dim=0).numpy()
                else:
                    mu_all = tid_all = None

                # compute prior (mu_p, logvar_p) for each task_id
                task_ids = torch.arange(args.num_tasks, dtype=torch.long).cuda()
                mu_p, logvar_p = raw.compute_prior_for_tasks(task_ids)

                # per-task L1 averages
                per_l1_avg = (per_task_l1_sum / per_task_count.clamp_min(1.0)).numpy()
                per_n = per_task_count.numpy()

                import numpy as _np
                out_npz = metrics_dir / f"metrics_step_{step:07d}.npz"
                _np.savez_compressed(
                    str(out_npz),
                    step=step,
                    use_task_prior=int(raw.use_task_prior),
                    posterior_mu=mu_all if mu_all is not None else _np.zeros((0, 32), dtype=_np.float32),
                    posterior_task_id=tid_all if tid_all is not None else _np.zeros((0,), dtype=_np.int64),
                    prior_mu=mu_p.numpy(),
                    prior_logvar=logvar_p.numpy(),
                    per_task_l1=per_l1_avg,
                    per_task_count=per_n,
                )
                print(f"[metrics] step {step}: dumped {out_npz.name} "
                      f"(post {0 if mu_all is None else len(mu_all)} samples, "
                      f"per_task_l1={[round(x,3) for x in per_l1_avg.tolist()]})",
                      flush=True)
                # reset buffers
                post_mu_buf.clear()
                post_tid_buf.clear()
                per_task_l1_sum.zero_()
                per_task_count.zero_()

            if is_main(rank) and step % args.save_every == 0 and not args.smoke_test:
                save_trainable(model, optimizer, scheduler, step, args.output_dir,
                               max_step_ckpts=int(getattr(args, "max_step_ckpts", 6)))

            # rank-0 best-ckpt selection by val L1
            if (is_main(rank) and val_loader is not None
                    and int(args.val_eval_every) > 0
                    and step % int(args.val_eval_every) == 0
                    and not args.smoke_test):
                vavg, vper, vn = evaluate_val_l1(model, val_loader, "cuda",
                                                 num_tasks=args.num_tasks,
                                                 max_samples=int(args.val_max_samples))
                print(f"[val ] step {step}: val_l1={vavg:.4f}  per_task={[round(float(x),4) for x in vper.tolist()]}  scanned={vn}",
                      flush=True)
                if vavg < best_val_l1 - 1e-6:
                    best_val_l1 = vavg
                    save_best_trainable(model, vavg, step, args.output_dir)
                    print(f"[val ] new best val_l1={vavg:.4f} → saved ckpt_best.pt", flush=True)

            if step >= max_steps:
                break

    if is_main(rank) and not args.smoke_test:
        save_trainable(model, optimizer, scheduler, step, args.output_dir,
                       max_step_ckpts=int(getattr(args, "max_step_ckpts", 6)))
        # Final val check
        if val_loader is not None:
            vavg, vper, vn = evaluate_val_l1(model, val_loader, "cuda",
                                             num_tasks=args.num_tasks,
                                             max_samples=int(args.val_max_samples))
            print(f"[val ] FINAL step {step}: val_l1={vavg:.4f}  per_task={[round(float(x),4) for x in vper.tolist()]}",
                  flush=True)
            if vavg < best_val_l1 - 1e-6:
                save_best_trainable(model, vavg, step, args.output_dir)
                print(f"[val ] FINAL is new best → saved ckpt_best.pt", flush=True)
        print("[done] final checkpoint saved")
    elif is_main(rank):
        print("[smoke_test] OK — model forward/backward verified for 5 steps")

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
