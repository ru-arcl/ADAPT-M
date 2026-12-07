"""Reconstruct metrics_*.npz dumps from a finished training run's saved ckpts.

Use when training finished WITHOUT in-loop metric collection — loads each
ckpt_step_XXXXXXX.pt, restores model state, runs forward over N sample
batches per task, and writes metrics_step_XXXXXXX.npz into <output_dir>/metrics/.

Usage:
    python -m sft.recompute_metrics \
        --output_dir /path/to/run \
        --samples_per_task 1000
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from transformers import AutoProcessor

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[1]  # ADAPT-M-main package root
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from models.qwenvl_act_model import QwenVLActSFTModel
from datasets.dataset_multitask import (
    RoboTwin5TaskDataset, build_collate_fn,
)


def collect_one_ckpt(model, loader, num_tasks):
    """Run a forward pass over `loader`, capture posterior μ_q per task + L1 per task."""
    model.eval()
    mu_all = []
    tid_all = []
    per_l1_sum = torch.zeros(num_tasks)
    per_n = torch.zeros(num_tasks)
    with torch.no_grad():
        for batch in loader:
            batch_gpu = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            for k in ("head_image", "qpos", "action_chunk"):
                batch_gpu[k] = batch_gpu[k].to(dtype=torch.float32)
            a_hat, _ = model(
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
            mu_q, _ = model.get_last_posterior()
            if mu_q is not None:
                mu_all.append(mu_q.cpu())
                tid_all.append(batch_gpu["task_id"].cpu())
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

    task_ids = torch.arange(num_tasks, dtype=torch.long).cuda()
    mu_p, logvar_p = model.compute_prior_for_tasks(task_ids)
    return {
        "posterior_mu": torch.cat(mu_all, dim=0).numpy() if mu_all else np.zeros((0, 32), np.float32),
        "posterior_task_id": torch.cat(tid_all, dim=0).numpy() if tid_all else np.zeros((0,), np.int64),
        "prior_mu": mu_p.numpy(),
        "prior_logvar": logvar_p.numpy(),
        "per_task_l1": (per_l1_sum / per_n.clamp_min(1.0)).numpy(),
        "per_task_count": per_n.numpy(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", required=True, help="training run output dir")
    p.add_argument("--qwen_path", default="/path/to/Code/ckpt_dir/Qwen3-VL-2B-Instruct")
    p.add_argument("--dino_path", default="/path/to/Code/ckpt_dir/dinov2-small")
    p.add_argument("--data_root", default="/path/to/Code/Dataset/robotwin_internvl_data_D405_filterd")
    p.add_argument("--stats_path",
                   default="/path/to/Code/Dataset/robotwin_internvl_data_D405_filterd/dataset_stats_all_task.pkl")
    p.add_argument("--samples_per_task", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=8)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    metrics_dir = out_dir / "metrics"
    metrics_dir.mkdir(exist_ok=True, parents=True)

    train_args_path = out_dir / "args.json"
    with open(train_args_path) as f:
        ta = json.load(f)

    # The dumped metrics are the CVAE posterior/prior (get_last_posterior,
    # compute_prior_for_tasks) -- neither exists on the diffusion / flowmatch / nf wrappers,
    # and this script builds only QwenVLActSFTModel, so a non-CVAE run would load under
    # strict=False into a randomly initialised head.
    # TODO: define what "metrics" mean for the latent-free heads, then dispatch.
    head_type = str(ta.get("head_type", "cvae"))
    if head_type != "cvae":
        raise ValueError(
            f"{train_args_path} has head_type={head_type!r}; sft/recompute_metrics.py only "
            f"supports the CVAE head (it dumps the latent posterior/prior, which the "
            f"{head_type} head does not have)."
        )

    camera_names = ["head_camera"] if ta["view_mode"] == "1view" else \
                   ["head_camera", "left_hand_camera", "right_hand_camera"]
    num_tasks = ta["num_tasks"]

    model = QwenVLActSFTModel(
        qwen_path=args.qwen_path,
        camera_names=camera_names,
        chunk_size=ta["chunk_size"],
        action_dim=ta["action_dim"],
        state_dim=ta["state_dim"],
        hidden_dim=ta["hidden_dim"],
        num_tasks=num_tasks,
        task_emb_dim=ta["task_emb_dim"],
        image_encoder=ta.get("image_encoder", "dinov2"),
        dino_path=args.dino_path,
        use_task_prior=bool(ta.get("use_task_prior", 1)),
    ).cuda()

    processor = AutoProcessor.from_pretrained(args.qwen_path)
    full = RoboTwin5TaskDataset(
        data_root=args.data_root,
        stats_path=args.stats_path,
        view_mode=ta["view_mode"],
        chunk_size=ta["chunk_size"],
        action_dim=ta["action_dim"],
        state_dim=ta["state_dim"],
        head_image_size=224,
    )
    # subset: K samples per task
    rng = np.random.RandomState(0)
    by_task = {}
    for i, (tid, _, _) in enumerate(full.samples):
        by_task.setdefault(tid, []).append(i)
    subset_idx = []
    for tid, lst in by_task.items():
        k = min(args.samples_per_task, len(lst))
        subset_idx.extend(rng.choice(lst, k, replace=False).tolist())
    subset = Subset(full, subset_idx)
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, num_workers=2,
                        collate_fn=build_collate_fn(processor))
    print(f"[recompute] {len(subset)} samples across {num_tasks} tasks")

    ckpts = sorted(out_dir.glob("ckpt_step_*.pt"),
                   key=lambda p: int(re.search(r"_step_(\d+)", p.name).group(1)))
    print(f"[recompute] found {len(ckpts)} ckpts in {out_dir}")

    for ck in ckpts:
        step = int(re.search(r"_step_(\d+)", ck.name).group(1))
        out_npz = metrics_dir / f"metrics_step_{step:07d}.npz"
        if out_npz.exists():
            print(f"  -- skip step {step} (exists)")
            continue
        blob = torch.load(ck, map_location="cpu")
        msg = model.load_state_dict(blob["trainable_state"], strict=False)
        # ignore qwen + backbone missing keys (frozen, weights still loaded from base)
        print(f"  ++ ckpt step={step}, running forward over subset...")
        m = collect_one_ckpt(model, loader, num_tasks)
        np.savez_compressed(
            str(out_npz),
            step=step,
            use_task_prior=int(model.use_task_prior),
            **m,
        )
        print(f"     -> {out_npz.name}   per_task_l1={[round(x,3) for x in m['per_task_l1'].tolist()]}")

    print(f"[done] metrics recomputed under {metrics_dir}")


if __name__ == "__main__":
    main()
