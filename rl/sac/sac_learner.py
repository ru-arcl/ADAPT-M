"""DDP SAC learner for QwenVL+ACT.

Polls actor shards directory, samples per-chunk files, runs SAC training step,
publishes latest snapshot for actor hot-reload.
"""

import argparse
import json
import math
import os
import pickle
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from transformers import AutoProcessor

try:
    import wandb
except Exception:
    wandb = None

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2]  # ADAPT-M-main package root
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rl.sac.qwenvl_act_sac_agent import (
    QwenVLActSACAgent, SACConfig,
)
from rl.common.sac_io import (
    NormStats, TASK_NAME_TO_ID, atomic_json_dump,
    dequantize_uint8, visual_uint8_to_pil_list, publish_snapshot,
)


def _build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--sft_args_path", required=True)
    p.add_argument("--sft_ckpt_path", required=True)
    p.add_argument("--qwen_path", default="/path/to/Code/ckpt_dir/Qwen3-VL-2B-Instruct")
    p.add_argument("--dino_path", default="/path/to/Code/ckpt_dir/dinov2-small")
    p.add_argument("--attn_implementation", default="flash_attention_2", choices=["flash_attention_2", "sdpa"])
    p.add_argument("--stats_path", required=True)
    p.add_argument("--sac_config", required=True)
    p.add_argument("--rollout_dir", required=True, help="root with shards/, shared/")
    # training
    p.add_argument("--per_device_train_batch_size", type=int, default=8)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--online_updates", type=int, default=200000)
    p.add_argument("--lr_actor", type=float, default=2e-4)
    p.add_argument("--lr_critic", type=float, default=4e-4)
    p.add_argument("--lr_alpha", type=float, default=8e-4)
    # data sampling
    p.add_argument("--poll_interval_steps", type=int, default=10)
    p.add_argument("--stable_polls", type=int, default=5)
    p.add_argument("--min_files_to_train", type=int, default=64)
    p.add_argument("--load_workers", type=int, default=8)
    # bc schedule
    p.add_argument("--bc_weight_init", type=float, default=0.5)
    p.add_argument("--bc_hold_steps", type=int, default=2000)
    p.add_argument("--bc_decay_steps", type=int, default=20000)
    p.add_argument("--bc_weight_min", type=float, default=0.05)
    p.add_argument("--bc_decay_method", default="cosine", choices=("linear", "cosine"))
    # snapshot
    p.add_argument("--publish_interval", type=int, default=200)
    p.add_argument("--snapshot_interval", type=int, default=2000)
    p.add_argument("--save_snapshot_history", type=int, default=1)
    # logging
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--wandb_enable", type=int, default=1)
    p.add_argument("--wandb_project", default="qwenvl-sac-rft-learner")
    p.add_argument("--wandb_run_name", default="")
    p.add_argument("--wandb_mode", default="offline")
    p.add_argument("--wandb_dir", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--robotwin_task_name", default="beat_block_hammer")
    return p


def _setup_distributed():
    if "RANK" not in os.environ:
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        return 0, 1, 0
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://")
    return rank, world, local_rank


def _compute_bc_weight(step, args):
    init = float(args.bc_weight_init); floor = float(args.bc_weight_min)
    hold = int(args.bc_hold_steps); decay = int(args.bc_decay_steps)
    if step < hold:
        return max(init, floor)
    if decay <= 0:
        return max(init, floor)
    prog = (step - hold) / float(decay)
    if prog >= 1.0:
        return floor
    if args.bc_decay_method == "cosine":
        val = init * 0.5 * (1.0 + math.cos(math.pi * prog))
    else:
        val = init * (1.0 - prog)
    return max(val, floor)


class PerChunkSampler:
    def __init__(self, shards_dir: str, stable_polls=5, rank=0, world=1, load_workers=8):
        self._dir = Path(shards_dir)
        self._files: List[str] = []
        self._last_count = -1; self._stable_count = 0
        self._stable_target = max(int(stable_polls), 1)
        self._frozen = False
        self._rank = int(rank); self._world = max(int(world), 1)
        self._pool = ThreadPoolExecutor(max_workers=max(int(load_workers), 1))

    def num_files(self): return len(self._files)
    def is_frozen(self): return self._frozen

    def maybe_refresh(self):
        if self._frozen:
            return len(self._files)
        if not self._dir.exists():
            return 0
        files = sorted(str(p) for p in self._dir.glob("shard_*.pkl"))
        cur = len(files)
        if cur == self._last_count:
            self._stable_count += 1
        else:
            self._stable_count = 0
            self._last_count = cur
        self._files = files
        if cur > 0 and self._stable_count >= self._stable_target:
            self._frozen = True
        return cur

    @staticmethod
    def _load_one(fp):
        try:
            with open(fp, "rb") as f:
                payload = pickle.load(f)
        except Exception:
            return None
        if isinstance(payload, dict) and "chunk" in payload:
            return payload["chunk"]
        return payload

    def sample(self, n):
        if n <= 0 or not self._files:
            return []
        paths = random.choices(self._files, k=int(n))
        results = list(self._pool.map(self._load_one, paths))
        return [r for r in results if r is not None]


def _decode_and_collate(chunks: List[dict], processor, head_tf, stats,
                        chunk_size: int, action_dim: int, qpos_dim: int,
                        device: torch.device) -> Optional[dict]:
    """Take a list of decoded chunks, build a batch dict for SAC forward."""
    chunks = [c for c in chunks if c is not None and "visual_observation" in c]
    if not chunks:
        return None
    B = len(chunks)
    pil_lists = []
    next_pil_lists = []
    prompts = []
    head_tensors = []
    next_head_tensors = []
    qpos_raws = []
    next_qpos_raws = []
    actions = []
    rewards = []
    terminals = []
    masks = []
    valids = []
    task_ids = []
    mcs = []

    for ch in chunks:
        vis = ch["visual_observation"]                 # uint8 (num_cam, 3, H, W)
        nxt = ch["next_visual_observation"]
        pil_lists.append(visual_uint8_to_pil_list(vis))
        next_pil_lists.append(visual_uint8_to_pil_list(nxt))
        # head_tensor: dequantize uint8 -> float [0,1], no resize needed (already correct size at actor)
        head_tensors.append(dequantize_uint8(vis))
        next_head_tensors.append(dequantize_uint8(nxt))
        prompts.append(ch.get("instruction", ""))
        qpos_raws.append(ch["pose_observation"])
        next_qpos_raws.append(ch["next_pose_observation"])
        actions.append(ch["action_chunk"])             # (chunk_size, action_dim)
        rewards.append(ch["rewards"])
        terminals.append(ch["terminals"])
        masks.append(ch["masks"])
        valids.append(ch["valid"])
        task_ids.append(int(ch.get("task_id", 0)))
        mcs.append(float(ch.get("mc_returns", 0.0)))

    head_image = torch.stack(head_tensors, dim=0).to(device, dtype=torch.float32, non_blocking=True)
    next_head_image = torch.stack(next_head_tensors, dim=0).to(device, dtype=torch.float32, non_blocking=True)
    qpos_raw_np = np.stack([q.cpu().numpy() if torch.is_tensor(q) else np.asarray(q) for q in qpos_raws], axis=0)
    next_qpos_raw_np = np.stack(
        [q.cpu().numpy() if torch.is_tensor(q) else np.asarray(q) for q in next_qpos_raws], axis=0
    )
    qpos = torch.from_numpy(stats.normalize_qpos(qpos_raw_np)).to(device, dtype=torch.float32)
    next_qpos = torch.from_numpy(stats.normalize_qpos(next_qpos_raw_np)).to(device, dtype=torch.float32)
    action_chunk_data = torch.stack(actions, dim=0).to(device, dtype=torch.float32)
    rewards_t = torch.stack(rewards, dim=0).to(device, dtype=torch.float32)
    terminals_t = torch.stack(terminals, dim=0).to(device, dtype=torch.float32)
    masks_t = torch.stack(masks, dim=0).to(device, dtype=torch.float32)
    mc_t = torch.tensor(mcs, device=device, dtype=torch.float32)
    task_id_t = torch.tensor(task_ids, device=device, dtype=torch.long)

    proc = processor(
        text=[processor.apply_chat_template(
            [{"role": "user",
              "content": [{"type": "image", "image": im} for im in pls] + [{"type": "text", "text": p}]}],
            tokenize=False, add_generation_prompt=True,
        ) for pls, p in zip(pil_lists, prompts)],
        images=[im for pls in pil_lists for im in pls],
        padding=True, return_tensors="pt",
    )
    next_proc = processor(
        text=[processor.apply_chat_template(
            [{"role": "user",
              "content": [{"type": "image", "image": im} for im in pls] + [{"type": "text", "text": p}]}],
            tokenize=False, add_generation_prompt=True,
        ) for pls, p in zip(next_pil_lists, prompts)],
        images=[im for pls in next_pil_lists for im in pls],
        padding=True, return_tensors="pt",
    )
    pixel_values = proc["pixel_values"].to(device, dtype=torch.bfloat16, non_blocking=True)
    input_ids = proc["input_ids"].to(device, non_blocking=True)
    attention_mask = proc["attention_mask"].to(device, non_blocking=True)
    image_grid_thw = proc.get("image_grid_thw", None)
    if image_grid_thw is not None:
        image_grid_thw = image_grid_thw.to(device, non_blocking=True)
    next_pixel_values = next_proc["pixel_values"].to(device, dtype=torch.bfloat16, non_blocking=True)
    next_input_ids = next_proc["input_ids"].to(device, non_blocking=True)
    next_attention_mask = next_proc["attention_mask"].to(device, non_blocking=True)
    next_image_grid_thw = next_proc.get("image_grid_thw", None)
    if next_image_grid_thw is not None:
        next_image_grid_thw = next_image_grid_thw.to(device, non_blocking=True)

    return {
        "pixel_values": pixel_values, "input_ids": input_ids,
        "attention_mask": attention_mask, "image_grid_thw": image_grid_thw,
        "head_image": head_image,
        "next_head_image": next_head_image,
        "next_pixel_values": next_pixel_values,
        "next_input_ids": next_input_ids, "next_attention_mask": next_attention_mask,
        "next_image_grid_thw": next_image_grid_thw,
        "qpos": qpos, "next_qpos": next_qpos,
        "action_chunk_data": action_chunk_data,
        "rewards": rewards_t, "terminals": terminals_t, "masks": masks_t,
        "mc_returns": mc_t, "task_id": task_id_t,
    }


def main():
    args = _build_parser().parse_args()
    rank, world, local_rank = _setup_distributed()
    is_main = rank == 0

    rollout_root = Path(args.rollout_dir)
    shards_dir = rollout_root / "shards"
    shared_dir = rollout_root / "shared"
    shared_dir.mkdir(parents=True, exist_ok=True)
    hist_dir = shared_dir / "learner_update_snapshots"
    if is_main and int(args.save_snapshot_history):
        hist_dir.mkdir(parents=True, exist_ok=True)

    base_seed = int(args.seed) + rank
    random.seed(base_seed); np.random.seed(base_seed % (2**32 - 1))
    torch.manual_seed(base_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(base_seed)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    sac_cfg_dict = json.load(open(args.sac_config))
    # drop comment-style underscore keys
    sac_cfg_dict = {k: v for k, v in sac_cfg_dict.items() if not k.startswith("_")}
    sac_cfg = SACConfig(**sac_cfg_dict)
    agent = QwenVLActSACAgent(
        sft_args_path=args.sft_args_path, sft_ckpt_path=args.sft_ckpt_path,
        qwen_path=args.qwen_path, dino_path=args.dino_path, sac_cfg=sac_cfg,
        task_id_for_rl=TASK_NAME_TO_ID.get(args.robotwin_task_name, 0),
        attn_implementation=args.attn_implementation,
    ).to(device)
    if world > 1:
        agent_ddp = DDP(agent, device_ids=[local_rank], output_device=local_rank,
                        find_unused_parameters=True, broadcast_buffers=False)
    else:
        agent_ddp = agent
    agent_mod = agent_ddp.module if hasattr(agent_ddp, "module") else agent_ddp

    # optimizers
    actor_params = list(agent_mod.residual_policy.parameters())
    critic_params = list(agent_mod.qf1.parameters()) + list(agent_mod.qf2.parameters())
    alpha_params = [agent_mod.log_alpha_action] if agent_mod.log_alpha_action.requires_grad else []
    actor_opt = torch.optim.AdamW(actor_params, lr=float(args.lr_actor), betas=(0.9, 0.95))
    critic_opt = torch.optim.AdamW(critic_params, lr=float(args.lr_critic), betas=(0.9, 0.95))
    alpha_opt = torch.optim.AdamW(alpha_params, lr=float(args.lr_alpha)) if alpha_params else None

    processor = AutoProcessor.from_pretrained(args.qwen_path)
    head_tf = T.Compose([T.Resize((agent_mod.head_image_size, agent_mod.head_image_size)), T.ToTensor()])
    stats = NormStats(args.stats_path)
    sampler = PerChunkSampler(str(shards_dir), int(args.stable_polls), rank, world,
                              load_workers=int(args.load_workers))

    snapshot_path = str(shared_dir / "latest_rl_snapshot.pt")
    wandb_run = None
    if is_main and int(args.wandb_enable) and wandb is not None and args.wandb_mode != "disabled":
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or f"learner_rank0",
            mode=args.wandb_mode,
            dir=args.wandb_dir or str(shared_dir / "wandb" / "online"),
            reinit="finish_previous",
            config=vars(args) | {"chunk_size": sac_cfg.chunk_size},
        )

    bs = int(args.per_device_train_batch_size)
    min_files = max(int(args.min_files_to_train), bs)
    step = 0
    total = int(args.online_updates)
    pbar = tqdm(total=total, desc="learner", dynamic_ncols=True) if is_main else None

    if is_main:
        print(f"[Learner] rank={rank}/{world} bs={bs} chunk={sac_cfg.chunk_size} "
              f"shards={shards_dir} snapshot_target={snapshot_path}", flush=True)

    while step < total:
        # refresh shard list periodically
        if not sampler.is_frozen() and step % int(args.poll_interval_steps) == 0:
            cur = sampler.maybe_refresh()
            if is_main and (step % 100 == 0 or sampler.is_frozen()):
                print(f"[Learner] step={step} sampler_files={cur} frozen={sampler.is_frozen()}", flush=True)

        # wait for enough data on all ranks
        local_ready = 1 if sampler.num_files() >= min_files else 0
        if world > 1:
            t = torch.tensor([local_ready], device=device, dtype=torch.int32)
            dist.all_reduce(t, op=dist.ReduceOp.MIN)
            ready = int(t.item()) == 1
        else:
            ready = local_ready == 1
        if not ready:
            if pbar is not None:
                pbar.set_postfix_str(f"wait files={sampler.num_files()}", refresh=False)
            time.sleep(1.0)
            continue

        for micro in range(int(args.grad_accum_steps)):
            samples = sampler.sample(bs)
            batch = _decode_and_collate(samples, processor, head_tf, stats,
                                        chunk_size=sac_cfg.chunk_size,
                                        action_dim=sac_cfg.action_dim, qpos_dim=sac_cfg.state_dim,
                                        device=device)
            if batch is None:
                continue
            bc_w = _compute_bc_weight(step, args)
            outputs = agent_ddp(bc_weight_override=bc_w, **batch)
            loss = outputs["loss"] / float(args.grad_accum_steps)
            loss.backward()

        # step grouped optimizers
        torch.nn.utils.clip_grad_norm_(actor_params, max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(critic_params, max_norm=1.0)
        actor_opt.step(); critic_opt.step()
        if alpha_opt is not None:
            alpha_opt.step()
        agent_mod.soft_update_target()
        actor_opt.zero_grad(set_to_none=True); critic_opt.zero_grad(set_to_none=True)
        if alpha_opt is not None:
            alpha_opt.zero_grad(set_to_none=True)

        step += 1
        if pbar is not None:
            pbar.update(1)
            pbar.set_postfix(loss=float(outputs["loss"].detach().item()),
                             bc=bc_w, refresh=False)

        if is_main and step % int(args.log_interval) == 0 and wandb_run is not None:
            log = {
                "learner/step": int(step),
                "learner/sampler_num_files": int(sampler.num_files()),
                "learner/sampler_frozen": int(sampler.is_frozen()),
                "learner/loss": float(outputs["loss"].detach().item()),
                "learner/critic_loss": float(outputs["critic_loss"].item()),
                "learner/actor_loss": float(outputs["actor_loss"].item()),
                "learner/actor_obj": float(outputs["actor_obj"].item()),
                "learner/bc_loss": float(outputs["bc_loss"].item()),
                "learner/alpha": float(outputs["alpha"].item()),
                "learner/q1_mean": float(outputs["q1_mean"].item()),
                "learner/q_target_mean": float(outputs["q_target_mean"].item()),
                "learner/log_pi_mean": float(outputs["log_pi_mean"].item()),
                "learner/std_mean": float(outputs["std_mean"].item()),
                "learner/bc_weight": float(bc_w),
            }
            wandb.log(log)

        # publish latest snapshot
        if is_main and step % int(args.publish_interval) == 0:
            try:
                publish_snapshot(agent_mod, snapshot_path, step=step)
            except Exception as e:
                print(f"[Learner] publish failed: {e}", flush=True)

        # versioned history snapshot
        if (is_main and int(args.save_snapshot_history)
                and step > 0 and step % int(args.snapshot_interval) == 0):
            try:
                publish_snapshot(agent_mod, str(hist_dir / f"learner_step_{step:08d}.pt"), step=step)
            except Exception as e:
                print(f"[Learner] history save failed: {e}", flush=True)

    if pbar is not None:
        pbar.close()
    if is_main and wandb_run is not None:
        wandb.finish()
    if world > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
