"""SAC rollout actor for QwenVL+ACT.

Per-chunk shard writing format compatible with sac_learner (CHUNK_FORMAT_VERSION
in sac_io.py). Single process, drives one or more vec-envs, periodically reloads
the learner's latest snapshot.
"""

import argparse
import json
import os
import pickle
import sys
import time
from collections import deque
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from transformers import AutoProcessor

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2]  # ADAPT-M-main package root
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import wandb
except Exception:
    wandb = None

from rl.sac.qwenvl_act_sac_agent import (
    QwenVLActSACAgent, SACConfig,
)
from rl.common.sac_io import (
    NormStats, TASK_NAME_TO_ID, atomic_pickle_dump, atomic_json_dump, safe_read_json,
    quantize_uint8, make_chunk_payload, load_snapshot_into,
)
from rl.env.legacy_loader import load_legacy_module


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    # paths
    p.add_argument("--sft_args_path", required=True,
                   help="Path to SFT args.json (sibling of ckpt)")
    p.add_argument("--sft_ckpt_path", required=True)
    p.add_argument("--qwen_path", default="/path/to/Code/ckpt_dir/Qwen3-VL-2B-Instruct")
    p.add_argument("--dino_path", default="/path/to/Code/ckpt_dir/dinov2-small")
    p.add_argument("--attn_implementation", default="flash_attention_2", choices=["flash_attention_2", "sdpa"])
    p.add_argument("--stats_path", required=True)
    p.add_argument("--sac_config", required=True, help="JSON file with SAC hyperparameters")
    # rollout io
    p.add_argument("--rollout_dir", required=True, help="Root dir; will create shards/, shared/")
    p.add_argument("--actor_id", default="actor_0")
    p.add_argument("--max_chunks_per_actor", type=int, default=2000)
    p.add_argument("--reload_interval_s", type=float, default=20.0,
                   help="Min seconds between snapshot polls")
    # env config
    p.add_argument("--env_num", type=int, default=4)
    p.add_argument("--max_rollout_episodes", type=int, default=1_000_000)
    p.add_argument("--max_rollout_steps_per_episode", type=int, default=120)
    p.add_argument("--robotwin_task_name", default="beat_block_hammer")
    p.add_argument("--robotwin_task_config", default="demo_randomized")
    p.add_argument("--robotwin_ckpt_setting", default="demo_randomized")
    p.add_argument("--robotwin_instruction_type", default="unseen")
    p.add_argument("--robotwin_root", default="/path/to/Code/VLA_RL_litao_0327_RL_LOOP/RoboTwin")
    p.add_argument("--robotwin_seed_file", default="")
    p.add_argument("--robotwin_env_gpu_ids", default="", help="comma-separated env GPU ids")
    p.add_argument("--robotwin_instruction", default="Grab the hammer and hit the block.",
                   help="Fallback instruction text if env doesn't provide one")
    # env selection (robotwin sim vs LIBERO sim)
    p.add_argument("--env_type", choices=["robotwin", "libero"], default="robotwin")
    p.add_argument("--libero_task_id", type=int, default=0, help="(libero) LIBERO task id to RFT on")
    p.add_argument("--libero_suite", default="libero_spatial")
    p.add_argument("--libero_resolution", type=int, default=256)
    # reward shaping
    p.add_argument("--base_penalty", type=float, default=-0.001)
    p.add_argument("--success_reward", type=float, default=1.0)
    p.add_argument("--fail_penalty", type=float, default=-1.0)
    p.add_argument("--discount", type=float, default=0.99)
    # device
    p.add_argument("--local_rank", type=int, default=-1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--actor_seed_offset", type=int, default=0)
    # wandb
    p.add_argument("--wandb_enable", type=int, default=1)
    p.add_argument("--wandb_project", default="qwenvl-sac-rft")
    p.add_argument("--wandb_run_name", default="")
    p.add_argument("--wandb_mode", default="offline")
    p.add_argument("--wandb_dir", default="")
    return p


def _resolve_local_rank(cli_local_rank: int) -> int:
    if cli_local_rank >= 0:
        return int(cli_local_rank)
    for k in ("LOCAL_RANK", "SLURM_LOCALID"):
        v = os.environ.get(k)
        if v:
            try:
                return int(v)
            except ValueError:
                pass
    return 0


def _build_legacy_for_env():
    """Load the legacy module just for env-builder helpers (no model load).

    EXTERNAL DEPENDENCY: the RoboTwin simulator + the legacy env-builder module are
    NOT vendored into ADAPT-M-main. These defaults point at the original VLA_RL repo
    where the env lives; override with env vars ADAPTM_LEGACY_ENV_PATH /
    ADAPTM_LEGACY_REPO_ROOT when running elsewhere.
    """
    legacy_path = os.environ.get(
        "ADAPTM_LEGACY_ENV_PATH",
        "/path/to/Code/VLA_RL_litao_0327_RL_LOOP/InternVL/internvl_chat/internvl/train/0513_RoboTwin_RL_loop_latent_residual_SAC.py")
    extra_sys = os.environ.get(
        "ADAPTM_LEGACY_REPO_ROOT",
        "/path/to/Code/VLA_RL_litao_0327_RL_LOOP/InternVL/internvl_chat")
    return load_legacy_module(legacy_path=legacy_path, extra_sys_path=extra_sys)


def _build_processor_and_transform(qwen_path, head_image_size):
    proc = AutoProcessor.from_pretrained(qwen_path)
    tf = T.Compose([T.Resize((head_image_size, head_image_size)), T.ToTensor()])
    return proc, tf


def _build_qwen_batch(processor, pil_lists, prompts):
    """Run Qwen processor over a batch; return tensors on CPU."""
    msgs = [
        [{"role": "user",
          "content": [{"type": "image", "image": im} for im in pls] + [{"type": "text", "text": p}]}]
        for pls, p in zip(pil_lists, prompts)
    ]
    texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
    flat_imgs = [im for pls in pil_lists for im in pls]
    out = processor(text=texts, images=flat_imgs, padding=True, return_tensors="pt")
    return out


def _obs_to_qpos_pil(obs_list, camera_names):
    """Pull (qpos_raw_np, pil_list_per_env) out of vec env observations."""
    qposes = []
    pil_lists = []
    for obs in obs_list:
        # qpos
        ja = obs.get("joint_action", {})
        if "vector" in ja:
            q = np.asarray(ja["vector"], dtype=np.float32)
        else:
            pieces = []
            for k in ("left_arm", "left_gripper", "right_arm", "right_gripper"):
                v = ja.get(k)
                if v is None: continue
                if np.isscalar(v):
                    pieces.append(np.asarray([v], dtype=np.float32))
                else:
                    pieces.append(np.asarray(v, dtype=np.float32).reshape(-1))
            q = np.concatenate(pieces, axis=0) if pieces else np.zeros(14, dtype=np.float32)
        qposes.append(q)
        # pils per cam
        pls = []
        for cam in camera_names:
            img = obs["observation"][cam]["rgb"]  # HWC uint8
            pls.append(Image.fromarray(img).convert("RGB"))
        pil_lists.append(pls)
    return np.stack(qposes, axis=0), pil_lists


def main():
    args = _build_parser().parse_args()
    args.seed = int(args.seed) + int(args.actor_seed_offset)

    # rollout dirs
    rollout_root = Path(args.rollout_dir)
    shards_dir = rollout_root / "shards"
    shared_dir = rollout_root / "shared"
    shards_dir.mkdir(parents=True, exist_ok=True)
    shared_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = shared_dir / "actor_metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / f"{args.actor_id}.json"

    # wandb
    wandb_run = None
    if int(args.wandb_enable) and wandb is not None and args.wandb_mode != "disabled":
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or args.actor_id,
            mode=args.wandb_mode,
            dir=args.wandb_dir or str(shared_dir / "wandb" / args.actor_id),
            reinit="finish_previous",
            config=vars(args),
        )

    local_rank = _resolve_local_rank(int(args.local_rank))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.cuda.set_device(local_rank) if torch.cuda.is_available() else None
    print(f"[Actor] device={device} actor_id={args.actor_id} seed={args.seed}", flush=True)

    # --- SAC agent (frozen base + residual + critic) ---
    sac_cfg_dict = json.load(open(args.sac_config))
    sac_cfg_dict = {k: v for k, v in sac_cfg_dict.items() if not k.startswith("_")}
    sac_cfg = SACConfig(**sac_cfg_dict)
    rl_task_id = (int(args.libero_task_id) if args.env_type == "libero"
                  else TASK_NAME_TO_ID.get(args.robotwin_task_name, 0))
    agent = QwenVLActSACAgent(
        sft_args_path=args.sft_args_path,
        sft_ckpt_path=args.sft_ckpt_path,
        qwen_path=args.qwen_path,
        dino_path=args.dino_path,
        sac_cfg=sac_cfg,
        task_id_for_rl=rl_task_id,
        attn_implementation=args.attn_implementation,
    ).to(device).eval()
    head_image_size = agent.head_image_size

    processor, head_tf = _build_processor_and_transform(args.qwen_path, head_image_size)
    stats = NormStats(args.stats_path)

    # --- env (RoboTwin sim or LIBERO sim) ---
    if args.env_type == "libero":
        from rl.env.libero_vec_env import (
            make_libero_train_envs, shape_step_rewards as _libero_shape, LIBERO_CAMERAS,
        )
        env, init_obs, instruction, seed_scheduler, _seeds = make_libero_train_envs(
            libero_task_id=int(args.libero_task_id), env_num=int(args.env_num),
            resolution=int(args.libero_resolution), seed=int(args.seed),
            max_steps=int(args.max_rollout_steps_per_episode), suite_name=args.libero_suite,
        )
        env_num = env.env_num
        camera_names = list(LIBERO_CAMERAS)
        rollout_instruction = instruction
        def reward_shaper(raw_reward, steps):
            return _libero_shape(raw_reward, steps, int(args.max_rollout_steps_per_episode),
                                 float(args.base_penalty), float(args.success_reward), float(args.fail_penalty))
        print(f"[Actor] LIBERO env built. env_num={env_num} task_id={args.libero_task_id} "
              f"instr='{instruction}'", flush=True)
    else:
        legacy = _build_legacy_for_env()
        # mimic the args structure expected by legacy.build_robotwin_train_envs
        class _EnvArgs: pass
        eargs = _EnvArgs()
        eargs.robotwin_root = args.robotwin_root
        eargs.robotwin_task_name = args.robotwin_task_name
        eargs.robotwin_task_config = args.robotwin_task_config
        eargs.robotwin_ckpt_setting = args.robotwin_ckpt_setting
        eargs.robotwin_instruction_type = args.robotwin_instruction_type
        eargs.robotwin_seed_file = args.robotwin_seed_file
        eargs.robotwin_env_gpu_ids = args.robotwin_env_gpu_ids
        eargs.env_num = int(args.env_num)
        eargs.seed = int(args.seed)
        eargs.robotwin_eval_video_log = False

        env, init_obs, task_instructions, seed_scheduler, _seeds = legacy.build_robotwin_train_envs(eargs)
        env_num = legacy.get_robotwin_vec_env_num(env)
        rollout_instruction = args.robotwin_instruction
        def reward_shaper(raw_reward, steps):
            return legacy.shape_step_rewards_112225(
                raw_reward=raw_reward, steps=steps,
                max_steps=int(args.max_rollout_steps_per_episode),
                base_penalty=float(args.base_penalty), success_reward=float(args.success_reward),
                fail_penalty=float(args.fail_penalty))
        print(f"[Actor] env built. env_num={env_num} task={args.robotwin_task_name}", flush=True)

        # Set camera_names based on SFT view_mode; use env-actual names (no '_hand' suffix).
        view_mode = agent.sft_args.get("view_mode", "1view")
        if view_mode == "1view":
            camera_names = ["head_camera"]
        elif view_mode == "3view":
            camera_names = ["head_camera", "left_camera", "right_camera"]
        else:
            raise ValueError(f"unknown view_mode={view_mode}")

    # Verify all requested cameras exist in env obs
    obs0 = init_obs[0] if isinstance(init_obs, list) else init_obs
    missing = [c for c in camera_names if c not in obs0.get("observation", {})]
    if missing:
        avail = list(obs0.get("observation", {}).keys())
        raise RuntimeError(f"env obs missing cameras {missing}; available={avail}")
    num_cam = len(camera_names)
    print(f"[Actor] env_type={args.env_type} camera_names={camera_names}", flush=True)

    chunk_size = sac_cfg.chunk_size
    action_dim = sac_cfg.action_dim
    qpos_dim = sac_cfg.state_dim
    max_per_actor = max(1, int(args.max_chunks_per_actor))
    next_slot = 0
    # resume cyclic slot pointer if files exist
    existing = list(shards_dir.glob(f"shard_{args.actor_id}_*.pkl"))
    if existing:
        slots = []
        for p in existing:
            try:
                slots.append(int(p.stem.rsplit("_", 1)[-1]))
            except Exception:
                pass
        if slots:
            next_slot = (max(slots) + 1) % max_per_actor

    snapshot_path = str(shared_dir / "latest_rl_snapshot.pt")
    snapshot_meta_path = shared_dir / "latest_rl_snapshot.pt.meta.json"
    last_seen_step = -1
    last_seen_mtime = -1.0
    last_reload_t = 0.0

    def _try_reload(trigger: str):
        nonlocal last_seen_step, last_seen_mtime, last_reload_t
        if not os.path.exists(snapshot_path):
            return
        if time.time() - last_reload_t < float(args.reload_interval_s):
            return
        cur_mt = os.path.getmtime(snapshot_path)
        cur_step = None
        meta = safe_read_json(snapshot_meta_path)
        if isinstance(meta, dict):
            try:
                cur_step = int(meta.get("step", -1))
            except Exception:
                cur_step = None
        should = False
        if cur_step is not None and cur_step > last_seen_step:
            should = True
        elif cur_step is None and cur_mt > last_seen_mtime + 1e-6:
            should = True
        if not should:
            return
        try:
            loaded_step = load_snapshot_into(agent, snapshot_path, strict=False)
            last_seen_step = cur_step if cur_step is not None else loaded_step
            last_seen_mtime = cur_mt
            last_reload_t = time.time()
            print(f"[Actor] reloaded snapshot ({trigger}) step={last_seen_step}", flush=True)
        except Exception as e:
            print(f"[Actor] snapshot reload failed: {e}", flush=True)

    local_succ_total = 0
    local_env_total = 0
    rollout_step_global = 0

    for episode in range(int(args.max_rollout_episodes)):
        _try_reload("episode_start")

        rollout_seeds = seed_scheduler.sample_batch(env_num)
        obs = env.reset_episode_all(rollout_seeds)

        ep_rewards = [[] for _ in range(env_num)]
        ep_dones = [[] for _ in range(env_num)]
        # per-env chunk dicts pending mc_returns backfill
        ep_chunks = [[] for _ in range(env_num)]      # list of (chunk_dict, t_start_in_ep)
        ep_t = [0 for _ in range(env_num)]
        ep_done_flag = [False for _ in range(env_num)]
        success_this_ep = [False for _ in range(env_num)]

        # initial qpos / pil for first base prediction
        qpos_raw, pil_lists = _obs_to_qpos_pil(obs, camera_names)
        prompts = [rollout_instruction] * env_num

        # current chunk buffers per env
        cur_chunk_actions = [None for _ in range(env_num)]    # (chunk_size, action_dim) on cpu
        cur_chunk_rewards = [[] for _ in range(env_num)]      # accumulating
        cur_chunk_dones = [[] for _ in range(env_num)]
        cur_chunk_obs_uint8 = [None for _ in range(env_num)]  # uint8 (num_cam, 3, H, W) at chunk start
        cur_chunk_qpos = [None for _ in range(env_num)]       # raw (qpos_dim,) at chunk start
        cur_chunk_t_start = [0 for _ in range(env_num)]
        chunk_step_in_chunk = 0

        for steps in range(int(args.max_rollout_steps_per_episode)):
            rollout_step_global += 1

            if chunk_step_in_chunk == 0:
                # decide new chunk for all active envs
                qpos_norm_t = torch.from_numpy(stats.normalize_qpos(qpos_raw)).to(device, dtype=torch.float32)
                head_imgs = torch.stack([
                    torch.stack([head_tf(im) for im in pls], dim=0) for pls in pil_lists
                ], dim=0).to(device, dtype=torch.float32)                              # (B, N, 3, H, W)
                proc = _build_qwen_batch(processor, pil_lists, prompts)
                pixel_values = proc["pixel_values"].to(device, dtype=torch.bfloat16)
                input_ids = proc["input_ids"].to(device)
                attention_mask = proc["attention_mask"].to(device)
                image_grid_thw = proc.get("image_grid_thw", None)
                if image_grid_thw is not None:
                    image_grid_thw = image_grid_thw.to(device)
                task_id_t = torch.full((env_num,), agent.task_id_for_rl,
                                       dtype=torch.long, device=device)
                with torch.no_grad():
                    a_chunk = agent.get_batch_action(
                        pixel_values=pixel_values, input_ids=input_ids,
                        attention_mask=attention_mask, image_grid_thw=image_grid_thw,
                        head_image=head_imgs, qpos=qpos_norm_t, task_id=task_id_t,
                        deterministic=False,
                    )                                                                   # (B, sac_H, A) normalized
                a_chunk_cpu = a_chunk.detach().to(device="cpu", dtype=torch.float32)
                # store chunk start obs (uint8) for shard
                head_imgs_uint8 = quantize_uint8(head_imgs)  # (B, N, 3, H, W) uint8
                for ei in range(env_num):
                    if ep_done_flag[ei]:
                        cur_chunk_actions[ei] = None
                        continue
                    cur_chunk_actions[ei] = a_chunk_cpu[ei]
                    cur_chunk_obs_uint8[ei] = head_imgs_uint8[ei].clone()
                    cur_chunk_qpos[ei] = torch.from_numpy(qpos_raw[ei].astype(np.float32))
                    cur_chunk_t_start[ei] = ep_t[ei]
                    cur_chunk_rewards[ei] = []
                    cur_chunk_dones[ei] = []

            # apply action for this micro-step inside the chunk
            actions_now_norm = np.stack([
                cur_chunk_actions[ei][chunk_step_in_chunk].numpy()
                if cur_chunk_actions[ei] is not None
                else np.zeros(action_dim, dtype=np.float32)
                for ei in range(env_num)
            ], axis=0)
            actions_now = stats.denormalize_action(actions_now_norm)
            next_obs, raw_reward, done, info = env.step(actions_now)

            # reward shaping per env (env-specific shaper bound above)
            shaped_rewards = reward_shaper(raw_reward, steps)

            for ei in range(env_num):
                if ep_done_flag[ei]:
                    continue
                r = float(shaped_rewards[ei]) if not np.isscalar(shaped_rewards) else float(shaped_rewards)
                d = bool(done[ei]) if hasattr(done, "__getitem__") else bool(done)
                cur_chunk_rewards[ei].append(r)
                cur_chunk_dones[ei].append(d)
                ep_rewards[ei].append(r)
                ep_dones[ei].append(float(d))
                ep_t[ei] += 1
                if float(raw_reward[ei] if hasattr(raw_reward, "__getitem__") else raw_reward) >= 1.0 - 1e-6:
                    success_this_ep[ei] = True
                if d:
                    ep_done_flag[ei] = True

            chunk_step_in_chunk += 1
            obs = next_obs
            qpos_raw, pil_lists = _obs_to_qpos_pil(obs, camera_names)

            # close chunk when we've taken chunk_size steps OR all envs done
            chunk_done_naturally = chunk_step_in_chunk >= chunk_size
            all_done = all(ep_done_flag)
            if chunk_done_naturally or all_done:
                # build per-env chunk payloads (those that have data)
                head_imgs_next = torch.stack([
                    torch.stack([head_tf(im) for im in pls], dim=0) for pls in pil_lists
                ], dim=0).to(dtype=torch.float32)                                      # (B, N, 3, H, W)
                next_obs_uint8 = quantize_uint8(head_imgs_next)                       # CPU
                for ei in range(env_num):
                    if cur_chunk_actions[ei] is None:
                        continue
                    Hreal = len(cur_chunk_rewards[ei])
                    if Hreal == 0:
                        continue
                    # pad rewards/dones to chunk_size with zeros (action chunk is already H)
                    rew = np.zeros(chunk_size, dtype=np.float32)
                    term = np.zeros(chunk_size, dtype=np.float32)
                    valid = np.zeros(chunk_size, dtype=np.float32)
                    mask = np.zeros(chunk_size, dtype=np.float32)
                    cum_done = 0.0
                    for k in range(Hreal):
                        rew[k] = cur_chunk_rewards[ei][k]
                        cum_done = max(cum_done, 1.0 if cur_chunk_dones[ei][k] else 0.0)
                        term[k] = cum_done
                        valid[k] = 1.0  # taken
                        mask[k] = 1.0 - (term[k - 1] if k > 0 else 0.0)
                    next_qpos_raw = torch.from_numpy(qpos_raw[ei].astype(np.float32))
                    payload = make_chunk_payload(
                        rewards=torch.from_numpy(rew),
                        terminals=torch.from_numpy(term),
                        masks=torch.from_numpy(mask),
                        valids=torch.from_numpy(valid),
                        visual_obs_uint8=cur_chunk_obs_uint8[ei],
                        next_visual_obs_uint8=next_obs_uint8[ei].clone(),
                        pose_obs=cur_chunk_qpos[ei],
                        next_pose_obs=next_qpos_raw,
                        action_chunk=cur_chunk_actions[ei],
                        task_id=agent.task_id_for_rl,
                        instruction=prompts[ei],
                        mc_returns=float("nan"),  # backfilled at episode end
                    )
                    ep_chunks[ei].append((payload, cur_chunk_t_start[ei]))
                    cur_chunk_actions[ei] = None
                chunk_step_in_chunk = 0

            if all_done:
                break

        # episode done: backfill mc_returns + flush shards
        gamma = float(args.discount)
        chunks_to_flush = []
        for ei in range(env_num):
            if len(ep_rewards[ei]) == 0:
                continue
            r_arr = np.asarray(ep_rewards[ei], dtype=np.float32)
            d_arr = np.asarray(ep_dones[ei], dtype=np.float32)
            T = len(r_arr)
            mc = np.zeros(T, dtype=np.float32)
            G = 0.0
            for t in reversed(range(T)):
                G = r_arr[t] + gamma * G * (1.0 - d_arr[t])
                mc[t] = G
            for payload, t_start in ep_chunks[ei]:
                payload["mc_returns"] = float(mc[t_start]) if 0 <= t_start < T else float(mc[0])
                chunks_to_flush.append(payload)

        if chunks_to_flush:
            np.random.shuffle(chunks_to_flush)
            for ch in chunks_to_flush:
                out_path = shards_dir / f"shard_{args.actor_id}_{next_slot:012d}.pkl"
                wrapped = {"meta": {"format": "chunk_per_file_v1", "actor_id": args.actor_id,
                                    "slot": next_slot, "created_at": time.time()},
                           "chunk": ch}
                atomic_pickle_dump(wrapped, str(out_path))
                next_slot = (next_slot + 1) % max_per_actor
            print(f"[Actor] ep={episode+1} wrote {len(chunks_to_flush)} chunks, next_slot={next_slot}", flush=True)

        succ_count = int(sum(1 for x in success_this_ep if x))
        local_succ_total += succ_count
        local_env_total += env_num
        metric_payload = {
            "actor_id": args.actor_id,
            "updated_at": time.time(),
            "episode": int(episode) + 1,
            "env_num": int(env_num),
            "local_success_this_episode": int(succ_count),
            "local_success_rate_this_episode": float(succ_count) / float(max(env_num, 1)),
            "local_success_total": int(local_succ_total),
            "local_env_total": int(local_env_total),
            "local_success_rate_cum": float(local_succ_total) / float(max(local_env_total, 1)),
            "chunk_size": int(chunk_size),
        }
        atomic_json_dump(metric_payload, str(metrics_path))
        print(
            f"[Actor] ep={episode+1} succ={succ_count}/{env_num} "
            f"cum={metric_payload['local_success_rate_cum']:.3f}",
            flush=True,
        )
        if wandb_run is not None:
            wandb.log({
                "actor/episode": int(episode) + 1,
                "actor/local_success_this_episode": int(succ_count),
                "actor/local_success_rate_this_episode": float(metric_payload["local_success_rate_this_episode"]),
                "actor/local_success_rate_cum": float(metric_payload["local_success_rate_cum"]),
                "actor/chunks_flushed": int(len(chunks_to_flush)),
                "actor/rollout_step_global": int(rollout_step_global),
            })

    if wandb_run is not None:
        wandb.finish()


if __name__ == "__main__":
    main()
