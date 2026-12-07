# --------------------------------------------------------
# RoboTwin RFT transitions aligned with 1.robotwin_data_process_D405_internvl_v0306.py
#
# In v0306 SFT, frame at step_id uses label actions_t[step_id + 1] (obs before act).
# Script 3.RoboTwin_process_RFT_data_for_single_task_031926.py uses chunk starting at
# actions_t[step_id] — one step earlier than v0306.
#
# This script loads HDF5 the same way as v0306 and writes robotwin_transition/*.pkl where
# for each (trajectory_id, step_id), chunk slot i uses:
#   actions[i]     = actions_t[step_id + 1 + i]
#   next_actions[i]= actions_t[step_id + 2 + i]
# (indices clamped at trajectory end, same style as script 3).
#
# Valid step_id range: 0 .. step_num - chunk_size - 1  (one fewer chunk per traj than script 3).
# Example: step_num=62, chunk_size=10 -> step_id in [0,51]; last chunk rows align with a[52:62].
# --------------------------------------------------------
from __future__ import annotations

import argparse
import json
import os
import re
import os.path as osp
import pickle
from io import BytesIO
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import tqdm

try:
    from loguru import logger
except ImportError:
    import logging

    logging.basicConfig(level=logging.INFO)
    _log = logging.getLogger(__name__)

    class _L:
        def success(self, m):
            _log.info(m)

        def info(self, m):
            _log.info(m)

        def warning(self, m):
            _log.warning(m)

    logger = _L()


IMAGE_PATTERN = re.compile(r".*/(\d+)-(\d+)-(\d+)-(\d+)\.jpg$")


def extract_first_id(path: str):
    match = IMAGE_PATTERN.match(path)
    if match is None:
        return None
    return int(match.group(1))


def extract_n_m(path: str):
    match = IMAGE_PATTERN.match(path)
    if match is None:
        return None
    n = int(match.group(2))
    m = int(match.group(3))
    return n, m


def load_jsonl(text: str):
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(json.loads(line))
    return out


def load_concat_json_objects(text: str):
    out = []
    decoder = json.JSONDecoder()
    idx, total = 0, len(text)
    while idx < total:
        while idx < total and text[idx].isspace():
            idx += 1
        if idx >= total:
            break
        obj, end = decoder.raw_decode(text, idx=idx)
        out.append(obj)
        idx = end
    return out


def load_any_json(path: Path):
    text = path.read_text(encoding="utf-8").strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return obj, "array"
    except Exception:
        pass
    try:
        return load_jsonl(text), "jsonl"
    except Exception:
        pass
    items = load_concat_json_objects(text)
    if items:
        return items, "concat"
    raise ValueError(f"unrecognized JSON/JSONL format: {path}")


def save_like_json(style: str, samples, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if style == "array":
        out_path.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    with out_path.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False))
            f.write("\n")


def sample_should_drop_by_horizon(sample: dict, min_horizon: int) -> bool:
    """Drop if any image path has insufficient tail length.

    Paths are ``{traj}-{step_id}-{step_num}-{view}.jpg`` (v0306). Here ``n=step_id``,
    ``m=step_num``. This script's aligned chunks need indices ``step_id+1 .. step_id+H``
    to exist, i.e. ``step_id + chunk_size <= step_num - 1`` ⇒
    ``(m - n) >= chunk_size + 1``. Pass ``min_horizon = chunk_size + 1`` for a strict
    match to ``robotwin_transition/*.pkl`` written here.
    """
    images = sample.get("image") or sample.get("images") or []
    for image_path in images:
        n_m = extract_n_m(image_path)
        if n_m is None:
            continue
        n, m = n_m
        if (m - n) < min_horizon:
            return True
    return False


def filter_and_reindex_jsonl_by_episode_ids(
    input_path: str,
    output_path: str,
    valid_episode_ids,
    min_horizon: int,
):
    valid_episode_ids = set(int(x) for x in valid_episode_ids)
    samples, style = load_any_json(Path(input_path))

    kept = []
    dropped_by_episode = 0
    dropped_by_horizon = 0
    for sample in samples:
        images = sample.get("image") or sample.get("images") or []
        keep = False
        for image_path in images:
            first_id = extract_first_id(image_path)
            if first_id is not None and first_id in valid_episode_ids:
                keep = True
                break
        if not keep:
            dropped_by_episode += 1
            continue
        if sample_should_drop_by_horizon(sample, min_horizon=min_horizon):
            dropped_by_horizon += 1
            continue
        kept.append(sample)

    for new_id, sample in enumerate(kept):
        sample["id"] = int(new_id)

    save_like_json(style, kept, Path(output_path))
    print(
        f"filtered jsonl: kept {len(kept)} / {len(samples)} samples, "
        f"dropped_by_episode={dropped_by_episode}, "
        f"dropped_by_horizon={dropped_by_horizon}, "
        f"min_horizon={min_horizon}, saved to {output_path}",
        flush=True,
    )


def jpeg_bytes_to_rgb_np(jpeg_bytes: bytes) -> np.ndarray:
    img = Image.open(BytesIO(jpeg_bytes)).convert("RGB")
    return np.array(img, dtype=np.uint8)


def load_trajectories_from_local_0208_robotwin_type(
    dir_path: str,
    image_name=None,
    lz4_flag: bool = False,
    filter: bool = False,
):
    """Same as 1.robotwin_data_process_D405_internvl_v0306.py — list per episode."""
    data_dir = os.path.join(dir_path, "data")
    p = Path(data_dir)

    if p.is_file():
        h5_files = [p]
    else:
        h5_files = sorted(list(p.glob("*.hdf5")) + list(p.glob("*.h5")))

    all_visual_observation, all_actions = [], []
    print(f"Total hdf5 files: {len(h5_files)}")

    for h5_path in tqdm.tqdm(h5_files, desc="Loading hdf5 files"):
        with h5py.File(str(h5_path), "r") as f:
            left_joint_action = f["joint_action"]["left_arm"][:]
            left_gripper = f["joint_action"]["left_gripper"][:]
            right_joint_action = f["joint_action"]["right_arm"][:]
            right_gripper = f["joint_action"]["right_gripper"][:]
            t = left_joint_action.shape[0]

            if left_gripper.ndim == 1:
                left_gripper = left_gripper.reshape(t, 1)
            if right_gripper.ndim == 1:
                right_gripper = right_gripper.reshape(t, 1)

            actions = np.concatenate(
                [left_joint_action, left_gripper, right_joint_action, right_gripper],
                axis=1,
            ).astype(np.float32)
            head_camera = f["observation"]["head_camera"]["rgb"][:]
            left_camera = f["observation"]["left_camera"]["rgb"][:]
            right_camera = f["observation"]["right_camera"]["rgb"][:]
            all_visual_observation.append((head_camera, left_camera, right_camera))
            all_actions.append(actions)

    return all_visual_observation, all_actions


def shape_demo_rewards(length: int, step_penalty: float, success_reward: float):
    rewards = np.full(length, step_penalty, dtype=np.float32)
    dones = np.zeros(length, dtype=np.float32)
    if length > 0:
        rewards[-1] = success_reward
        dones[-1] = 1.0
    return rewards, dones


def shape_demo_rewards_with_zero_initial_step(
    length: int,
    step_penalty: float,
    success_reward: float,
):
    rewards, dones = shape_demo_rewards(
        length=length,
        step_penalty=step_penalty,
        success_reward=success_reward,
    )
    if length > 0:
        rewards[0] = 0.0
    return rewards, dones


def compute_mc_returns(rewards: np.ndarray, dones: np.ndarray, gamma: float) -> np.ndarray:
    mc_returns = np.zeros_like(rewards, dtype=np.float32)
    ret = 0.0
    for t in reversed(range(len(rewards))):
        ret = float(rewards[t]) + gamma * ret * (1.0 - float(dones[t]))
        mc_returns[t] = ret
    return mc_returns


def build_chunk_transition_obs_aligned(
    actions_t: np.ndarray,
    rewards_t: np.ndarray,
    dones_t: np.ndarray,
    mc_returns_t: np.ndarray,
    step_id: int,
    chunk_size: int,
):
    """
    Align with v0306: observation index step_id pairs with first executed action a[step_id+1].

    Chunk row i uses timestep index (step_id + 1 + i) for actions / rewards.
    """
    step_num = int(actions_t.shape[0]) # step num就是step最大的数
    action_dim = int(actions_t.shape[-1]) # action的维度

    actions = np.zeros((chunk_size, action_dim), dtype=np.float32)
    next_actions = np.zeros((chunk_size, action_dim), dtype=np.float32)
    rewards = np.zeros((chunk_size,), dtype=np.float32)
    terminals = np.zeros((chunk_size,), dtype=np.float32)
    masks = np.ones((chunk_size,), dtype=np.float32)
    valid = np.ones((chunk_size,), dtype=np.float32)

    for i in range(chunk_size):
        cur_idx = min(step_id + 1 + i, step_num - 1) # 当前step的index
        next_idx = min(step_id + 2 + i, step_num - 1) # 下一个step的index

        actions[i] = actions_t[cur_idx]
        next_actions[i] = actions_t[next_idx]
        rewards[i] = rewards_t[cur_idx]

        if i == 0:
            terminals[i] = dones_t[cur_idx]
        else:
            terminals[i] = max(terminals[i - 1], dones_t[cur_idx])
            masks[i] = 1.0 - terminals[i]
            valid[i] = 1.0 - terminals[i - 1]

    anchor = min(step_id + 1, step_num - 1)
    mc_ret_scalar = float(mc_returns_t[anchor])

    return {
        "actions": actions,
        "next_actions": next_actions,
        "rewards": rewards,
        "terminals": terminals,
        "masks": masks,
        "valid": valid,
        "mc_return": mc_ret_scalar,
    }


def extract_transitions_for_trajectory_aligned(
    actions_t: np.ndarray,
    output_dir: str,
    chunk_size: int,
    gamma: float,
    step_penalty: float,
    success_reward: float,
    trajectory_id: int,
) -> int:
    step_num = int(actions_t.shape[0]) # step_num是当前trajectory的step数量，等于action的第一维长度
    if step_num < chunk_size + 1:
        return 0

    rewards_t, dones_t = shape_demo_rewards_with_zero_initial_step(
        length=step_num,
        step_penalty=step_penalty,
        success_reward=success_reward,
    )
    mc_returns_t = compute_mc_returns(rewards_t, dones_t, gamma)

    # step_id + 1 + (chunk_size - 1) <= step_num - 1  =>  step_id <= step_num - chunk_size - 1
    num_chunks = step_num - chunk_size
    saved = 0
    for step_id in range(num_chunks):
        transition = build_chunk_transition_obs_aligned(
            actions_t=actions_t,
            rewards_t=rewards_t,
            dones_t=dones_t,
            mc_returns_t=mc_returns_t,
            step_id=step_id,
            chunk_size=chunk_size,
        )
        save_path = os.path.join(output_dir, f"{trajectory_id}-{step_id}-{step_num}.pkl")
        with open(save_path, "wb") as f:
            pickle.dump(transition, f)
        saved += 1
    return saved


def parse_args():
    p = argparse.ArgumentParser(
        description="RFT transition pkls aligned with v0306 obs/action (+1) indexing."
    )
    p.add_argument(
        "--process_task",
        type=str,
        default="task_0",
        help="task key in robotwin_task_infos.json",
    )
    p.add_argument(
        "--task-info-path",
        type=str,
        default="/path/to/Code/VLA_RL_litao_0327_RL_LOOP/vla_sft/data_process/robotwin_data_process/robotwin_task_infos.json",
    )
    p.add_argument("--output-dir-override", type=str, default="")
    p.add_argument("--input-dir-override", type=str, default="")
    p.add_argument(
        "--transition-subdir",
        type=str,
        default="robotwin_transition",
        help="Subdirectory under output_path for pkl files.",
    )
    p.add_argument("--chunk-size", type=int, default=10)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--step-penalty", type=float, default=-0.001)
    p.add_argument("--success-reward", type=float, default=1.0)
    p.add_argument("--limit-episodes", type=int, default=-1)
    p.add_argument(
        "--input-jsonl",
        type=str,
        default="",
        help="If set, filter this jsonl/json after writing transitions (same as script 031926).",
    )
    p.add_argument(
        "--output-jsonl",
        type=str,
        default="",
        help="Filtered output path; default: input stem + _filtered.jsonl in same dir.",
    )
    p.add_argument(
        "--min-jsonl-horizon",
        type=int,
        default=-1,
        help="Drop samples if any image path has (step_num - step_id) < this. "
        "If <=0, uses chunk_size+1 so jsonl matches aligned pkls (v0306 +1 action indexing). "
        "Script 031926 uses chunk_size only.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    json_path = Path(args.task_info_path)
    with json_path.open("r", encoding="utf-8") as f:
        task_infos = json.load(f)

    process_task = args.process_task
    raw_data_path = args.input_dir_override or task_infos[process_task]["hdf5_folder_path"]
    output_path = args.output_dir_override or task_infos[process_task]["data_process_output_path_sft"]

    out_trans = os.path.join(output_path, args.transition_subdir)
    os.makedirs(out_trans, exist_ok=True)

    data_dir = os.path.join(raw_data_path, "data")
    n_h5 = len(list(Path(data_dir).glob("*.hdf5"))) + len(list(Path(data_dir).glob("*.h5")))
    logger.info(
        f"[040926] raw_data_path={raw_data_path!r} data_dir={data_dir!r} "
        f"dir_exists={osp.isdir(data_dir)} hdf5+h5_count={n_h5}"
    )
    if n_h5 == 0 and not Path(data_dir).is_file():
        logger.warning(
            "[040926] No HDF5 under data_dir. For task_0 use the same parent as "
            "filter_hdf_input_path (…/robotwin_clean_data/.../demo_clean), not clean_rft_data."
        )

    _, actions_list = load_trajectories_from_local_0208_robotwin_type(
        raw_data_path, image_name=["head_camera"], lz4_flag=False, filter=False
    )

    n_ep = len(actions_list)
    if args.limit_episodes > 0:
        n_ep = min(n_ep, args.limit_episodes)

    total = 0
    for trajectory_id in tqdm.tqdm(range(n_ep), desc="aligned_transitions"):
        total += extract_transitions_for_trajectory_aligned(
            actions_t=actions_list[trajectory_id],
            output_dir=out_trans,
            chunk_size=args.chunk_size,
            gamma=args.gamma,
            step_penalty=args.step_penalty,
            success_reward=args.success_reward,
            trajectory_id=trajectory_id,
        )

    logger.success(
        f"[aligned RFT] wrote {total} transitions under {out_trans} "
        f"(chunk_size={args.chunk_size}, episodes={n_ep})"
    )

    if args.input_jsonl:
        processed_episode_ids = list(range(n_ep))
        if args.min_jsonl_horizon > 0:
            min_jsonl_horizon = args.min_jsonl_horizon
        else:
            # Aligned: last valid step_id is step_num - chunk_size - 1 ⇒ (m-n) >= chunk_size + 1
            min_jsonl_horizon = args.chunk_size + 1
        output_jsonl = args.output_jsonl or str(
            Path(args.input_jsonl).with_name(
                Path(args.input_jsonl).stem + "_filtered.jsonl"
            )
        )
        filter_and_reindex_jsonl_by_episode_ids(
            input_path=args.input_jsonl,
            output_path=output_jsonl,
            valid_episode_ids=processed_episode_ids,
            min_horizon=min_jsonl_horizon,
        )


if __name__ == "__main__":
    main()




