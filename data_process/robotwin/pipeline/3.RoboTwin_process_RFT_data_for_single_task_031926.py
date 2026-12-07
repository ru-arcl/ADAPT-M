import argparse
import glob
import json
import os
import pickle
import re
from pathlib import Path

import h5py
import numpy as np
import tqdm


EPISODE_PATTERN = re.compile(r"episode(\d+)\.hdf5$")
IMAGE_PATTERN = re.compile(r".*/(\d+)-(\d+)-(\d+)-(\d+)\.jpg$")


def parse_episode_id(path: str) -> int:
    name = os.path.basename(path)
    match = EPISODE_PATTERN.match(name)
    if match is None:
        raise ValueError(f"unexpected episode file name: {name}")
    return int(match.group(1))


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
        f"min_horizon={min_horizon}, saved to {output_path}"
    )


def load_robotwin_episode(path: str):
    with h5py.File(path, "r") as f:
        actions = np.asarray(f["joint_action/vector"][:], dtype=np.float32)
    return actions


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
    """Align offline demo rewards with the online RL loop.

    The first slot corresponds to the initial observation before the first
    policy transition, so its immediate reward should be 0.0.
    """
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


def build_chunk_transition(
    actions_t: np.ndarray,
    rewards_t: np.ndarray,
    dones_t: np.ndarray,
    mc_returns_t: np.ndarray,
    step_id: int,
    chunk_size: int,
):
    step_num = int(actions_t.shape[0])
    action_dim = int(actions_t.shape[-1])

    actions = np.zeros((chunk_size, action_dim), dtype=np.float32)
    next_actions = np.zeros((chunk_size, action_dim), dtype=np.float32)
    rewards = np.zeros((chunk_size,), dtype=np.float32)
    terminals = np.zeros((chunk_size,), dtype=np.float32)
    masks = np.ones((chunk_size,), dtype=np.float32)
    valid = np.ones((chunk_size,), dtype=np.float32)

    for i in range(chunk_size):
        cur_idx = min(step_id + i, step_num - 1)
        next_idx = min(cur_idx + 1, step_num - 1)

        actions[i] = actions_t[cur_idx]
        next_actions[i] = actions_t[next_idx]
        rewards[i] = rewards_t[cur_idx]

        if i == 0:
            terminals[i] = dones_t[cur_idx]
        else:
            terminals[i] = max(terminals[i - 1], dones_t[cur_idx])
            masks[i] = 1.0 - terminals[i]
            valid[i] = 1.0 - terminals[i - 1]

    return {
        "actions": actions,
        "next_actions": next_actions,
        "rewards": rewards,
        "terminals": terminals,
        "masks": masks,
        "valid": valid,
        "mc_return": float(mc_returns_t[step_id]),
    }


def extract_transitions_for_episode(
    episode_path: str,
    output_dir: str,
    chunk_size: int,
    gamma: float,
    step_penalty: float,
    success_reward: float,
    trajectory_id: int,
):
    actions_t = load_robotwin_episode(episode_path)
    step_num = int(actions_t.shape[0])

    if step_num < 2:
        return 0

    rewards_t, dones_t = shape_demo_rewards_with_zero_initial_step(
        length=step_num,
        step_penalty=step_penalty,
        success_reward=success_reward,
    )
    mc_returns_t = compute_mc_returns(rewards_t, dones_t, gamma)

    saved = 0
    max_start = step_num - chunk_size
    if max_start < 0:
        return 0
    for step_id in range(max_start + 1):
        transition = build_chunk_transition(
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


def main():
    parser = argparse.ArgumentParser(description="Extract RoboTwin RL transitions from episode hdf5 files.")
    parser.add_argument(
        "--input-dir",
        type=str,
        default="/path/to/data/dataset/RoboTwin-RFT-dataset/beat_block_hammer/demo_randomized/data",
        help="Directory containing episode*.hdf5 files.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/path/to/data/dataset/robotwin_internvl_data_D405_v0306/task_0_beat_block_hammer/robotwin_transition",
        help="Directory to save RL transition pkl files.",
    )
    parser.add_argument("--chunk-size", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--step-penalty", type=float, default=-0.001)
    parser.add_argument("--success-reward", type=float, default=1.0)
    parser.add_argument("--limit-episodes", type=int, default=-1)
    parser.add_argument("--input-jsonl", type=str, default="")
    parser.add_argument("--output-jsonl", type=str, default="")
    parser.add_argument(
        "--min-jsonl-horizon",
        type=int,
        default=-1,
        help="Drop jsonl samples whose any image path has m-n smaller than this value. "
        "Default uses chunk-size, matching 4.process_q_chunking_json.py.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"input dir not found: {input_dir}")

    episode_files = sorted(glob.glob(str(input_dir / "episode*.hdf5")))
    if args.limit_episodes > 0:
        episode_files = episode_files[: args.limit_episodes]

    if not episode_files:
        raise FileNotFoundError(f"no episode*.hdf5 found under {input_dir}")

    os.makedirs(args.output_dir, exist_ok=True)

    total_saved = 0
    processed_episode_ids = []
    for trajectory_id, episode_path in enumerate(tqdm.tqdm(episode_files, desc="extract_robotwin_transitions")):
        processed_episode_ids.append(trajectory_id)
        total_saved += extract_transitions_for_episode(
            episode_path=episode_path,
            output_dir=args.output_dir,
            chunk_size=args.chunk_size,
            gamma=args.gamma,
            step_penalty=args.step_penalty,
            success_reward=args.success_reward,
            trajectory_id=trajectory_id,
        )

    print(f"done, saved {total_saved} transitions to {args.output_dir}")

    if args.input_jsonl:
        min_jsonl_horizon = args.min_jsonl_horizon if args.min_jsonl_horizon > 0 else args.chunk_size
        output_jsonl = args.output_jsonl or str(Path(args.input_jsonl).with_name(Path(args.input_jsonl).stem + "_filtered.jsonl"))
        filter_and_reindex_jsonl_by_episode_ids(
            input_path=args.input_jsonl,
            output_path=output_jsonl,
            valid_episode_ids=processed_episode_ids,
            min_horizon=min_jsonl_horizon,
        )


if __name__ == "__main__":
    main()
