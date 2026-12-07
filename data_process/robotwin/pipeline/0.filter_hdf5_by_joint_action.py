#!/usr/bin/env python3
"""
Batch-filter HDF5 episodes by duplicate joint action.

Rule:
- Use /joint_action/vector as the deduplication key.
- Keep the first occurrence of each action vector.
- Remove later duplicate steps across all time-aligned datasets.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import json
from pathlib import Path




def build_keep_indices(action_vec: np.ndarray) -> np.ndarray:
    seen = set()
    keep = []
    for i, row in enumerate(action_vec):
        key = tuple(row.tolist())
        if key in seen:
            continue
        seen.add(key)
        keep.append(i)
    return np.asarray(keep, dtype=np.int64)


def copy_group_filtered(g_in: h5py.Group, g_out: h5py.Group, keep_idx: np.ndarray, time_len: int) -> None:
    for k, v in g_in.attrs.items():
        g_out.attrs[k] = v

    for name, obj in g_in.items():
        if isinstance(obj, h5py.Group):
            sub = g_out.create_group(name)
            copy_group_filtered(obj, sub, keep_idx, time_len)
            continue

        data = obj[()]
        if getattr(data, "ndim", 0) >= 1 and data.shape[0] == time_len:
            data = data[keep_idx]

        ds = g_out.create_dataset(name, data=data)
        for k, v in obj.attrs.items():
            ds.attrs[k] = v


def process_one_file(src_file: Path, dst_file: Path) -> tuple[int, int]:
    with h5py.File(src_file, "r") as fin:
        if "joint_action/vector" not in fin:
            raise KeyError(f"{src_file.name} missing dataset: /joint_action/vector")

        action_vec = fin["joint_action/vector"][()]
        time_len = action_vec.shape[0]
        keep_idx = build_keep_indices(action_vec)

    dst_file.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(src_file, "r") as fin, h5py.File(dst_file, "w") as fout:
        copy_group_filtered(fin, fout, keep_idx, time_len)

    return time_len, int(keep_idx.shape[0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter duplicate steps in HDF5 files using /joint_action/vector."
    )

    parser.add_argument(
        "--process_task",
        type=str,
        default="task_0",
        help="task key in robotwin_task_infos.json, e.g. task_0 / task_1 ..."
    )
    parser.add_argument(
        "--pattern",
        default="*.hdf5",
        help="Glob pattern for input files (default: *.hdf5).",
    )
    return parser.parse_args()


def main() -> int:
    
    json_path = Path("/path/to/Code/VLA_RL_litao/vla_sft/data_process/robotwin_data_process/robotwin_task_infos.json")

    with json_path.open("r", encoding="utf-8") as f:
        task_infos = json.load(f)
    
    args = parse_args()
    process_task = args.process_task
    src_dir = Path(task_infos[process_task]['filter_hdf_input_path'])
    dst_dir = Path(task_infos[process_task]['filter_hdf_output_path'])

    files = sorted(src_dir.glob(args.pattern))
    if not files:
        print(f"[INFO] No files matched in: {src_dir}")
        return 0

    print(f"[INFO] Input dir : {src_dir}")
    print(f"[INFO] Output dir: {dst_dir}")
    print(f"[INFO] Files     : {len(files)}")

    ok_count = 0
    for src_file in files:
        dst_file = dst_dir / src_file.name
        try:
            total, kept = process_one_file(src_file, dst_file)
            print(
                f"[OK] {src_file.name}: total={total}, keep={kept}, removed={total - kept} -> {dst_file}"
            )
            ok_count += 1
        except Exception as exc:  # pylint: disable=broad-except
            print(f"[ERR] {src_file.name}: {exc}")

    print(f"[DONE] success={ok_count}/{len(files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
