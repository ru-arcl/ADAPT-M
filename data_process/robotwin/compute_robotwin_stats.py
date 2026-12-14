#!/usr/bin/env python3
"""Build the RoboTwin normalization statistics pickle (``dataset_stats_all_task.pkl``).

This is the RoboTwin counterpart of ``compute_libero_spatial_stats`` in
``datasets/dataset_libero_spatial.py``. The released ``dataset_stats_all_task.pkl``
predates this repository, so this script regenerates an equivalent file from the
converted RoboTwin episode pickles, letting you train on your own data.

Source layout (the same files ``RoboTwin5TaskDataset`` reads)::

    <data_root>/<task_dir>/<PKL_NAME_{1,3}VIEW>

Each pickle holds a list of episodes; each episode is a list of timesteps with
    ts["joint_state_raw"] : (state_dim,)  raw joint state, radians
    ts["action_chunk"]    : (T, action_dim) raw action chunk

Statistics are pooled over every timestep of every selected task, matching how the
dataset normalizes: ``(x - mean) / (std + 1e-6)``.

Emitted keys (dtypes chosen to match the released file exactly)::

    action_mean/std/max/min        float32 (action_dim,)
    qjoint_mean/std                float32 (state_dim,)
    qjoint_max/min                 float64 (state_dim,)
    action_norm_min/max            float32   post-normalization extrema
    qjoint_norm_min/max            float64   post-normalization extrema
    task_embeddings_dict           dict      kept for backward compatibility

Usage::

    python -m data_process.robotwin.compute_robotwin_stats \
        --data_root /path/to/robotwin_internvl_data_D405_filterd \
        --out       /path/to/dataset_stats_all_task.pkl \
        --view_mode 1view                     # which episode pickle to read
        [--task_dirs task_0_beat_block_hammer,task_3_handover_mic]   # default: the 5-task TASK_SPEC
        [--all_tasks]                         # use every task dir present under data_root
        [--compare_to /path/to/existing_stats.pkl]   # sanity-check against a reference file

Note on matching a previously built ``dataset_stats_all_task.pkl`` exactly
-------------------------------------------------------------------------
You generally will not, and that is expected. Regenerating from the public
5-task ``*_filterd`` release and diffing against the shipped file gives
``max|Δ| ≈ 0.15`` on the means/stds, because the shipped file was pooled over the
**full 9-task D405 set** (the same corpus behind the ``..._full_9_ALL_tasks_D405_v0306``
checkpoint), whereas the filtered release keeps only 5 task directories.

What matters for training is self-consistency: normalize with statistics computed
over *the data you actually train on*. Use ``--compare_to`` only as a sanity check
that the schema and magnitudes are sane, not as an equality test.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

# Reuse the dataset's own constants so this script cannot drift from the loader.
from datasets.dataset_multitask import (  # noqa: E402
    ALL_D405_TASK_DIRS,
    PKL_NAME_1VIEW,
    PKL_NAME_3VIEW,
    TASK_SPEC,
)

# Only the two RoboTwin simulation view modes: everything in this release is sim-trained.
PKL_BY_VIEW = {"1view": PKL_NAME_1VIEW, "3view": PKL_NAME_3VIEW}


def collect(data_root: str, task_dirs, pkl_name: str, action_dim: int, state_dim: int):
    """Pool every raw action-chunk row and joint state across the selected tasks."""
    actions, qpos = [], []
    per_task = []
    for tdir in task_dirs:
        path = os.path.join(data_root, tdir, pkl_name)
        if not os.path.exists(path):
            print(f"  [skip] {tdir}: missing {pkl_name}")
            continue
        with open(path, "rb") as f:
            eps = pickle.load(f)
        n_ts = 0
        for ep in eps:
            for ts in ep:
                q = np.asarray(ts["joint_state_raw"], dtype=np.float64).reshape(-1)[:state_dim]
                a = np.asarray(ts["action_chunk"], dtype=np.float64).reshape(-1, action_dim)
                qpos.append(q)
                actions.append(a)
                n_ts += 1
        per_task.append((tdir, len(eps), n_ts))
        print(f"  [ok]   {tdir}: {len(eps)} episodes, {n_ts} timesteps")
    if not actions:
        raise SystemExit("no data collected -- check --data_root / --view_mode / --task_dirs")
    return np.concatenate(actions, axis=0), np.stack(qpos, axis=0), per_task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--view_mode", choices=list(PKL_BY_VIEW), default="1view")
    ap.add_argument("--task_dirs", default=None,
                    help="comma-separated task dir names; default = the 5-task TASK_SPEC")
    ap.add_argument("--all_tasks", action="store_true",
                    help="use every ALL_D405_TASK_DIRS entry present under --data_root")
    ap.add_argument("--action_dim", type=int, default=14)
    ap.add_argument("--state_dim", type=int, default=14)
    ap.add_argument("--compare_to", default=None,
                    help="optional reference stats pkl to diff against (sanity check)")
    args = ap.parse_args()

    if args.task_dirs:
        task_dirs = [t.strip() for t in args.task_dirs.split(",") if t.strip()]
    elif args.all_tasks:
        task_dirs = [t for t in ALL_D405_TASK_DIRS
                     if os.path.isdir(os.path.join(args.data_root, t))]
    else:
        task_dirs = [spec[1] for spec in TASK_SPEC]

    pkl_name = PKL_BY_VIEW[args.view_mode]
    print(f"[stats] data_root={args.data_root}\n[stats] view_mode={args.view_mode} -> {pkl_name}")
    print(f"[stats] tasks ({len(task_dirs)}): {task_dirs}")

    acts, qs, per_task = collect(args.data_root, task_dirs, pkl_name,
                                 args.action_dim, args.state_dim)
    print(f"[stats] pooled action rows={acts.shape}, joint states={qs.shape}")

    a_mean, a_std = acts.mean(0), acts.std(0)
    q_mean, q_std = qs.mean(0), qs.std(0)
    # Guard against a degenerate (constant) dimension; the loader adds 1e-6 anyway.
    a_std = np.where(a_std < 1e-8, 1.0, a_std)
    q_std = np.where(q_std < 1e-8, 1.0, q_std)

    stats = {
        "action_mean": a_mean.astype(np.float32),
        "action_std": a_std.astype(np.float32),
        "action_max": acts.max(0).astype(np.float32),
        "action_min": acts.min(0).astype(np.float32),
        "qjoint_std": q_std.astype(np.float32),
        "qjoint_mean": q_mean.astype(np.float32),
        "qjoint_max": qs.max(0).astype(np.float64),
        "qjoint_min": qs.min(0).astype(np.float64),
        "task_embeddings_dict": {},
        # extrema AFTER z-normalization -- exactly the transform the dataset applies
        "action_norm_min": ((acts.min(0) - a_mean) / (a_std + 1e-6)).astype(np.float32),
        "action_norm_max": ((acts.max(0) - a_mean) / (a_std + 1e-6)).astype(np.float32),
        "qjoint_norm_min": ((qs.min(0) - q_mean) / (q_std + 1e-6)).astype(np.float64),
        "qjoint_norm_max": ((qs.max(0) - q_mean) / (q_std + 1e-6)).astype(np.float64),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(stats, f)
    print(f"[stats] wrote {args.out}")
    for k, v in stats.items():
        if hasattr(v, "shape"):
            print(f"    {k:18s} {str(v.shape):8s} {v.dtype}  head={np.round(v[:4], 4)}")

    if args.compare_to:
        with open(args.compare_to, "rb") as f:
            ref = pickle.load(f)
        print(f"\n[compare] against {args.compare_to}")
        missing = [k for k in ref if k not in stats]
        extra = [k for k in stats if k not in ref]
        if missing:
            print(f"    keys missing here : {missing}")
        if extra:
            print(f"    keys only here    : {extra}")
        for k in ("action_mean", "action_std", "qjoint_mean", "qjoint_std"):
            if k in ref and hasattr(ref[k], "shape"):
                d = float(np.abs(np.asarray(ref[k], np.float64)
                                 - np.asarray(stats[k], np.float64)).max())
                print(f"    {k:12s} max|Δ| = {d:.6g}")
        print("    (differences are expected unless you regenerate from the identical episode set)")


if __name__ == "__main__":
    main()
