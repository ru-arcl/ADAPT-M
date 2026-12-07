#!/usr/bin/env python3
"""ADAPT-M / LIBERO-Spatial repro: one-shot data validation + normalization stats.

This is the single entry point a user runs BEFORE any SFT / eval / RFT command.
It does three things and nothing else (it never downloads or modifies your demos):

  1. VALIDATE that `--data_root` has the layout the training code expects, i.e. one
     HDF5 per LIBERO-Spatial task:
         <data_root>/<task_name>_demo.hdf5      for each of the 10 task names in
         datasets.dataset_libero_spatial.LIBERO_SPATIAL_TASKS  (imported, not copied)
     and that each file contains the groups/datasets the loader reads:
         data/demo_<i>/actions              (T, 7)   float
         data/demo_<i>/obs/joint_states     (T, 7)   float
         data/demo_<i>/obs/agentview_rgb    (T, H, W, 3) uint8
         data/demo_<i>/obs/eye_in_hand_rgb  (T, H, W, 3) uint8
     Missing files / missing datasets / wrong dims are reported precisely.

  2. COMPUTE + CACHE the normalization stats pickle by calling
     datasets.dataset_libero_spatial.compute_libero_spatial_stats(data_root, stats_path)
     -- the exact same function the SFT dataset calls, so there is zero chance of the
     released stats disagreeing with training. (Not reimplemented here.)

  3. PRINT a dataset summary: per-task #demos / #transitions, and the action / qpos
     mean+std (shape and values) that came out of the stats file.

Usage (from the repo root, or anywhere with PYTHONPATH=<repo root>):

    python -m release.adaptm_libero_repro.data.prepare_libero_spatial \
        --data_root  /path/to/LIBERO_data_no_noops/libero_spatial \
        --stats_path /path/to/LIBERO_data_no_noops/libero_spatial_stats.pkl

    # validate the layout only, do not touch/compute the stats pickle
    python -m release.adaptm_libero_repro.data.prepare_libero_spatial \
        --data_root /path/... --stats_path /path/...  --check_only

Running the file by path works too (it bootstraps the repo root onto sys.path):

    python release/adaptm_libero_repro/data/prepare_libero_spatial.py --data_root ... --stats_path ...

Exit codes: 0 = OK, 1 = validation failed (missing files / bad layout), 2 = bad args.

See ./README.md for where to obtain the LIBERO-Spatial demos (we cannot redistribute
them) and which variant ("no_noops") this project used.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys

# --- repo-root bootstrap: makes `python <path>/prepare_libero_spatial.py` work the
# --- same as `python -m release.adaptm_libero_repro.data.prepare_libero_spatial`.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, os.pardir, os.pardir, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import h5py
    import numpy as np
except ImportError as e:  # pragma: no cover - environment problem, not a code problem
    sys.stderr.write(
        f"[fatal] missing python dependency: {e}\n"
        "        Activate the project conda env first, e.g. `conda activate RoboTwin`\n"
        "        (or `libero-clean`); both provide h5py + numpy.\n")
    raise SystemExit(2)

try:
    from datasets.dataset_libero_spatial import (  # noqa: E402
        LIBERO_SPATIAL_TASKS,
        compute_libero_spatial_stats,
    )
except ImportError as e:  # pragma: no cover
    sys.stderr.write(
        f"[fatal] cannot import datasets.dataset_libero_spatial ({e}).\n"
        f"        Expected repo root: {_REPO_ROOT}\n"
        f"        Run from the repo root, or set PYTHONPATH=<repo root>.\n")
    raise SystemExit(2)


# ----------------------------------------------------------------------------- utils
def _fmt_vec(v, prec: int = 4) -> str:
    return "[" + ", ".join(f"{float(x):+.{prec}f}" for x in np.asarray(v).ravel()) + "]"


def _human_bytes(n: int) -> str:
    x = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if x < 1024.0 or unit == "TB":
            return f"{x:,.1f} {unit}"
        x /= 1024.0
    return f"{x:,.1f} TB"


def _sorted_demo_keys(grp) -> list:
    """demo_0, demo_1, ... in numeric order (same rule as the SFT dataset)."""
    keys = list(grp.keys())
    try:
        return sorted(keys, key=lambda s: int(s.split("_")[1]))
    except (IndexError, ValueError):
        return sorted(keys)


# ------------------------------------------------------------------------ validation
def inspect_task_file(path: str, action_dim: int, state_dim: int, deep: bool):
    """Open one task HDF5 and return (info dict, list of error strings).

    Only shapes/metadata are read (cheap); `deep` additionally checks every demo
    instead of just the first one.
    """
    errors: list = []
    info = {"path": path, "n_demos": 0, "n_transitions": 0,
            "img_shape": None, "bytes": 0}
    try:
        info["bytes"] = os.path.getsize(path)
    except OSError:
        pass

    try:
        f = h5py.File(path, "r")
    except Exception as e:
        errors.append(f"cannot open HDF5: {e}")
        return info, errors

    with f:
        if "data" not in f:
            errors.append("missing top-level group 'data'")
            return info, errors
        grp = f["data"]
        demo_keys = _sorted_demo_keys(grp)
        info["n_demos"] = len(demo_keys)
        if not demo_keys:
            errors.append("group 'data' contains no demos")
            return info, errors

        check_keys = demo_keys if deep else demo_keys[:1]
        total_T = 0
        for k in demo_keys:
            d = grp[k]
            if "actions" not in d:
                errors.append(f"{k}: missing dataset 'actions'")
                continue
            total_T += int(d["actions"].shape[0])
        info["n_transitions"] = total_T

        for k in check_keys:
            d = grp[k]
            if "obs" not in d:
                errors.append(f"{k}: missing group 'obs'")
                continue
            obs = d["obs"]
            for name in ("joint_states", "agentview_rgb", "eye_in_hand_rgb"):
                if name not in obs:
                    errors.append(f"{k}/obs: missing dataset '{name}'")
            if "actions" in d and d["actions"].ndim == 2 and d["actions"].shape[1] != action_dim:
                errors.append(f"{k}/actions: expected (T, {action_dim}), got {tuple(d['actions'].shape)}")
            if "joint_states" in obs:
                js = obs["joint_states"]
                if js.ndim != 2 or js.shape[1] < state_dim:
                    errors.append(f"{k}/obs/joint_states: expected (T, >={state_dim}), "
                                  f"got {tuple(js.shape)}")
            for cam in ("agentview_rgb", "eye_in_hand_rgb"):
                if cam not in obs:
                    continue
                im = obs[cam]
                if im.ndim != 4 or im.shape[-1] != 3:
                    errors.append(f"{k}/obs/{cam}: expected (T, H, W, 3), got {tuple(im.shape)}")
                    continue
                if info["img_shape"] is None:
                    info["img_shape"] = (int(im.shape[1]), int(im.shape[2]))
            # length agreement inside a demo
            if "actions" in d and "joint_states" in obs:
                if int(d["actions"].shape[0]) != int(obs["joint_states"].shape[0]):
                    errors.append(f"{k}: len(actions)={d['actions'].shape[0]} != "
                                  f"len(obs/joint_states)={obs['joint_states'].shape[0]}")

    return info, errors


def validate(data_root: str, task_ids, action_dim: int, state_dim: int, deep: bool):
    """Validate the on-disk layout. Returns (ok, per_task_info list)."""
    print(f"[check] data_root = {data_root}")
    if not os.path.isdir(data_root):
        print(f"[FAIL ] --data_root does not exist or is not a directory: {data_root}")
        return False, []

    print(f"[check] expecting {len(task_ids)} file(s): <data_root>/<task_name>_demo.hdf5")
    missing, broken, per_task = [], [], []
    for tid in task_ids:
        tname = LIBERO_SPATIAL_TASKS[tid]
        path = os.path.join(data_root, f"{tname}_demo.hdf5")
        if not os.path.isfile(path):
            missing.append((tid, tname, path))
            per_task.append({"task_id": tid, "task_name": tname, "path": path,
                             "ok": False, "n_demos": 0, "n_transitions": 0,
                             "img_shape": None, "bytes": 0})
            continue
        info, errs = inspect_task_file(path, action_dim, state_dim, deep)
        info.update({"task_id": tid, "task_name": tname, "ok": not errs})
        per_task.append(info)
        if errs:
            broken.append((tid, tname, path, errs))

    if missing:
        print(f"\n[FAIL ] {len(missing)} of {len(task_ids)} task file(s) MISSING under {data_root}:")
        for tid, tname, path in missing:
            print(f"        - T{tid}: {os.path.basename(path)}")
        print("        (see release/adaptm_libero_repro/data/README.md for how to obtain them)")
    if broken:
        print(f"\n[FAIL ] {len(broken)} task file(s) present but MALFORMED:")
        for tid, tname, path, errs in broken:
            print(f"        - T{tid}: {os.path.basename(path)}")
            for e in errs[:10]:
                print(f"            * {e}")
            if len(errs) > 10:
                print(f"            * ... and {len(errs) - 10} more")

    ok = not missing and not broken
    if ok:
        img_shapes = {i["img_shape"] for i in per_task if i["img_shape"]}
        print(f"[ok   ] all {len(task_ids)} task file(s) present and well-formed "
              f"(image size(s): {sorted(s for s in img_shapes if s)})")
        if img_shapes and img_shapes != {(256, 256)}:
            print("[warn ] images are not 256x256; this repro was produced with 256px renders "
                  "(they are resized to --head_image_size 224 at load time, so this is usually fine).")
    return ok, per_task


# -------------------------------------------------------------------------- printing
def print_summary(per_task, stats: dict | None, action_dim: int, state_dim: int):
    if not per_task:
        return
    print("\n" + "=" * 92)
    print("LIBERO-Spatial dataset summary")
    print("=" * 92)
    print(f"{'id':>3}  {'demos':>6}  {'transitions':>12}  {'size':>10}  task")
    tot_d = tot_t = tot_b = 0
    for i in per_task:
        tot_d += i["n_demos"]
        tot_t += i["n_transitions"]
        tot_b += i.get("bytes", 0)
        name = i["task_name"]
        short = name if len(name) <= 56 else name[:53] + "..."
        print(f"T{i['task_id']:<2}  {i['n_demos']:>6}  {i['n_transitions']:>12,}  "
              f"{_human_bytes(i.get('bytes', 0)):>10}  {short}")
    print("-" * 92)
    print(f"{'ALL':>3}  {tot_d:>6}  {tot_t:>12,}  {_human_bytes(tot_b):>10}  "
          f"{len(per_task)} task(s)")

    if stats is None:
        return
    print("\nNormalization stats (used by both SFT and RFT):")
    print(f"  num_episodes        = {stats.get('num_episodes')}")
    print(f"  num_action_samples  = {stats.get('num_action_samples')}")
    for key, dim in (("action_mean", action_dim), ("action_std", action_dim),
                     ("qjoint_mean", state_dim), ("qjoint_std", state_dim)):
        v = np.asarray(stats[key])
        flag = "" if v.shape == (dim,) else f"  <-- WARNING: expected shape ({dim},)"
        print(f"  {key:<18} shape={tuple(v.shape)}  {_fmt_vec(v)}{flag}")
    for key in ("action_max", "action_min"):
        if key in stats:
            print(f"  {key:<18} shape={tuple(np.asarray(stats[key]).shape)}  "
                  f"{_fmt_vec(stats[key])}")


# ------------------------------------------------------------------------------ main
def parse_task_ids(spec: str) -> list:
    if spec.strip().lower() in ("", "all"):
        return list(range(len(LIBERO_SPATIAL_TASKS)))
    ids = []
    for tok in spec.replace(" ", "").split(","):
        if not tok:
            continue
        try:
            tid = int(tok)
        except ValueError:
            sys.stderr.write(f"[fatal] --task_ids: '{tok}' is not an integer\n")
            raise SystemExit(2)
        if not 0 <= tid < len(LIBERO_SPATIAL_TASKS):
            sys.stderr.write(f"[fatal] --task_ids: {tid} out of range "
                             f"[0, {len(LIBERO_SPATIAL_TASKS)})\n")
            raise SystemExit(2)
        ids.append(tid)
    if not ids:
        sys.stderr.write("[fatal] --task_ids resolved to an empty list\n")
        raise SystemExit(2)
    return sorted(set(ids))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="prepare_libero_spatial",
        description=("Validate the LIBERO-Spatial demo layout and build the normalization "
                     "stats pickle used by SFT / eval / RFT."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("example:\n"
                "  python -m release.adaptm_libero_repro.data.prepare_libero_spatial \\\n"
                "      --data_root  $LIBERO_DATA_ROOT \\\n"
                "      --stats_path $LIBERO_DATA_ROOT/libero_spatial_stats.pkl\n"))
    ap.add_argument("--data_root", required=True,
                    help="directory containing <task_name>_demo.hdf5 for the 10 LIBERO-Spatial tasks")
    ap.add_argument("--stats_path", required=True,
                    help="path of the normalization stats pickle to write/read "
                         "(convention: <data_root>/libero_spatial_stats.pkl)")
    ap.add_argument("--task_ids", default="all",
                    help="comma-separated task ids to validate/summarize, e.g. '0,1,2'. "
                         "Default 'all' (= all 10). NOTE: stats are only written when all "
                         "10 tasks are selected, unless --allow_subset_stats is given.")
    ap.add_argument("--allow_subset_stats", action="store_true",
                    help="compute stats over the --task_ids subset only (smoke tests). "
                         "Such a pickle is NOT comparable with the paper numbers.")
    ap.add_argument("--check_only", action="store_true",
                    help="validate the layout and print the summary; do not compute or write stats")
    ap.add_argument("--force", action="store_true",
                    help="recompute the stats pickle even if it already exists (it is cached by default)")
    ap.add_argument("--deep_check", action="store_true",
                    help="inspect every demo of every task instead of just the first demo (slower)")
    ap.add_argument("--action_dim", type=int, default=7)
    ap.add_argument("--state_dim", type=int, default=7)
    args = ap.parse_args(argv)

    data_root = os.path.abspath(os.path.expanduser(args.data_root))
    # abspath so compute_libero_spatial_stats' os.makedirs(dirname(cache_path)) is safe
    stats_path = os.path.abspath(os.path.expanduser(args.stats_path))
    task_ids = parse_task_ids(args.task_ids)

    print("=" * 92)
    print("ADAPT-M LIBERO-Spatial data preparation")
    print("=" * 92)
    print(f"  repo root  : {_REPO_ROOT}")
    print(f"  data_root  : {data_root}")
    print(f"  stats_path : {stats_path}")
    print(f"  tasks      : {'all 10' if len(task_ids) == 10 else task_ids}")
    print(f"  mode       : {'check_only' if args.check_only else 'validate + compute stats'}")
    print()

    ok, per_task = validate(data_root, task_ids, args.action_dim, args.state_dim, args.deep_check)
    if not ok:
        print_summary(per_task, None, args.action_dim, args.state_dim)
        print("\n[FAIL ] layout validation failed -- fix the items above before training.")
        return 1

    stats = None
    if args.check_only:
        print("\n[skip ] --check_only: not computing stats.")
    else:
        subset = len(task_ids) != len(LIBERO_SPATIAL_TASKS)
        if subset and not args.allow_subset_stats:
            print(f"\n[FAIL ] --task_ids selects {len(task_ids)}/{len(LIBERO_SPATIAL_TASKS)} tasks. "
                  "Stats for the paper runs must cover all 10 tasks.\n"
                  "        Re-run without --task_ids, or pass --allow_subset_stats for a smoke-test pickle.")
            print_summary(per_task, None, args.action_dim, args.state_dim)
            return 1

        if os.path.exists(stats_path) and args.force:
            print(f"[stats] --force: removing existing {stats_path}")
            os.remove(stats_path)
        cached = os.path.exists(stats_path)
        if cached:
            print(f"[stats] cache hit -> reusing {stats_path} (pass --force to recompute)")
        else:
            print(f"[stats] computing over {len(task_ids)} task(s) -> {stats_path}")
            print("[stats] (this streams every demo's actions + joint_states; takes ~10-60 s)")
        os.makedirs(os.path.dirname(stats_path), exist_ok=True)
        task_names = [LIBERO_SPATIAL_TASKS[t] for t in task_ids]
        # single source of truth: the very function the SFT dataset calls
        stats = compute_libero_spatial_stats(data_root, stats_path, task_names=task_names)
        if not isinstance(stats, dict):  # defensive
            with open(stats_path, "rb") as f:
                stats = pickle.load(f)
        verb = "reused" if cached else "written"
        print(f"[ok   ] stats {verb}: {stats_path} "
              f"({_human_bytes(os.path.getsize(stats_path))})")

    print_summary(per_task, stats, args.action_dim, args.state_dim)

    print("\n[done ] data is ready.")
    if not args.check_only:
        print("        Pass these to every downstream command:")
        print(f"          --data_root  {data_root}")
        print(f"          --stats_path {stats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
