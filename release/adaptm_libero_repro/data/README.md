# Data: LIBERO-Spatial for the ADAPT-M Table 3 reproduction

This directory contains **one script**, `prepare_libero_spatial.py`, which validates your
copy of the LIBERO-Spatial demonstrations and produces the normalization-stats pickle that
every downstream command (SFT training, LIBERO eval, RFT) needs.

> **We cannot redistribute the LIBERO data.** LIBERO-Spatial is released by the LIBERO
> authors under their own license/terms; this repository ships code only. You must download
> the demonstrations yourself from the official source below. No dataset files, no
> checkpoints, and no stats pickle are included here.

---

## 1. What the training code expects on disk

`datasets/dataset_libero_spatial.py` reads **one HDF5 per task**, named after the task:

```
<data_root>/
  pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5   # T0
  pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate_demo.hdf5                 # T1
  pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate_demo.hdf5                   # T2
  pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate_demo.hdf5                   # T3
  pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate_demo.hdf5  # T4
  pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate_demo.hdf5                      # T5
  pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate_demo.hdf5              # T6
  pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate_demo.hdf5                        # T7
  pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate_demo.hdf5                   # T8
  pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate_demo.hdf5               # T9
  libero_spatial_stats.pkl        # <-- created by prepare_libero_spatial.py (step 4)
```

The task list and its **order** (T0..T9, the same order LIBERO's own evaluator uses) is the
single source of truth `LIBERO_SPATIAL_TASKS` in `datasets/dataset_libero_spatial.py`; the
prepare script imports it rather than duplicating it. Do not sort these names
alphabetically — the task ids used by `--task_ids` / `--libero_task_id` follow this order.

Inside each file, the loader uses exactly these entries:

```
data/demo_<i>/actions                 (T, 7)            float    end-effector delta + gripper
data/demo_<i>/obs/joint_states        (T, 7)            float    robot qpos  (state_dim=7)
data/demo_<i>/obs/agentview_rgb       (T, 256, 256, 3)  uint8    camera 1
data/demo_<i>/obs/eye_in_hand_rgb     (T, 256, 256, 3)  uint8    camera 2 (wrist)
```

(Other datasets written by the regeneration script — `states`, `robot_states`, `rewards`,
`dones`, `obs/gripper_states`, `obs/ee_*` — are not read by SFT, but are harmless and are
what the LIBERO RFT env replay expects.)

Two cameras, `action_dim = 7`, `state_dim = 7`, `chunk_size = 8`, images resized to
224x224 at load time and rotated 180 degrees (OpenVLA convention).

---

## 2. Obtain the raw LIBERO-Spatial demonstrations

Official benchmark: **LIBERO** — <https://github.com/Lifelong-Robot-Learning/LIBERO>
(project page / paper: <https://libero-project.github.io/>).

Install LIBERO (we use a dedicated conda env called `libero-clean`), then download only the
`libero_spatial` suite with the downloader that ships with the benchmark:

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO && pip install -e .
python benchmark_scripts/download_libero_datasets.py --datasets libero_spatial
# -> <LIBERO>/libero/datasets/libero_spatial/*_demo.hdf5   (10 tasks x 50 human demos)
```

Call the directory holding those 10 raw files `$LIBERO_RAW`.

## 3. Regenerate the `no_noops` variant (this is the variant this project used)

**Important:** ADAPT-M was trained on the **`no_noops`** version of LIBERO-Spatial, i.e. the
demonstrations replayed in the simulator with **no-op transitions removed and unsuccessful
replays dropped** — the same preprocessing introduced by OpenVLA
(<https://github.com/openvla/openvla>, "modified LIBERO datasets"; their RLDS copies live at
<https://huggingface.co/datasets/openvla/modified_libero_rlds>). We do **not** consume the
RLDS copies; we regenerate HDF5 ourselves so the observation layout above matches exactly.

The regeneration script is already in this repo (it needs the LIBERO simulator, so run it in
the `libero-clean` env with EGL rendering):

```bash
MUJOCO_GL=egl python data_process/libero/regenerate_libero_spatial.py \
    --raw_dir  $LIBERO_RAW \
    --out_dir  $LIBERO_DATA_ROOT \
    --resolution 256
# writes $LIBERO_DATA_ROOT/<task_name>_demo.hdf5 for all 10 tasks
#      + libero_spatial_metainfo.json + libero_spatial_stats.pkl
```

Runtime: roughly 1-3 h on one CPU/EGL node for all 10 tasks (it replays every demo).
Add `--tasks 0 1 2` for a quick 3-task smoke set, `--max_demos_per_task N` to subsample,
`--overwrite` to redo existing files.

**Approximate disk size** (measure yours with `du -sh $LIBERO_DATA_ROOT`):

| stage | approx. size |
|---|---|
| raw `libero_spatial` download (10 x `*_demo.hdf5`) | a few GB |
| regenerated `no_noops` set, 256px, 2 cameras, all 10 tasks | ~20-30 GB (uncompressed uint8 frames dominate) |
| `libero_spatial_stats.pkl` | < 1 KB |

Put `$LIBERO_DATA_ROOT` on a large scratch/data filesystem, **not** inside the repo.

---

## 4. Prepare: validate the layout + build the stats pickle

Run this once, from the repo root (or from anywhere with `PYTHONPATH=<repo root>`), in an env
that has `h5py` + `numpy` (`RoboTwin` or `libero-clean` both work — no GPU, no simulator
needed):

```bash
export REPO_ROOT=/path/to/ADAPT-M-main
export LIBERO_DATA_ROOT=/path/to/LIBERO_data_no_noops/libero_spatial

cd "$REPO_ROOT"
python -m release.adaptm_libero_repro.data.prepare_libero_spatial \
    --data_root  "$LIBERO_DATA_ROOT" \
    --stats_path "$LIBERO_DATA_ROOT/libero_spatial_stats.pkl"
```

Equivalent invocation by path (same behaviour; the script bootstraps the repo root itself):

```bash
PYTHONPATH="$REPO_ROOT" python "$REPO_ROOT/release/adaptm_libero_repro/data/prepare_libero_spatial.py" \
    --data_root "$LIBERO_DATA_ROOT" --stats_path "$LIBERO_DATA_ROOT/libero_spatial_stats.pkl"
```

What it does:

1. checks that all 10 `<task_name>_demo.hdf5` files exist and lists **exactly which are
   missing** (by task id) if not;
2. checks each file's internal layout (`data/demo_i/actions` `(T,7)`,
   `obs/joint_states` `(T,>=7)`, both RGB streams `(T,H,W,3)`, matching lengths);
3. calls `datasets.dataset_libero_spatial.compute_libero_spatial_stats(...)` — the *same*
   function the SFT dataset calls, so the released stats can never drift from training — and
   caches the result to `--stats_path`;
4. prints per-task `#demos` / `#transitions` / file size, plus
   `action_mean/std` and `qjoint_mean/std` (shape `(7,)` each).

Useful flags:

| flag | meaning |
|---|---|
| `--check_only` | validate + summarize only; never writes the stats pickle |
| `--force` | recompute the stats pickle even if it already exists (it is cached) |
| `--deep_check` | inspect *every* demo, not just the first per task (slower, thorough) |
| `--task_ids 0,1,2` | restrict validation/summary to a subset |
| `--allow_subset_stats` | allow writing a stats pickle from a subset (smoke tests only — **not** comparable to the paper numbers, which normalize over all 10 tasks) |

Exit codes: `0` OK, `1` validation failed, `2` bad arguments / missing python deps.

Sanity expectation for the full `no_noops` set: 10 tasks, ~50 demos each (a few replays may
be dropped as unsuccessful), on the order of ~10<sup>4</sup>-10<sup>5</sup> total transitions.

---

## 5. What to do next

Both values printed at the end of the run are the ones every later command takes:

```
--data_root  $LIBERO_DATA_ROOT
--stats_path $LIBERO_DATA_ROOT/libero_spatial_stats.pkl
```

Note the eval entry point `sft.eval_libero_spatial` has a stale built-in default for
`--stats_path`; **always pass `--stats_path` explicitly**. See the top-level
`release/adaptm_libero_repro/README.md` for the SFT / eval / RFT commands.
