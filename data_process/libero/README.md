# data_process/libero

LIBERO data-preparation scripts. Two ways in:

- **Canonical (recommended): one-click** `regenerate_libero_spatial.py` — raw LIBERO-Spatial
  demos → cleaned training HDF5 + stats in a single pass. Use this for new runs.
- **Historical pipeline** under `sft/` and `rl/` — the original per-stage scripts from the
  research repo, kept verbatim for traceability (same "keep all dated versions" policy as
  `robotwin/`). Superseded by the one-click script, but preserved so older datasets remain
  reproducible.

All scripts have **in-file** I/O paths — edit the constants at the top before running. They
are standalone, not importable modules.

## Canonical one-click — `regenerate_libero_spatial.py`
Raw LIBERO-Spatial demos → cleaned training HDF5 (no-op filtered, successful demos only,
256×256 obs) + a stats pkl, in one pass. Output is directly consumable by both
`datasets.dataset_libero_spatial` (SFT) and `rl/env/libero_vec_env.py` (RFT).

Run in the **`libero-clean`** conda env (the only one with the `libero` sim package):
```bash
MUJOCO_GL=egl python data_process/libero/regenerate_libero_spatial.py \
  --raw_dir /path/to/dataset/LIBERO_data/libero_spatial \
  --out_dir /path/to/dataset/LIBERO_data_adaptm/libero_spatial \
  [--tasks 0 1 2] [--max_demos_per_task N] [--resolution 256] [--overwrite]
```
SLURM launcher: `scripts/data/sbatch_regen_libero_spatial_subset.sh`.

Output dir contains:
- `<task_name>_demo.hdf5` per task (groups `data/demo_i/{actions, states, robot_states,
  rewards, dones, obs/{joint_states, gripper_states, ee_states, ee_pos, ee_ori,
  agentview_rgb, eye_in_hand_rgb}}`)
- `libero_spatial_stats.pkl` (action/joint mean/std/max/min — keys match the loaders)
- `libero_spatial_metainfo.json` (per-task replay/success/no-op counts)

Task ids follow the LIBERO benchmark order (== `datasets.dataset_libero_spatial.LIBERO_SPATIAL_TASKS`),
so `--tasks 0 1 2` stays aligned with SFT `--task_subset 0,1,2` and RFT `--libero_task_id`.

## Historical pipeline

**Filename convention** (numeric prefix = stage, run in order; dated suffixes are successive
iterations, all kept):
`0.` raw filtering/prep → `1.` HDF5/dataset regeneration → `2.` VLM/training-data export →
`4.` JSON post-processing. `foam_` = FoAM-variant branch; `_2_view` = dual-camera export.

### `sft/` — supervised-training (VLM) data
Raw LIBERO demos → InternVL/VLM SFT data. **Latest canonical:**
- stage-1 (HDF5 regen): `1.libero_dataset_process.py`
- stage-2 (2-view VLM export): `2.0721_process_libero_data_2_view.py`

Other kept variants: `0.1008_process_libero_4_FoAM.py`, the `foam_*` multi-file/different-length
variants, `1.0923_internvl_FAST_dataset_process.py` (FAST action-tokenizer export),
`2.0625_*` / `2.0708_*` (earlier single-/multi-file training-data exports).

### `rl/` — q-chunking / RFT replay data
Offline q-chunking replay-buffer prep for residual RFT. **Latest canonical:**
- stage-1 (q-chunking → pkl, w/ Monte-Carlo return): `1.1129_q_chunking_in_libero_2_single_data_w_mc_return.py`
- stage-2: `2.1023_q_chunking_in_libero.py`
- stage-4 (JSON post-process / reindex): `4.112125_process_q_chunking_json_for_single_task.py`

Other kept variants cover earlier reward shapings (`_modified_rewards*`), per-pkl vs.
single-data layouts, and the generic (non-single-task) JSON processor `4.process_q_chunking_json.py`.

> **Note on RFT:** the live ADAPT-M LIBERO RFT path uses **online** rollouts
> (`rl/env/libero_vec_env.py`), not these offline q-chunking buffers. They are retained for
> reproducing the original offline-replay experiments and as the LIBERO counterpart to
> `robotwin/rl/`.
