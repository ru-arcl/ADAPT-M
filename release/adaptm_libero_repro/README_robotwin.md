# Training on RoboTwin2.0 instead of LIBERO

The LIBERO-Spatial path in [`README.md`](README.md) is fully wrapped: launchers, smoke test,
every path an explicit argument. There are no wrapper scripts for RoboTwin2.0 in this
release. This page lists what differs and which entry points to call directly.

---

## 1. Prerequisites that LIBERO does not need

* **The RoboTwin2.0 simulator is not vendored in this repository.** Install it from its own
  checkout (RoboTwin / SAPIEN) and pass its location with `--robotwin_root` (RL actors) or
  `ROBOTWIN_ROOT`.
* The simulator is expected to be importable as `robotwin2`. One way is a one-time symlink
  placed on `PYTHONPATH`: `<dir>/robotwin2 -> /path/to/RoboTwin`.
* One conda env with SAPIEN, the simulator and `flash_attn` is used for both training and RL.
* SAPIEN prints a Vulkan ICD warning on start-up; it is harmless.
* **Data is not redistributable and not included.** Build the training data from your own
  RoboTwin2.0 demonstrations with the pipeline in `data_process/robotwin/` (see its
  README); `datasets/dataset_multitask.py` defines the on-disk contract. Once the per-task
  dataset pickles exist, build the stats pickle with
  `python -m data_process.robotwin.compute_robotwin_stats --data_root ... --view_mode 3view
  --out dataset_stats_all_task.pkl`.

---

## 2. Differences from the LIBERO configuration

| | LIBERO-Spatial | RoboTwin2.0 |
|---|---|---|
| `--dataset` | `libero_spatial` | `robotwin` (default) |
| `--action_dim` / `--state_dim` | 7 / 7 | **14 / 14** (bimanual) |
| `--chunk_size` | 8 | **10** |
| cameras | fixed 2 (agentview + eye-in-hand) | `--view_mode` selects: `1view` = `head_camera`; `3view` = `head_camera + left_hand_camera + right_hand_camera` |
| `--num_tasks` | 10 | number of selected task directories |
| RL env | `--env_type libero --libero_suite libero_spatial --libero_task_id N` | `--env_type robotwin` + the `--robotwin_*` flags (`--robotwin_task_name`, `--robotwin_task_config`, `--robotwin_root`, …) |
| RL config | `rl/{sac,ppo}/configs/{sac,ppo}_config_libero.json` | `rl/sac/configs/sac_config_bigres05.json` (chunk 10, 14-D, residual scale 0.5); `rl/{sac,ppo}/configs/{sac,ppo}_config_chunk_h.json` is a template whose `chunk_size` the caller sets |
| attention | `--attn_implementation sdpa`, `MUJOCO_GL=egl` | default `flash_attention_2` |

Task directories are listed in `datasets/dataset_multitask.py` (`TASK_SPEC` and
`ALL_D405_TASK_DIRS`); select a subset with `--task_dirs`. The paper's six tasks are
`beat_block_hammer`, `handover_mic`, `stack_bowls_two`, `place_empty_cup`,
`place_phone_stand` and `move_can_pot`.

The paper's RFT table (project-page appendix, Table A6) uses chunk length 10, action
dimension 14 and residual scale 0.5 for RoboTwin2.0; the other SAC settings are shared with
LIBERO.

---

## 3. Entry points

* **SFT:** `python -m sft.train_sft --dataset robotwin --action_dim 14 --state_dim 14
  --chunk_size 10 --view_mode 3view ...`. The head flags in
  [`configs/heads.sh`](configs/heads.sh) transfer unchanged.
* **InternVL2-8B pipeline:** `data_process/robotwin/training_launchers/` holds the
  InternVL2-8B VLM and VLA launchers for RoboTwin2.0 (see `data_process/robotwin/README.md`).
* **RFT:** `rl/sac/sac_actor.py` / `rl/sac/sac_learner.py` (and the PPO counterparts) with
  `--env_type robotwin` and a RoboTwin config JSON. The actor/learner contract is the one
  described in [`rft/README.md`](rft/README.md); only the env flags and the config change.
  **The RoboTwin2.0 env builder is not included in this release.** With `--env_type robotwin`
  the actors load `build_robotwin_train_envs`, `get_robotwin_vec_env_num` and
  `shape_step_rewards_112225` from an external module (`ADAPTM_LEGACY_ENV_PATH`, with
  `ADAPTM_LEGACY_REPO_ROOT` added to `sys.path`). RoboTwin2.0 RFT therefore needs a module
  that provides these three functions; LIBERO RFT runs from this repository alone.

Notes:
* Several RoboTwin defaults are placeholder paths (`/path/to/...`); pass every path
  explicitly.
* Point `OUTPUT_DIR` / `ROLLOUT_DIR` at a scratch filesystem, not at the repository checkout.
* The RoboTwin2.0 env's `step()` takes one action vector; loop over the decoded chunk.
  Reward is sparse 0/1.
