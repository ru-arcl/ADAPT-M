# Training on RoboTwin instead of LIBERO — pointer guide

The LIBERO-Spatial path in [`README.md`](README.md) is the one we packaged for
reproduction: fully wrapped, smoke-tested, every path an explicit argument.

**RoboTwin is provided for completeness, with much less hand-holding.** There are no
wrapper scripts in this release for it. What follows is a map of the *real* in-repo
launchers plus the deltas you need to know. Expect to read and edit those scripts —
several of them hard-code in-house paths and one references a SLURM partition we no
longer have access to.

---

## 1. Prerequisites that LIBERO does not need

* **The RoboTwin simulator is not vendored in this repository.** It lives in a separate
  checkout (RoboTwin / SAPIEN). You must install it and export
  `ROBOTWIN_ROOT=/path/to/RoboTwin`; the RL env wrapper reads that variable.
* The simulator additionally expects to be importable as `robotwin2`. The in-repo
  convention is a one-time symlink placed on `PYTHONPATH`:
  `~/.cache/robotwin2_link/robotwin2 -> /path/to/RoboTwin`.
* Conda env **`RoboTwin`** (SAPIEN + the sim + `flash_attn`) is used for *both* training
  and RL here — unlike LIBERO, there is no separate sim env.
* SAPIEN prints a Vulkan ICD warning on start-up; it is harmless, rendering still works.
* **Data is not redistributable and not included.** The RoboTwin runs consume an in-house
  preprocessed D405 dataset directory plus a `dataset_stats_all_task.pkl`; you will have to
  regenerate an equivalent from your own RoboTwin rollouts. See
  `datasets/dataset_multitask.py` for the exact on-disk contract. Once the per-task dataset
  pkls exist, the stats pickle is a build product:
  `python -m data_process.robotwin.compute_robotwin_stats --data_root ... --view_mode 3view
  --out dataset_stats_all_task.pkl`. The full D405 → pkl pipeline that produced the corpus is
  now bundled too, under `data_process/robotwin/` — see its README.

---

## 2. Differences from the LIBERO configuration

| | LIBERO-Spatial (this release) | RoboTwin |
|---|---|---|
| `--dataset` | `libero_spatial` | `robotwin` (default) |
| `--action_dim` / `--state_dim` | 7 / 7 | **14 / 14** (bimanual) |
| `--chunk_size` | 8 | **10** |
| cameras | fixed 2 (agentview + eye-in-hand) | `--view_mode` selects: `1view` = `head_camera`; `3view` = `head_camera + left_hand_camera + right_hand_camera` |
| `--num_tasks` | 10 | **5** (the 5-task layout) |
| eval entry point | `sft.eval_libero_spatial` | `sft.eval_robotwin` |
| RL env | `--env_type libero --libero_suite libero_spatial --libero_task_id N` | `--env_type robotwin` + the `--robotwin_*` flags (`--robotwin_task_name`, `--robotwin_task_config`, `--robotwin_seed_file`, `--robotwin_root`, …) |
| RL config | `rl/{sac,ppo}/configs/{sac,ppo}_config_libero.json` | `rl/{sac,ppo}/configs/{sac,ppo}_config_chunk_h.json` (and variants) |
| env / attention | `libero-clean`, `--attn_implementation sdpa`, `MUJOCO_GL=egl` | `RoboTwin`, default `flash_attention_2`, no `MUJOCO_GL` |

**5-task list** (`TASK_SPEC` in `datasets/dataset_multitask.py`, task_id order):

| id | task |
|---|---|
| 0 | `beat_block_hammer` |
| 1 | `place_phone_stand` |
| 2 | `move_can_pot` |
| 3 | `stack_bowls_two` |
| 4 | `handover_mic` |

The wider registry (`ALL_D405_TASK_DIRS`) also has `blocks_ranking_rgb`,
`handover_block`, `pick_dual_bottles`, `place_empty_cup`; select subsets with
`--task_dirs`.

---

## 3. The real launchers

### SFT

| script | what it is |
|---|---|
| `scripts/sft/run_sft_qwen3vl_5task_1view.sh` | **start here** — 8-GPU DDP, frozen Qwen3-VL-2B + CVAE task-prior head, 5-task, 1 view, 40 k steps. All knobs (`OUTPUT_DIR`, `DATA_ROOT`, `STATS_PATH`, `QWEN_PATH`, `PER_DEVICE_BS`, `LR`, `MAX_STEPS`, `NPROC`) are env-overridable |
| `scripts/sft/run_sft_qwen3vl_5task_1view_no_prior.sh` | same, `--use_task_prior 0` |
| `scripts/sft/run_sft_qwen3vl_5task_3view.sh`, `..._3view_v2_task_prior.sh` | 3-camera variants |
| `scripts/sft/run_sft_5task_1view_D9_diffusion*.sh` | diffusion action head |
| `scripts/sft/run_sft_5task_1view_B5_mog.sh`, `..._B7_state_cond.sh` | alternative CVAE priors (`--prior_mode mog` / `state_cond`) |
| `scripts/sft/sbatch_sft_d405_per_task_{1view,3view}.sh` | per-task SLURM variants |

All of them call the same `python -m sft.train_sft` used by the LIBERO path — only the
dims, view mode and dataset flag differ. The action-head registry idea in
[`configs/heads.sh`](configs/heads.sh) transfers directly: swap `--action_dim 14
--state_dim 14 --chunk_size 10 --num_tasks 5` and drop `--dataset libero_spatial`.

### Evaluation

```
python -m sft.eval_robotwin --ckpt <ckpt.pt> --task beat_block_hammer \
    --num_envs 1 --task_config demo_clean [--deterministic_prior]
```
`--num_envs 1` is the robust single-env path; `>1` uses the vectorized subprocess env.
Other flags: `--num_seeds`, `--seed_file`, `--ckpt_setting`, `--task_infos`,
`--robotwin2_root`, `--save_video`, `--override_camera_names`.
Note the RoboTwin env's `step()` takes **one** action vector despite the argument name —
loop over the decoded chunk. Reward is sparse 0/1; success is `info["complete"]`.

### RFT

| script | what it is |
|---|---|
| `scripts/sac/run_sac_all_in_one_8gpu.sh` | **the main one** — single 8-GPU node: GPUs 0–2 run 3 rollout actors, GPUs 3–7 run a 5-way DDP SAC learner. Requires `ROLLOUT_DIR`, `SFT_DIR`, `CHUNK_SIZE`; everything else (`ROBOTWIN_ROOT`, `ROBOTWIN_SEED_FILE`, `ROBOTWIN_TASK_NAME`, `BC_*`, `ONLINE_UPDATES`, …) is env-overridable |
| `scripts/ppo/run_ppo_all_in_one_8gpu.sh` | PPO counterpart, same layout |
| `scripts/sac/run_sac_bigres05_8gpu.sh` | larger residual scale variant |
| `scripts/rl/run_residual_rl_with_validators_8gpu.sh`, `scripts/rl/launch_bbh_rft_adaptm.sh` | orchestration wrappers incl. periodic validation evals |
| `scripts/rl/sbatch_*.sh`, `scripts/{sac,ppo}/sbatch_*.sh` | SLURM job files for the above |

The actor/learner contract is identical to the LIBERO one described in
[`rft/README.md`](rft/README.md) — same shards/snapshot filesystem coupling, same
`residual_scale` / BC-anchor scheme. Only the env flags and the config JSON change.

There *is* a RoboTwin-only offline snapshot evaluator: `rl/ppo/eval_ppo_rl_snapshot.py`
(plays a fixed seed set with the residual deterministic, `--base_only` for the SFT
baseline). The LIBERO path has no equivalent.

---

## 4. Things that will bite you

* **`-p eailab_link` appears in usage comments and `#SBATCH` headers of several RoboTwin
  scripts. That partition is not available.** Substitute your own scheduler/partition, or
  run the scripts directly on a node — none of them require SLURM to function.
* Every script hard-codes in-house absolute paths as *defaults* (`REPO_ROOT`,
  `QWEN_PATH`, `DINO_PATH`, `DATA_ROOT`, `STATS_PATH`, `ROBOTWIN_ROOT`,
  `ROBOTWIN_SEED_FILE`). Most are env-overridable; a few (`REPO_ROOT` in particular) are
  literal assignments you must edit.
* Never write large outputs to the repo checkout; point `OUTPUT_DIR`/`ROLLOUT_DIR` at a
  scratch filesystem.
* `sft/train_sft.py` accepts `--attn_implementation sdpa` (added for this release) if your
  env lacks `flash_attn`.
* **TODO:** the RoboTwin path has no packaged reproduction script, no smoke
  test, and no released data. Numbers obtained through it are not covered by the
  reproduction guarantees (such as they are) in `README.md` §7.
