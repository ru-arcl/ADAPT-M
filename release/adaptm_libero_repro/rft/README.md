# RFT — Reinforcement Fine-Tuning on LIBERO-Spatial (SAC and PPO)

This directory drives online **reinforcement fine-tuning** of a LIBERO-Spatial SFT
checkpoint. The VLM backbone (Qwen3-VL-2B-Instruct) and the DINOv2-small visual
encoder stay **frozen**; so does the SFT action head. RFT only trains a small
**residual policy** (plus critics/value head) on top of the frozen base policy.

Two algorithms are exposed and share the exact same actor/learner scaffolding:

| `ALGO` | learner objective | extra networks | entry points |
|---|---|---|---|
| `sac` | off-policy SAC (twin-Q, TD target, entropy term, BC anchor) | 2 critics + 2 targets | `rl.sac.sac_actor` / `rl.sac.sac_learner` |
| `ppo` | on-policy clipped surrogate (+ value loss, BC anchor) | 1 value head | `rl.ppo.ppo_actor` / `rl.ppo.ppo_learner` |

---

## 1. Architecture: actor ⇄ learner, coupled through the filesystem

There is **no RPC and no shared memory** — the two processes talk through
`${ROLLOUT_DIR}`, which makes the whole thing restartable and easy to run
without a scheduler.

```
                     ${ROLLOUT_DIR}/
  ┌──────────────┐      shards/                       ┌───────────────┐
  │   ACTOR      │  shard_actor_0_000000000000.pkl ─►  │   LEARNER     │
  │  (GPU 0)     │  ...one pickle per action chunk     │   (GPU 1)     │
  │              │                                      │               │
  │ LIBERO sim   │                                      │ residual SAC/ │
  │ (mujoco/egl) │      shared/                         │ PPO updates   │
  │ frozen VLM + │  ◄─ latest_rl_snapshot.pt  ◄──────── │ publishes     │
  │ residual π   │     latest_rl_snapshot.pt.meta.json  │ snapshots     │
  └──────────────┘     learner_update_snapshots/        └───────────────┘
                       actor_metrics/, wandb/
```

**Actor** (`rl/<algo>/<algo>_actor.py`, single process, `--env_num` parallel LIBERO envs):

1. Builds the LIBERO env for `--libero_task_id` in `--libero_suite libero_spatial`
   (`rl/env/libero_vec_env.py`), 2 cameras (agentview + eye-in-hand), 7-D action / 7-D state.
2. Each step: one forward pass of the frozen VLM+SFT head gives the **base action chunk**;
   the residual head adds `residual_scale * tanh(mu + std*eps)` on top; the resulting
   8-step chunk is executed in the sim (one action vector per env step).
3. Rewards are shaped from the sparse LIBERO success signal
   (`--success_reward 1.0`, `--fail_penalty -1.0`, `--base_penalty -0.001` per step).
   On episode end the actor backfills Monte-Carlo returns and **flushes one pickle
   shard per chunk** into `shards/`.
4. Between episodes it polls `shared/latest_rl_snapshot.pt` (at most every
   `--reload_interval_s` seconds) and **hot-reloads** the learner's newest residual
   policy weights. The frozen backbone is never reloaded.

**Learner** (`rl/<algo>/<algo>_learner.py`, launched under `torchrun --standalone --nproc_per_node=1`):

1. Polls `shards/`, waits until `--min_files_to_train` shards exist, then samples
   per-chunk batches (`--per_device_train_batch_size` chunks per step).
2. Runs `--online_updates` gradient steps on the residual policy + critics
   (SAC) / value head (PPO). The frozen base is used only to recompute the base
   action chunk and the state features.
3. Every `--publish_interval` updates it atomically rewrites
   `shared/latest_rl_snapshot.pt` (what the actor reloads); every
   `--snapshot_interval` updates it also drops a versioned copy in
   `shared/learner_update_snapshots/learner_step_XXXXXXXX.pt`.
4. It **exits after `--online_updates` updates** — that's the run's clock. The
   launcher then kills the actor and writes a `.rft_done` sentinel.

Logs: `${ROLLOUT_DIR}/launch_logs/{actor,learner}.log`.
W&B is `offline` by default (`${ROLLOUT_DIR}/shared/wandb/...`); set `WANDB_MODE=online` if you want it live.

---

## 2. Requirements

**Conda env: `libero-clean`.** It has the LIBERO / robosuite / mujoco stack.
The scripts activate it for you unless you pass `SKIP_CONDA=1` (use that if you
have already activated it, or if you named your env differently — or set
`CONDA_ENV=<yourenv>`).

- `MUJOCO_GL=egl` is exported by the launcher — required for headless rendering
  on a compute node with no X server.
- `--attn_implementation sdpa` is passed to **both** actor and learner. `libero-clean`
  does not ship `flash_attn`, and the model defaults to `flash_attention_2`, so
  omitting this flag will crash at model construction.

**GPUs: 2 (one actor + one learner).** Both hold their own frozen
Qwen3-VL-2B + DINOv2-small copy in bf16; ~20 GB each is comfortable, and the actor
additionally renders `ENV_NUM` LIBERO envs on the same device.
If you only have one GPU, set `ACTOR_GPU=0 LEARNER_GPU=0` and shrink
`ENV_NUM` / `BATCH_SIZE` — it works but is slower and memory-tight.

> **The residual RL agents only support a CVAE base.** Both
> `rl/sac/qwenvl_act_sac_agent.py` and `rl/ppo/qwenvl_act_ppo_agent.py` construct the
> frozen base as `QwenVLActSFTModel` (the CVAE head) regardless of what `args.json`
> says, and load the checkpoint with `strict=False` — so a `diffusion` / `flowmatch` / `nf`
> SFT dir would load quietly and give a wrong base policy. `run_rft_one_task.sh` reads
> `head_type` from `args.json` and **refuses** anything but `cvae`
> (`ALLOW_NON_CVAE_BASE=1` overrides). *TODO: dispatch on `head_type` in the
> agents, or validate there.*

**Inputs you must have already produced:**

| what | where it comes from |
|---|---|
| `SFT_DIR` with `args.json` + `ckpt_latest.pt` | the `train/` component of this release |
| `STATS_PATH` = `libero_spatial_stats.pkl` | `compute_libero_spatial_stats(...)` in `datasets/dataset_libero_spatial.py` |
| `QWEN_PATH`, `DINO_PATH` | frozen backbones (defaults point at the in-house copies; override for your machine) |

---

## 3. Running

### One task, one algorithm

```bash
ALGO=sac TASK_ID=0 \
SFT_DIR=/abs/path/to/libero_sft_run \
STATS_PATH=/abs/path/to/libero_spatial_stats.pkl \
ROLLOUT_DIR=/abs/path/to/out/rft_sac/task0 \
  bash run_rft_one_task.sh
```

The script prints both fully-resolved commands before launching, then runs the
actor in the background, waits 5 s, runs the learner, and waits on the learner.

### All 10 tasks, sequentially

```bash
ALGO=ppo \
SFT_DIR=/abs/path/to/libero_sft_run \
STATS_PATH=/abs/path/to/libero_spatial_stats.pkl \
ROLLOUT_ROOT=/abs/path/to/out/rft_ppo \
  bash run_rft_all_tasks.sh
```

Each task gets `${ROLLOUT_ROOT}/task<i>/`. A task whose learner completed all
`ONLINE_UPDATES` updates leaves the sentinel `${ROLLOUT_ROOT}/task<i>/.rft_done`,
and re-running the sweep **skips** it (`FORCE=1` to re-run anyway). A crashed
learner leaves **no** sentinel, so a re-run picks it back up; the sweep keeps
going after a failure (`STOP_ON_FAIL=1` to abort instead) and exits non-zero with
the list of failed task ids. Subset / retry:

```bash
TASK_IDS="0 3 7" ALGO=sac ... bash run_rft_all_tasks.sh
```

### Environment variables

`run_rft_all_tasks.sh` inherits the environment, so **every knob below also works
on the sweep script**.

| var | default | meaning |
|---|---|---|
| `ALGO` | `sac` | `sac` or `ppo`; selects the module pair *and* the config flag (`--sac_config` / `--ppo_config`) |
| `TASK_ID` | `0` | LIBERO-Spatial task id 0..9 (`LIBERO_SPATIAL_TASKS` in `datasets/dataset_libero_spatial.py`) |
| `TASK_IDS` | `0 1 ... 9` | sweep script only: which tasks to run |
| `SFT_DIR` | *(required)* | SFT run dir; `args.json` is read from here (must be a **CVAE** run) |
| `SFT_CKPT` | `${SFT_DIR}/ckpt_latest.pt` | frozen base checkpoint |
| `SFT_ARGS` | `${SFT_DIR}/args.json` | override if your args live elsewhere |
| `STATS_PATH` | *(required)* | LIBERO action/state normalization stats |
| `ROLLOUT_DIR` / `ROLLOUT_ROOT` | *(required)* | output dir / sweep parent dir |
| `QWEN_PATH`, `DINO_PATH` | in-house paths | frozen backbones |
| `ENV_NUM` | `2` | parallel LIBERO envs in the actor |
| `EP_STEPS` | `64` | max env steps per episode |
| `ONLINE_UPDATES` | `60` | learner updates → **the run length** |
| `BATCH_SIZE` | `4` | learner chunks per update |
| `MIN_FILES` | `8` | shards required before the first update |
| `PUBLISH_INTERVAL` / `SNAPSHOT_INTERVAL` | `15` / `30` | snapshot cadence (updates) |
| `RELOAD_INTERVAL_S` | `15` | actor snapshot-poll throttle (seconds) |
| `ACTOR_GPU` / `LEARNER_GPU` | `0` / `1` | `CUDA_VISIBLE_DEVICES` for each process |
| `RFT_CONFIG` | `rl/${ALGO}/configs/${ALGO}_config_libero.json` | override the hyperparameter JSON |
| `CONDA_ENV` / `SKIP_CONDA` | `libero-clean` / `0` | env activation control |
| `ALLOW_NON_CVAE_BASE` | `0` | `1` bypasses the `head_type == cvae` check on `SFT_DIR/args.json` |
| `WANDB_MODE` | `offline` | |
| `FORCE`, `STOP_ON_FAIL` | `0`, `0` | sweep script: ignore sentinels / abort on first failure |

> The shipped defaults are a **short run-through** (60 updates) so a user can
> verify the loop end-to-end in minutes. For a real RFT run raise
> `ONLINE_UPDATES` (thousands), `ENV_NUM`, `EP_STEPS` (LIBERO-Spatial episodes need
> ~200 steps), `MIN_FILES` and `BATCH_SIZE`.

---

## 4. Choosing SAC vs PPO

- **SAC** (`rl/sac/configs/sac_config_libero.json`) is **off-policy**: shards are
  reused across many updates, so it is far more sample-efficient — the right choice
  when the LIBERO sim is your bottleneck (it usually is: rendering + a VLM forward
  per step). Cost: twin critics and a TD target that is sensitive to reward scale;
  entropy is effectively fixed here (`learn_alpha: false`, `alpha_action_init: 0.01`)
  because a learned temperature tends to crush the residual's exploration.
- **PPO** (`rl/ppo/configs/ppo_config_libero.json`) is **on-policy**: it only trusts
  shards produced by (near-)current weights, so it needs a much higher rollout
  throughput to make progress, but it has no critic-bootstrapping pathology and its
  clipped update is very stable. Prefer it when you can afford many envs, or when
  SAC's Q-values are visibly diverging in the learner log.

Both start from the *same* frozen base and the *same* residual parameterization, so
the comparison is apples-to-apples. Start with `sac`.

## 5. What the config knobs mean

Both JSONs (`rl/<algo>/configs/<algo>_config_libero.json`) are LIBERO-specific:

- **`chunk_size: 8`** — the RFT action chunk. The residual head emits
  `chunk_size * action_dim = 56` numbers; the actor executes them one env step at a
  time. Must match the chunk the SFT model was trained with for LIBERO (8).
  (The agent slices the base model's chunk down to this length, so a longer SFT
  chunk is tolerated, but keep them equal for the reproduction.)
- **`action_dim: 7`, `state_dim: 7`** — LIBERO's 7-DoF OSC delta action
  (x, y, z, roll, pitch, yaw, gripper) and the 7-D proprio state. RoboTwin configs
  in the same folders use different dims; do not cross-use them.
- **`residual_scale: 0.1`** — the residual is `residual_scale * tanh(u)`, i.e. the RL
  policy can move each normalized action dimension by **at most ±0.1**. This is the
  trust region that keeps RFT from destroying the SFT policy. Raise it for more
  authority (and more risk of collapse), lower it if RFT degrades the base.
- **`bc_weight_init: 0.5`** — weight of the **behavior anchor**: an MSE term pulling
  the effective action back toward the action actually taken in the collected data.
  It is held for `--bc_hold_steps` updates, then decayed (cosine) over
  `--bc_decay_steps` to `--bc_weight_min`. Together with `residual_scale` this is
  what makes early RFT monotone rather than destructive; drop it to 0 only once the
  run is clearly improving.
- **`discount: 0.99`**, **`tau: 0.005`** (SAC target-net Polyak), **`num_qs: 2`**
  (twin critics), **`clip_eps: 0.2` / `vf_coef: 0.5` / `ent_coef: 0.0`** (PPO) —
  standard values, unchanged from the paper runs.
- **`z_dim: 2048`, `image_feat_dim: 384`, `hidden_dim: 512`** — dimensions of the
  frozen features the residual/critic MLPs consume (VLM hidden, DINOv2-small feature,
  SFT head hidden). These must match the SFT checkpoint; don't touch them.

## 6. Evaluating the result

RFT writes **residual-policy snapshots**, not full SFT checkpoints:

- `${ROLLOUT_DIR}/shared/latest_rl_snapshot.pt` — newest weights (what the actor reloads)
- `${ROLLOUT_DIR}/shared/learner_update_snapshots/learner_step_XXXXXXXX.pt` — versioned history

The quickest in-loop signal is the actor's own online success rate: it is logged to
`launch_logs/actor.log` and to `${ROLLOUT_DIR}/shared/actor_metrics/` / the offline
W&B run, and it is measured under the *current* residual policy, so a rising curve
there is the RFT gain.

Note that `sft/eval_libero_spatial.py` (the `eval/` component of this release)
evaluates the **SFT checkpoint only** — it has no hook for loading an RL snapshot.
The repo ships a standalone snapshot evaluator only for PPO
(`rl/ppo/eval_ppo_rl_snapshot.py`) and only for the RoboTwin env, so a clean
offline LIBERO re-scoring of an RFT snapshot is **not part of this release**;
report the actor-side success rate. (If you want a dedicated eval pass, re-run the
**actor alone** against a finished `ROLLOUT_DIR`: on start-up it loads
`shared/latest_rl_snapshot.pt`, and with no learner running that snapshot never
changes, so its episode successes are a fixed-policy evaluation.)

## 7. Troubleshooting

| symptom | cause / fix |
|---|---|
| `flash_attn` import error / `FlashAttention only supports ...` | `--attn_implementation sdpa` was dropped, or you are in the SFT env `RoboTwin` instead of `libero-clean` |
| mujoco `GLFW`/`EGL` error, or a hang at env creation | `MUJOCO_GL=egl` not set (the launcher sets it — check you did not override it) |
| learner never starts updating (no `[Learner]` step lines) | it is still waiting for `MIN_FILES` shards — either the actor crashed (read `launch_logs/actor.log`) or `MIN_FILES` exceeds what the actor produces in this run |
| CUDA OOM on the actor | lower `ENV_NUM`; on the learner, lower `BATCH_SIZE` |
| both processes on one GPU | you set `ACTOR_GPU == LEARNER_GPU`; that is supported but halves the memory budget |
| sweep skips tasks you wanted re-run | delete `task<i>/.rft_done` or pass `FORCE=1` |
