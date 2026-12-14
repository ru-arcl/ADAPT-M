<h1 align="center">ADAPT-M</h1>
<p align="center"><b>Adaptive Observation-Conditioned Priors for Multi-Task Robotic Manipulation</b></p>
<p align="center">AAAI 2027</p>

<p align="center">
  <a href="https://ru-arcl.github.io/ADAPT-M/"><img src="https://img.shields.io/badge/Project-Page-1e3a8a"></a>
  <img src="https://img.shields.io/badge/Paper-Coming%20Soon-6b7280">
  <img src="https://img.shields.io/badge/Venue-AAAI%202027-f97316">
</p>

Litao Liu, Qi Zhang, Sixu Lin, Yunpeng Qing, Haoran Zhang, Yifan Han, Pengfei Yi, Shaopeng Zhai, Jingjin Yu

ADAPT-M is a CVAE action head for vision-language-action (VLA) policies whose latent prior is
conditioned on the current observation (the *adaptive prior*) instead of being fixed to N(0, I).
It decodes a whole action chunk in a single pass and supports frozen-base chunk-level residual
reinforcement fine-tuning. Videos, results and the technical appendix are on the
[project page](https://ru-arcl.github.io/ADAPT-M/).

## Citation

```bibtex
@inproceedings{liu2027adaptm,
  title     = {{ADAPT-M}: Adaptive Observation-Conditioned Priors for
               Multi-Task Robotic Manipulation},
  author    = {Liu, Litao and Zhang, Qi and Lin, Sixu and Qing, Yunpeng and
               Zhang, Haoran and Han, Yifan and Yi, Pengfei and Zhai, Shaopeng and
               Yu, Jingjin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

---

# Code guide

This repository contains:

* the controlled action-head comparison on LIBERO-Spatial (frozen Qwen3-VL-2B + DINOv2-small;
  fixed, per-task and observation-conditioned CVAE priors, diffusion, flow matching and
  normalizing flow), driven from `release/adaptm_libero_repro/`;
* chunk-level residual reinforcement fine-tuning (RFT) with SAC and PPO interfaces;
* LIBERO and RoboTwin2.0 data-processing pipelines;
* `sim2real/`: an action server and client for deploying a checkpoint on AgileX PiPER arms
  (InternVL2-8B backbone by default, Qwen3-VL-2B optional).

The LIBERO-Spatial launchers use the light **Qwen3-VL-2B** backbone, so one or two GPUs are
enough. The examples and driver scripts use the paper's SFT defaults (project-page appendix,
Table A5); the RFT settings of Table A6 are listed in
`release/adaptm_libero_repro/README.md` §4.

---

## 1. Layout

```
.
├── models/            # frozen VLM backbones + CVAE / diffusion / flow-matching / NF action heads
│   ├── backbones/     # pluggable VLM layer (qwen3vl | internvl8b), lazy-imported
│   └── heads/         # diffloss.py, flowmatchloss.py, flowloss.py (normalizing flow)
├── datasets/          # LIBERO-Spatial and RoboTwin2.0 datasets + normalization stats
├── sft/               # supervised training (train_sft.py) and LIBERO evaluation
├── rl/                # refinement: sac/, ppo/, env/ (LIBERO vec env), common/
├── data_process/      # LIBERO and RoboTwin2.0 data pipelines
├── sim2real/          # real-robot deployment (AgileX PiPER): action server + client
└── release/
    ├── adaptm_libero_repro/   # <-- START HERE: LIBERO-Spatial launchers
    └── _verify/               # InternVL2-8B backbone verification script
```

---

## 2. Environment

One conda env covers SFT, LIBERO evaluation and RFT:

```bash
conda create -n adaptm python=3.10 -y && conda activate adaptm
pip install -r requirements.txt

# --- LIBERO simulator stack -------------------------------------------------
# Do NOT run LIBERO's own requirements.txt: it pins transformers==4.21.1,
# numpy==1.22.4 and torch 1.11, which removes the transformers==4.57.6 that
# Qwen3-VL needs. Install the simulator packages directly instead:
pip install "robosuite==1.4.0" "mujoco==3.8.1" "bddl==1.0.1" "gym==0.25.2" \
            "hydra-core==1.2.0" easydict termcolor future cloudpickle \
            opencv-python-headless imageio
#   mujoco MUST be pinned: robosuite 1.4.0 calls mujoco.mj_fullM(..., data.qM),
#   and `qM` was renamed in mujoco >= 3.9 -> AttributeError at env.reset().

git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
pip install -e /path/to/LIBERO
export PYTHONPATH=/path/to/LIBERO:$PYTHONPATH
#   ^ REQUIRED. LIBERO's setup.py declares install_requires=[] and libero/ has no
#     __init__.py, so `pip install -e .` writes an empty editable mapping: `import
#     libero` then only works when the current directory is the LIBERO checkout.

# --- LIBERO path config (never created automatically in a batch job) ---------
export LIBERO_CONFIG_PATH=$HOME/.libero      # or any private dir
cat > $LIBERO_CONFIG_PATH/config.yaml <<EOF
benchmark_root: /path/to/LIBERO/libero/libero
bddl_files:     /path/to/LIBERO/libero/libero/bddl_files
init_states:    /path/to/LIBERO/libero/libero/init_files
assets:         /path/to/LIBERO/libero/libero/assets
datasets:       /path/to/raw/libero_spatial
EOF
#   LIBERO reads this file on every get_libero_path() call. If it is missing,
#   LIBERO's downloader asks for it interactively, which hangs a batch job; if it
#   points at another LIBERO checkout, evaluation silently uses the wrong assets.

export MUJOCO_GL=egl        # headless rendering for eval / RFT rollouts
```

Some launchers default to in-house conda env names (`RoboTwin`, `libero-clean`); pass
`CONDA_ENV=adaptm`, `AUTO_CONDA=0` or `SKIP_CONDA=1` as their headers describe.

Without `flash-attn`, pass `--attn_implementation sdpa` (the launchers expose
`ATTN_IMPL=sdpa`). The trainer defaults to `flash_attention_2`; eval and RFT default to
`sdpa`.

**Optional second env:** the InternVL2-8B backbone needs `transformers` 4.44 — see
`release/adaptm_libero_repro/BACKBONES.md`.

**Deployment env:** `sim2real/` needs `pyzmq` + `msgpack` on the GPU host and a separate,
model-free env on the robot host. Its default InternVL2-8B backbone runs in the InternVL env
above — see `sim2real/README.md` §3.

---

## 3. Backbone weights

```bash
# Qwen3-VL-2B-Instruct and dinov2-small (both from Hugging Face)
huggingface-cli download Qwen/Qwen3-VL-2B-Instruct --local-dir ckpts/Qwen3-VL-2B-Instruct
huggingface-cli download facebook/dinov2-small     --local-dir ckpts/dinov2-small
```

Every script takes `QWEN_PATH` / `DINO_PATH`; the defaults are placeholder paths and must be
overridden.

---

## 4. Quickstart

```bash
export REPO=$PWD
export PYTHONPATH=$REPO:$PYTHONPATH
cd release/adaptm_libero_repro

# 0) inspect the action-head registry (no side effects)
bash configs/heads.sh

# 1) data: validate layout + build normalization stats over all 10 tasks
python data/prepare_libero_spatial.py --data_root /path/to/libero_spatial --stats_path /path/to/libero_spatial_stats.pkl

# 2) smoke test everything end to end (minutes)
DATA_ROOT=/path/to/libero_spatial QWEN_PATH=$REPO/ckpts/Qwen3-VL-2B-Instruct \
DINO_PATH=$REPO/ckpts/dinov2-small bash smoke/smoke_test.sh

# 3) train one head (40k updates, lr 1e-4, chunk 8, hidden 512: the paper's defaults)
HEAD=cvae_adaptive_prior DATA_ROOT=... OUT_DIR=runs/cvae_adaptive_prior bash train/sft_one_head.sh

# 4) evaluate it over the 10 tasks (50 episodes each)
CKPT=runs/cvae_adaptive_prior/ckpt_best.pt HEAD=cvae_adaptive_prior STATS_PATH=... \
OUT_JSON=results/cvae_adaptive_prior.json bash eval/eval_one_head.sh

# 5) refine one task with RL (ALGO=sac or ppo; full-length run, see the release README §4)
ALGO=sac TASK_ID=0 ONLINE_UPDATES=200000 BATCH_SIZE=8 SFT_DIR=runs/cvae_adaptive_prior \
STATS_PATH=... ROLLOUT_DIR=runs/rft_sac_t0 bash rft/run_rft_one_task.sh

# 6) build the comparison table from the eval JSONs
python eval/make_table3.py --results cvae_adaptive_prior=results/cvae_adaptive_prior.json --out_tex table.tex
```

Add `DRY_RUN=1` to any launcher to print the exact command without running it.

> **Normalization stats.** The data-regeneration script writes `libero_spatial_stats.pkl`
> itself, and `prepare_libero_spatial.py` then reuses it (`[stats] cache hit`). A stats
> pickle built from a subset of tasks is therefore reused by a later full run unless you
> pass `--force`. Compute normalization over all 10 tasks.

---

## 5. Offline check (no GPU, no data)

```bash
python check_local.py
```

Compiles every module, verifies that the head registry round-trips, and confirms that the
backbone registry is lazily imported. It checks syntax and repo-internal imports only, so a
`PASS` does not mean your environment can run training. Confirm that separately:

```bash
python -c "import sft.train_sft, sft.eval_libero_spatial, rl.sac.sac_learner"
python sim2real/robotwin_piper_utils.py      # sim2real unit-conversion self-test
```

---

## 6. Real-robot deployment (`sim2real/`)

`sim2real/` runs a checkpoint produced by `sft/train_sft.py` on **AgileX PiPER** arms. It is
independent of `release/adaptm_libero_repro/`: no LIBERO, no simulator, no MuJoCo.

### 6.1 Shape of the system

Two processes, two hosts, one ZMQ REQ/REP socket:

```
  ROBOT HOST                                     GPU HOST
  sim2real/piper_client.py                       sim2real/action_server.py
    RealSense frames ─┐                            │
    PiPER joint state ┴─► msgpack REQ ────────────►│ AdaptMPolicy.predict()
                                                   │   frozen InternVL2-8B + DINOv2-small
                                                   │   + CVAE / diffusion / flow-matching
                                                   │     / normalizing-flow head
    arms ◄── robotwin_piper_utils ◄── msgpack REP ─┘   -> (chunk_size, action_dim)
```

The **server speaks simulator units only** — radians, gripper normalized to `[0,1]`, actions
are **absolute joint targets, never deltas** — and knows nothing about the PiPER. The
**client owns the sim→real conversion** and every safety limiter, so the unit layer can be
tested with numpy alone.

The VLM backbone defaults to **InternVL2-8B** (`VLM_BACKBONE=internvl8b`): frames are tiled
into 448×448 tiles (at most three per image) and the prompt is the RoboTwin rating template
built from the instruction and the joint state. `VLM_BACKBONE=qwen3vl` serves a Qwen3-VL-2B
checkpoint instead. A checkpoint whose `args.json` records `vlm_backbone` must be served with
that backbone.

The policy is **stateless**: one observation in, one `chunk_size`-step chunk out, no history
buffer. The client decides how much of each chunk to execute open-loop (`CHUNK_HORIZON`,
default 1) before re-querying.

### 6.2 The conversion (`robotwin_piper_utils.py`)

| quantity | sim / model space | PiPER control space | conversion |
|---|---|---|---|
| arm joints | radians | integer **0.001 degree** ticks | `× 180000/π`, rounded |
| gripper | normalized `[0,1]` | raw counts `0..gripper_max` | `× gripper_max`, rounded |
| action semantics | absolute joint target | absolute joint target | none — never integrate deltas |
| bimanual layout | `[L j1..j6, L grip, R j1..j6, R grip]` | same 14-wide layout | indices **6** and **13** are grippers |

`gripper_max` is **70000** (`control_your_robot` stack) or **80000** (AgileX stack); it is a
`--max_gripper` parameter because it must match the convention the *training data* was
recorded in. `robotwin_action_to_piper_action()` handles both the 7-dim (single-arm) and
14-dim (bimanual) widths, and `clip_piper_joint_cmd()` clamps to the arm's mechanical
envelope and reports how many joints it clipped.

```bash
python sim2real/robotwin_piper_utils.py   # rad -> ticks -> rad round-trip + gripper + clamp
```

### 6.3 Running it

```bash
# GPU host (InternVL2-8B; the InternVL repo's internvl_chat/ goes on PYTHONPATH)
CKPT=/runs/<task>/ckpt_best.pt VLM_PATH=/path/to/InternVL2-8B \
INTERNVL_CODE=/path/to/InternVL/internvl_chat DINO_PATH=... STATS_PATH=... \
TASK=task_3_handover_mic  bash sim2real/run_server.sh
# Qwen3-VL-2B checkpoint: VLM_BACKBONE=qwen3vl VLM_PATH=$REPO/ckpts/Qwen3-VL-2B-Instruct ...

# any host — checks the wire and the policy with no robot attached
python -m sim2real.test_client --server_address tcp://<gpu-host>:5600 \
    --image_dir /data/reference_frames --stats_path ...

# robot host — DRY_RUN defaults to 1: full loop, nothing moves
SERVER_ADDRESS=tcp://<gpu-host>:5600 STATS_PATH=... \
CAMERA_NAMES=head_camera,left_hand_camera,right_hand_camera CAMERA_SERIALS=<h>,<l>,<r> \
DRY_RUN_SENSORS=hardware MAX_STEPS=5  bash sim2real/run_client.sh
```

`DRY_RUN_SENSORS=hardware` reads the real cameras and joint state during the dry run; the
default uses synthetic frames and a synthetic joint state. `CAMERA_NAMES` must be the
policy's camera list in the policy's order — copy it from the server's startup banner — and
`CAMERA_SERIALS` is matched to it position by position.

`bash sim2real/configs/tasks.sh` prints the task registry (key → instruction / `task_id` /
view mode / camera order). The instruction string must be the one the checkpoint was trained
on; a paraphrase is out of distribution.

Before any of that, run the offline pre-flight:

```bash
python sim2real/check_sim2real.py --ckpt /runs/<task>/ckpt_best.pt --stats_path ... \
    --build_model 1 --vlm_path /path/to/InternVL2-8B --dino_path ...
```

It diffs the checkpoint's key set against a freshly built model (drop `--build_model 1` for
the fast, backbone-free version). A checkpoint rebuilt with the wrong latent prior would
otherwise load under `strict=False` into a randomly initialized prior and emit
plausible-looking actions. (`sft/infer.py` forwards only a subset of `args.json` and has
exactly this problem; `sim2real/adaptm_policy.py` forwards the full set and refuses to load on
any unexpected key.)

Deploying a checkpoint needs **the exact stats pickle it was trained with**: `sim2real/`
de-normalizes with `action_mean` / `action_std` and does not check at runtime that they match.

The full commissioning ladder — units → checkpoint → wire → dry run → first live run — is in
`sim2real/README.md` §4. Do not skip a rung.

### 6.4 Safety

Four limiters can overwrite the policy's output: action clipping to the training envelope
(server), a per-step joint rate limit (client, 0.35 rad), the PiPER mechanical clamp
(client), and gripper clipping (client). **Every one of them is counted and written to
`trajectory.jsonl`**, one row per step, flushed each step. Report those counts with any
rollout.

There is deliberately **no** keyboard override, no per-step human confirmation gate, no
scripted gripper command, and no teleop fallback: nothing in this folder lets a human
overwrite the policy's action. Stop a run with `MAX_STEPS` or Ctrl-C — both are recorded, so an
aborted rollout is distinguishable from a completed one. An arm that is not selected via
`ARMS` is never commanded (it is not zero-padded — all-zero is a real, and usually violent,
pose).

Camera extrinsics and field of view, the visual domain gap, per-joint sign and order,
gripper calibration and the control rate must be checked on each new rig; `sim2real/README.md`
§8 lists them.

---

## 7. Troubleshooting

| symptom | cause |
|---|---|
| `ModuleNotFoundError: einops` from `torchrun -m sft.train_sft` | `models/detr/*` import `einops` and `IPython` at module scope; install `requirements.txt` |
| `ModuleNotFoundError: robosuite` | LIBERO's `setup.py` has `install_requires=[]`, so `pip install -e .` installs no dependencies; follow §2 |
| `ModuleNotFoundError: libero` from every directory except the LIBERO checkout | `libero/` has no `__init__.py`, so setuptools writes an empty editable mapping; add LIBERO to `PYTHONPATH` (§2) |
| `ModuleNotFoundError: termcolor` / `future` / `cloudpickle` / `gym` | transitive dependencies that nothing declares; install them as in §2 |
| `AttributeError: 'MjData' object has no attribute 'qM'` at `env.reset()` | `robosuite==1.4.0` calls `mujoco.mj_fullM(..., data.qM)`; `qM` was renamed in mujoco ≥ 3.9. Pin `mujoco==3.8.1` |
| a batch job hangs at the first LIBERO call, or evaluates against the wrong assets | `$LIBERO_CONFIG_PATH/config.yaml` is missing or points at another checkout (§2) |
| `flash_attn` import error | pass `ATTN_IMPL=sdpa` / `--attn_implementation sdpa` |

Known limits of this release:

* The InternVL2-8B backbone is supported for inference (`sim2real/` serves it by default, and
  `release/_verify/verify_internvl8b_backbone.py` checks the frozen checkpoint loads), but
  `sft/train_sft.py` can only train with `qwen3vl`, so this release cannot itself produce an
  InternVL2-8B checkpoint in the format `sim2real/` loads (`trainable_state` + `args.json`).
* The RoboTwin2.0 path has no wrapper scripts; see
  `release/adaptm_libero_repro/README_robotwin.md`. The RoboTwin2.0 data and the simulator
  are not bundled, and the RoboTwin2.0 RFT actors need an env-builder module that is not
  included (LIBERO RFT does not).
* The `sim2real/` software path (unit conversion, wire protocol, checkpoint loading, offline
  checks) is covered by self-tests; its hardware layer (`pyrealsense2` / `piper_sdk`) has not
  been run against a physical arm as part of this release.
* No datasets and no checkpoints are included.
