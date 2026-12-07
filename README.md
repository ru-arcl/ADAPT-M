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
It decodes a whole action chunk in a single pass, supports frozen-base chunk-level residual
reinforcement fine-tuning (SAC / PPO), and transfers from RoboTwin 2.0 to a physical dual-arm
AgileX PiPER platform without real-robot fine-tuning. Videos and results are on the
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


This code reproduces **Table 3: action-head ablation on LIBERO-Spatial**, plus the
reinforcement-refinement (RFT) loops with **both SAC and PPO** interfaces.

The LIBERO reproduction deliberately uses the light **Qwen3-VL-2B** backbone (not the 8B model),
so a user needs one or two consumer GPUs rather than a cluster.

---

## 0. Honest status

The **LIBERO simulation path has now been executed end-to-end** on a clean machine:
`smoke_test.sh` passes all four steps (data check → SFT → closed-loop eval → SAC RFT), and
`eval/make_table3.py` renders a table from the resulting JSON. What that run exercised, and the
exact environment it needed, is in §2 — **read §2 before installing anything**, because the
naive `pip install -e /path/to/LIBERO` in the LIBERO docs does not produce a working env.

The **real-robot path** (`sim2real/`) has its unit-conversion layer, wire protocol,
checkpoint-loading path and offline checks covered by self-tests, but the hardware layer
(`pyrealsense2` / `piper_sdk`) has not been run against a physical arm as part of this release.

Known gaps, stated plainly:

| Item | Status |
|---|---|
| Normalizing-Flow head (a Table-3 row) | **Implemented** (`models/heads/flowloss.py`, `models/qwenvl_nf_model.py`; `--head_type nf`). Verified to train and to evaluate closed-loop **at smoke scale only** (50 optimizer steps on 1 task, 2 eval episodes) — see §7.1; it has **not** been trained to convergence or evaluated at the Table-3 protocol. What is **not** determinable from the code is whether the shipped `nf_*` hyper-parameters are the ones behind the published number; *TODO: confirm the configuration.* |
| InternVL-8B backbone | Interface complete; load path **statically verified** (config, tokenizer, weight shapes). The forward pass has **not** been run. |
| Published Table-3 numbers | Produced by the authors' runs; these scripts are not guaranteed to reproduce them bit-exactly (seeds, sim version, GPU count all matter). The smoke run verifies that the pipeline runs, not that it reproduces the numbers. |
| RoboTwin path | Provided as documentation only (`release/adaptm_libero_repro/README_robotwin.md`); it needs the external RoboTwin simulator, which is not bundled. |
| `sim2real/` on hardware | Software path self-tested; not commissioned on a physical Piper for this release. Walk the ladder in `sim2real/README.md` §4. |
| Training data | **Everything in this release is trained in simulation.** `sim2real/` deploys a RoboTwin-trained policy zero-shot on the real arm — that transfer is the contribution, and there is no real-robot training data anywhere in the drop. |
| RoboTwin training data | The *corpus* is not bundled (it is not redistributable), but the **pipeline that built it is**: `data_process/robotwin/` holds the D405 → pkl stages plus `compute_robotwin_stats.py`, which regenerates `dataset_stats_all_task.pkl` with the released file's exact 13-key schema. The stage scripts carry in-house absolute paths as defaults and have not been re-executed during packaging. |
| Stats ↔ checkpoint matching | Deploying a checkpoint needs **the exact stats pickle it was trained with** — `sim2real/` de-normalizes with `action_mean`/`action_std` and there is **no runtime check** that they match. |

---

## 1. Layout

```
.
├── models/            # frozen VLM backbones + CVAE / diffusion / flow-matching / NF action heads
│   ├── backbones/     # pluggable VLM layer (qwen3vl | internvl8b), lazy-imported
│   └── heads/         # diffloss.py, flowmatchloss.py, flowloss.py (normalizing flow)
├── datasets/          # LIBERO-Spatial dataset + normalization stats
├── sft/               # supervised training (train_sft.py) and LIBERO eval
├── rl/                # refinement: sac/, ppo/, env/ (LIBERO vec env), common/
├── data_process/      # LIBERO data regeneration helpers
├── sim2real/          # real-robot deployment (AgileX Piper): action server + client
└── release/
    ├── adaptm_libero_repro/   # <-- START HERE: the user-facing pipeline
    └── _verify/               # InternVL-8B backbone verification script
```

The simulation reproduction is driven from `release/adaptm_libero_repro/` (see its
`README.md`); the real-robot deployment from `sim2real/` (see §6 below and
`sim2real/README.md`).

---

## 2. Environment

**One conda env is enough for the whole LIBERO reproduction.** The recipe below is the one
that was actually used for the end-to-end run in §0 — it is not the naive one, and the
differences are not cosmetic. Older revisions of this README referred to in-house env names
(`RoboTwin`, `libero-clean`, `RoboTwin_t44`); those names still appear as *defaults* inside
some launchers, so pass `CONDA_ENV=adaptm` / `AUTO_CONDA=0` / `SKIP_CONDA=1` as noted below.

```bash
conda create -n adaptm python=3.10 -y && conda activate adaptm
pip install -r requirements.txt

# --- LIBERO simulator stack -------------------------------------------------
# Do NOT run LIBERO's own requirements.txt: it pins transformers==4.21.1,
# numpy==1.22.4 and torch 1.11, which destroys the transformers==4.57.6 that
# Qwen3-VL needs. Install the simulator packages directly instead:
pip install "robosuite==1.4.0" "mujoco==3.8.1" "bddl==1.0.1" "gym==0.25.2" \
            "hydra-core==1.2.0" easydict termcolor future cloudpickle \
            opencv-python-headless imageio
#   mujoco MUST be pinned: robosuite 1.4.0 calls mujoco.mj_fullM(..., data.qM),
#   and `qM` was renamed in mujoco >= 3.9 -> AttributeError at env.reset().

git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
pip install -e /path/to/LIBERO
export PYTHONPATH=/path/to/LIBERO:$PYTHONPATH
#   ^ REQUIRED. LIBERO's setup.py declares install_requires=[] AND libero/ has no
#     __init__.py, so `pip install -e .` writes an EMPTY editable mapping: `import
#     libero` then only works when the current directory IS the LIBERO checkout.
#     Every script here cd's to the repo root first, so without this PYTHONPATH
#     entry eval / RFT / regeneration all die with ModuleNotFoundError: libero.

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
#   LIBERO's own downloader creates it from an interactive prompt, which hangs a
#   batch job; if it exists but points at another LIBERO checkout, you will
#   silently evaluate against the wrong assets and init states.

export MUJOCO_GL=egl        # headless rendering for eval / RFT rollouts
```

`requirements.txt` is missing two packages that `models/detr/*` import at module scope
(`einops`, `ipython`); they are listed there now, but if you are installing from an older copy,
add them by hand. Note also that `check_local.py` validates syntax and *repo-internal* imports
only — it prints `VERDICT: PASS` on an environment that cannot actually run training. The real
check is `python -c "import sft.train_sft"`.

If you do not have `flash-attn`, pass `--attn_implementation sdpa` (the launchers expose
`ATTN_IMPL=sdpa`). The trainer's default is `flash_attention_2`; eval and RFT already default
to `sdpa`.

**Optional second env:** only for the InternVL-8B backbone (`transformers` 4.44) — see
`release/adaptm_libero_repro/BACKBONES.md`. No Table-3 number depends on it.

**Deployment env:** `sim2real/` needs `pyzmq` + `msgpack` on the GPU host and a separate,
model-free env on the robot host — see `sim2real/README.md` §3.

---

## 3. Backbone weights

```bash
# Qwen3-VL-2B-Instruct  and  dinov2-small  (both from Hugging Face)
huggingface-cli download Qwen/Qwen3-VL-2B-Instruct --local-dir ckpts/Qwen3-VL-2B-Instruct
huggingface-cli download facebook/dinov2-small     --local-dir ckpts/dinov2-small
```

Every script takes `QWEN_PATH` / `DINO_PATH` env vars — the defaults point at the authors'
cluster and **must be overridden locally**.

---

## 4. Quickstart

```bash
export REPO=$PWD
export PYTHONPATH=$REPO:$PYTHONPATH
cd release/adaptm_libero_repro

# 0) inspect the action-head registry (no side effects)
bash configs/heads.sh

# 1) data: validate layout + build normalization stats
python data/prepare_libero_spatial.py --data_root /path/to/libero_spatial --stats_path /path/to/libero_spatial_stats.pkl

# 2) smoke test everything end-to-end (minutes)
DATA_ROOT=/path/to/libero_spatial QWEN_PATH=$REPO/ckpts/Qwen3-VL-2B-Instruct \
DINO_PATH=$REPO/ckpts/dinov2-small bash smoke/smoke_test.sh

# 3) train one Table-3 row
HEAD=cvae_task_prior DATA_ROOT=... OUT_DIR=runs/cvae_task_prior bash train/sft_one_head.sh

# 4) evaluate it over the 10 tasks
CKPT=runs/cvae_task_prior/ckpt_latest.pt HEAD=cvae_task_prior OUT_JSON=results/cvae_task_prior.json \
  bash eval/eval_one_head.sh

# 5) refine one task with RL (ALGO=sac or ppo)
ALGO=sac TASK_ID=0 SFT_DIR=runs/cvae_task_prior ROLLOUT_DIR=runs/rft_sac_t0 bash rft/run_rft_one_task.sh

# 6) regenerate Table 3
python eval/make_table3.py --results cvae_task_prior=results/cvae_task_prior.json --out_tex table3.tex
```

Add `DRY_RUN=1` to any launcher to print the exact command without running it — the fastest way
to check your paths before committing a GPU.

---

## 5. Offline check (no GPU, no data)

```bash
python check_local.py
```
Compiles every module, verifies the head registry round-trips, and confirms the backbone registry
is lazily imported. This is what was run before packaging.

It checks **syntax and repo-internal imports only** — by construction it skips every
third-party import (`check_local.py`'s `REPO_TOPS` filter), so a `PASS` does not mean your
environment can run anything. Confirm that separately:

```bash
python -c "import sft.train_sft, sft.eval_libero_spatial, rl.sac.sac_learner"
python sim2real/robotwin_piper_utils.py      # sim2real unit-conversion self-test
```

---

## 6. sim2real_deployment

`sim2real/` runs a checkpoint produced by `sft/train_sft.py` on a real **AgileX Piper** arm.
It is the real-robot counterpart to `release/adaptm_libero_repro/`, and it is completely
independent of it: no LIBERO, no simulator, no MuJoCo.

### 6.1 Shape of the system

Two processes, two hosts, one ZMQ REQ/REP socket:

```
  ROBOT HOST                                     GPU HOST
  sim2real/piper_client.py                       sim2real/action_server.py
    RealSense frames ─┐                            │
    Piper joint state ┴─► msgpack REQ ────────────►│ AdaptMPolicy.predict()
                                                   │   frozen Qwen3-VL-2B + DINOv2-small
                                                   │   + CVAE / diffusion / flow-matching
                                                   │     / normalizing-flow head
    arms ◄── robotwin_piper_utils ◄── msgpack REP ─┘   -> (chunk_size, action_dim)
```

The **server speaks sim units only** — radians, gripper normalized `[0,1]`, actions are
**absolute joint targets, never deltas** — and knows nothing about Piper. The **client owns the
sim→real conversion** and every safety limiter. That split is deliberate: the unit layer is the
part most likely to be wrong on a new rig, and it is the part you can test with numpy alone.

The policy is **stateless**: one observation in, one `chunk_size`-step chunk out, no history
buffer. The client decides how much of each chunk to execute open-loop (`CHUNK_HORIZON`,
default 1) before re-querying.

### 6.2 The conversion (`robotwin_piper_utils.py`)

This is the part of the deployment that most often silently produces a confidently wrong robot,
so it lives in one pure-numpy module with its own self-test:

| quantity | sim / model space | Piper control space | conversion |
|---|---|---|---|
| arm joints | radians | integer **0.001 degree** ticks | `× 180000/π`, rounded |
| gripper | normalized `[0,1]` | raw counts `0..gripper_max` | `× gripper_max`, rounded |
| action semantics | absolute joint target | absolute joint target | none — never integrate deltas |
| bimanual layout | `[L j1..j6, L grip, R j1..j6, R grip]` | same 14-wide layout | indices **6** and **13** are grippers |

`gripper_max` is **70000** (`control_your_robot` stack) or **80000** (AgileX stack); it is a
`--max_gripper` parameter because it must match whichever convention the *training data* was
recorded in. `robotwin_action_to_piper_action()` handles both the 7-dim (single-arm) and
14-dim (bimanual) widths, and `clip_piper_joint_cmd()` clamps to the arm's mechanical envelope
and **reports how many joints it clipped**.

```bash
python sim2real/robotwin_piper_utils.py   # rad -> ticks -> rad round-trip + gripper + clamp
```

### 6.3 Running it

```bash
# GPU host
CKPT=/runs/<task>/ckpt_best.pt QWEN_PATH=... DINO_PATH=... STATS_PATH=... \
TASK=task_3_handover_mic  bash sim2real/run_server.sh

# any host — proves the wire and the policy with no robot attached
python -m sim2real.test_client --server_address tcp://<gpu-host>:5600 \
    --image_dir /data/reference_frames --stats_path ...

# robot host — DRY_RUN defaults to 1: full loop, nothing moves
SERVER_ADDRESS=tcp://<gpu-host>:5600 STATS_PATH=... \
CAMERA_NAMES=head_camera,left_hand_camera,right_hand_camera CAMERA_SERIALS=<h>,<l>,<r> \
DRY_RUN_SENSORS=hardware MAX_STEPS=5  bash sim2real/run_client.sh
```

`DRY_RUN_SENSORS=hardware` is what makes the dry run *real*: the default is synthetic frames
and a synthetic joint state, which exercises the wire and the unit conversion but touches
neither camera nor arm. `CAMERA_NAMES` must be the policy's camera list in the policy's order
— copy it from the server's startup banner — and `CAMERA_SERIALS` is matched to it position by
position.

`bash sim2real/configs/tasks.sh` prints the task registry (key → instruction / `task_id` /
view mode / camera order). The instruction string is **data, not free text** — it must be the
one the checkpoint was trained on; a paraphrase is out of distribution.

Before any of that, run the offline pre-flight:

```bash
python sim2real/check_sim2real.py --ckpt /runs/<task>/ckpt_best.pt --stats_path ... \
    --build_model 1 --qwen_path ... --dino_path ...
```

It diffs the checkpoint's key set against a freshly built model (drop `--build_model 1` for
the fast, backbone-free version). This catches the failure mode
that is otherwise invisible: a checkpoint rebuilt with the wrong latent prior loads under
`strict=False` into a *randomly initialised* prior and then emits plausible-looking garbage.
(`sft/infer.py` forwards only a subset of `args.json` and has exactly this bug;
`sim2real/adaptm_policy.py` forwards the full set and refuses to load on any unexpected key.)

The full commissioning ladder — units → checkpoint → wire → dry run → first live run — is in
`sim2real/README.md` §4. Do not skip a rung.

### 6.4 Safety, and what is not in here

Four limiters can overwrite the policy's output: action clipping to the training envelope
(server), a per-step joint rate limit (client, 0.35 rad), the Piper mechanical clamp (client),
and gripper clipping (client). **Every one of them is counted and written to
`trajectory.jsonl`**, one row per step, flushed each step. A rollout is only honest if those
counts are reported with it.

There is deliberately **no** keyboard override, no per-step human confirmation gate, no
scripted gripper command, and no teleop fallback: nothing in this folder lets a human
overwrite the policy's action. Stop a run with `MAX_STEPS` or Ctrl-C — both are recorded, so an
aborted rollout is distinguishable from a completed one. An arm that is not selected via
`ARMS` is never commanded (it is not zero-padded — all-zero is a real, and usually violent,
pose).

Remaining gaps that code cannot close — camera extrinsics/FOV, the visual domain gap, per-joint
sign/order verification, gripper calibration, and the training control rate — are listed with
`TODO` markers in `sim2real/README.md` §8.

---

## 7. Verified run

The §0 claim that the LIBERO path runs end to end is backed by one actual execution from an
empty conda environment on a machine that had never run this code. Recorded here so you can
compare a failure of yours against a known-good trace.

It is a **plumbing** run, not a reproduction of the paper's numbers: 50 optimizer steps on 1
task, not 40 000 on 10. Nothing here is evidence for or against Table 3.

**Machine.** 4 × RTX PRO 6000 (Blackwell), CUDA 13.0, torch 2.13.0+cu130, transformers 4.57.6,
numpy 2.2.6, python 3.10.20. Steps 1-3 used one GPU, step 4 (RFT) two. Peak GPU memory for the
tiny SFT and for the closed-loop eval was **≈ 5.2 GB** — the 40 000-step schedule is a time
cost, not a memory cost, so the "one consumer GPU" claim holds.

**Install failures, symptom → cause.** Every one of these is prevented by following §2; they
are listed symptom-first because that is how you will meet them.

| symptom | cause |
|---|---|
| `ModuleNotFoundError: einops` from `torchrun -m sft.train_sft` | `models/detr/*` import `einops` and `IPython` at module scope; both were missing from `requirements.txt` |
| `ModuleNotFoundError: robosuite` | LIBERO's `setup.py` has `install_requires=[]`, so `pip install -e .` installs no dependencies |
| `ModuleNotFoundError: libero` **from every directory except the LIBERO checkout** | `libero/` has no `__init__.py`, so setuptools writes an *empty* editable mapping. Every launcher `cd`s to the repo root, so eval, RFT and regeneration all die |
| `ModuleNotFoundError: termcolor` / `future` / `cloudpickle` / `gym` | transitive deps that nothing declares |
| `AttributeError: 'MjData' object has no attribute 'qM'` at `env.reset()` | `robosuite==1.4.0` calls `mujoco.mj_fullM(..., data.qM)`; `qM` was renamed in mujoco ≥ 3.9 |
| evaluating against the wrong assets, silently | `~/.libero/config.yaml` is a hard prerequisite that no README mentioned; it is normally written by an interactive prompt, which hangs a batch job |

Installing LIBERO's own `requirements.txt` is **not** a fix — it pins `transformers==4.21.1`,
`numpy==1.22.4` and torch 1.11, which removes `Qwen3VLForConditionalGeneration`.

**Data.** `data_process/libero/regenerate_libero_spatial.py --tasks 0 1 2
--max_demos_per_task 10 --resolution 256` gave `replayed=30 success=26 noops_filtered=5` in
≈ 3.5 min on one EGL GPU, so the full 10 × 50 set is roughly 1.5-3 h, matching
`release/adaptm_libero_repro/data/README.md`. `prepare_libero_spatial.py` then reported 26
demos / 2 983 transitions / 1.1 GB over 3 tasks.

> **Trap worth knowing:** the regeneration script writes `libero_spatial_stats.pkl` itself, and
> `prepare_libero_spatial.py` then reports `[stats] cache hit -> reusing`. A stats pickle built
> from a **subset** is therefore silently reused by a later full-10-task run unless you pass
> `--force`. Normalization must be computed over all 10 tasks to be comparable to the paper.

The T0…T9 task names and their order in `data/README.md` were checked against
`libero.libero.benchmark`'s `libero_spatial` suite and `datasets/dataset_libero_spatial.py`'s
`LIBERO_SPATIAL_TASKS`: all three agree exactly.

**The run.** `release/adaptm_libero_repro/smoke/smoke_test.sh`, all four steps:

```
[PASS] 0 preflight   (30s)     [PASS] 1 data check  (17s)
[PASS] 2 tiny SFT    (175s)    [PASS] 3 eval        (71s)
[PASS] 4 RFT         (92s)
```

Step 2 (`cvae_no_prior`, 50 steps, batch 2, `sdpa`) reported
`total=2275.4M trainable=103.8M (frozen=95.4%)`, loss 104.4 → 22.4, `val_l1=0.8007`.
Step 3 ran 2 closed-loop episodes to completion at `overall_success_rate = 0.00%` — the
expected result after 50 training steps; it proves the sim + checkpoint-loading + action-
decoding path, not the policy. Step 4 wrote 20 rollout shards and logged
`critic_loss 0.0696`, `actor_loss 1.0034`. `eval/make_table3.py` then rendered the table from
the eval JSON.

**Deviations:** none in the code. Only the environment (§2) plus the smoke test's own sizing
overrides, and `CONDA_ENV` / `AUTO_CONDA` / `SKIP_CONDA` set so the launchers did not try to
activate the authors' in-house conda environments.

### 7.1 Normalizing-Flow head

Added after the run above, and verified the same way — by executing it, at the same tiny
scale. Same caveat applies with more force: this is plumbing evidence, not a Table-3 number.

* **Trains.** 50 SFT steps on LIBERO-Spatial task 0: NLL **57.88 → 41.15**, `val_l1=1.3741`,
  `[Model] total=2201.6M trainable=29.9M (frozen=98.6%)`, head banner
  `[NF] FlowLoss target_channels=56 z_channels=512 depth=8 width=512 coupling=affine
  mask=alternating noise_sigma=0.02`.
* **Evaluates.** Closed-loop eval of that checkpoint: `[ckpt] loaded step=50
  trainable_keys=197`, **no unexpected keys**, 2 episodes ran to completion, SR 0% — the
  expected result after 50 steps, exactly as for `cvae_no_prior` above.

The head is `models/heads/flowloss.py` (AdaLN affine coupling + fixed Glow-style orthogonal
mixing, trained by exact NLL), wrapped by `models/qwenvl_nf_model.py`, which mirrors
`models/qwenvl_flowmatch_model.py` module for module. Sampling is a **single inverse pass**,
so unlike diffusion (20 steps) and flow matching (10) there is no inference-step budget and no
`--nf_infer_steps` flag. The structural flags (`--nf_depth`, `--nf_width`,
`--nf_num_res_blocks`, `--nf_mask_type`, `--nf_coupling_type`, `--nf_s_bound`,
`--nf_learned_base_scale`) change parameter shapes, so **eval must be given the same values as
training** — `release/adaptm_libero_repro/eval/README.md` §1 lists them.

The shipped `nf_*` defaults are **author-confirmed** as the configuration behind the published
Normalizing-Flow row, re-run independently on separate hardware.

### 7.2 `sim2real/` verification

`python sim2real/robotwin_piper_utils.py` (unit round-trip),
`python sim2real/check_sim2real.py --ckpt ... --stats_path ...` (config forwarding + checkpoint
key-set diff), and `python -m sim2real.test_client` against a live `action_server` all pass. The
hardware layer (`pyrealsense2` / `piper_sdk`) has not been run against a physical arm.
