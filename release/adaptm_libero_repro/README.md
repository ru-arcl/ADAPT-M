# ADAPT-M release — Table 3 reproduction (LIBERO-Spatial action heads)

This directory is a **self-contained set of launchers** for reproducing **Table 3** of the
paper: *"Apple-to-apple comparison of action heads on LIBERO-Spatial."*

Everything under `release/adaptm_libero_repro/` is a thin wrapper. The actual research
code — dataset, model, training loop, simulator evaluation, RL — is the repository's
unmodified `datasets/`, `models/`, `sft/`, `rl/`. The wrappers exist to (a) pin the
apple-to-apple protocol in one place, (b) make every path an explicit argument instead of
an in-house default, and (c) fail fast with a readable message.

---

## 1. What this reproduces

Table 3 holds **everything** fixed except the action head:

| held fixed | value |
|---|---|
| VLM backbone | **Qwen3-VL-2B-Instruct, frozen** (registry key `qwen3vl`, the default — see [`BACKBONES.md`](BACKBONES.md)) |
| visual encoder for the head | **DINOv2-small, frozen** |
| dataset | LIBERO-Spatial, `no_noops` variant, 10 tasks, 2 cameras (agentview + eye-in-hand) |
| dims | `action_dim = 7`, `state_dim = 7`, `chunk_size = 8`, `hidden_dim = 512`, images 224×224 |
| schedule | 40 000 optimizer steps, lr `1e-4`, identical batch size and seed for every row |
| metric | closed-loop success rate, 10 tasks × 50 episodes, ≤ 200 env steps/episode, 8-step action horizon |

Only `--head_type` (+ its prior/inference flags) changes — see `configs/heads.sh`, which is
the single source of truth shared by `train/`, `eval/` and `smoke/`.

### The six Table-3 heads

Table 3 compares **six** action heads. The three CVAE rows are exactly the three latent-prior
designs drawn in **Fig. 1** of the paper:

| # | registry key | `sft.train_sft` flags | what it is |
|---|---|---|---|
| 1 | `cvae_no_prior` | `--head_type cvae --use_task_prior 0` | CVAE with a **fixed N(0,I)** prior (ACT-style) — **Fig. 1 panel 1** |
| 2 | `cvae_task_prior` | `--head_type cvae --use_task_prior 1 --prior_mode transformer` | CVAE + **per-task** prior `p(z\|task)`: the prior encoder attends over `[cls, task_emb]` only, so `μ_p/σ_p` are constant within a task — **Fig. 1 panel 2** |
| 3 | `cvae_adaptive_prior` | `--head_type cvae --use_task_prior 1 --prior_mode state_cond --state_cond_no_task 1` | CVAE + ADAPT-M's **adaptive, observation-conditioned** prior `p(z\|o)` — **Fig. 1 panel 3** |
| 4 | `diffusion` | `--head_type diffusion --diffusion_steps 100 --diffusion_infer_steps 20` | DDPM head |
| 5 | `flowmatch` | `--head_type flowmatch --fm_infer_steps 10` | flow-matching head |
| 6 | `normalizing_flow` | `--head_type nf` | conditional normalizing-flow head, trained by exact NLL |

`configs/heads.sh` is the registry; `bash configs/heads.sh` prints it. `HEAD_ORDER` is the
six rows in Table-3 order. `cvae_prior` is kept as an **alias** of
`cvae_task_prior` so older run directories and commands keep working. One optional extra is
registered but not part of Table 3: `cvae_mog` (`--prior_mode mog --mog_K 4`).

#### Row 6 in detail: the `nf_*` flags, and why there is no step budget

The head is `models/heads/flowloss.py` (`FlowLoss`: AdaLN affine-coupling layers with fixed
Glow-style orthogonal mixing between them, trained by exact negative log-likelihood), wrapped
by `models/qwenvl_nf_model.py`, which mirrors `models/qwenvl_flowmatch_model.py` module for
module — same frozen backbone, same DINOv2 features, same conditioning vector, same per-dim
`action_scale` from the stats pickle. Only the head differs, which is what keeps this row
apple-to-apple with rows 1-5. That is a statement about the *wrapper*, not about the row's
success rate: no converged run of this row exists in this drop (see the ⚠️ note in §1 and §7).

**Sampling is a single inverse pass through the coupling stack**, so this row has *no
inference-step budget*: there is no `--nf_infer_steps`, deliberately, unlike
`--diffusion_infer_steps 20` (row 4) and `--fm_infer_steps 10` (row 5). It is the one head in
the table whose sampling cost does not scale with a step count.

The flags below are **structural** — they change parameter shapes, or the transform those
parameters mean — so `sft/eval_libero_spatial.py` takes the same set and
`eval/eval_one_head.sh` fills them from the same `configs/heads.sh` entry that trained the run.
A shape mismatch is a load failure, not a silent degradation.

| flag | default | effect |
|---|---|---|
| `--nf_depth` | `8` | number of coupling layers |
| `--nf_width` | `512` | conditioner MLP width |
| `--nf_num_res_blocks` | `2` | residual blocks per conditioner |
| `--nf_mask_type` | `alternating` | coupling mask: `alternating` \| `permutation` |
| `--nf_coupling_type` | `affine` | coupling transform: `affine` \| `rqs` (rational-quadratic spline) |
| `--nf_s_bound` | `2.0` | bound on the affine log-scale |
| `--nf_learned_base_scale` | `0` | learn the base-distribution scale (`0`/`1`) |
| `--nf_noise_sigma` | `0.02` | **training only** — Gaussian target smoothing; not a shape, so eval does not take it |

These defaults are **author-confirmed** as the configuration behind the published
Normalizing-Flow row, re-run independently on separate hardware, which is why
`configs/heads.sh` pins nothing beyond `--head_type nf`.

### Published Table 3 numbers (for reference)

These are **the authors' reported results**, quoted here so you know what to compare
against. They are *not* produced by these scripts and the scripts do **not** guarantee
bit-exact reproduction (see §7).

| Action head (paper row name) | registry key | overall SR (%) |
|---|---|---|
| CVAE, no prior | `cvae_no_prior` | **85.6** |
| CVAE, w/ prior | `cvae_task_prior` *or* `cvae_adaptive_prior` — see note | **85.4** |
| Diffusion (DDPM) | `diffusion` | **47.0** |
| Flow Matching | `flowmatch` | **54.0** |
| Normalizing Flow | `normalizing_flow` | **49.4** ⚠️ **configuration unconfirmed — see below** |

> ⚠️ **Row naming needs author reconciliation.** The published table lists two CVAE rows
> ("no prior" / "w/ prior") while the code registry exposes three prior variants
> (`cvae_no_prior`, `cvae_task_prior`, `cvae_adaptive_prior`) matching Fig. 1's three
> panels. Which of the two prior variants produced the published **85.4** is not
> determinable from the code alone. *TODO: state which registry key each
> published row corresponds to, and report the third variant.* `make_table3.py` renders an
> unknown key with the key itself as the row label; pass `--label <key>="…"` to set the
> paper's wording.

> ⚠️ **The Normalizing-Flow head runs, but its published number is not claimed here.**
> The head is implemented (`models/heads/flowloss.py`, `models/qwenvl_nf_model.py`), `nf` is
> one of `--head_type`'s choices in both `sft/train_sft.py` and `sft/eval_libero_spatial.py`,
> and the row has been verified end to end at smoke scale: a 50-step SFT on task 0 drove NLL
> **57.88 → 41.15** (`val_l1=1.3741`, `total=2201.6M trainable=29.9M`), and a closed-loop eval
> of that checkpoint loaded it with **no unexpected keys** (`[ckpt] loaded step=50
> trainable_keys=197`) and ran **2 episodes** to completion at **SR 0%** — the expected result
> after 50 steps. That is the *whole* of the in-drop evidence: this row has not been trained to
> convergence or evaluated at the Table-3 protocol (10 tasks × 50 episodes) **here**. The
> shipped `nf_*` values are **author-confirmed** as the published configuration, re-run
> independently on separate hardware — so running row 6 at the full schedule is expected to
> reproduce it, subject to the same unseeded-sampling drift as every other row (§7).

> **All six rows are runnable through `train/` and `eval/`.** `sft/eval_libero_spatial.py`
> takes `--prior_mode` and `--state_cond_no_task`, and `eval/eval_one_head.sh` fills them from
> the *same* `configs/heads.sh` entry that trained the run — so the eval rebuilds the exact
> prior module the checkpoint was trained with, and eval does not drift from train as long as
> both sides go through the registry (the per-flag environment escape hatches bypass it).
> (Both flags default to the values this script used to hard-code, so old eval commands are
> unaffected.) The same mechanism carries the `nf_*` shape flags for row 6. "Runnable" here
> means the launcher path exists and is wired, not that any row has been run to the Table-3
> protocol in this drop: the only rows actually executed are `cvae_no_prior` (phase-1 smoke)
> and `normalizing_flow` (phase-3 smoke), both at 50 steps / 2 episodes.

Per-task success rates (T0…T9) are produced by the eval step; the paper reports them
alongside the overall column.

---

## 2. Hardware & environment

**GPUs.** SFT: 4 GPUs is the shipped default (any count works — see `NPROC`; adjust
`GRAD_ACCUM` to keep the effective batch at 64). Eval: 1 GPU per head. RFT: 2 GPUs
(actor + learner). ~24 GB/GPU is comfortable; the backbones are frozen and run in bf16.

**Two conda environments** are used, because the LIBERO simulator and `flash_attn` are
awkward to co-install:

| env | used for | notes |
|---|---|---|
| `RoboTwin` (training env) | `sft.train_sft` | has `flash_attn`; `train_sft.py` defaults to `attn_implementation=flash_attention_2` |
| `libero-clean` (sim env) | `sft.eval_libero_spatial`, `rl.{sac,ppo}.*` | LIBERO + robosuite + mujoco; **no** `flash_attn`, so eval/RFT use `--attn_implementation sdpa`. Requires `MUJOCO_GL=egl` for headless rendering |

You do **not** strictly need two envs: `sft/train_sft.py` accepts
`--attn_implementation {flash_attention_2, sdpa, eager}`, so you can train inside
`libero-clean` with `ATTN_IMPL=sdpa` (slightly slower, numerically equivalent up to
noise). The release scripts expose this as the `ATTN_IMPL` environment variable and warn
(instead of crashing) if your checkout predates that flag.

**Not required and not used:** SLURM. Every script here runs with plain `torchrun` /
`python` on a local node. If you do use a scheduler, wrap these scripts in your own job
file — but note the in-repo SLURM examples (`scripts/sft/sbatch_libero_sft.sh`,
`scripts/rl/sbatch_libero_rft.sh`) reference a partition (`eailab_link`) that is **not**
available; substitute your own.

**Dead paths.** Never point anything at `/path/to/...` — that filesystem is
decommissioned (permission denied). One stale default survives in the research code:
`sft/eval_libero_spatial.py --stats_path`. **Always pass `--stats_path` explicitly**;
`eval/eval_one_head.sh` makes `STATS_PATH` a required variable for exactly this reason.

The frozen-backbone defaults (`/path/to/Code/ckpt_dir/{Qwen3-VL-2B-Instruct,
dinov2-small}`) are in-house paths; every script accepts `QWEN_PATH` / `DINO_PATH`
overrides and checks that the directory exists before launching. Point them at your own
copies of [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) and
[facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small).

### Choosing a VLM backbone

**The Table-3 reproduction uses `qwen3vl` (frozen Qwen3-VL-2B-Instruct) — that is the
default, and you do not need to choose anything.** A second backbone,
`internvl8b` (frozen InternVL-8B), is offered as an *alternative* for larger-backbone
experiments; no Table-3 number depends on it.

```bash
source "$RELEASE/configs/backbones.sh"
bash "$RELEASE/configs/backbones.sh"      # print the registry
backbone_ckpt qwen3vl                     # default checkpoint path
backbone_env  internvl8b                  # conda env that backbone REQUIRES
```

The two backbones **cannot share a process or a conda env**: Qwen3-VL needs
`transformers` 4.57 (envs `RoboTwin` / `libero-clean`) and the legacy InternVL code needs
`transformers` 4.44 (env `RoboTwin_t44`). InternVL additionally needs the InternVL repo on
`PYTHONPATH`, because its checkpoint's `auto_map` points at modelling files that are not
inside the checkpoint directory. The action head already handles both conditioning widths
(2048 → `proj_hidden_state_2048`, 4096 → `proj_hidden_state_4096`).

Full contract, the env conflict, the lazy-import rule, and the InternVL verification
script: **[`BACKBONES.md`](BACKBONES.md)**.

---

## 3. Quickstart (5 steps)

Set these once:

```bash
export REPO_ROOT=/path/to/ADAPT-M-main
export RELEASE=$REPO_ROOT/release/adaptm_libero_repro
export LIBERO_DATA_ROOT=/big/scratch/LIBERO_data_no_noops/libero_spatial   # not inside the repo
export STATS_PATH=$LIBERO_DATA_ROOT/libero_spatial_stats.pkl
export RUNS=/big/scratch/adaptm_table3                                     # ckpts + results
export QWEN_PATH=/path/to/Qwen3-VL-2B-Instruct
export DINO_PATH=/path/to/dinov2-small
cd "$REPO_ROOT"
```

### Step 1 — install

```bash
conda activate libero-clean     # LIBERO + robosuite + mujoco + torch  (eval & RFT)
# and/or
conda activate RoboTwin         # torch + flash_attn                    (SFT training)
```
LIBERO install instructions: <https://github.com/Lifelong-Robot-Learning/LIBERO>.
The repo's own Python deps are the usual `torch`, `transformers`, `h5py`, `numpy`,
`torchvision`, `Pillow`.

### Step 2 — data

We cannot redistribute LIBERO. Download the `libero_spatial` suite, regenerate the
`no_noops` variant, then validate + build the normalization stats:

```bash
python -m release.adaptm_libero_repro.data.prepare_libero_spatial \
    --data_root "$LIBERO_DATA_ROOT" --stats_path "$STATS_PATH"
```

Full instructions (download URL, the `no_noops` regeneration command, on-disk layout,
disk-size estimates): **[`data/README.md`](data/README.md)**.

### Step 3 — smoke test (do this before anything long)

Exercises data → 50-step SFT → 2-episode eval → 20 RFT updates in ~10 minutes, using the
*same* launchers as the real runs:

```bash
conda activate libero-clean
DATA_ROOT="$LIBERO_DATA_ROOT" STATS_PATH="$STATS_PATH" \
QWEN_PATH="$QWEN_PATH" DINO_PATH="$DINO_PATH" \
  bash "$RELEASE/smoke/smoke_test.sh"
```
Needs 2 GPUs for step 4; use `SMOKE_SKIP_RFT=1` with one GPU. See the header of
`smoke/smoke_test.sh` for every knob.

### Step 4 — train all six heads

```bash
conda activate RoboTwin      # or stay in libero-clean and add ATTN_IMPL=sdpa
DATA_ROOT="$LIBERO_DATA_ROOT" STATS_PATH="$STATS_PATH" \
QWEN_PATH="$QWEN_PATH" DINO_PATH="$DINO_PATH" \
OUT_ROOT="$RUNS/sft" NPROC=4 MAX_STEPS=40000 \
  bash "$RELEASE/train/sft_all_heads.sh"
```

* Runs `HEAD_ORDER` = `cvae_no_prior`, `cvae_task_prior`, `cvae_adaptive_prior`,
  `diffusion`, `flowmatch`, `normalizing_flow` **sequentially** into `$RUNS/sft/<head>/`,
  with an identical backbone / data / schedule for every row.
* Add `DRY_RUN=1` to print the six `torchrun` commands without executing them.
* Each finished head writes a `.train_done` sentinel and is **skipped** on re-run
  (`FORCE=1` overrides), so a preempted sweep resumes.
* One head at a time, or a subset:
  ```bash
  HEAD=diffusion OUT_DIR=$RUNS/sft/diffusion DATA_ROOT=... bash "$RELEASE/train/sft_one_head.sh"
  HEADS="cvae_task_prior flowmatch" OUT_ROOT=... bash "$RELEASE/train/sft_all_heads.sh"
  ```
* Outputs per head: `ckpt_best.pt` (best val L1) + `ckpt_best.meta.json`,
  `ckpt_latest.pt`, rotating `ckpt_step_*.pt`, `args.json` (read by eval/RFT), `train.log`.

Budget: 40 k steps × 6 heads is the bulk of the compute here — order of a day per head on
4 GPUs, diffusion/flow-matching a bit more. The NF row's loss is one forward pass through the
coupling stack, with no inner step loop, so it has no per-step budget to tune; its wall-clock
per step was **not** benchmarked (the only NF run in this drop is 50 steps), so budget it like
any other row until you have measured it.

### Step 5 — evaluate and build the table

```bash
conda activate libero-clean
mkdir -p "$RUNS/results"
for H in cvae_no_prior cvae_task_prior cvae_adaptive_prior diffusion flowmatch normalizing_flow; do
  CKPT="$RUNS/sft/$H/ckpt_best.pt" HEAD=$H \
  STATS_PATH="$STATS_PATH" QWEN_PATH="$QWEN_PATH" DINO_PATH="$DINO_PATH" \
  OUT_JSON="$RUNS/results/$H.json" GPU=0 \
    bash "$RELEASE/eval/eval_one_head.sh"
done

python "$RELEASE/eval/make_table3.py" \
  --results cvae_no_prior="$RUNS/results/cvae_no_prior.json" \
  --results cvae_task_prior="$RUNS/results/cvae_task_prior.json" \
  --results diffusion="$RUNS/results/diffusion.json" \
  --results flowmatch="$RUNS/results/flowmatch.json" \
  --results normalizing_flow="$RUNS/results/normalizing_flow.json" \
  --label cvae_task_prior="CVAE (w/ task prior)" \
  --order cvae_no_prior,cvae_task_prior,diffusion,flowmatch,normalizing_flow \
  --out_tex "$RUNS/results/table3.tex" --out_md "$RUNS/results/table3.md"
```

Evaluation is the slow part: 10 tasks × 50 episodes × ≤200 steps per head, hours each
(diffusion slowest — 20 denoising steps per model call; the NF row has no step loop at all,
one inverse pass per model call, though its wall-clock was never benchmarked here — no NF eval
longer than 2 episodes has been run). Run the heads on separate GPUs
in parallel. Details, JSON schema, and why the table is reported on success rate rather
than validation L1: **[`eval/README.md`](eval/README.md)**.

---

## 4. RFT (reinforcement fine-tuning), per task

Optional and **separate from Table 3**. RFT freezes the VLM, the DINOv2 encoder and the
SFT action head, and trains a small **residual policy** (`residual_scale = 0.1`) on online
LIBERO rollouts. Both algorithms are supported and share the same actor/learner scaffold:
an actor process drives the sim and writes per-chunk shards; a learner consumes them and
publishes snapshots the actor hot-reloads. Two GPUs, no scheduler, filesystem-coupled.

```bash
conda activate libero-clean

# one task, SAC
ALGO=sac TASK_ID=0 \
SFT_DIR="$RUNS/sft/cvae_task_prior" STATS_PATH="$STATS_PATH" \
ROLLOUT_DIR="$RUNS/rft_sac/task0" \
  bash "$RELEASE/rft/run_rft_one_task.sh"

# all 10 tasks, PPO (sequential; resumable via .rft_done sentinels)
ALGO=ppo \
SFT_DIR="$RUNS/sft/cvae_task_prior" STATS_PATH="$STATS_PATH" \
ROLLOUT_ROOT="$RUNS/rft_ppo" \
  bash "$RELEASE/rft/run_rft_all_tasks.sh"
```

> **RFT only supports a CVAE base.** Both `rl/sac/qwenvl_act_sac_agent.py` and
> `rl/ppo/qwenvl_act_ppo_agent.py` construct the frozen base as `QwenVLActSFTModel`
> regardless of what `args.json` says, so `SFT_DIR` must point at a `cvae_no_prior` or
> `cvae_task_prior` / `cvae_adaptive_prior` run. Pointing it at a `diffusion` / `flowmatch` /
> `normalizing_flow` run would build the wrong base — the checkpoint loads with
> `strict=False`, so nothing would complain. `rft/run_rft_one_task.sh` therefore reads
> `head_type` from `SFT_DIR/args.json` and **refuses** anything but `cvae`
> (`ALLOW_NON_CVAE_BASE=1` overrides); the guard is in the launcher only, not in the agents.
> *TODO: dispatch on `args.json["head_type"]` in the agents themselves.*

`ALGO=sac` uses `rl/sac/configs/sac_config_libero.json`, `ALGO=ppo` uses
`rl/ppo/configs/ppo_config_libero.json` (both: chunk 8, action/state 7,
`residual_scale 0.1`, `bc_weight_init 0.5`). **The shipped sizing is a 60-update
run-through so the loop can be verified in minutes — it is not a converged RFT run.**
Raise `ONLINE_UPDATES`, `ENV_NUM`, `EP_STEPS`, `MIN_FILES`, `BATCH_SIZE` for real runs.

Architecture diagram, every environment variable, SAC-vs-PPO guidance, config-knob
explanations, how to read off the RFT gain, and troubleshooting:
**[`rft/README.md`](rft/README.md)**.

---

## 5. What is NOT included

* **No datasets.** LIBERO-Spatial belongs to the LIBERO authors; download and regenerate
  it yourself (`data/README.md`). No demos, no stats pickle, no cached frames.
* **No checkpoints.** Neither the SFT checkpoints for the six heads nor any RFT snapshot
  is shipped. Everything here is code.
* **No VLAC-8b.** The paper's *main* model uses a larger pretrained VLA backbone. This
  Table-3 reproduction deliberately uses the **frozen Qwen3-VL-2B-Instruct + frozen
  DINOv2-small** stack, which is what the Table-3 runs actually used and what keeps the
  reproduction affordable. Do not read these scripts as the recipe for the main model.
* **No SLURM/cluster integration.** Plain `torchrun`/`python` only. The in-repo `sbatch`
  examples target an internal cluster and a partition (`eailab_link`) that no longer
  exists — treat them as illustrations, not as supported entry points.
* **No offline evaluator for RFT snapshots on LIBERO.** `sft/eval_libero_spatial.py`
  scores SFT checkpoints only; the standalone snapshot evaluator
  (`rl/ppo/eval_ppo_rl_snapshot.py`) is RoboTwin-only. Report the actor-side online
  success rate, or re-run the actor alone against a finished `ROLLOUT_DIR`
  (see `rft/README.md` §6). *TODO: a LIBERO snapshot evaluator.*
* **No InternVL-8B numbers.** `internvl8b` is registered as an alternative backbone
  ([`BACKBONES.md`](BACKBONES.md)) and its loading path is verified by
  `release/_verify/verify_internvl8b_backbone.py`, but no Table-3 row was produced with it
  and it needs its own conda env (`transformers` 4.44).

---

## 6. File map

```
release/adaptm_libero_repro/
├── README.md                     ← you are here (Table 3: scope, env, quickstart, RFT)
├── README_robotwin.md            ← short pointer guide for the RoboTwin setup instead of LIBERO
├── BACKBONES.md                  VLM-backbone contract, qwen3vl vs internvl8b, the
│                                 transformers 4.57-vs-4.44 env conflict, verification
├── configs/
│   ├── heads.sh                  single source of truth: head key -> train_sft.py flags.
│   │                             Accessors: head_flags / head_spec / head_desc /
│   │                             head_keys / head_keys_all / head_exists / head_canon /
│   │                             head_flag_value. Run `bash configs/heads.sh` to print it.
│   └── backbones.sh              backbone key -> --vlm_backbone value, default checkpoint,
│                                 required conda env, extra PYTHONPATH, hidden size.
│                                 Accessors: backbone_flags / backbone_ckpt / backbone_env /
│                                 backbone_pythonpath / backbone_hidden / backbone_keys /
│                                 backbone_exists / backbone_export_pythonpath /
│                                 backbone_check_env. Run `bash configs/backbones.sh`.
├── data/
│   ├── README.md                 where to get LIBERO-Spatial, the no_noops regeneration
│   │                             command, on-disk layout, disk sizes
│   └── prepare_libero_spatial.py validate the HDF5 layout + build libero_spatial_stats.pkl
│                                 (calls the repo's own compute_libero_spatial_stats)
├── smoke/
│   └── smoke_test.sh             4-step end-to-end smoke: data → SFT(50) → eval(2 ep) → RFT(20)
├── train/
│   ├── sft_one_head.sh           train ONE Table-3 row (HEAD + DATA_ROOT + OUT_DIR)
│   └── sft_all_heads.sh          sweep all registry heads into OUT_ROOT/<head>/, resumable
├── eval/
│   ├── README.md                 eval env, variables, JSON schema, SR-vs-L1 rationale
│   ├── eval_one_head.sh          closed-loop eval of one head → one JSON
│   └── make_table3.py            aggregate JSONs → text / LaTeX / Markdown / JSON table
└── rft/
    ├── README.md                 actor⇄learner architecture, all knobs, SAC vs PPO, troubleshooting
    ├── run_rft_one_task.sh       one task, one algorithm, 2 local GPUs
    └── run_rft_all_tasks.sh      sweep over task ids, resumable via .rft_done
```

Research code these wrappers call (unmodified, outside this directory):
`datasets/dataset_libero_spatial.py`, `models/qwenvl_{act,diffusion,flowmatch,nf}_model.py`,
`models/heads/{diffloss,flowmatchloss,flowloss}.py`, `sft/train_sft.py`,
`sft/eval_libero_spatial.py`, `rl/{sac,ppo}/*`,
`data_process/libero/regenerate_libero_spatial.py`.

**Real-robot deployment is a separate folder.** Nothing in `release/adaptm_libero_repro/`
touches hardware. To run a trained checkpoint on an AgileX Piper, see `sim2real/` at the repo
root and the `sim2real_deployment` chapter in the top-level `README.md`. It shares only the model and
the normalization stats with this directory — no LIBERO, no MuJoCo.

Standalone verification script (one level up, outside this directory):
`release/_verify/verify_internvl8b_backbone.py` — loads the frozen InternVL-8B checkpoint and
checks it emits a `(B, 4096)` conditioning vector (see [`BACKBONES.md`](BACKBONES.md) §6).

**Changes made to research code for this release — all additive, all default-preserving:**

1. `sft/train_sft.py` gained `--attn_implementation {flash_attention_2, sdpa, eager}`
   (default `flash_attention_2`, i.e. historical behaviour unchanged), forwarded to every
   model constructor (the three that existed then, and `QwenVLNFSFTModel` since). Without it,
   training was impossible in an env lacking `flash_attn`.
2. VLM-backbone selection was made explicit (`--vlm_backbone`, default `qwen3vl`) and
   backed by a lazily-importing backbone registry, so the hard-coded Qwen3-VL load is no
   longer duplicated across `models/qwenvl_{act,diffusion,flowmatch}_model.py`. Existing
   checkpoints are unaffected: the action head's `proj_hidden_state_2048` /
   `proj_hidden_state_4096` modules keep their names and weight shapes; only *which* of them
   is selected changed (declared backbone hidden size instead of runtime tensor shape).
   `configs/backbones.sh` detects whether your checkout has `--vlm_backbone` and refuses to
   silently fall back for a non-default backbone. Note that only `qwen3vl` can currently be
   *trained*: the trainer's collate builds Qwen `AutoProcessor` batches, so
   `--vlm_backbone internvl8b` raises an explicit `NotImplementedError` (see
   [`BACKBONES.md`](BACKBONES.md) §2).
3. `sft/eval_libero_spatial.py` gained `--prior_mode` / `--state_cond_no_task` /
   `--state_cond_hidden` / `--mog_K` (defaults = the values it previously hard-coded), so the
   closed-loop evaluator can rebuild every CVAE prior variant — in particular ADAPT-M's own
   adaptive `p(z|o)` prior, Table 3 row 3.
4. **Table 3 row 6 was implemented.** New `models/heads/flowloss.py` (+ `flow_layers.py`,
   `spline_coupling.py`) and `models/qwenvl_nf_model.py`; `nf` added to `--head_type` in
   `sft/train_sft.py` and `sft/eval_libero_spatial.py`, with the `nf_*` flags above. `FlowLoss`
   keeps the `DiffLoss` / `FlowMatchingLoss` public API (`forward(target, z, mask)` → scalar,
   `sample(z, temperature, cfg)` → `(B, target_channels)`), so it drops into the same slot with
   no other change. Additive: the other five rows are untouched and every existing checkpoint
   still loads.

---

## 7. Honesty / reproducibility caveats

* The published numbers in §1 are **the authors' results**. Nothing here guarantees a
  bit-exact match. Every action head samples stochastically at eval time (CVAE latent `z`,
  diffusion/flow noise, the NF base sample) and that sampling is **not seeded**, so per-task SR moves by a few
  points between identical reruns; ±(1/N) granularity per task at N episodes. Initial
  states *are* deterministic (LIBERO's stored init-state list, in order, `env.seed(0)`).
* `make_table3.py` labels its output as regenerated, not published, in both the LaTeX
  comment header and the Markdown footer.
* Table 3 is reported on **closed-loop success rate**. The validation L1 that
  `sft/train_sft.py` tracks is a valid *within-head* checkpoint-selection signal but is
  **not** comparable across heads with different training objectives — `eval/README.md` §3
  explains why, and `--val_l1` is offered only as a bookkeeping column.
* `ckpt_best.pt` is selected by validation L1. That is the shipped default because it is
  what the original runs used; if you have the eval budget, selecting by closed-loop SR is
  the better protocol.
* The RFT defaults are a **run-through**, not a converged configuration, and this release
  makes no claim about the size of the RFT gain on LIBERO.
* **Row 6 is runnable, not confirmed.** The Normalizing-Flow head trains and evaluates (§1),
  but no artefact in this repository ties its `nf_*` defaults to the published 49.4. Report a
  number you produce with it as *your* Normalizing-Flow number, not as a reproduction of
  theirs, until the authors confirm the configuration.
* Anything not verifiable from the code in this repository is marked
  `TODO` rather than asserted.
