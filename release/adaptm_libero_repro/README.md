# ADAPT-M release — LIBERO-Spatial action-head launchers

This directory holds the launchers for the paper's controlled action-head comparison on
LIBERO-Spatial (Table 3 of the paper) and for chunk-level residual reinforcement
fine-tuning (RFT) on top of a trained CVAE head.

Everything under `release/adaptm_libero_repro/` is a thin wrapper around the repository's
`datasets/`, `models/`, `sft/` and `rl/`. The wrappers keep the shared protocol in one place,
make every path an explicit argument, and fail fast with a readable message.

The examples and driver scripts use the paper's SFT defaults (project-page appendix,
Table A5). The RFT launchers default to a short run; §4 lists the values that match the
paper's RFT table (Table A6).

---

## 1. Setting

Every head shares everything except the action head:

| held fixed | value |
|---|---|
| VLM backbone | **Qwen3-VL-2B-Instruct, frozen** (registry key `qwen3vl`, the default — see [`BACKBONES.md`](BACKBONES.md)) |
| visual encoder for the head | **DINOv2-small, frozen** |
| dataset | LIBERO-Spatial, `no_noops` variant, 10 tasks, 2 cameras (agentview + eye-in-hand) |
| dims | `action_dim = 7`, `state_dim = 7`, `chunk_size = 8`, `hidden_dim = 512`, latent dimension 32, images 224×224 |
| optimizer | AdamW, lr `1e-4`, weight decay `1e-4`, betas `(0.9, 0.95)`, cosine schedule with 200 warmup steps |
| schedule | 40 000 updates, 5% validation split, identical batch size and seed for every head |
| metric | closed-loop success rate, 10 tasks × 50 episodes, ≤ 200 env steps/episode, 8-step action horizon |

Only `--head_type` (plus its prior/inference flags) changes — see `configs/heads.sh`, which is
the single source of truth shared by `train/`, `eval/` and `smoke/`.

### The six action heads

The three CVAE heads are the three latent-prior designs of Fig. 1 in the paper:

| registry key | `sft.train_sft` flags | paper name |
|---|---|---|
| `cvae_no_prior` | `--head_type cvae --use_task_prior 0` | Fixed prior, N(0,I) (ACT-style), Fig. 1a |
| `cvae_task_prior` | `--head_type cvae --use_task_prior 1 --prior_mode transformer` | Per-task prior `p(z\|task)`, Fig. 1b |
| `cvae_adaptive_prior` | `--head_type cvae --use_task_prior 1 --prior_mode state_cond --state_cond_no_task 1` | Observation-conditioned (adaptive) prior `p(z\|o)`, Fig. 1c |
| `diffusion` | `--head_type diffusion --diffusion_steps 100 --diffusion_infer_steps 20` | Diffusion |
| `flowmatch` | `--head_type flowmatch --fm_infer_steps 10` | Flow matching |
| `normalizing_flow` | `--head_type nf` | Normalizing flow |

`bash configs/heads.sh` prints the registry. `HEAD_ORDER` lists the six heads.
`cvae_prior` is an alias of `cvae_task_prior`. One optional extra is registered but is not
part of the paper's comparison: `cvae_mog` (`--prior_mode mog --mog_K 4`).

#### Normalizing-flow flags

The head is `models/heads/flowloss.py` (AdaLN affine-coupling layers with fixed Glow-style
orthogonal mixing, trained by exact negative log-likelihood), wrapped by
`models/qwenvl_nf_model.py`. Sampling is a single inverse pass through the coupling stack, so
there is no inference-step flag.

The flags below change parameter shapes, so `sft/eval_libero_spatial.py` takes the same set
and `eval/eval_one_head.sh` fills them from the same `configs/heads.sh` entry that trained the
run. The defaults are the paper's configuration.

| flag | default | effect |
|---|---|---|
| `--nf_depth` | `8` | number of coupling layers |
| `--nf_width` | `512` | conditioner MLP width |
| `--nf_num_res_blocks` | `2` | residual blocks per conditioner |
| `--nf_mask_type` | `alternating` | coupling mask: `alternating` \| `permutation` |
| `--nf_coupling_type` | `affine` | coupling transform: `affine` \| `rqs` (rational-quadratic spline) |
| `--nf_s_bound` | `2.0` | bound on the affine log-scale |
| `--nf_learned_base_scale` | `0` | learn the base-distribution scale (`0`/`1`) |
| `--nf_noise_sigma` | `0.02` | **training only** — Gaussian target smoothing |

All six heads run through `train/` and `eval/`. `eval/eval_one_head.sh` derives
`--prior_mode`, `--state_cond_no_task` and the `nf_*` flags from the same registry entry that
trained the run, so eval rebuilds exactly the module the checkpoint was trained with.

---

## 2. Hardware & environment

**GPUs.** SFT: 4 GPUs is the shipped default (any count works — see `NPROC`; adjust
`GRAD_ACCUM` to keep the effective batch at 64). Eval: 1 GPU per head. RFT: 2 GPUs
(actor + learner). About 24 GB per GPU is comfortable; the backbones are frozen and run in
bf16.

**Environment.** The top-level [`README.md`](../../README.md) §2 gives a single-env recipe
(`adaptm`) that covers SFT, eval and RFT. Some launchers default to the in-house env names
`RoboTwin` (training, with `flash_attn`) and `libero-clean` (simulator, without `flash_attn`);
pass `CONDA_ENV=adaptm` (or `AUTO_CONDA=0` / `SKIP_CONDA=1`) to use your own env.
`sft/train_sft.py` accepts `--attn_implementation {flash_attention_2, sdpa, eager}`; the
launchers expose it as `ATTN_IMPL`, so `ATTN_IMPL=sdpa` trains without `flash_attn`.

**No scheduler required.** Every script runs with plain `torchrun` / `python` on a local node.
Wrap them in your own job file if you use a scheduler.

**Paths.** Every `/path/to/...` default is a placeholder. Pass `QWEN_PATH` / `DINO_PATH`
(local copies of [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
and [facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small)) and always pass
`STATS_PATH` explicitly; `eval/eval_one_head.sh` makes it a required variable.

### Choosing a VLM backbone

The launchers use `qwen3vl` (frozen Qwen3-VL-2B-Instruct) by default. A second backbone,
`internvl8b` (frozen InternVL2-8B), is registered for larger-backbone experiments.

```bash
source "$RELEASE/configs/backbones.sh"
bash "$RELEASE/configs/backbones.sh"      # print the registry
backbone_ckpt qwen3vl                     # default checkpoint path
backbone_env  internvl8b                  # conda env that backbone requires
```

The two backbones cannot share a process or a conda env: Qwen3-VL needs `transformers` 4.57
and the InternVL code needs `transformers` 4.44, plus the InternVL repo on `PYTHONPATH`.
Only `qwen3vl` can currently be trained with `sft/train_sft.py`. Details:
**[`BACKBONES.md`](BACKBONES.md)**.

---

## 3. Quickstart

Set these once:

```bash
export REPO_ROOT=/path/to/ADAPT-M
export RELEASE=$REPO_ROOT/release/adaptm_libero_repro
export LIBERO_DATA_ROOT=/big/scratch/LIBERO_data_no_noops/libero_spatial   # not inside the repo
export STATS_PATH=$LIBERO_DATA_ROOT/libero_spatial_stats.pkl
export RUNS=/big/scratch/adaptm_heads                                      # ckpts + results
export QWEN_PATH=/path/to/Qwen3-VL-2B-Instruct
export DINO_PATH=/path/to/dinov2-small
cd "$REPO_ROOT"
```

### Step 1 — install

Follow the top-level [`README.md`](../../README.md) §2. LIBERO itself:
<https://github.com/Lifelong-Robot-Learning/LIBERO>.

### Step 2 — data

LIBERO cannot be redistributed. Download the `libero_spatial` suite, regenerate the
`no_noops` variant, then validate it and build the normalization stats:

```bash
python -m release.adaptm_libero_repro.data.prepare_libero_spatial \
    --data_root "$LIBERO_DATA_ROOT" --stats_path "$STATS_PATH"
```

Download URL, the `no_noops` regeneration command, on-disk layout and disk sizes:
**[`data/README.md`](data/README.md)**.

### Step 3 — smoke test

Runs data → 50-step SFT → 2-episode eval → 20 RFT updates in about 10 minutes, using the
same launchers as the full runs:

```bash
DATA_ROOT="$LIBERO_DATA_ROOT" STATS_PATH="$STATS_PATH" \
QWEN_PATH="$QWEN_PATH" DINO_PATH="$DINO_PATH" \
  bash "$RELEASE/smoke/smoke_test.sh"
```

Step 4 of the smoke test needs 2 GPUs; use `SMOKE_SKIP_RFT=1` with one GPU. The header of
`smoke/smoke_test.sh` lists every knob.

### Step 4 — train all six heads

```bash
DATA_ROOT="$LIBERO_DATA_ROOT" STATS_PATH="$STATS_PATH" \
QWEN_PATH="$QWEN_PATH" DINO_PATH="$DINO_PATH" \
OUT_ROOT="$RUNS/sft" NPROC=4 MAX_STEPS=40000 \
  bash "$RELEASE/train/sft_all_heads.sh"
```

* Runs the six heads of `HEAD_ORDER` sequentially into `$RUNS/sft/<head>/`, with an
  identical backbone, data and schedule.
* `DRY_RUN=1` prints the six `torchrun` commands without executing them.
* Each finished head writes a `.train_done` sentinel and is skipped on re-run (`FORCE=1`
  overrides), so a preempted sweep resumes.
* One head, or a subset:
  ```bash
  HEAD=diffusion OUT_DIR=$RUNS/sft/diffusion DATA_ROOT=... bash "$RELEASE/train/sft_one_head.sh"
  HEADS="cvae_adaptive_prior flowmatch" OUT_ROOT=... bash "$RELEASE/train/sft_all_heads.sh"
  ```
* Outputs per head: `ckpt_best.pt` (best validation L1) + `ckpt_best.meta.json`,
  `ckpt_latest.pt`, rotating `ckpt_step_*.pt`, `args.json` (read by eval/RFT), `train.log`.

### Step 5 — evaluate and build the table

```bash
mkdir -p "$RUNS/results"
for H in cvae_no_prior cvae_task_prior cvae_adaptive_prior diffusion flowmatch normalizing_flow; do
  CKPT="$RUNS/sft/$H/ckpt_best.pt" HEAD=$H \
  STATS_PATH="$STATS_PATH" QWEN_PATH="$QWEN_PATH" DINO_PATH="$DINO_PATH" \
  OUT_JSON="$RUNS/results/$H.json" GPU=0 \
    bash "$RELEASE/eval/eval_one_head.sh"
done

python "$RELEASE/eval/make_table3.py" \
  --results diffusion="$RUNS/results/diffusion.json" \
  --results flowmatch="$RUNS/results/flowmatch.json" \
  --results normalizing_flow="$RUNS/results/normalizing_flow.json" \
  --results cvae_task_prior="$RUNS/results/cvae_task_prior.json" \
  --results cvae_no_prior="$RUNS/results/cvae_no_prior.json" \
  --results cvae_adaptive_prior="$RUNS/results/cvae_adaptive_prior.json" \
  --order diffusion,flowmatch,normalizing_flow,cvae_task_prior,cvae_no_prior,cvae_adaptive_prior \
  --out_tex "$RUNS/results/table3.tex" --out_md "$RUNS/results/table3.md"
```

Evaluation takes hours per head (10 tasks × 50 episodes × up to 200 steps; diffusion is the
slowest with 20 denoising steps per model call). Run the heads on separate GPUs in parallel.
Variables, JSON schema and table options: **[`eval/README.md`](eval/README.md)**.

---

## 4. RFT (reinforcement fine-tuning), per task

RFT freezes the VLM, the DINOv2 encoder and the SFT action head, and trains a small
**residual policy** on online LIBERO rollouts. SAC and PPO share the same actor/learner
scaffold: an actor process drives the simulator and writes per-chunk shards; a learner
consumes them and publishes snapshots that the actor hot-reloads. Two GPUs, no scheduler.

```bash
# one task, SAC, with the paper's learner budget and batch size (Table A6)
ALGO=sac TASK_ID=0 ONLINE_UPDATES=200000 BATCH_SIZE=8 \
SFT_DIR="$RUNS/sft/cvae_adaptive_prior" STATS_PATH="$STATS_PATH" \
ROLLOUT_DIR="$RUNS/rft_sac/task0" \
  bash "$RELEASE/rft/run_rft_one_task.sh"

# all 10 tasks, PPO (sequential; resumable via .rft_done sentinels)
ALGO=ppo \
SFT_DIR="$RUNS/sft/cvae_adaptive_prior" STATS_PATH="$STATS_PATH" \
ROLLOUT_ROOT="$RUNS/rft_ppo" \
  bash "$RELEASE/rft/run_rft_all_tasks.sh"
```

> **RFT only supports a CVAE base.** Both `rl/sac/qwenvl_act_sac_agent.py` and
> `rl/ppo/qwenvl_act_ppo_agent.py` build the frozen base as `QwenVLActSFTModel` regardless
> of `args.json`, so `SFT_DIR` must point at a `cvae_*` run. A `diffusion` / `flowmatch` /
> `normalizing_flow` checkpoint would load with `strict=False` into the wrong base without an
> error. `rft/run_rft_one_task.sh` therefore reads `head_type` from `SFT_DIR/args.json` and
> refuses anything but `cvae` (`ALLOW_NON_CVAE_BASE=1` overrides).

`ALGO=sac` uses `rl/sac/configs/sac_config_libero.json` and `ALGO=ppo` uses
`rl/ppo/configs/ppo_config_libero.json` (both: chunk 8, action/state 7,
`residual_scale 0.1`, `bc_weight_init 0.5`). The SAC learner defaults (actor/critic lr
`2e-4`/`4e-4`, BC weight held for 2k updates then cosine-decayed over 20k to `0.05`,
200k updates) match Table A6. The launcher's own defaults (`ONLINE_UPDATES=60`,
`BATCH_SIZE=4`, `ENV_NUM=2`, `EP_STEPS=64`) are a short run that checks the loop in minutes;
override them as in the example above for a full run. The paper's runs used three rollout
actors and a five-rank learner on one eight-GPU node; this launcher uses one actor and one
learner.

Architecture, every environment variable, SAC-vs-PPO guidance and troubleshooting:
**[`rft/README.md`](rft/README.md)**.

---

## 5. What is not included

* **No datasets.** LIBERO-Spatial belongs to the LIBERO authors; download and regenerate it
  yourself (`data/README.md`).
* **No checkpoints.** Neither SFT checkpoints nor RFT snapshots are shipped.
* **Not the full pipeline.** The paper's main LIBERO and RoboTwin2.0 results use an
  InternVL2-8B backbone continued-pretrained on robot data. These launchers use the frozen
  Qwen3-VL-2B-Instruct + DINOv2-small stack of the controlled action-head comparison.
* **No LIBERO evaluator for RFT snapshots.** `sft/eval_libero_spatial.py` scores SFT
  checkpoints only. Use the actor-side online success rate, or re-run the actor alone
  against a finished `ROLLOUT_DIR` (see `rft/README.md` §6).

---

## 6. File map

```
release/adaptm_libero_repro/
├── README.md                     ← you are here
├── README_robotwin.md            short guide for the RoboTwin2.0 configuration
├── BACKBONES.md                  VLM-backbone contract, qwen3vl vs internvl8b
├── configs/
│   ├── heads.sh                  head key -> train_sft.py flags (run `bash configs/heads.sh`)
│   └── backbones.sh              backbone key -> flags, checkpoint, conda env, PYTHONPATH
├── data/
│   ├── README.md                 where to get LIBERO-Spatial, regeneration, on-disk layout
│   └── prepare_libero_spatial.py validate the HDF5 layout + build libero_spatial_stats.pkl
├── smoke/
│   └── smoke_test.sh             end-to-end smoke: data → SFT(50) → eval(2 ep) → RFT(20)
├── train/
│   ├── sft_one_head.sh           train one head (HEAD + DATA_ROOT + OUT_DIR)
│   └── sft_all_heads.sh          sweep all registry heads into OUT_ROOT/<head>/, resumable
├── eval/
│   ├── README.md                 eval variables, JSON schema, table options
│   ├── eval_one_head.sh          closed-loop eval of one head → one JSON
│   └── make_table3.py            aggregate JSONs → text / LaTeX / Markdown / JSON table
└── rft/
    ├── README.md                 actor⇄learner architecture, knobs, SAC vs PPO, troubleshooting
    ├── run_rft_one_task.sh       one task, one algorithm, 2 local GPUs
    └── run_rft_all_tasks.sh      sweep over task ids, resumable via .rft_done
```

Real-robot deployment is in `sim2real/` at the repository root; see the top-level
`README.md` §6.

---

## 7. Determinism

* Episodes use LIBERO's stored init states in order and `env.seed(0)`, so a rerun of the
  same checkpoint starts from the same initial conditions.
* Head sampling at eval time (CVAE latent, diffusion/flow noise, NF base sample) is not
  seeded, so per-task success moves by a few points between reruns of the same checkpoint;
  the granularity is 1/N per task at N episodes.
* `ckpt_best.pt` is selected by validation L1.
