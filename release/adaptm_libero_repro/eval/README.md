# Evaluation (LIBERO-Spatial action heads)

This directory evaluates trained action-head checkpoints in the setting of the paper's
action-head ablation (Table 3): identical frozen backbone (Qwen3-VL-2B-Instruct +
DINOv2-small), identical data and training schedule; **only the action head differs**.

| file | what it does |
|---|---|
| `eval_one_head.sh` | closed-loop evaluation of ONE head over the 10 LIBERO-Spatial tasks → one JSON |
| `make_table3.py` | reads those JSONs → text table + LaTeX tabular (+ Markdown/JSON) |

Both are thin wrappers: the actual rollout code is the repo's unmodified
`sft/eval_libero_spatial.py`.

---

## 0. Environment

Evaluation runs the **LIBERO simulator**, so use the sim env, *not* the training env:

```bash
conda activate libero-clean       # mujoco + libero + robosuite; no flash_attn needed
export MUJOCO_GL=egl              # headless rendering (exported by the script too)
```

`sft/eval_libero_spatial.py` hard-codes `attn_implementation="sdpa"` when it builds the
model, so an env without `flash_attn` is fine. SFT training defaults to
`flash_attention_2` and therefore normally runs in the `RoboTwin` env; pass
`ATTN_IMPL=sdpa` to `train/sft_one_head.sh` to train in a flash-attn-free env instead
(see the top-level `../README.md`, step 4).

`eval_one_head.sh` tries to `conda activate $CONDA_ENV` (default `libero-clean`) for you.
Set `AUTO_CONDA=0` if you'd rather manage the env yourself.

You need one GPU per concurrent head. Set `GPU=<id>` to pick the device.

---

## 1. Evaluate one head

```bash
cd /path/to/Code/ADAPT-M-main/release/adaptm_libero_repro

RESULTS=$PWD/results          # anywhere writable
mkdir -p "$RESULTS"

CKPT=/path/to/runs/cvae_task_prior/ckpt_best.pt \
HEAD=cvae_task_prior \
STATS_PATH=/path/to/libero_spatial/libero_spatial_stats.pkl \
OUT_JSON=$RESULTS/cvae_task_prior.json \
GPU=0 \
bash eval/eval_one_head.sh
```

**`STATS_PATH` is mandatory and always passed through explicitly** — the default baked
into `sft/eval_libero_spatial.py` is a placeholder path. Use the same `libero_spatial_stats.pkl` that training used
(`datasets/dataset_libero_spatial.py::compute_libero_spatial_stats`); action/joint
normalization must match or the policy is evaluated on the wrong action scale.

### Environment variables

| var | default | meaning |
|---|---|---|
| `CKPT` | *(required)* | checkpoint from `sft/train_sft.py` (payload with `trainable_state`), e.g. `ckpt_best.pt` |
| `HEAD` | *(required)* | registry key, resolved via `../configs/heads.sh` → `--head_type` + `--use_task_prior` |
| `STATS_PATH` | *(required)* | `libero_spatial_stats.pkl` |
| `QWEN_PATH` | `/path/to/Code/ckpt_dir/Qwen3-VL-2B-Instruct` | frozen VLM |
| `DINO_PATH` | `/path/to/Code/ckpt_dir/dinov2-small` | frozen visual encoder for the head |
| `N_EPISODES` | `50` | episodes per task (capped by the number of LIBERO init states) |
| `MAX_STEPS` | `200` | env steps per episode before it counts as a failure |
| `CHUNK_HORIZON` | `8` | actions executed per model call (= `chunk_size`) |
| `TASK_IDS` | `0,...,9` | which LIBERO-Spatial tasks to run |
| `OUT_JSON` | `<ckpt_dir>/eval_<HEAD>.json` | result JSON (a `.log` next to it gets the full stdout) |
| `GPU` | `0` | `CUDA_VISIBLE_DEVICES` |
| `CONDA_ENV` / `AUTO_CONDA` | `libero-clean` / `1` | conda activation |
| `REPO_ROOT` | 3 levels up | ADAPT-M repo root |
| `HEAD_TYPE`,`USE_TASK_PRIOR` | — | escape hatch: set **both** to bypass the registry |

### Head registry

`HEAD` is a key in `../configs/heads.sh`, which maps each action head to its training and
eval flags. `eval_one_head.sh` sources that file and calls its `head_spec <key>` accessor, which
echoes `"<head_type> <use_task_prior> <prior_mode>"` derived from the *same*
`HEAD_FLAGS` string training uses — so eval does not drift from train whenever both sides use
the registry (the `HEAD_TYPE` / `USE_TASK_PRIOR` / `NF_*` escape hatches below bypass it). If
`configs/heads.sh` is absent the script warns and falls back to an equivalent
built-in table:

| `HEAD` (canonical) | `--head_type` | `--use_task_prior` | `--prior_mode` | paper name |
|---|---|---|---|---|
| `cvae_no_prior` | `cvae` | `0` | — | Fixed prior, N(0,I) (Fig. 1a) |
| `cvae_task_prior` | `cvae` | `1` | `transformer` | Per-task prior p(z\|task) (Fig. 1b) |
| `cvae_adaptive_prior` | `cvae` | `1` | `state_cond` | Observation-conditioned (adaptive) prior p(z\|o) (Fig. 1c) |
| `diffusion` | `diffusion` | `0` | — | Diffusion |
| `flowmatch` | `flowmatch` | `0` | — | Flow matching |
| `nflow` / `normalizing_flow` | `nf` | `0` | — | Normalizing flow (see the `nf_*` note below) |

Aliases accepted for convenience: `cvae_noprior`, `cvae`, `cvae_prior`, `cvae_with_prior`,
`cvae_taskprior`, `cvae_adaptive`, `cvae_obs_prior`, `cvae_state_cond`, `adaptm`, `ddpm`,
`flow_matching`, `fm`, `normflow`, `nf`.

**Every CVAE prior variant is evaluable.** `sft/eval_libero_spatial.py` accepts
`--prior_mode {transformer,table,state_cond,mog}` and `--state_cond_no_task {0,1}`;
`eval_one_head.sh` derives both from the head's `configs/heads.sh` flag string (via
`head_spec` and `head_flag_value`) and passes them for every `cvae` head. The prior module
is therefore rebuilt exactly as it was trained — required, because a mismatch loads the
checkpoint into a randomly initialized prior. Both flags default to `transformer` / `0`,
the values the script used to hard-code.

**The `nf_*` flags are shape flags, and eval takes them too.** `sft/eval_libero_spatial.py`
accepts `--nf_depth` (8), `--nf_width` (512), `--nf_num_res_blocks` (2),
`--nf_mask_type {alternating,permutation}`, `--nf_coupling_type {affine,rqs}`,
`--nf_s_bound` (2.0) and `--nf_learned_base_scale` (0). Unlike `--diffusion_infer_steps` /
`--fm_infer_steps`, these are **not** inference-budget knobs: they change parameter shapes (or
the transform those parameters mean), so eval must be given exactly the values training used
or the checkpoint will not load — a shape mismatch is a hard failure, not a quality dip. As with
the CVAE prior flags, `eval_one_head.sh` derives them from the *same* `configs/heads.sh` entry,
so eval does not drift from train **as long as both sides go through the registry** — the
`NF_DEPTH` / `NF_WIDTH` / … environment escape hatches in `eval_one_head.sh` (and a hand-written
`torchrun` line at training time) bypass that guarantee. `--nf_noise_sigma` is training-only
(target smoothing) and has no eval counterpart.

**There is no `--nf_infer_steps`, on purpose.** NF sampling is a single inverse pass through
the coupling stack, so this row has no step budget to set or to tune — contrast diffusion's 20
denoising steps and flow matching's 10 Euler steps.

The `nf_*` defaults above are the paper's configuration, so eval needs no `nf_*` overrides.

### All evaluable heads

Sequentially (one GPU):

```bash
for H in cvae_no_prior cvae_task_prior cvae_adaptive_prior diffusion flowmatch normalizing_flow; do
  CKPT=/path/to/runs/$H/ckpt_best.pt HEAD=$H \
  STATS_PATH=/path/to/libero_spatial_stats.pkl \
  OUT_JSON=$RESULTS/$H.json GPU=0 \
  bash eval/eval_one_head.sh
done
```

In parallel (one GPU each) — replace `GPU=0` with `GPU=$i` and background each call, or
submit one job per head on your scheduler. Expect **hours per head** for the full
10 tasks x 50 episodes x up to 200 steps (each model call is one VLM forward per 8 env
steps; the diffusion head is the slowest because it runs 20 denoising steps per call, and
`normalizing_flow` runs one inverse pass per call). For a smoke test use `N_EPISODES=2 TASK_IDS=0,1`.

### Output JSON

Written by `sft/eval_libero_spatial.py` (schema reproduced here because `make_table3.py`
parses exactly these keys):

```json
{
  "ckpt": "...", "ckpt_step": 40000,
  "head_type": "cvae", "use_task_prior": 1,
  "n_episodes_per_task": 50, "max_steps": 200, "chunk_horizon": 8,
  "overall_success_rate": 0.8, "total_success": 400, "total_episodes": 500,
  "per_task": {
    "task_0_pick_up_the_black_bowl_between_...": {
      "task_id": 0, "n_success": 40, "n_episodes": 50, "success_rate": 0.8
    }
  }
}
```

Note `n_episodes` per task is `min(N_EPISODES, #init_states)`, so it can be smaller than
what you asked for.

---

## 2. Build the comparison table

```bash
python eval/make_table3.py \
  --results cvae_no_prior=$RESULTS/cvae_no_prior.json \
  --results cvae_task_prior=$RESULTS/cvae_task_prior.json \
  --results diffusion=$RESULTS/diffusion.json \
  --results flowmatch=$RESULTS/flowmatch.json \
  --results normalizing_flow=$RESULTS/normalizing_flow.json \
  --results cvae_adaptive_prior=$RESULTS/cvae_adaptive_prior.json \
  --order diffusion,flowmatch,normalizing_flow,cvae_task_prior,cvae_no_prior,cvae_adaptive_prior \
  --out_tex $RESULTS/table3.tex \
  --out_md  $RESULTS/table3.md
```

Prints a readable table to stdout and writes a LaTeX `tabular`
(`booktabs`: `\toprule/\midrule/\bottomrule`) plus a Markdown copy.

| flag | meaning |
|---|---|
| `--results HEAD=PATH` | repeatable; one eval JSON per head |
| `--order k1,k2,...` | fixes row order (built-in default is the legacy `cvae_no_prior,cvae_prior,diffusion,flowmatch`, then extras — pass `--order` explicitly when using the `cvae_task_prior` / `cvae_adaptive_prior` keys) |
| `--task_ids` | which task columns to show (default `0..9`) |
| `--val_l1 HEAD=VALUE` | optional extra column; `VALUE` is a float, a `ckpt_best.meta.json`, or a run dir containing one |
| `--label HEAD=TEXT` | override the printed row label |
| `--out_tex` / `--out_md` / `--out_json` | write LaTeX / Markdown / machine-readable aggregate |

Behavior worth knowing:

- **Overall SR = unweighted mean over the tasks actually evaluated.** When every task has
  the same episode count this equals the pooled `overall_success_rate` in the JSON; if
  they differ (ragged episode counts) the script prints a `[note]` with both numbers.
- **Missing head → dash row.** A head with no `--results` entry, a nonexistent file, or a
  malformed JSON is printed as `--` with a warning on stderr, so you can build the table
  while evals are still running. Tasks that a JSON does not contain are `--` too, and
  Overall is then the mean over the present tasks only.
- The **caption states the episode budget** (e.g. "50 episodes/task") derived from the
  JSONs, and flags the case where heads were evaluated with inconsistent budgets — those
  rows are *not* apples-to-apples and the caption says so.

Layout of the printed table (`xx.x` stands for a success rate in %):

```
Head                    T0    T1  ...    T9  Overall
---------------------------------------------------
Diffusion             xx.x  xx.x  ...  xx.x     xx.x
Fixed prior           xx.x  xx.x  ...  xx.x     xx.x
```

---

## 3. Metrics

The table reports closed-loop success rate: same simulator, same tasks, same initial
states (LIBERO's fixed init-state sets, deterministic per episode index), same episode
budget, same 8-step action horizon. `sft/train_sft.py` also tracks a validation **L1** on
held-out action chunks and selects `ckpt_best.pt` by it; pass `--val_l1` to add it as an
extra column.

---

## 4. Determinism notes

- Episodes use LIBERO's stored init states in order (`init_states[ep]`) and `env.seed(0)`,
  so a rerun of the same checkpoint uses the same initial conditions. Head sampling
  is stochastic (CVAE `z`, diffusion/flow noise, the NF base sample) and is *not* seeded, so per-task SR can
  differ between runs of the same checkpoint; the granularity is 1/N per task at N episodes.
- Images are rotated 180° at load (OpenVLA convention) — matching the data-prep script.
- Success is LIBERO's `done` flag within `MAX_STEPS`; timeouts count as failures.
- Replace every `/path/to/...` placeholder with your own paths.
