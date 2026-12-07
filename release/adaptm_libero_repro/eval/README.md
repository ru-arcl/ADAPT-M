# Evaluation & Table 3 (LIBERO-Spatial)

This directory turns trained action-head checkpoints into **Table 3 — "Apple-to-apple
comparison of action heads on LIBERO-Spatial"**: identical frozen backbone
(Qwen3-VL-2B-Instruct + DINOv2-small, both frozen), identical data and training
schedule; **only the action head differs**.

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

RESULTS=$PWD/results          # anywhere writable; keep off /path/to (dead)
mkdir -p "$RESULTS"

CKPT=/path/to/runs/cvae_task_prior/ckpt_best.pt \
HEAD=cvae_task_prior \
STATS_PATH=/path/to/libero_spatial/libero_spatial_stats.pkl \
OUT_JSON=$RESULTS/cvae_task_prior.json \
GPU=0 \
bash eval/eval_one_head.sh
```

**`STATS_PATH` is mandatory and always passed through explicitly** — the default baked
into `sft/eval_libero_spatial.py` points at decommissioned storage (`/path/to/...`,
permission denied). Use the same `libero_spatial_stats.pkl` that training used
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

`HEAD` is a key in `../configs/heads.sh`, which maps a row of Table 3 to its training and
eval flags. `eval_one_head.sh` sources that file and calls its `head_spec <key>` accessor, which
echoes `"<head_type> <use_task_prior> <prior_mode>"` derived from the *same*
`HEAD_FLAGS` string training uses — so eval does not drift from train whenever both sides use
the registry (the `HEAD_TYPE` / `USE_TASK_PRIOR` / `NF_*` escape hatches below bypass it). If
`configs/heads.sh` is absent the script warns and falls back to an equivalent
built-in table:

| `HEAD` (canonical) | `--head_type` | `--use_task_prior` | `--prior_mode` | Table 3 row |
|---|---|---|---|---|
| `cvae_no_prior` | `cvae` | `0` | — | CVAE, fixed N(0,I) prior (Fig. 1 panel 1) |
| `cvae_task_prior` | `cvae` | `1` | `transformer` | CVAE, per-task prior p(z\|task) (Fig. 1 panel 2) |
| `cvae_adaptive_prior` | `cvae` | `1` | `state_cond` | CVAE, adaptive prior p(z\|o) (Fig. 1 panel 3) |
| `diffusion` | `diffusion` | `0` | — | Diffusion |
| `flowmatch` | `flowmatch` | `0` | — | Flow Matching |
| `nflow` / `normalizing_flow` | `nf` | `0` | — | Normalizing Flow (see the `nf_*` note below) |

Aliases accepted for convenience: `cvae_noprior`, `cvae`, `cvae_prior`, `cvae_with_prior`,
`cvae_taskprior`, `cvae_adaptive`, `cvae_obs_prior`, `cvae_state_cond`, `adaptm`, `ddpm`,
`flow_matching`, `fm`, `normflow`, `nf`.

**Every CVAE prior variant is evaluable.** `sft/eval_libero_spatial.py` accepts
`--prior_mode {transformer,table,state_cond,mog}` and `--state_cond_no_task {0,1}`;
`eval_one_head.sh` derives both from the head's `configs/heads.sh` flag string (via
`head_spec` and `head_flag_value`) and passes them for every `cvae` head. The prior module
is therefore rebuilt exactly as it was trained — required, because a mismatch loads the
checkpoint into a randomly initialised prior. Both flags default to `transformer` / `0`,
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
denoising steps and flow matching's 10 Euler steps. That is a structural property of the head;
its eval wall-clock has not been measured here (the longest NF eval run in this drop is 2
episodes).

The `nf_*` defaults above are **author-confirmed** as the configuration behind the paper's
published Normalizing-Flow row (re-run independently on separate hardware), so eval needs no
`nf_*` overrides for the Table-3 protocol.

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
`normalizing_flow` runs no step loop at all — one inverse pass per call — though no NF eval
past 2 episodes has been timed here). For a smoke test use `N_EPISODES=2 TASK_IDS=0,1`.

### Output JSON

Written by `sft/eval_libero_spatial.py` (schema reproduced here because `make_table3.py`
parses exactly these keys):

```json
{
  "ckpt": "...", "ckpt_step": 40000,
  "head_type": "cvae", "use_task_prior": 1,
  "n_episodes_per_task": 50, "max_steps": 200, "chunk_horizon": 8,
  "overall_success_rate": 0.854, "total_success": 427, "total_episodes": 500,
  "per_task": {
    "task_0_pick_up_the_black_bowl_between_...": {
      "task_id": 0, "n_success": 43, "n_episodes": 50, "success_rate": 0.86
    }
  }
}
```

Note `n_episodes` per task is `min(N_EPISODES, #init_states)`, so it can be smaller than
what you asked for.

---

## 2. Build Table 3

```bash
python eval/make_table3.py \
  --results cvae_no_prior=$RESULTS/cvae_no_prior.json \
  --results cvae_task_prior=$RESULTS/cvae_task_prior.json \
  --results diffusion=$RESULTS/diffusion.json \
  --results flowmatch=$RESULTS/flowmatch.json \
  --results normalizing_flow=$RESULTS/normalizing_flow.json \
  --label cvae_task_prior="CVAE (w/ task prior)" \
  --order cvae_no_prior,cvae_task_prior,diffusion,flowmatch,normalizing_flow \
  --out_tex $RESULTS/table3.tex \
  --out_md  $RESULTS/table3.md
```

Prints a readable table to stdout and writes a paper-format LaTeX `tabular`
(`booktabs`: `\toprule/\midrule/\bottomrule`) plus a Markdown copy.

| flag | meaning |
|---|---|
| `--results HEAD=PATH` | repeatable; one eval JSON per head |
| `--order k1,k2,...` | fixes row order (built-in default is the legacy `cvae_no_prior,cvae_prior,diffusion,flowmatch`, then extras — pass `--order` explicitly when using the `cvae_task_prior` / `cvae_adaptive_prior` keys) |
| `--task_ids` | which task columns to show (default `0..9`) |
| `--val_l1 HEAD=VALUE` | optional extra column; `VALUE` is a float, a `ckpt_best.meta.json`, or a run dir containing one |
| `--label HEAD=TEXT` | override the printed row label |
| `--out_tex` / `--out_md` / `--out_json` | write LaTeX / Markdown / machine-readable aggregate |

Behaviour worth knowing:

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

Example of the printed layout. **The numbers below are the paper's published Table-3
values, quoted for reference only** — they are the authors' results, not something these
scripts guarantee to reproduce bit-exactly (see §4):

```
Head                    T0    T1  ...    T9  Overall
---------------------------------------------------
CVAE (no prior)         --    --  ...    --     85.6
CVAE (w/ task prior)    --    --  ...    --     85.4
Diffusion               --    --  ...    --     47.0
Flow Matching           --    --  ...    --     54.0
Normalizing Flow        --    --  ...    --     49.4   <- head runs; its nf_* config is unconfirmed
```

(Per-task columns are left as `--` here because only the overall figures are published;
your own run fills every cell.)

---

## 3. Why success rate, not validation L1

`sft/train_sft.py` tracks a validation **L1** on held-out action chunks and saves
`ckpt_best.pt` / `ckpt_best.meta.json` by that metric. That is a fine *within-head*
model-selection signal, but it is **not** a valid cross-head comparison:

- **Different training objectives.** The CVAE head is trained with an L1 reconstruction
  term (+KL), so val L1 is close to its own loss; diffusion is trained with a noise-
  prediction MSE and flow matching with a velocity-regression loss. Their L1 numbers are
  produced by different sampling procedures (20 denoising steps / 10 flow steps vs. a
  single deterministic decode) and are not on a common scale. The `normalizing_flow` head
  makes this sharpest: it is trained on an exact **negative log-likelihood**, a quantity in
  different units from a loss, so its `val_l1` cannot be compared against any other row's —
  in the 50-step smoke run its NLL fell 57.88 → 41.15 while `val_l1` sat at 1.3741, higher
  than a CVAE row's 0.8007 (two separate smoke runs, both 50 steps on task 0; neither is a
  trained model, and neither number says anything about closed-loop success).
- **Multimodality is penalized by L1.** A head that samples a valid alternative mode of a
  multimodal action distribution scores a *worse* L1 than a head that regresses the
  conditional mean — even though the sampled mode may execute the task and the mean may
  not.
- **L1 is a known-bad proxy for closed-loop performance in this codebase.** Offline L1
  keeps improving long after closed-loop success rate has plateaued, and a run can have a
  perfectly good val L1 while being badly broken in the loop.

So **Table 3 is reported on closed-loop success rate** — same simulator, same tasks, same
initial states (LIBERO's fixed init-state sets, deterministic per episode index), same
episode budget, same 8-step action horizon. Best val L1 may be included as an extra
column via `--val_l1` for bookkeeping, but it must not be used to rank heads.

---

## 4. Reproducibility notes

- Episodes use LIBERO's stored init states in order (`init_states[ep]`) and `env.seed(0)`,
  so a rerun of the same checkpoint reproduces the same initial conditions. Head sampling
  is stochastic (CVAE `z`, diffusion/flow noise, the NF base sample) and is *not* seeded, so per-task SR can
  move by a few points between runs; ±(1/N) granularity per task at N episodes.
- Images are rotated 180° at load (OpenVLA convention) — matching the data-prep script.
- Success is LIBERO's `done` flag within `MAX_STEPS`; timeouts count as failures.
- Do **not** point any path at `/path/to/...` (decommissioned, permission denied) and
  do not submit to the `eailab_link` SLURM partition (unauthorized).
