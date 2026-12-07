# CHANGELOG — `release/adaptm_libero_repro`

Every change listed here is **additive and default-preserving**. Running any pre-existing
command without the new flags reproduces the previous behaviour exactly, and every existing
`.pt` checkpoint still loads: no `state_dict` key was renamed, removed or re-shaped.

---

## Phase 1 — the reproduction package

Created `release/adaptm_libero_repro/`, a self-contained supplement for reproducing
**Table 3** (apple-to-apple comparison of action heads on LIBERO-Spatial). It wraps the
unmodified research code in the repo root rather than forking it.

**What exists**

| path | what it is |
|---|---|
| `README.md` | end-to-end walkthrough: data → SFT → eval → table, plus the honesty/caveats section |
| `README_robotwin.md` | the same pipeline on RoboTwin instead of LIBERO |
| `BACKBONES.md` | the `VLMBackbone` contract, the transformers 4.57 / 4.44 conflict, InternVL-8B load path |
| `configs/heads.sh` | action-head registry: head key → exact `sft.train_sft` flags (single source of truth) |
| `configs/backbones.sh` | VLM-backbone registry: key → flag, ckpt, conda env, extra `PYTHONPATH`, hidden size |
| `data/prepare_libero_spatial.py`, `data/README.md` | LIBERO-Spatial HDF5 preparation + stats pkl |
| `train/sft_one_head.sh`, `train/sft_all_heads.sh` | one Table-3 row / all rows, identical schedule; only the head flags differ |
| `eval/eval_one_head.sh`, `eval/make_table3.py`, `eval/README.md` | closed-loop eval per head, then aggregation into LaTeX/Markdown/JSON |
| `rft/run_rft_one_task.sh`, `rft/run_rft_all_tasks.sh`, `rft/README.md` | the RL fine-tuning stage |
| `smoke/smoke_test.sh` | fast, GPU-free sanity checks |

**Changes to the research code in phase 1**

* `sft/train_sft.py` gained `--attn_implementation {flash_attention_2, sdpa, eager}`
  (default `flash_attention_2` = historical behaviour), threaded into all three model
  constructors. Without it, training was impossible in an env lacking `flash_attn`.

---

## Phase 2 — backbone registry, head-registry correction, eval passthrough

### 2.1 Pluggable VLM backbones (`models/backbones/`)

The hard-coded `Qwen3VLForConditionalGeneration.from_pretrained(...)` load was duplicated in
three near-copies (`models/qwenvl_{act,diffusion,flowmatch}_model.py`). It is now one
registry plus one shared base class.

* `models/backbones/base.py` — `VLMBackbone` abstract contract: `name`, `hidden_size`
  (**declared**, read from config at construction time), `build_processor()`,
  `encode(batch) -> (B, hidden_size)` **detached**, plus a `train()` override that keeps a
  frozen backbone in eval mode.
* `models/backbones/registry.py` — `build_backbone(name, path, ...)`, `list_backbones()`.
  **Strictly lazy**: the registry stores import paths as *strings* and `importlib`-imports
  only the selected backend, inside the factory. Verified by a static AST check plus
  `models/backbones/_smoke.py`, which asserts `transformers` is not in `sys.modules` after
  importing the registry.
* `models/backbones/qwen3vl.py` — faithful extraction of the previous Qwen path: same
  `from_pretrained` kwargs (bf16 + `attn_implementation`), same freeze, same pooling
  (`hidden_states[-1]` at `attention_mask.sum(1) - 1`), same `.detach()`.
* `models/backbones/internvl.py` — InternVL-8B adapter (`batch_chat` →
  `outputs.hidden_states[-1][-1][:, -1, :]` → `(B, 4096)`), with an actionable ImportError
  naming the required `PYTHONPATH` and conda env.
* `models/vlm_action_model_base.py` — `VLMActionModelBase`, now the base class of all three
  wrappers: `_setup_vlm()`, `_setup_frozen_dino()`, `_vlm_forward()`, `_encode_images()`.
* `models/backbones/_smoke.py` — `python -m models.backbones._smoke`: lazy-import check,
  error paths, adapter kwargs/freeze/eval-pinning, and bit-identity of `encode()` against the
  pre-registry `_vlm_forward`. No weights, no GPU, runs in seconds.

**Why the two backbones cannot share a process:** Qwen3-VL needs `transformers` 4.57.6
(envs `RoboTwin`, `libero-clean`); the legacy InternVL-8B code needs 4.44.0 (env
`RoboTwin_t44`) and breaks on 4.57. That constraint is the reason the registry is lazy.

### 2.2 Projection selection by declared width (`models/detr/modeling_action_head.py`)

The head owns two conditioning projections and always instantiates both:

| backbone | width | module |
|---|---|---|
| Qwen3-VL-2B | 2048 | `proj_hidden_state_2048` |
| InternVL-8B | 4096 | `proj_hidden_state_4096` |

Selection used to be `if hidden_state.shape[-1] == 2048 … elif … == 4096`. It now goes
through `project_vlm_hidden_state(module, hidden_state)`, driven by the **declared**
`module.vlm_hidden_size` (set from `config.vlm_hidden_size`, default 2048). If that attribute
is absent — an older pickle, a third-party call site — it falls back to the tensor shape,
reproducing the old dispatch exactly. A declared/actual mismatch honours the tensor and warns
once.

**Selection logic only.** Module names and weight shapes are untouched.

### 2.3 Table 3 head registry corrected to six rows (`configs/heads.sh`)

Phase 1 shipped a four-head registry. Corrected by the author to six, with the three CVAE
rows mapping onto the three prior designs in Fig. 1:

| # | key | flags | Fig. 1 |
|---|---|---|---|
| 1 | `cvae_no_prior` | `--head_type cvae --use_task_prior 0` | panel 1 — fixed N(0,I) (ACT-style) |
| 2 | `cvae_task_prior` | `--head_type cvae --use_task_prior 1 --prior_mode transformer` | panel 2 — per-task prior `p(z\|task)`, constant within a task |
| 3 | `cvae_adaptive_prior` | `--head_type cvae --use_task_prior 1 --prior_mode state_cond --state_cond_no_task 1` | panel 3 — ADAPT-M adaptive `p(z\|o)` |
| 4 | `diffusion` | `--head_type diffusion --diffusion_steps 100 --diffusion_infer_steps 20` | — |
| 5 | `flowmatch` | `--head_type flowmatch --fm_infer_steps 10` | — |
| 6 | `normalizing_flow` | not implemented at the time — commented placeholder + TODO (**superseded in phase 3**) | — |

`cvae_prior` is kept as an alias of `cvae_task_prior` for backward compatibility with the
phase-1 registry and any run directory already named that way. `cvae_mog`
(`--prior_mode mog --mog_K 4`) stays registered as an optional extra outside Table 3.
`eval/make_table3.py` now defaults to the same runnable keys in the same order (five at the
time; six since phase 3).

### 2.4 Fixes made while verifying phase 2

* **Duplicated `vlm.*` state-dict keys (checkpoint-compat regression).**
  `_setup_vlm` registered *both* the inner HF module (as `self.qwen`) and the backbone
  wrapper (as `self.vlm`), so `state_dict()` emitted every VLM tensor twice
  (`qwen.dummy.weight` **and** `vlm.model.dummy.weight`) and `model.train()` no longer
  propagated to the backbone the way it used to. The wrapper is now stored with
  `object.__setattr__`, i.e. as a plain attribute that PyTorch does not register; the inner
  module keeps the historical `qwen.*` prefix. A guard detects a backbone that owns tensors
  outside its inner module and registers the wrapper anyway (with a printed warning) rather
  than silently leaving parameters off the device.
* **Table 3 row 3 could not be evaluated.** `sft/eval_libero_spatial.py::build_model`
  hard-coded `prior_mode="transformer"`, so `eval/eval_one_head.sh` had to refuse
  `cvae_adaptive_prior` — i.e. ADAPT-M's own head. Added `--prior_mode`,
  `--state_cond_no_task`, `--state_cond_hidden` and `--mog_K` (defaults = the previously
  hard-coded values); `eval_one_head.sh` now derives them from the *same* `configs/heads.sh`
  entry that trained the run, so eval cannot drift from train.
* **`--vlm_backbone` did not exist.** `configs/backbones.sh` probed `sft/train_sft.py` for it
  and always came up empty. Added `--vlm_backbone {qwen3vl,internvl8b}` (default `qwen3vl`)
  and `--vlm_path` (defaults to `--qwen_path`), threaded into all three constructors, with an
  explicit `NotImplementedError` for non-Qwen backbones (see the TODO below).
  `train/sft_one_head.sh` gained an optional `VLM_BACKBONE` env var wired through the
  registry; unset (the default) changes nothing.
* **Stale registry defaults in `eval/make_table3.py`** — `DEFAULT_ORDER` still listed the
  phase-1 four heads under the old `cvae_prior` spelling; now the five canonical keys, with
  labels for every alias.
* **Documentation drift** — `BACKBONES.md` §7 still described "three near-copies of the
  hard-coded Qwen load"; `README.md` / `eval/README.md` still said the adaptive-prior row was
  refused at eval time. Both corrected.
* **Chinese comments translated to English** — 198 comments and 3 docstrings in
  `models/detr/modeling_action_head.py` (verified comment/docstring-only via a tokenizer
  pass; no code line changed), plus two fullwidth U+FF5C pipe characters in `README.md`
  replaced with the GFM-escaped ASCII form.

---

## Compatibility verification performed (phases 1–2)

| check | how | result |
|---|---|---|
| syntax | `py_compile` on every changed `.py` | pass |
| lazy registry | static AST scan of `models/backbones/{registry,__init__,base}.py` and `models/vlm_action_model_base.py` for module-level `transformers` / `internvl` imports | pass — none |
| lazy registry (runtime) | `python -m models.backbones._smoke` | pass — `transformers` absent from `sys.modules` after importing the registry |
| pooling identity | `_smoke.py` step 4: `backbone.encode(batch)` vs. the verbatim pre-registry `_vlm_forward` | `torch.equal` |
| **state-dict identity** | built `ACTWithDistributionPlan2` from `git show HEAD:models/detr/modeling_action_head.py` and from the current file, compared key sets and shapes | **407 == 407 keys, zero added, zero removed, zero shape changes** |
| projection dispatch | `project_vlm_hidden_state` vs. the old shape branch, for 2048 and 4096, with and without the declared attribute | `torch.equal` on all four paths |
| width independence | head built with `vlm_hidden_size=2048` vs. `4096` | identical state-dict key sets |
| wrapper state dict | stub backbone through `VLMActionModelBase._setup_vlm` | only `qwen.*` + head keys; no `vlm.*` |
| defaults | `sft.train_sft.parse_args()` with no flags | `vlm_backbone=qwen3vl`, `vlm_path=None`, `attn_implementation=flash_attention_2` |
| shell | `bash -n` on all 8 release scripts; `head_flags` / `head_spec` / `head_flag_value` exercised for all 6 registry keys and all 12 aliases | pass |
| flag reality | every `--flag` in `release/**/*.sh` cross-checked against the target `argparse` | pass (only `torchrun`'s `--standalone` / `--nproc_per_node` and `conda info --base` remain, as expected) |
| table build | `make_table3.py` on synthetic eval JSONs for all five heads | pass |
| CJK | `grep -P '[\x{4e00}-\x{9fff}…]'` over every changed file | zero |

---

## Phase 3 — the normalizing-flow head (Table 3 row 6)

Row 6 was the one Table-3 row this package could not run. It now runs. Additive as before:
nothing in rows 1–5 changed, and every existing `.pt` still loads.

### 3.1 New files (research code)

| path | what it is |
|---|---|
| `models/heads/flowloss.py` | `FlowLoss` — AdaLN affine-coupling flow with fixed Glow-style orthogonal mixing between couplings, trained by **exact NLL** |
| `models/heads/flow_layers.py` | the coupling primitives (`AffineCouplingAdaLN`, alternating / permutation masks) |
| `models/heads/spline_coupling.py` | optional rational-quadratic-spline coupling (`--nf_coupling_type rqs`) |
| `models/qwenvl_nf_model.py` | `QwenVLNFSFTModel` — mirrors `QwenVLFlowMatchSFTModel`: same frozen backbone, same DINOv2 features, same conditioning vector, same per-dim `action_scale` from the stats pickle. Only the head differs |

`FlowLoss` keeps the `DiffLoss` / `FlowMatchingLoss` public API — `forward(target, z, mask)`
→ scalar, `sample(z, temperature, cfg)` → `(B, target_channels)` — which is why it drops into
the existing slot with no other change.

### 3.2 Wiring

* `sft/train_sft.py`: `--head_type` is now `{cvae, diffusion, flowmatch, nf}`; new flags
  `--nf_depth` (8), `--nf_width` (512), `--nf_num_res_blocks` (2),
  `--nf_mask_type {alternating,permutation}` (alternating),
  `--nf_coupling_type {affine,rqs}` (affine), `--nf_s_bound` (2.0),
  `--nf_noise_sigma` (0.02), `--nf_learned_base_scale` (0).
* `sft/eval_libero_spatial.py`: `--head_type` accepts `nf` and takes the **same** `nf_*` flags
  minus `--nf_noise_sigma` (training-only target smoothing). It has to: unlike
  `--diffusion_infer_steps` / `--fm_infer_steps`, the `nf_*` flags change **parameter shapes**,
  so a train/eval mismatch is a load failure rather than a quality regression.
* **No `--nf_infer_steps`, deliberately.** NF sampling is a single inverse pass through the
  coupling stack, so this row has no inference-step budget — contrast diffusion's 20 denoising
  steps and flow matching's 10 Euler steps.

### 3.3 Verification (by execution, at smoke scale)

| check | result |
|---|---|
| SFT, 50 steps, LIBERO-Spatial task 0 | NLL **57.88 → 41.15**, `val_l1=1.3741` |
| parameter accounting | `[Model] total=2201.6M trainable=29.9M (frozen=98.6%)` |
| head construction banner | `[NF] FlowLoss target_channels=56 z_channels=512 depth=8 width=512 coupling=affine mask=alternating noise_sigma=0.02` |
| closed-loop eval of that checkpoint | `[ckpt] loaded step=50 trainable_keys=197`, **no unexpected keys**, 2 episodes ran to completion, SR 0% — the expected result after 50 steps (the phase-1 `cvae_no_prior` smoke run behaved identically) |

This is plumbing evidence: it shows the row trains, checkpoints, reloads and rolls out. It is
**not** evidence about Table 3 — the row has not been trained to convergence (50 steps, not
40 000) and has not been evaluated at the Table-3 protocol (2 episodes on 1 task, not
10 tasks × 50 episodes). No success-rate number for this head exists in this drop.

> ⚠️ **The published 49.4 is still not claimed.** The `nf_*` defaults above are the head's own
> defaults; nothing in this repository records the configuration the authors used for the
> published Normalizing-Flow run. *TODO: state the intended `nf_*` values so
> `configs/heads.sh` can pin them.*

---

## Still TODO (not blocking any Table 3 row)

1. **The Normalizing-Flow configuration is unconfirmed.** The head is implemented and runs
   (phase 3), but whether its `nf_*` defaults are the ones behind the published 49.4 is not
   determinable from the code. The 49.4 remains the authors' number.
2. **Training with a non-Qwen backbone.** `models/backbones/internvl.py` is complete and
   independently verifiable (`release/_verify/verify_internvl8b_backbone.py`), but
   `sft/train_sft.py`'s collate builds Qwen `AutoProcessor` batches
   (`pixel_values`/`input_ids`/`attention_mask`/`image_grid_thw`) while InternVL needs
   pre-tiled 448×448 patches plus `prompts` and `num_patches_list`. Passing
   `--vlm_backbone internvl8b` therefore raises an explicit `NotImplementedError`. A
   backbone-specific collate is the missing piece.
3. **No InternVL-8B Table-3 numbers.** Nothing in the paper depends on that backbone.
4. **No LIBERO evaluator for RFT snapshots** — `rl/ppo/eval_ppo_rl_snapshot.py` is
   RoboTwin-only; report the actor-side online success rate instead (`rft/README.md` §6).
5. **Not verified on this machine:** the end-to-end load of a real trained checkpoint into
   the refactored wrappers (`rl/steering/_smoke_decode`, `sft/eval_robotwin.load_model`).
   That needs a GPU *and* the `/path/to` checkpoint store, which was not mounted on the
   node used for this verification pass. The state-dict identity check above covers the key
   set; only the numerical end-to-end path is unverified here.
