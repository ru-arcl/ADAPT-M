#!/usr/bin/env bash
# ============================================================================
# ADAPT-M / LIBERO-Spatial repro -- ACTION-HEAD REGISTRY
# ============================================================================
# Single source of truth mapping a head KEY -> the exact `sft.train_sft` flags
# that select that action head. Everything else (backbone, data, schedule,
# batch size, lr, seed) is held identical by train/sft_one_head.sh, so this
# file is the ONLY thing that differs between Table 3 rows.
#
# HOW TO USE
#   source configs/heads.sh
#   head_flags cvae_task_prior     # -> prints the train_sft.py flag string
#   head_spec  cvae_task_prior     # -> prints "<head_type> <use_task_prior> <prior_mode>"
#                                  #    (this is what eval/eval_one_head.sh consumes)
#   head_keys                      # -> prints the default (Table 3) key order
#   head_keys_all                  # -> prints every registered key, incl. extras
#   head_exists diffusion && ...   # -> 0/1 exit status
#   head_desc  diffusion           # -> human-readable description
#
# HOW TO ADD / REMOVE A HEAD  (one-line edit, by design)
#   Add:    one `HEAD_FLAGS[my_key]="--head_type ... "` line below.
#   Remove: delete (or comment out) that one line.
#   Order in Table 3 is controlled by HEAD_ORDER (also one line).
#
# Only flags that already exist in sft/train_sft.py may be used here. Verified
# against sft/train_sft.py argparse (2026-07):
#   --head_type          choices = {cvae, diffusion, flowmatch, nf}  (default cvae)
#   --use_task_prior     {0,1}                                    (default 1)
#   --prior_mode         choices = {transformer, table, state_cond, mog}
#   --state_cond_no_task {0,1}                                    (default 0)
#   --mog_K, --diffusion_steps, --diffusion_infer_steps, --fm_infer_steps
#   --nf_depth (8), --nf_width (512), --nf_num_res_blocks (2),
#   --nf_mask_type {alternating,permutation}, --nf_coupling_type {affine,rqs},
#   --nf_s_bound (2.0), --nf_noise_sigma (0.02), --nf_learned_base_scale {0,1}
# ============================================================================
#
# TABLE 3 = SIX action heads. The three CVAE rows are exactly the three prior
# designs drawn in Fig. 1 of the paper:
#
#   Fig.1 panel 1  fixed N(0,I) prior              -> cvae_no_prior       (ACT-style)
#   Fig.1 panel 2  per-task prior p(z|task)        -> cvae_task_prior
#   Fig.1 panel 3  adaptive prior p(z|o)           -> cvae_adaptive_prior (ADAPT-M)
#
# plus diffusion, flow matching, and normalizing flow. All six rows are runnable
# from this file; see the normalizing_flow entry for what is and is not pinned
# down about that row's hyper-parameters.
# ============================================================================

# NOTE: this file is a SOURCED LIBRARY, so it deliberately does NOT `set -euo pipefail`
# (that would leak shell options into whatever sourced it). Every executable script in
# this release does set them.
#
# Guard against double-sourcing (associative arrays are not re-declarable
# cleanly under `set -u` in some bash builds).
if [[ -n "${ADAPTM_HEADS_SH_LOADED:-}" ]]; then
  return 0 2>/dev/null || exit 0
fi
ADAPTM_HEADS_SH_LOADED=1

if [[ -z "${BASH_VERSION:-}" ]]; then
  echo "[heads.sh] ERROR: must be sourced from bash (associative arrays)." >&2
  return 1 2>/dev/null || exit 1
fi
if (( ${BASH_VERSINFO[0]} < 4 )); then
  echo "[heads.sh] ERROR: bash >= 4 required (found ${BASH_VERSION})." >&2
  return 1 2>/dev/null || exit 1
fi

declare -gA HEAD_FLAGS
declare -gA HEAD_DESC

# ---------------------------------------------------------------------------
# TABLE 3 HEADS (code-verified: these flags exist in sft/train_sft.py today)
# ---------------------------------------------------------------------------

# Row 1 -- CVAE with a FIXED N(0,I) latent prior (ACT-style, no prior network).
HEAD_FLAGS[cvae_no_prior]="--head_type cvae --use_task_prior 0"
HEAD_DESC[cvae_no_prior]="CVAE head, fixed N(0,I) latent prior (ACT-style; Fig.1 panel 1)"

# Row 2 -- CVAE with a per-TASK prior. `--prior_mode transformer` runs a small
# encoder over [cls, task_emb] ONLY, so mu_p / sigma_p are constant within a
# task: the prior is conditioned on the task name/embedding, not on the
# observation.
HEAD_FLAGS[cvae_task_prior]="--head_type cvae --use_task_prior 1 --prior_mode transformer"
HEAD_DESC[cvae_task_prior]="CVAE head + per-task prior p(z|task) over [cls,task_emb]; mu_p/sigma_p constant within a task (Fig.1 panel 2)"

# Row 3 -- ADAPT-M's own adaptive, OBSERVATION-conditioned prior p(z|o).
# `--prior_mode state_cond` builds an MLP over (vlm_z, qpos, task_emb);
# `--state_cond_no_task 1` drops task_emb from that input, leaving p(z|o).
HEAD_FLAGS[cvae_adaptive_prior]="--head_type cvae --use_task_prior 1 --prior_mode state_cond --state_cond_no_task 1"
HEAD_DESC[cvae_adaptive_prior]="CVAE head + ADAPT-M adaptive observation-conditioned prior p(z|o) (Fig.1 panel 3)"

# Row 4 -- DDPM action head.
HEAD_FLAGS[diffusion]="--head_type diffusion --diffusion_steps 100 --diffusion_infer_steps 20"
HEAD_DESC[diffusion]="DDPM action head (100 train noise steps, 20 inference steps)"

# Row 5 -- flow-matching action head.
HEAD_FLAGS[flowmatch]="--head_type flowmatch --fm_infer_steps 10"
HEAD_DESC[flowmatch]="Flow-matching action head (10 Euler ODE inference steps)"

# Row 6 -- normalizing-flow action head (models/heads/flowloss.py, wired into
# sft/train_sft.py as --head_type nf via models/qwenvl_nf_model.py). Trained by
# exact NLL, so it has no denoising/ODE step budget to tune at inference.
# Nothing beyond --head_type is pinned on purpose: the trainer's own defaults
# (depth 8, width 512, 2 res blocks, alternating mask, affine coupling,
# s_bound 2.0, noise_sigma 0.02, learned_base_scale 0) then apply, and
# sft/eval_libero_spatial.py's nf_* defaults are the same values, so eval
# rebuilds the trained parameter shapes without any extra plumbing.
# Author-confirmed: these defaults are the configuration behind the paper's
# Table 3 row 6 (49.4 overall SR), re-run independently on separate hardware.
# This drop's own NF run was a 50-step smoke test (LIBERO-Spatial task 0:
# NLL 57.88 -> 41.15, val_l1 1.3741) plus a 2-episode closed-loop eval, so it
# verifies the machinery, not the number.
HEAD_FLAGS[normalizing_flow]="--head_type nf"
HEAD_DESC[normalizing_flow]="Normalizing-flow action head, exact-NLL AdaLN affine coupling (train_sft.py nf_* defaults = the author-confirmed published configuration)"

# ---------------------------------------------------------------------------
# OPTIONAL / EXTRA head variants -- NOT part of the published Table 3, but
# fully selectable with existing train_sft.py flags. Add the key to HEAD_ORDER
# (or pass HEADS="..." to sft_all_heads.sh) if you want them trained.
# ---------------------------------------------------------------------------
HEAD_FLAGS[cvae_mog]="--head_type cvae --use_task_prior 1 --prior_mode mog --mog_K 4"
HEAD_DESC[cvae_mog]="[OPTIONAL] CVAE + mixture-of-Gaussians per-task prior (K=4)"

# ---------------------------------------------------------------------------
# If you add an nf_* flag to a normalizing-flow entry above (e.g.
# `--nf_coupling_type rqs` or a different `--nf_depth`), note that unlike the
# diffusion / flow-matching step counts those flags change PARAMETER SHAPES: the
# run MUST then be evaluated with the same values. eval/eval_one_head.sh reads
# them back out of the registry entry for exactly that reason.
# ---------------------------------------------------------------------------

# Deterministic iteration order for sft_all_heads.sh / results tables: the SIX
# Table-3 rows, in Table-3 row order. Keys listed here MUST exist in
# HEAD_FLAGS. One-line edit to reorder/extend.
HEAD_ORDER=(cvae_no_prior cvae_task_prior cvae_adaptive_prior diffusion flowmatch normalizing_flow)

# --------------------------- accessor helpers ------------------------------

# Convenience spellings accepted everywhere a key is taken. The CANONICAL keys
# are the HEAD_FLAGS indices above; these are only aliases so that a user
# typing the obvious variant does not hit "unknown head".
# `cvae_prior` is kept as an alias of `cvae_task_prior` for backward
# compatibility with the earlier 4-head registry and with any run directory
# already named `cvae_prior`.
declare -gA HEAD_ALIASES=(
  [cvae_noprior]=cvae_no_prior
  [cvae]=cvae_no_prior
  [cvae_prior]=cvae_task_prior
  [cvae_with_prior]=cvae_task_prior
  [cvae_taskprior]=cvae_task_prior
  [cvae_adaptive]=cvae_adaptive_prior
  [cvae_obs_prior]=cvae_adaptive_prior
  [cvae_state_cond]=cvae_adaptive_prior
  [adaptm]=cvae_adaptive_prior
  [ddpm]=diffusion
  [flow_matching]=flowmatch
  [fm]=flowmatch
  [nf]=normalizing_flow
  [nflow]=normalizing_flow
  [normflow]=normalizing_flow
)

# head_canon <key> -- echo the canonical registry key for <key> (identity if none).
head_canon() {
  local k="${1:-}"
  printf '%s' "${HEAD_ALIASES[${k}]:-${k}}"
}

# head_keys -- echo the ordered list of heads trained by default.
head_keys() { printf '%s\n' "${HEAD_ORDER[@]}"; }

# head_keys_all -- echo every registered key, including OPTIONAL extras.
head_keys_all() { printf '%s\n' "${!HEAD_FLAGS[@]}" | sort; }

# head_exists <key> -- exit 0 if the key (or an alias of it) is registered.
head_exists() { local k; k="$(head_canon "${1:-}")"; [[ -n "${HEAD_FLAGS[${k}]+x}" ]]; }

# head_flags <key> -- echo the train_sft.py flags for the head; fail loudly.
head_flags() {
  local key; key="$(head_canon "${1:-}")"
  if [[ -z "${HEAD_FLAGS[${key}]+x}" ]]; then
    {
      echo "[heads.sh] ERROR: unknown head '${1:-}'."
      echo "[heads.sh] Registered heads: $(head_keys_all | tr '\n' ' ')"
      echo "[heads.sh] Aliases: ${!HEAD_ALIASES[*]}"
    } >&2
    return 1
  fi
  printf '%s' "${HEAD_FLAGS[${key}]}"
}

# head_desc <key> -- echo the human-readable description (empty if none).
head_desc() { local k; k="$(head_canon "${1:-}")"; printf '%s' "${HEAD_DESC[${k}]:-}"; }

# head_flag_value <key> <--flag> [default] -- echo the value that follows <--flag>
# in the head's flag string, or [default] when the flag is not present. Useful for
# head-specific extras that head_spec does not carry (e.g. --state_cond_no_task).
head_flag_value() {
  local key="${1:-}" want="${2:-}" fallback="${3:-}" flags
  flags="$(head_flags "${key}")" || return 1
  # shellcheck disable=SC2206
  local toks=( ${flags} ) i
  for (( i = 0; i < ${#toks[@]}; i++ )); do
    if [[ "${toks[$i]}" == "${want}" ]]; then
      printf '%s' "${toks[$((i+1))]:-${fallback}}"
      return 0
    fi
  done
  printf '%s' "${fallback}"
}

# head_spec <key> -- echo "<head_type> <use_task_prior> <prior_mode>", derived from
# the SAME HEAD_FLAGS string that training uses, so eval can never drift from train.
#   use_task_prior defaults to 1 (train_sft.py's own default) when the flag is absent;
#   prior_mode     defaults to transformer (ditto).
# This is the ONE accessor eval/eval_one_head.sh calls -- do not rename it, and do not
# change its three-field output shape, without updating that script.
head_spec() {
  local key="${1:-}" flags
  flags="$(head_flags "${key}")" || return 1
  local head_type="cvae" use_prior="1" prior_mode="transformer"
  # shellcheck disable=SC2206
  local toks=( ${flags} )
  local i
  for (( i = 0; i < ${#toks[@]}; i++ )); do
    case "${toks[$i]}" in
      --head_type)      head_type="${toks[$((i+1))]:-cvae}" ;;
      --use_task_prior) use_prior="${toks[$((i+1))]:-1}" ;;
      --prior_mode)     prior_mode="${toks[$((i+1))]:-transformer}" ;;
    esac
  done
  # non-CVAE heads have no latent prior at all; report 0 so eval passes 0.
  if [[ "${head_type}" != "cvae" ]]; then use_prior=0; prior_mode="none"; fi
  printf '%s %s %s' "${head_type}" "${use_prior}" "${prior_mode}"
}

# Run directly (`bash configs/heads.sh`) to print the registry.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "ADAPT-M LIBERO-Spatial action-head registry"
  echo "default order (Table 3 rows 1-6): ${HEAD_ORDER[*]}"
  echo
  while read -r k; do
    printf '  %-21s %s\n' "${k}" "${HEAD_FLAGS[$k]}"
    printf '  %-21s   spec: %s\n' "" "$(head_spec "$k")"
    printf '  %-21s   %s\n' "" "${HEAD_DESC[$k]:-}"
  done < <(head_keys_all)
  echo
  echo "  aliases: ${!HEAD_ALIASES[*]}"
  echo "  normalizing_flow (Table 3 row 6) -- implemented (models/heads/flowloss.py); these"
  echo "  flags are the author-confirmed published configuration (see the comment above)."
fi
