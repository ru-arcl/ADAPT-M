#!/usr/bin/env bash
# ============================================================================
# ADAPT-M / LIBERO-Spatial -- VLM BACKBONE REGISTRY
# ============================================================================
# Single source of truth mapping a backbone KEY -> everything a launcher needs
# to run that backbone:
#
#   (a) the `--vlm_backbone` value passed to sft/train_sft.py
#   (b) the default frozen-checkpoint path
#   (c) the conda env it REQUIRES (they need different transformers versions)
#   (d) the extra PYTHONPATH entry it needs (empty for most backbones)
#   (e) the conditioning width it emits, which selects the action-head
#       projection: 2048 -> proj_hidden_state_2048, 4096 -> proj_hidden_state_4096
#
# Same one-line-to-add design as configs/heads.sh.
#
# HOW TO USE
#   source configs/backbones.sh
#   backbone_flags      qwen3vl      # -> "--vlm_backbone qwen3vl" (or "" if unsupported, see below)
#   backbone_ckpt       internvl8b   # -> default checkpoint dir
#   backbone_env        internvl8b   # -> conda env name
#   backbone_pythonpath internvl8b   # -> extra PYTHONPATH entry ("" if none)
#   backbone_hidden     internvl8b   # -> 4096
#   backbone_keys                    # -> registry keys, default order
#   backbone_exists qwen3vl && ...   # -> 0/1 exit status
#
# HOW TO ADD A BACKBONE (one line per field, by design)
#   BACKBONE_VLM[my_key]="my_key"; BACKBONE_CKPT[my_key]="/path"; ...
#   then append the key to BACKBONE_ORDER.
#
# ---------------------------------------------------------------------------
# HARD CONSTRAINT -- THE TWO BACKBONES CANNOT SHARE A PROCESS (or an env):
#   Qwen3-VL requires transformers 4.57.x  (conda envs: RoboTwin, libero-clean)
#   InternVL-8B legacy code requires transformers 4.44.x (conda env: RoboTwin_t44)
#   and breaks on 4.57.
# The Python-side backbone registry therefore uses LAZY IMPORTS: importing the
# registry must not import either backend; only the selected backend module is
# imported, inside the factory. Do not try to run both in one process.
# See ../BACKBONES.md for the full contract.
# ---------------------------------------------------------------------------
#
# The LIBERO-Spatial launchers use `qwen3vl` (frozen Qwen3-VL-2B-Instruct).
# `internvl8b` (frozen InternVL2-8B) is offered as an ALTERNATIVE backbone.
# ============================================================================

# NOTE: this file is a SOURCED LIBRARY, so it deliberately does NOT
# `set -euo pipefail` (that would leak shell options into whatever sourced it).
if [[ -n "${ADAPTM_BACKBONES_SH_LOADED:-}" ]]; then
  return 0 2>/dev/null || exit 0
fi
ADAPTM_BACKBONES_SH_LOADED=1

if [[ -z "${BASH_VERSION:-}" ]]; then
  echo "[backbones.sh] ERROR: must be sourced from bash (associative arrays)." >&2
  return 1 2>/dev/null || exit 1
fi
if (( ${BASH_VERSINFO[0]} < 4 )); then
  echo "[backbones.sh] ERROR: bash >= 4 required (found ${BASH_VERSION})." >&2
  return 1 2>/dev/null || exit 1
fi

declare -gA BACKBONE_VLM          # registry key -> --vlm_backbone value
declare -gA BACKBONE_CKPT         # registry key -> default checkpoint dir
declare -gA BACKBONE_ENV          # registry key -> required conda env
declare -gA BACKBONE_PYTHONPATH   # registry key -> extra PYTHONPATH entry ("" = none)
declare -gA BACKBONE_HIDDEN       # registry key -> conditioning width fed to the head
declare -gA BACKBONE_DESC         # registry key -> human-readable description

# ---------------------------------------------------------------------------
# qwen3vl -- DEFAULT. The backbone of the paper's action-head comparison (Table 3).
# transformers 4.57 (env RoboTwin has flash_attn; libero-clean works with
# --attn_implementation sdpa). No extra PYTHONPATH: Qwen3VLForConditionalGeneration
# ships inside transformers.
# ---------------------------------------------------------------------------
BACKBONE_VLM[qwen3vl]="qwen3vl"
BACKBONE_CKPT[qwen3vl]="/path/to/Code/ckpt_dir/Qwen3-VL-2B-Instruct"
BACKBONE_ENV[qwen3vl]="RoboTwin"
BACKBONE_PYTHONPATH[qwen3vl]=""
BACKBONE_HIDDEN[qwen3vl]="2048"
BACKBONE_DESC[qwen3vl]="[DEFAULT] Qwen3-VL-2B-Instruct, frozen. transformers 4.57. hidden 2048 -> proj_hidden_state_2048."

# ---------------------------------------------------------------------------
# internvl8b -- ALTERNATIVE backbone (InternVL2-8B), not needed by the LIBERO-Spatial launchers.
# Legacy InternVL modeling code: needs transformers 4.44 (env RoboTwin_t44) AND
# the InternVL repo on PYTHONPATH, because the checkpoint's config `auto_map`
# points at modeling_internvl_chat.py / configuration_internvl_chat.py which are
# NOT shipped inside the checkpoint dir -- so trust_remote_code alone cannot load it.
# ---------------------------------------------------------------------------
BACKBONE_VLM[internvl8b]="internvl8b"
BACKBONE_CKPT[internvl8b]="/path/to/Code/Dataset/ckpt_dir/internvl_sft_model/033126_robotwin_internvl_8B_full_9_ALL_tasks_D405_v0306/checkpoint-42140"
BACKBONE_ENV[internvl8b]="RoboTwin_t44"
BACKBONE_PYTHONPATH[internvl8b]="/path/to/Code/VLA_RL_litao_0327_RL_LOOP/InternVL/internvl_chat"
BACKBONE_HIDDEN[internvl8b]="4096"
BACKBONE_DESC[internvl8b]="[ALTERNATIVE] InternVL-8B (InternVLChatModel), frozen. transformers 4.44 + InternVL repo on PYTHONPATH. hidden 4096 -> proj_hidden_state_4096."

# Deterministic order for sweeps / docs. One-line edit to reorder/extend.
BACKBONE_ORDER=(qwen3vl internvl8b)

# --------------------------- accessor helpers ------------------------------

# Convenience spellings accepted anywhere a key is taken.
declare -gA BACKBONE_ALIASES=(
  [qwen]=qwen3vl
  [qwen3]=qwen3vl
  [qwen3vl2b]=qwen3vl
  [qwen3-vl-2b]=qwen3vl
  [internvl]=internvl8b
  [internvl_8b]=internvl8b
  [internvl-8b]=internvl8b
)

# backbone_canon <key> -- echo the canonical registry key (identity if none).
backbone_canon() {
  local k="${1:-}"
  printf '%s' "${BACKBONE_ALIASES[${k}]:-${k}}"
}

# backbone_keys -- echo the registry keys in default order.
backbone_keys() { printf '%s\n' "${BACKBONE_ORDER[@]}"; }

# backbone_exists <key> -- exit 0 if the key (or an alias) is registered.
backbone_exists() { local k; k="$(backbone_canon "${1:-}")"; [[ -n "${BACKBONE_VLM[${k}]+x}" ]]; }

# _backbone_require <key> -- echo the canonical key or fail loudly.
_backbone_require() {
  local key; key="$(backbone_canon "${1:-}")"
  if [[ -z "${BACKBONE_VLM[${key}]+x}" ]]; then
    {
      echo "[backbones.sh] ERROR: unknown backbone '${1:-}'."
      echo "[backbones.sh] Registered: $(backbone_keys | tr '\n' ' ')"
      echo "[backbones.sh] Aliases: ${!BACKBONE_ALIASES[*]}"
    } >&2
    return 1
  fi
  printf '%s' "${key}"
}

# backbone_ckpt / backbone_env / backbone_pythonpath / backbone_hidden / backbone_desc
backbone_ckpt()       { local k; k="$(_backbone_require "${1:-}")" || return 1; printf '%s' "${BACKBONE_CKPT[$k]}"; }
backbone_env()        { local k; k="$(_backbone_require "${1:-}")" || return 1; printf '%s' "${BACKBONE_ENV[$k]}"; }
backbone_pythonpath() { local k; k="$(_backbone_require "${1:-}")" || return 1; printf '%s' "${BACKBONE_PYTHONPATH[$k]}"; }
backbone_hidden()     { local k; k="$(_backbone_require "${1:-}")" || return 1; printf '%s' "${BACKBONE_HIDDEN[$k]}"; }
backbone_desc()       { local k; k="$(_backbone_require "${1:-}")" || return 1; printf '%s' "${BACKBONE_DESC[$k]:-}"; }

# backbone_train_script -- path to the trainer whose argparse we probe.
# Override with ADAPTM_TRAIN_SFT=/path/to/train_sft.py.
backbone_train_script() {
  if [[ -n "${ADAPTM_TRAIN_SFT:-}" ]]; then printf '%s' "${ADAPTM_TRAIN_SFT}"; return 0; fi
  local here repo
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"          # <release>/configs
  repo="${REPO_ROOT:-$(cd "${here}/../../.." && pwd)}"          # repo root
  printf '%s' "${repo}/sft/train_sft.py"
}

# backbone_flag_supported -- exit 0 if sft/train_sft.py declares --vlm_backbone.
# The flag is added by the backbone-registry change; older checkouts do not have
# it and only support the historical hard-coded Qwen3-VL path.
backbone_flag_supported() {
  local script; script="$(backbone_train_script)"
  [[ -f "${script}" ]] && grep -q -- '--vlm_backbone' "${script}"
}

# backbone_flags <key> -- echo the train_sft.py flag string for this backbone.
#   * If --vlm_backbone exists, echo "--vlm_backbone <value>".
#   * If it does NOT exist and the key is the default qwen3vl, echo nothing
#     (the historical hard-coded path IS qwen3vl -- behavior is identical).
#   * If it does not exist and a non-default backbone was asked for, fail loudly
#     instead of silently training the wrong backbone.
backbone_flags() {
  local key; key="$(_backbone_require "${1:-}")" || return 1
  if backbone_flag_supported; then
    printf '%s' "--vlm_backbone ${BACKBONE_VLM[$key]}"
    return 0
  fi
  if [[ "${key}" == "qwen3vl" ]]; then
    printf ''    # default backbone == historical behavior; nothing to pass
    return 0
  fi
  {
    echo "[backbones.sh] ERROR: backbone '${key}' requested, but $(backbone_train_script)"
    echo "[backbones.sh] does not declare --vlm_backbone (older checkout)."
    echo "[backbones.sh] Update the repo, or use the default qwen3vl backbone."
  } >&2
  return 1
}

# backbone_check_env <key> -- warn (do not fail) when the active conda env is not
# the one this backbone needs. The two backbones need different transformers
# versions, so a mismatch is almost always a load error a few minutes later.
backbone_check_env() {
  local key want
  key="$(_backbone_require "${1:-}")" || return 1
  want="${BACKBONE_ENV[$key]}"
  if [[ -n "${want}" && "${CONDA_DEFAULT_ENV:-}" != "${want}" ]]; then
    echo "[backbones.sh] WARN: backbone '${key}' expects conda env '${want}', active env is '${CONDA_DEFAULT_ENV:-<none>}'." >&2
    echo "[backbones.sh]       qwen3vl needs transformers 4.57; internvl8b needs transformers 4.44." >&2
    return 1
  fi
  return 0
}

# backbone_export_pythonpath <key> -- prepend this backbone's extra PYTHONPATH
# entry to PYTHONPATH in the CURRENT shell (no-op when the entry is empty or
# already present). Call it from a launcher after sourcing this file.
backbone_export_pythonpath() {
  local key extra
  key="$(_backbone_require "${1:-}")" || return 1
  extra="${BACKBONE_PYTHONPATH[$key]}"
  [[ -z "${extra}" ]] && return 0
  case ":${PYTHONPATH:-}:" in
    *":${extra}:"*) : ;;
    *) export PYTHONPATH="${extra}:${PYTHONPATH:-}" ;;
  esac
  return 0
}

# Run directly (`bash configs/backbones.sh`) to print the registry.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "ADAPT-M VLM backbone registry"
  echo "default order: ${BACKBONE_ORDER[*]}   (LIBERO-Spatial launchers use: qwen3vl)"
  echo
  for k in "${BACKBONE_ORDER[@]}"; do
    printf '  %-12s --vlm_backbone %s\n' "${k}" "${BACKBONE_VLM[$k]}"
    printf '  %-12s   ckpt:       %s\n' "" "${BACKBONE_CKPT[$k]}"
    printf '  %-12s   conda env:  %s\n' "" "${BACKBONE_ENV[$k]}"
    printf '  %-12s   pythonpath: %s\n' "" "${BACKBONE_PYTHONPATH[$k]:-<none>}"
    printf '  %-12s   hidden:     %s (-> proj_hidden_state_%s)\n' "" "${BACKBONE_HIDDEN[$k]}" "${BACKBONE_HIDDEN[$k]}"
    printf '  %-12s   %s\n' "" "${BACKBONE_DESC[$k]:-}"
    echo
  done
  echo "  aliases: ${!BACKBONE_ALIASES[*]}"
  if backbone_flag_supported; then
    echo "  --vlm_backbone: SUPPORTED by $(backbone_train_script)"
  else
    echo "  --vlm_backbone: NOT declared in $(backbone_train_script) -- only qwen3vl (the historical default) can run"
  fi
  echo "  NOTE: qwen3vl (transformers 4.57) and internvl8b (transformers 4.44) cannot share a process or an env."
fi
