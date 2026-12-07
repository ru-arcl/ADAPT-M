#!/usr/bin/env bash
# =============================================================================
# eval_one_head.sh -- closed-loop LIBERO-Spatial evaluation of ONE trained
# action head (one row of Table 3).
#
# Wraps `python -m sft.eval_libero_spatial` (repo root, unmodified research
# code) and writes one JSON per head; eval/make_table3.py aggregates those
# JSONs into Table 3.
#
# ENVIRONMENT (important):
#   Run this in the LIBERO simulation conda env `libero-clean`
#   (mujoco + libero + robosuite installed, NO flash_attn required -- the eval
#   script hard-codes attn_implementation="sdpa"). MUJOCO_GL=egl is exported
#   below for headless rendering. By default the script tries to activate
#   $CONDA_ENV for you; set AUTO_CONDA=0 if you manage the env yourself.
#
# USAGE:
#   CKPT=/path/ckpt_best.pt HEAD=cvae_task_prior \
#   STATS_PATH=/path/libero_spatial_stats.pkl \
#   OUT_JSON=/path/results/cvae_task_prior.json \
#   bash eval/eval_one_head.sh
#
# ENV VARS:
#   CKPT          (required) .pt checkpoint saved by sft/train_sft.py
#                            (payload with "trainable_state"; e.g. ckpt_best.pt)
#   HEAD          (required) registry key from ../configs/heads.sh; resolved via
#                            that file's `head_spec` accessor into --head_type +
#                            --use_task_prior. Canonical keys:
#                            cvae_no_prior | cvae_task_prior | cvae_adaptive_prior |
#                            diffusion | flowmatch | normalizing_flow  (aliases such
#                            as cvae_prior, cvae_noprior, ddpm, fm, nf also work). The
#                            prior design is forwarded to the eval script as
#                            --prior_mode / --state_cond_no_task, so every CVAE row
#                            (including cvae_adaptive_prior and the optional cvae_mog)
#                            rebuilds the exact prior module it was trained with; the
#                            normalizing_flow row likewise forwards its nf_* flags,
#                            which set PARAMETER SHAPES and so must match training.
#   STATS_PATH    (required) libero_spatial_stats.pkl -- ALWAYS passed
#                            explicitly: the eval script's built-in default
#                            points at dead storage (/path/to/...).
#   QWEN_PATH     frozen Qwen3-VL-2B-Instruct dir
#   DINO_PATH     frozen dinov2-small dir
#   N_EPISODES    episodes per task            (default 50)
#   MAX_STEPS     env steps per episode        (default 200)
#   CHUNK_HORIZON actions executed per model call (default 8 = chunk_size)
#   TASK_IDS      comma list of LIBERO-Spatial task ids (default 0..9)
#   OUT_JSON      output JSON path             (default <ckpt_dir>/eval_<HEAD>.json)
#   REPO_ROOT     ADAPT-M repo root            (default: 3 levels above this file)
#   CONDA_ENV     conda env to activate        (default libero-clean)
#   AUTO_CONDA    1 = activate CONDA_ENV, 0 = don't touch the env (default 1)
#   GPU           CUDA_VISIBLE_DEVICES to use  (default 0)
#   HEAD_TYPE / USE_TASK_PRIOR / PRIOR_MODE
#                 escape hatch: if HEAD_TYPE and USE_TASK_PRIOR are BOTH set they
#                 override the registry (PRIOR_MODE defaults to transformer, which
#                 is the only CVAE prior sft/eval_libero_spatial.py can build).
#   NF_DEPTH / NF_WIDTH / NF_NUM_RES_BLOCKS / NF_MASK_TYPE / NF_COUPLING_TYPE /
#   NF_S_BOUND / NF_LEARNED_BASE_SCALE
#                 escape hatch for HEAD_TYPE=nf: each overrides the value read back
#                 from configs/heads.sh for the matching --nf_* flag.
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_DIR="$(dirname "${HERE}")"                       # release/adaptm_libero_repro
REPO_ROOT="${REPO_ROOT:-$(cd "${RELEASE_DIR}/../.." && pwd)}"

# ---------------------------------------------------------------- head registry
# ../configs/heads.sh is the single source of truth for "registry key -> head
# flags". It is sourced when present; the fallback table below keeps this
# script standalone-runnable and must stay in sync with it.
HEADS_SH="${HEADS_SH:-${RELEASE_DIR}/configs/heads.sh}"
if [[ -f "${HEADS_SH}" ]]; then
  # shellcheck disable=SC1090
  set +u; source "${HEADS_SH}"; set -u
else
  echo "[warn] ${HEADS_SH} not found -- using eval/eval_one_head.sh built-in head table" >&2
fi

resolve_head() {
  # Sets HEAD_TYPE / USE_TASK_PRIOR / PRIOR_MODE / SCNT_DEFAULT for registry key $1.
  local key="$1"
  SCNT_DEFAULT=0

  # (1) the registry in configs/heads.sh is the single source of truth. It exposes
  #     head_spec <key> -> "<head_type> <use_task_prior> <prior_mode>".
  if declare -F head_spec >/dev/null 2>&1; then
    local spec
    spec="$(head_spec "${key}")" || exit 2      # head_flags already printed the error
    read -r HEAD_TYPE USE_TASK_PRIOR PRIOR_MODE <<<"${spec}"
    return 0
  fi

  # (2) standalone fallback (configs/heads.sh not present). MUST stay in sync
  #     with the HEAD_FLAGS table there.
  case "${key}" in
    cvae_no_prior|cvae_noprior|cvae)                  HEAD_TYPE=cvae;      USE_TASK_PRIOR=0; PRIOR_MODE=transformer ;;
    cvae_task_prior|cvae_prior|cvae_with_prior|cvae_taskprior)
                                                      HEAD_TYPE=cvae;      USE_TASK_PRIOR=1; PRIOR_MODE=transformer ;;
    cvae_adaptive_prior|cvae_adaptive|cvae_obs_prior|cvae_state_cond|adaptm)
                                                      HEAD_TYPE=cvae;      USE_TASK_PRIOR=1; PRIOR_MODE=state_cond; SCNT_DEFAULT=1 ;;
    cvae_mog)                                         HEAD_TYPE=cvae;      USE_TASK_PRIOR=1; PRIOR_MODE=mog ;;
    diffusion|ddpm)                                   HEAD_TYPE=diffusion; USE_TASK_PRIOR=0; PRIOR_MODE=none ;;
    flowmatch|flow_matching|fm)                       HEAD_TYPE=flowmatch; USE_TASK_PRIOR=0; PRIOR_MODE=none ;;
    normalizing_flow|nf|nflow|normflow)               HEAD_TYPE=nf;        USE_TASK_PRIOR=0; PRIOR_MODE=none ;;
    *)
      echo "[error] unknown HEAD='${key}'. Canonical keys: cvae_no_prior cvae_task_prior cvae_adaptive_prior diffusion flowmatch normalizing_flow" >&2
      exit 2 ;;
  esac
}

# ------------------------------------------------------------------- arguments
: "${CKPT:?set CKPT=/path/to/ckpt_best.pt}"
: "${HEAD:?set HEAD=<registry key> (cvae_no_prior|cvae_task_prior|cvae_adaptive_prior|diffusion|flowmatch|normalizing_flow)}"
: "${STATS_PATH:?set STATS_PATH=/path/to/libero_spatial_stats.pkl (the script default is dead storage)}"

PRIOR_MODE="${PRIOR_MODE:-transformer}"
SCNT_DEFAULT=0
if [[ -n "${HEAD_TYPE:-}" && -n "${USE_TASK_PRIOR:-}" ]]; then
  echo "[info] HEAD_TYPE/USE_TASK_PRIOR set explicitly -- ignoring registry for HEAD=${HEAD}"
else
  resolve_head "${HEAD}"
fi

# The CVAE prior module must be rebuilt exactly as it was trained, otherwise the
# checkpoint loads into the wrong (or a randomly initialised) prior and the number is
# meaningless. sft/eval_libero_spatial.py takes --prior_mode / --state_cond_no_task
# for this; both are derived from the SAME configs/heads.sh entry that trained the run.
# Non-CVAE heads have no latent prior -- head_spec reports prior_mode=none for them and
# the flags below are simply not passed.
CVAE_PRIOR_ARGS=()
if [[ "${HEAD_TYPE}" == "cvae" ]]; then
  CVAE_PRIOR_ARGS+=(--prior_mode "${PRIOR_MODE}")
  # --state_cond_no_task only matters for prior_mode=state_cond; read it back from the
  # registry flag string so eval can never drift from training.
  SCNT="${STATE_COND_NO_TASK:-}"
  if [[ -z "${SCNT}" ]] && declare -F head_flag_value >/dev/null 2>&1; then
    SCNT="$(head_flag_value "${HEAD}" --state_cond_no_task "${SCNT_DEFAULT:-0}" 2>/dev/null || echo "${SCNT_DEFAULT:-0}")"
  fi
  CVAE_PRIOR_ARGS+=(--state_cond_no_task "${SCNT:-${SCNT_DEFAULT:-0}}")
fi

# The normalizing-flow head needs the same treatment, for a stronger reason: unlike
# --diffusion_infer_steps / --fm_infer_steps (pure inference budgets) the nf_* flags
# change PARAMETER SHAPES, so a mismatch here silently loads the checkpoint into a
# differently-shaped flow. Each value is read back from the SAME configs/heads.sh entry
# that trained the run; the defaults below are train_sft.py's and eval_libero_spatial.py's
# own nf_* defaults, so a registry entry pinning only `--head_type nf` round-trips.
# --nf_noise_sigma is deliberately absent: it is training-only (eval has no such flag).
NF_ARGS=()
if [[ "${HEAD_TYPE}" == "nf" ]]; then
  for _spec in --nf_depth:8 --nf_width:512 --nf_num_res_blocks:2 \
               --nf_mask_type:alternating --nf_coupling_type:affine \
               --nf_s_bound:2.0 --nf_learned_base_scale:0; do
    _flag="${_spec%%:*}"; _def="${_spec##*:}"
    # env escape hatch: --nf_depth -> NF_DEPTH, etc.
    _envvar="${_flag#--}"; _envvar="${_envvar^^}"
    _val="${!_envvar:-}"
    if [[ -z "${_val}" ]] && declare -F head_flag_value >/dev/null 2>&1; then
      _val="$(head_flag_value "${HEAD}" "${_flag}" "${_def}" 2>/dev/null || echo "${_def}")"
    fi
    NF_ARGS+=("${_flag}" "${_val:-${_def}}")
  done
fi

QWEN_PATH="${QWEN_PATH:-/path/to/Code/ckpt_dir/Qwen3-VL-2B-Instruct}"
DINO_PATH="${DINO_PATH:-/path/to/Code/ckpt_dir/dinov2-small}"
N_EPISODES="${N_EPISODES:-50}"
MAX_STEPS="${MAX_STEPS:-200}"
CHUNK_HORIZON="${CHUNK_HORIZON:-8}"
TASK_IDS="${TASK_IDS:-0,1,2,3,4,5,6,7,8,9}"
OUT_JSON="${OUT_JSON:-$(dirname "${CKPT}")/eval_${HEAD}.json}"
GPU="${GPU:-0}"

[[ -f "${CKPT}" ]]       || { echo "[error] CKPT not found: ${CKPT}" >&2; exit 1; }
[[ -f "${STATS_PATH}" ]] || { echo "[error] STATS_PATH not found: ${STATS_PATH}" >&2; exit 1; }
[[ -d "${QWEN_PATH}" ]]  || echo "[warn] QWEN_PATH not a directory: ${QWEN_PATH}" >&2
[[ -d "${DINO_PATH}" ]]  || echo "[warn] DINO_PATH not a directory: ${DINO_PATH}" >&2

# ----------------------------------------------------------------- environment
CONDA_ENV="${CONDA_ENV:-libero-clean}"
if [[ "${AUTO_CONDA:-1}" == "1" && "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV}" ]]; then
  export ZSH_VERSION="${ZSH_VERSION:-}"   # some cluster profiles reference it under `set -u`
  set +u
  if [[ -n "${CONDA_EXE:-}" ]]; then
    # shellcheck disable=SC1091
    source "$(dirname "$(dirname "${CONDA_EXE}")")/etc/profile.d/conda.sh"
  elif [[ -f "${HOME}/.bashrc" ]]; then
    # shellcheck disable=SC1090
    source "${HOME}/.bashrc"
  fi
  conda activate "${CONDA_ENV}" 2>/dev/null \
    || echo "[warn] could not activate conda env '${CONDA_ENV}' -- continuing with the current env" >&2
  set -u
fi

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY 2>/dev/null || true

mkdir -p "$(dirname "${OUT_JSON}")"
LOG="${LOG:-${OUT_JSON%.json}.log}"

cat <<EOF
[eval] head=${HEAD}  head_type=${HEAD_TYPE}  use_task_prior=${USE_TASK_PRIOR}  prior_mode=${PRIOR_MODE}
[eval] ckpt        = ${CKPT}
[eval] stats       = ${STATS_PATH}
[eval] tasks       = ${TASK_IDS}   episodes/task=${N_EPISODES}  max_steps=${MAX_STEPS}  chunk_horizon=${CHUNK_HORIZON}
[eval] env         = ${CONDA_DEFAULT_ENV:-<unknown>}  MUJOCO_GL=${MUJOCO_GL}  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}
[eval] out_json    = ${OUT_JSON}
[eval] log         = ${LOG}
EOF
if (( ${#NF_ARGS[@]} )); then
  echo "[eval] nf_args     = ${NF_ARGS[*]}   (must match training: these set parameter shapes)"
fi

cd "${REPO_ROOT}"
python -m sft.eval_libero_spatial \
  --ckpt "${CKPT}" \
  --head_type "${HEAD_TYPE}" \
  --use_task_prior "${USE_TASK_PRIOR}" \
  ${CVAE_PRIOR_ARGS[@]+"${CVAE_PRIOR_ARGS[@]}"} \
  ${NF_ARGS[@]+"${NF_ARGS[@]}"} \
  --stats_path "${STATS_PATH}" \
  --qwen_path "${QWEN_PATH}" \
  --dino_path "${DINO_PATH}" \
  --n_episodes_per_task "${N_EPISODES}" \
  --max_steps "${MAX_STEPS}" \
  --chunk_horizon "${CHUNK_HORIZON}" \
  --task_ids "${TASK_IDS}" \
  --output_json "${OUT_JSON}" \
  2>&1 | tee "${LOG}"

echo "[eval] done -> ${OUT_JSON}"
