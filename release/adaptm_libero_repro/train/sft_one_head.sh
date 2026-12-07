#!/usr/bin/env bash
# ============================================================================
# ADAPT-M / LIBERO-Spatial repro -- train ONE action head (Table 3 row)
# ============================================================================
# Apple-to-apple protocol: frozen Qwen3-VL-2B + frozen dinov2-small backbone,
# identical LIBERO-Spatial data, identical 40k-step schedule / batch / lr /
# seed. The ONLY thing that varies across rows is the head flag block, which
# comes from configs/heads.sh.
#
# USAGE
#   HEAD=cvae_prior \
#   DATA_ROOT=/path/to/libero_spatial \
#   OUT_DIR=/path/to/runs/cvae_prior \
#   bash train/sft_one_head.sh
#
# EVERY variable below is overridable from the environment.
#   HEAD           (required) registry key, see `bash configs/heads.sh`
#   DATA_ROOT      (required) dir with <task_name>_demo.hdf5 (10 LIBERO-Spatial tasks)
#   OUT_DIR        (required) output dir for this run (ckpts + args.json + train.log)
#   STATS_PATH     default ${DATA_ROOT}/libero_spatial_stats.pkl (auto-built if missing)
#   QWEN_PATH      default /path/to/Code/ckpt_dir/Qwen3-VL-2B-Instruct
#   DINO_PATH      default /path/to/Code/ckpt_dir/dinov2-small
#   NPROC          default 4      (GPUs / torchrun processes)
#   MAX_STEPS      default 40000  (Table 3 apple-to-apple schedule)
#   PER_DEVICE_BS  default 8
#   GRAD_ACCUM     default 2      (effective batch = NPROC*BS*ACCUM = 64)
#   TASK_SUBSET    default ""     (empty = all 10 tasks; e.g. "0,1,2" for a smoke run)
#   LR/SAVE_EVERY/NUM_WORKERS/SEED/CHUNK_SIZE/ACTION_DIM/STATE_DIM/HIDDEN_DIM/
#   NUM_TASKS/HEAD_IMAGE_SIZE/METRICS_EVERY/VAL_EVAL_EVERY/MAX_STEP_CKPTS
#   CONDA_ENV      default ""     (non-empty => `conda activate $CONDA_ENV` first;
#                                  training needs flash_attn -> env 'RoboTwin')
#   ATTN_IMPL      default ""     (e.g. "sdpa"; only passed if train_sft.py
#                                  supports --attn_implementation, else warned+skipped)
#   VLM_BACKBONE   default ""     (empty = trainer default 'qwen3vl' = historical
#                                  behaviour. A key from configs/backbones.sh selects
#                                  another frozen VLM; the registry also checks the
#                                  conda env and extends PYTHONPATH. See BACKBONES.md.)
#   EXTRA_ARGS     default ""     (appended verbatim to the torchrun command)
#   FORCE          default 0      (1 = retrain even if ${OUT_DIR}/.train_done exists)
#   DRY_RUN        default 0      (1 = print the command, do not run it)
#
# IDEMPOTENCE: skips immediately if ${OUT_DIR}/.train_done exists; writes that
# sentinel only on a zero exit status.
# ============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_ROOT="$(cd "${HERE}/.." && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${RELEASE_ROOT}/../.." && pwd)}"

# --------------------------- required inputs -------------------------------
HEAD="${HEAD:-}"
DATA_ROOT="${DATA_ROOT:-}"
OUT_DIR="${OUT_DIR:-}"

die() { echo "[sft_one_head] ERROR: $*" >&2; exit 1; }

[[ -n "${HEAD}"      ]] || die "HEAD is required (see: bash ${RELEASE_ROOT}/configs/heads.sh)"
[[ -n "${DATA_ROOT}" ]] || die "DATA_ROOT is required (dir containing <task>_demo.hdf5)"
[[ -n "${OUT_DIR}"   ]] || die "OUT_DIR is required"

# --------------------------- registry lookup -------------------------------
# shellcheck source=../configs/heads.sh
source "${RELEASE_ROOT}/configs/heads.sh"
HEAD_ARGS="$(head_flags "${HEAD}")" || exit 1
HEAD_TEXT="$(head_desc "${HEAD}")"

# --------------------------- defaults --------------------------------------
STATS_PATH="${STATS_PATH:-${DATA_ROOT%/}/libero_spatial_stats.pkl}"
QWEN_PATH="${QWEN_PATH:-/path/to/Code/ckpt_dir/Qwen3-VL-2B-Instruct}"
DINO_PATH="${DINO_PATH:-/path/to/Code/ckpt_dir/dinov2-small}"

NPROC="${NPROC:-4}"
MAX_STEPS="${MAX_STEPS:-40000}"
PER_DEVICE_BS="${PER_DEVICE_BS:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
TASK_SUBSET="${TASK_SUBSET:-}"

LR="${LR:-1e-4}"
SEED="${SEED:-42}"
SAVE_EVERY="${SAVE_EVERY:-2000}"
NUM_WORKERS="${NUM_WORKERS:-4}"
METRICS_EVERY="${METRICS_EVERY:-1000}"
VAL_EVAL_EVERY="${VAL_EVAL_EVERY:-2000}"
VAL_SPLIT_RATIO="${VAL_SPLIT_RATIO:-0.05}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-2000}"
MAX_STEP_CKPTS="${MAX_STEP_CKPTS:-4}"

CHUNK_SIZE="${CHUNK_SIZE:-8}"
ACTION_DIM="${ACTION_DIM:-7}"
STATE_DIM="${STATE_DIM:-7}"
HIDDEN_DIM="${HIDDEN_DIM:-512}"
NUM_TASKS="${NUM_TASKS:-10}"
HEAD_IMAGE_SIZE="${HEAD_IMAGE_SIZE:-224}"

CONDA_ENV="${CONDA_ENV:-}"
ATTN_IMPL="${ATTN_IMPL:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"
AUTO_STATS="${AUTO_STATS:-1}"

SENTINEL="${OUT_DIR%/}/.train_done"

# --------------------------- banner ----------------------------------------
echo "============================================================================"
echo " ADAPT-M LIBERO-Spatial SFT  |  head = ${HEAD}"
echo "   ${HEAD_TEXT}"
echo "----------------------------------------------------------------------------"
printf '  %-14s %s\n' \
  "head flags"  "${HEAD_ARGS}" \
  "repo root"   "${REPO_ROOT}" \
  "data root"   "${DATA_ROOT}" \
  "stats"       "${STATS_PATH}" \
  "out dir"     "${OUT_DIR}" \
  "qwen"        "${QWEN_PATH}" \
  "dino"        "${DINO_PATH}" \
  "schedule"    "${MAX_STEPS} steps | lr ${LR} | seed ${SEED}" \
  "batch"       "nproc ${NPROC} x bs ${PER_DEVICE_BS} x accum ${GRAD_ACCUM} = $(( NPROC * PER_DEVICE_BS * GRAD_ACCUM ))" \
  "tasks"       "${TASK_SUBSET:-all ${NUM_TASKS}}"
echo "============================================================================"

# --------------------------- idempotence -----------------------------------
if [[ -f "${SENTINEL}" && "${FORCE}" != "1" ]]; then
  echo "[sft_one_head] SKIP: ${SENTINEL} exists (set FORCE=1 to retrain)."
  exit 0
fi

# --------------------------- preflight -------------------------------------
[[ -d "${REPO_ROOT}/sft" ]]   || die "REPO_ROOT=${REPO_ROOT} does not look like the ADAPT-M repo (no sft/)"
[[ -d "${DATA_ROOT}" ]]       || die "DATA_ROOT does not exist: ${DATA_ROOT}"
[[ -d "${QWEN_PATH}" ]]       || die "QWEN_PATH does not exist: ${QWEN_PATH}"
[[ -d "${DINO_PATH}" ]]       || die "DINO_PATH does not exist: ${DINO_PATH}"

if ! ls "${DATA_ROOT%/}"/*_demo.hdf5 >/dev/null 2>&1; then
  die "no <task_name>_demo.hdf5 files under ${DATA_ROOT}. Generate them first with
      data_process/libero/regenerate_libero_spatial.py"
fi

mkdir -p "${OUT_DIR}"

# --------------------------- env -------------------------------------------
export ZSH_VERSION="${ZSH_VERSION:-}"   # some cluster profiles deref it under set -u
if [[ -n "${CONDA_ENV}" ]]; then
  echo "[sft_one_head] conda activate ${CONDA_ENV}"
  set +u
  # shellcheck disable=SC1090
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
  set -u
fi

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
cd "${REPO_ROOT}"

PY="${PYTHON:-python}"

# --------------------------- stats (auto-build) ----------------------------
if [[ ! -f "${STATS_PATH}" ]]; then
  if [[ "${AUTO_STATS}" == "1" ]]; then
    echo "[sft_one_head] stats pkl missing -> building ${STATS_PATH}"
    mkdir -p "$(dirname "${STATS_PATH}")"
    "${PY}" - "${DATA_ROOT}" "${STATS_PATH}" <<'PYEOF'
import sys
from datasets.dataset_libero_spatial import compute_libero_spatial_stats
compute_libero_spatial_stats(sys.argv[1], sys.argv[2])
print("[stats] wrote", sys.argv[2])
PYEOF
  else
    die "STATS_PATH not found: ${STATS_PATH} (set AUTO_STATS=1 to build it)"
  fi
fi

# --------------------------- optional backbone passthrough -----------------
# Unset (the default) => nothing is passed and the trainer uses its own default
# backbone, qwen3vl -- i.e. byte-identical to the pre-registry behaviour.
# Set VLM_BACKBONE=<key from configs/backbones.sh> to select another one; the
# registry supplies the flag, the required conda env check and the extra PYTHONPATH.
BACKBONE_ARGS=""
if [[ -n "${VLM_BACKBONE:-}" ]]; then
  # shellcheck source=../configs/backbones.sh
  set +u; source "${RELEASE_ROOT}/configs/backbones.sh"; set -u
  BACKBONE_ARGS="$(backbone_flags "${VLM_BACKBONE}")" || exit 1
  backbone_check_env "${VLM_BACKBONE}" || true      # warn only
  backbone_export_pythonpath "${VLM_BACKBONE}"
  echo "[sft_one_head] backbone=${VLM_BACKBONE} flags='${BACKBONE_ARGS}' hidden=$(backbone_hidden "${VLM_BACKBONE}")"
fi

# --------------------------- optional attn passthrough ---------------------
ATTN_ARGS=""
if [[ -n "${ATTN_IMPL}" ]]; then
  if grep -q '"--attn_implementation"' "${REPO_ROOT}/sft/train_sft.py"; then
    ATTN_ARGS="--attn_implementation ${ATTN_IMPL}"
  else
    echo "[sft_one_head] WARN: sft/train_sft.py has no --attn_implementation flag;" >&2
    echo "[sft_one_head] WARN: ignoring ATTN_IMPL=${ATTN_IMPL}. Training defaults to" >&2
    echo "[sft_one_head] WARN: flash_attention_2, so use a conda env that has flash_attn" >&2
    echo "[sft_one_head] WARN: (e.g. CONDA_ENV=RoboTwin)." >&2
  fi
fi

# --------------------------- build command ---------------------------------
CMD=( torchrun --standalone --nproc_per_node="${NPROC}" -m sft.train_sft
      --dataset libero_spatial
      --image_encoder dinov2
      --qwen_path "${QWEN_PATH}"
      --dino_path "${DINO_PATH}"
      --data_root "${DATA_ROOT}"
      --stats_path "${STATS_PATH}"
      --output_dir "${OUT_DIR}"
      --chunk_size "${CHUNK_SIZE}"
      --action_dim "${ACTION_DIM}"
      --state_dim "${STATE_DIM}"
      --hidden_dim "${HIDDEN_DIM}"
      --num_tasks "${NUM_TASKS}"
      --head_image_size "${HEAD_IMAGE_SIZE}"
      --per_device_batch_size "${PER_DEVICE_BS}"
      --grad_accum_steps "${GRAD_ACCUM}"
      --lr "${LR}"
      --seed "${SEED}"
      --max_steps "${MAX_STEPS}"
      --save_every "${SAVE_EVERY}"
      --num_workers "${NUM_WORKERS}"
      --metrics_every "${METRICS_EVERY}"
      --val_split_ratio "${VAL_SPLIT_RATIO}"
      --val_eval_every "${VAL_EVAL_EVERY}"
      --val_max_samples "${VAL_MAX_SAMPLES}"
      --max_step_ckpts "${MAX_STEP_CKPTS}" )

# head-specific flags (word-split on purpose: they are a flag string)
# shellcheck disable=SC2206
CMD+=( ${HEAD_ARGS} )
if [[ -n "${TASK_SUBSET}" ]]; then CMD+=( --task_subset "${TASK_SUBSET}" ); fi
# shellcheck disable=SC2206
if [[ -n "${ATTN_ARGS}"  ]]; then CMD+=( ${ATTN_ARGS} ); fi
# shellcheck disable=SC2206
if [[ -n "${BACKBONE_ARGS}" ]]; then CMD+=( ${BACKBONE_ARGS} ); fi
# shellcheck disable=SC2206
if [[ -n "${EXTRA_ARGS}" ]]; then CMD+=( ${EXTRA_ARGS} ); fi

echo "[sft_one_head] command:"
printf '  %q' "${CMD[@]}"; echo
echo

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[sft_one_head] DRY_RUN=1 -> not executing."
  exit 0
fi

# --------------------------- run -------------------------------------------
echo "[sft_one_head] start $(date -Is) -> ${OUT_DIR}/train.log"
set +e
"${CMD[@]}" 2>&1 | tee -a "${OUT_DIR}/train.log"
STATUS=${PIPESTATUS[0]}
set -e

if [[ "${STATUS}" -ne 0 ]]; then
  echo "[sft_one_head] FAILED (exit ${STATUS}) head=${HEAD}. See ${OUT_DIR}/train.log" >&2
  exit "${STATUS}"
fi

{
  echo "head=${HEAD}"
  echo "head_flags=${HEAD_ARGS}"
  echo "max_steps=${MAX_STEPS}"
  echo "nproc=${NPROC} per_device_bs=${PER_DEVICE_BS} grad_accum=${GRAD_ACCUM}"
  echo "data_root=${DATA_ROOT}"
  echo "stats_path=${STATS_PATH}"
  echo "task_subset=${TASK_SUBSET:-all}"
  echo "finished_at=$(date -Is)"
} > "${SENTINEL}"

echo "[sft_one_head] DONE head=${HEAD} -> ${OUT_DIR} (sentinel: ${SENTINEL})"
