#!/usr/bin/env bash
# ============================================================================
# ADAPT-M / LIBERO-Spatial -- train ALL action heads of the comparison (paper Table 3)
# ============================================================================
# Sequentially runs train/sft_one_head.sh once per registry head, into
#   ${OUT_ROOT}/<head>/
# with an identical backbone / data / 40k-step schedule for every row, so the
# resulting checkpoints form the controlled action-head comparison.
#
# USAGE
#   DATA_ROOT=/path/to/libero_spatial \
#   OUT_ROOT=/path/to/runs/heads \
#   bash train/sft_all_heads.sh
#
#   # subset / different order:
#   HEADS="cvae_prior diffusion" ... bash train/sft_all_heads.sh
#
#   # just print what would run (one command per head):
#   DRY_RUN=1 ... bash train/sft_all_heads.sh
#
# ENV
#   OUT_ROOT       (required) parent dir; each head gets ${OUT_ROOT}/<head>/
#   DATA_ROOT      (required) passed through
#   HEADS          default = HEAD_ORDER from configs/heads.sh
#   CONTINUE_ON_ERROR  default 0 (1 = keep going after a head fails, report at end)
#   FORCE / DRY_RUN / NPROC / MAX_STEPS / PER_DEVICE_BS / GRAD_ACCUM /
#   TASK_SUBSET / STATS_PATH / QWEN_PATH / DINO_PATH / CONDA_ENV / ATTN_IMPL /
#   EXTRA_ARGS ... -- all forwarded verbatim to sft_one_head.sh.
#
# Already-finished heads (those with ${OUT_ROOT}/<head>/.train_done) are
# skipped, so re-running after a preemption resumes the sweep.
# ============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_ROOT="$(cd "${HERE}/.." && pwd)"

die() { echo "[sft_all_heads] ERROR: $*" >&2; exit 1; }

OUT_ROOT="${OUT_ROOT:-}"
DATA_ROOT="${DATA_ROOT:-}"
[[ -n "${OUT_ROOT}"  ]] || die "OUT_ROOT is required"
[[ -n "${DATA_ROOT}" ]] || die "DATA_ROOT is required"

# shellcheck source=../configs/heads.sh
source "${RELEASE_ROOT}/configs/heads.sh"

# Which heads? env override wins, else the registry's default order.
if [[ -n "${HEADS:-}" ]]; then
  read -r -a HEAD_LIST <<< "${HEADS}"
else
  HEAD_LIST=( "${HEAD_ORDER[@]}" )
fi
(( ${#HEAD_LIST[@]} > 0 )) || die "empty head list"

# Validate up-front so a typo fails in 1s, not 10h.
for h in "${HEAD_LIST[@]}"; do
  head_exists "${h}" || die "unknown head '${h}'. Registered: $(head_keys_all | tr '\n' ' ')"
done

CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
DRY_RUN="${DRY_RUN:-0}"

# Make every per-run knob visible to the child script, whether the user
# used `VAR=x bash ...` (already exported) or plain `VAR=x; bash ...`.
for _v in STATS_PATH QWEN_PATH DINO_PATH NPROC MAX_STEPS PER_DEVICE_BS \
          GRAD_ACCUM TASK_SUBSET LR SEED SAVE_EVERY NUM_WORKERS METRICS_EVERY \
          VAL_EVAL_EVERY VAL_SPLIT_RATIO VAL_MAX_SAMPLES MAX_STEP_CKPTS \
          CHUNK_SIZE ACTION_DIM STATE_DIM HIDDEN_DIM NUM_TASKS HEAD_IMAGE_SIZE \
          CONDA_ENV ATTN_IMPL EXTRA_ARGS AUTO_STATS REPO_ROOT PYTHON FORCE; do
  if [[ -n "${!_v:-}" ]]; then export "${_v}"; fi
done
unset _v

mkdir -p "${OUT_ROOT}"

echo "############################################################################"
echo "# ADAPT-M LIBERO-Spatial action-head sweep"
echo "#   heads    : ${HEAD_LIST[*]}"
echo "#   out root : ${OUT_ROOT}"
echo "#   data root: ${DATA_ROOT}"
echo "#   steps    : ${MAX_STEPS:-40000} (identical for every head)"
echo "############################################################################"
echo

FAILED=()
OKS=()
SKIPPED=()

for h in "${HEAD_LIST[@]}"; do
  out_dir="${OUT_ROOT%/}/${h}"
  if [[ -f "${out_dir}/.train_done" && "${FORCE:-0}" != "1" ]]; then
    echo "[sft_all_heads] SKIP ${h} (already done: ${out_dir}/.train_done)"
    SKIPPED+=( "${h}" )
    echo
    continue
  fi

  echo "----------------------------------------------------------------------------"
  echo "[sft_all_heads] ($(( ${#OKS[@]} + ${#FAILED[@]} + ${#SKIPPED[@]} + 1 ))/${#HEAD_LIST[@]}) head=${h} -> ${out_dir}"
  echo "----------------------------------------------------------------------------"

  set +e
  HEAD="${h}" OUT_DIR="${out_dir}" DATA_ROOT="${DATA_ROOT}" DRY_RUN="${DRY_RUN}" \
    bash "${HERE}/sft_one_head.sh"
  rc=$?
  set -e

  if [[ ${rc} -eq 0 ]]; then
    OKS+=( "${h}" )
  else
    FAILED+=( "${h}" )
    echo "[sft_all_heads] head ${h} FAILED (exit ${rc})" >&2
    if [[ "${CONTINUE_ON_ERROR}" != "1" ]]; then
      echo "[sft_all_heads] aborting (set CONTINUE_ON_ERROR=1 to continue)" >&2
      exit ${rc}
    fi
  fi
  echo
done

echo "############################################################################"
echo "# sweep summary"
echo "#   ok      : ${OKS[*]:-(none)}"
echo "#   skipped : ${SKIPPED[*]:-(none)}"
echo "#   failed  : ${FAILED[*]:-(none)}"
echo "#   runs    : ${OUT_ROOT}/<head>/  (ckpts, args.json, train.log, .train_done)"
echo "############################################################################"

(( ${#FAILED[@]} == 0 )) || exit 1
