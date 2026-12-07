#!/usr/bin/env bash
# =============================================================================
# ADAPT-M / LIBERO-Spatial reproduction -- RFT sweep over tasks
# Runs run_rft_one_task.sh sequentially for each LIBERO-Spatial task id,
# each into its own ROLLOUT_ROOT subdirectory. No SLURM.
#
# Usage:
#   ALGO=sac \
#   SFT_DIR=/path/to/libero_sft_run \
#   STATS_PATH=/path/to/libero_spatial_stats.pkl \
#   ROLLOUT_ROOT=/path/to/out/rft_sac \
#     bash run_rft_all_tasks.sh
#
#   # subset + resume (skips any task whose ROLLOUT_DIR/.rft_done exists)
#   TASK_IDS="0 3 7" ALGO=ppo ... bash run_rft_all_tasks.sh
#   FORCE=1 ...                 # ignore sentinels and re-run everything
# Each task lands in: ${ROLLOUT_ROOT}/task${TASK_ID}/
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONE="${SCRIPT_DIR}/run_rft_one_task.sh"
[[ -f "${ONE}" ]] || { echo "[rft_all] ERROR: missing ${ONE}" >&2; exit 3; }

ALGO="${ALGO:-sac}"
case "${ALGO}" in sac|ppo) ;; *) echo "[rft_all] ERROR: ALGO must be sac|ppo (got '${ALGO}')" >&2; exit 2 ;; esac

TASK_IDS="${TASK_IDS:-0 1 2 3 4 5 6 7 8 9}"
SFT_DIR="${SFT_DIR:?need SFT_DIR (LIBERO SFT run dir with args.json + ckpt)}"
STATS_PATH="${STATS_PATH:?need STATS_PATH (libero_spatial_stats.pkl)}"
ROLLOUT_ROOT="${ROLLOUT_ROOT:?need ROLLOUT_ROOT (parent output dir; one subdir per task)}"
FORCE="${FORCE:-0}"

mkdir -p "${ROLLOUT_ROOT}"
SWEEP_LOG="${ROLLOUT_ROOT}/sweep.log"

echo "=============================================================="
echo "[rft_all] $(date '+%F %T')  ALGO=${ALGO}"
echo "[rft_all] TASK_IDS     = ${TASK_IDS}"
echo "[rft_all] SFT_DIR      = ${SFT_DIR}"
echo "[rft_all] STATS_PATH   = ${STATS_PATH}"
echo "[rft_all] ROLLOUT_ROOT = ${ROLLOUT_ROOT}"
echo "[rft_all] FORCE        = ${FORCE}   (1 = ignore .rft_done sentinels)"
echo "=============================================================="

FAILED=()
for tid in ${TASK_IDS}; do
  RD="${ROLLOUT_ROOT}/task${tid}"
  if [[ "${FORCE}" != "1" && -f "${RD}/.rft_done" ]]; then
    echo "[rft_all] SKIP task ${tid} (sentinel ${RD}/.rft_done exists)" | tee -a "${SWEEP_LOG}"
    continue
  fi
  mkdir -p "${RD}"
  echo "--------------------------------------------------------------"
  echo "[rft_all] START task ${tid} -> ${RD}   $(date '+%F %T')" | tee -a "${SWEEP_LOG}"
  echo "[rft_all] cmd: ALGO=${ALGO} TASK_ID=${tid} SFT_DIR=${SFT_DIR} \\"
  echo "               STATS_PATH=${STATS_PATH} ROLLOUT_DIR=${RD} bash ${ONE}"
  echo "--------------------------------------------------------------"
  # env is inherited, so every knob of run_rft_one_task.sh (ENV_NUM, EP_STEPS,
  # ONLINE_UPDATES, BATCH_SIZE, QWEN_PATH, DINO_PATH, ACTOR_GPU, ...) passes through.
  if ALGO="${ALGO}" TASK_ID="${tid}" ROLLOUT_DIR="${RD}" bash "${ONE}"; then
    echo "[rft_all] OK   task ${tid}  $(date '+%F %T')" | tee -a "${SWEEP_LOG}"
  else
    rc=$?
    echo "[rft_all] FAIL task ${tid} (exit ${rc}) -- see ${RD}/launch_logs/" | tee -a "${SWEEP_LOG}"
    FAILED+=("${tid}")
    if [[ "${STOP_ON_FAIL:-0}" == "1" ]]; then
      echo "[rft_all] STOP_ON_FAIL=1 -> aborting"; exit "${rc}"
    fi
  fi
done

echo "=============================================================="
if ((${#FAILED[@]})); then
  echo "[rft_all] finished with failures on tasks: ${FAILED[*]}" | tee -a "${SWEEP_LOG}"
  echo "[rft_all] re-run just those with: TASK_IDS=\"${FAILED[*]}\" ALGO=${ALGO} ... bash run_rft_all_tasks.sh"
  exit 1
fi
echo "[rft_all] ALL DONE  ALGO=${ALGO}  tasks: ${TASK_IDS}" | tee -a "${SWEEP_LOG}"
echo "[rft_all] snapshots: ${ROLLOUT_ROOT}/task<i>/shared/latest_rl_snapshot.pt"
exit 0
