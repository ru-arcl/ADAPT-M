#!/usr/bin/env bash
# =============================================================================
# ADAPT-M / LIBERO-Spatial reproduction -- RFT (reinforcement fine-tuning)
# Run ONE LIBERO-Spatial task with ONE algorithm (SAC or PPO), WITHOUT SLURM.
#
# Architecture (2 local GPUs, 2 processes, file-system coupled):
#   actor   (GPU ${ACTOR_GPU})  -- drives the LIBERO sim, writes per-chunk shards
#                                 into ${ROLLOUT_DIR}/shards/
#   learner (GPU ${LEARNER_GPU})-- polls those shards, runs residual SAC/PPO
#                                 updates, publishes
#                                 ${ROLLOUT_DIR}/shared/latest_rl_snapshot.pt
#                                 which the actor hot-reloads.
# The learner exits after ONLINE_UPDATES updates; we then stop the actor.
#
# Usage (everything is env-overridable):
#   ALGO=sac TASK_ID=0 \
#   SFT_DIR=/path/to/libero_sft_run \
#   STATS_PATH=/path/to/libero_spatial_stats.pkl \
#   ROLLOUT_DIR=/path/to/out/rft_sac_task0 \
#     bash run_rft_one_task.sh
# =============================================================================
set -euo pipefail

# ----------------------------------------------------------------------------
# 0. locate the repo (this file lives at <repo>/release/adaptm_libero_repro/rft/)
# ----------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"

# ----------------------------------------------------------------------------
# 1. conda env (LIBERO sim + sdpa attention). Skip with SKIP_CONDA=1.
# ----------------------------------------------------------------------------
CONDA_ENV="${CONDA_ENV:-libero-clean}"
if [[ "${SKIP_CONDA:-0}" != "1" && "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV}" ]]; then
  export ZSH_VERSION="${ZSH_VERSION:-}"   # some site profiles reference it under set -u
  set +u
  # shellcheck disable=SC1090
  source "${HOME}/.bashrc" 2>/dev/null || true
  conda activate "${CONDA_ENV}" || {
    echo "[run_rft] ERROR: could not 'conda activate ${CONDA_ENV}'." >&2
    echo "[run_rft]        Activate it yourself and re-run with SKIP_CONDA=1." >&2
    exit 1
  }
  set -u
fi

# ----------------------------------------------------------------------------
# 2. runtime env
# ----------------------------------------------------------------------------
export MUJOCO_GL="${MUJOCO_GL:-egl}"        # headless LIBERO/mujoco rendering
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY 2>/dev/null || true

# ----------------------------------------------------------------------------
# 3. arguments
# ----------------------------------------------------------------------------
ALGO="${ALGO:-sac}"                          # sac | ppo
case "${ALGO}" in
  sac) CFG_FLAG="--sac_config" ;;
  ppo) CFG_FLAG="--ppo_config" ;;
  *)   echo "[run_rft] ERROR: ALGO must be 'sac' or 'ppo' (got '${ALGO}')" >&2; exit 2 ;;
esac

TASK_ID="${TASK_ID:-0}"
if ! [[ "${TASK_ID}" =~ ^[0-9]$ ]]; then
  echo "[run_rft] ERROR: TASK_ID must be an integer 0..9 (got '${TASK_ID}')" >&2; exit 2
fi

SFT_DIR="${SFT_DIR:?need SFT_DIR (LIBERO SFT run dir containing args.json + ckpt)}"
SFT_CKPT="${SFT_CKPT:-${SFT_DIR}/ckpt_latest.pt}"
SFT_ARGS="${SFT_ARGS:-${SFT_DIR}/args.json}"
STATS_PATH="${STATS_PATH:?need STATS_PATH (libero_spatial_stats.pkl)}"
ROLLOUT_DIR="${ROLLOUT_DIR:?need ROLLOUT_DIR (output dir for shards/, shared/, logs)}"

QWEN_PATH="${QWEN_PATH:-/path/to/Code/ckpt_dir/Qwen3-VL-2B-Instruct}"
DINO_PATH="${DINO_PATH:-/path/to/Code/ckpt_dir/dinov2-small}"
LIBERO_SUITE="${LIBERO_SUITE:-libero_spatial}"

# ---- rollout / update sizing (defaults = quick run-through; raise for real runs)
ENV_NUM="${ENV_NUM:-2}"                      # parallel LIBERO envs in the actor
EP_STEPS="${EP_STEPS:-64}"                   # max env steps per episode
MAX_EPISODES="${MAX_EPISODES:-1000000}"      # actor runs until we kill it
ONLINE_UPDATES="${ONLINE_UPDATES:-60}"       # learner stops after this many updates
BATCH_SIZE="${BATCH_SIZE:-4}"                # learner per-device batch (chunks)
MIN_FILES="${MIN_FILES:-8}"                  # shards required before first update
STABLE_POLLS="${STABLE_POLLS:-1000000000}"   # effectively "never stop polling"
POLL_INTERVAL_STEPS="${POLL_INTERVAL_STEPS:-5}"
PUBLISH_INTERVAL="${PUBLISH_INTERVAL:-15}"   # learner updates between snapshot publishes
SNAPSHOT_INTERVAL="${SNAPSHOT_INTERVAL:-30}" # learner updates between versioned snapshots
LOG_INTERVAL="${LOG_INTERVAL:-5}"
RELOAD_INTERVAL_S="${RELOAD_INTERVAL_S:-15}" # actor min seconds between snapshot reloads
DISCOUNT="${DISCOUNT:-0.99}"
SEED="${SEED:-42}"

ACTOR_GPU="${ACTOR_GPU:-0}"
LEARNER_GPU="${LEARNER_GPU:-1}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"               # LIBERO envs run in libero-clean (no flash-attn)
WANDB_MODE="${WANDB_MODE:-offline}"
ACTOR_WARMUP_S="${ACTOR_WARMUP_S:-5}"        # head start so shards exist before learner polls

CFG="${RFT_CONFIG:-${REPO_ROOT}/rl/${ALGO}/configs/${ALGO}_config_libero.json}"

# ----------------------------------------------------------------------------
# 4. sanity checks (fail early, with a readable message)
# ----------------------------------------------------------------------------
for f in "${SFT_ARGS}" "${SFT_CKPT}" "${STATS_PATH}" "${CFG}"; do
  [[ -f "${f}" ]] || { echo "[run_rft] ERROR: missing file: ${f}" >&2; exit 3; }
done
for d in "${QWEN_PATH}" "${DINO_PATH}"; do
  [[ -d "${d}" ]] || { echo "[run_rft] ERROR: missing backbone dir: ${d}" >&2; exit 3; }
done

# Both RL agents (rl/{sac,ppo}/qwenvl_act_{sac,ppo}_agent.py) hard-construct the frozen
# base as QwenVLActSFTModel -- i.e. the CVAE head -- no matter what args.json says. A
# diffusion / flow-matching / normalizing-flow SFT dir would load with strict=False and
# silently give a wrong base policy, so refuse it here instead. The check is
# head_type != cvae, so it already covers every head added since.
# Set ALLOW_NON_CVAE_BASE=1 to override.
SFT_HEAD_TYPE="$(python - "${SFT_ARGS}" <<'PYEOF' 2>/dev/null || echo "unknown"
import json, sys
print(json.load(open(sys.argv[1])).get("head_type", "cvae"))
PYEOF
)"
if [[ "${SFT_HEAD_TYPE}" != "cvae" && "${SFT_HEAD_TYPE}" != "unknown" && "${ALLOW_NON_CVAE_BASE:-0}" != "1" ]]; then
  echo "[run_rft] ERROR: ${SFT_ARGS} has head_type='${SFT_HEAD_TYPE}', but the residual" >&2
  echo "[run_rft]        RL agents only build a CVAE base (QwenVLActSFTModel)." >&2
  echo "[run_rft]        Point SFT_DIR at a cvae_no_prior / cvae_prior run," >&2
  echo "[run_rft]        or set ALLOW_NON_CVAE_BASE=1 if you know what you are doing." >&2
  exit 3
fi

mkdir -p "${ROLLOUT_DIR}/shards" "${ROLLOUT_DIR}/shared"
LOG_DIR="${ROLLOUT_DIR}/launch_logs"; mkdir -p "${LOG_DIR}"

# ----------------------------------------------------------------------------
# 5. build the two commands
# ----------------------------------------------------------------------------
ACTOR_CMD=(
  python -m "rl.${ALGO}.${ALGO}_actor"
  --sft_args_path "${SFT_ARGS}"
  --sft_ckpt_path "${SFT_CKPT}"
  --qwen_path "${QWEN_PATH}"
  --dino_path "${DINO_PATH}"
  --stats_path "${STATS_PATH}"
  "${CFG_FLAG}" "${CFG}"
  --rollout_dir "${ROLLOUT_DIR}"
  --actor_id actor_0
  --env_type libero
  --libero_task_id "${TASK_ID}"
  --libero_suite "${LIBERO_SUITE}"
  --attn_implementation "${ATTN_IMPL}"
  --env_num "${ENV_NUM}"
  --max_rollout_episodes "${MAX_EPISODES}"
  --max_rollout_steps_per_episode "${EP_STEPS}"
  --reload_interval_s "${RELOAD_INTERVAL_S}"
  --discount "${DISCOUNT}"
  --seed "${SEED}"
  --local_rank 0
  --wandb_mode "${WANDB_MODE}"
  --wandb_dir "${ROLLOUT_DIR}/shared/wandb/actor"
)

LEARNER_CMD=(
  torchrun --standalone --nproc_per_node=1
  -m "rl.${ALGO}.${ALGO}_learner"
  --sft_args_path "${SFT_ARGS}"
  --sft_ckpt_path "${SFT_CKPT}"
  --qwen_path "${QWEN_PATH}"
  --dino_path "${DINO_PATH}"
  --stats_path "${STATS_PATH}"
  "${CFG_FLAG}" "${CFG}"
  --rollout_dir "${ROLLOUT_DIR}"
  --attn_implementation "${ATTN_IMPL}"
  --per_device_train_batch_size "${BATCH_SIZE}"
  --online_updates "${ONLINE_UPDATES}"
  --min_files_to_train "${MIN_FILES}"
  --stable_polls "${STABLE_POLLS}"
  --poll_interval_steps "${POLL_INTERVAL_STEPS}"
  --publish_interval "${PUBLISH_INTERVAL}"
  --snapshot_interval "${SNAPSHOT_INTERVAL}"
  --log_interval "${LOG_INTERVAL}"
  --seed "${SEED}"
  --wandb_mode "${WANDB_MODE}"
  --wandb_dir "${ROLLOUT_DIR}/shared/wandb/learner"
)

echo "=============================================================="
echo "[run_rft] $(date '+%F %T')"
echo "[run_rft] ALGO=${ALGO}  TASK_ID=${TASK_ID}  suite=${LIBERO_SUITE}"
echo "[run_rft] REPO_ROOT   = ${REPO_ROOT}"
echo "[run_rft] conda env   = ${CONDA_DEFAULT_ENV:-<none>}   MUJOCO_GL=${MUJOCO_GL}"
echo "[run_rft] SFT_ARGS    = ${SFT_ARGS}"
echo "[run_rft] SFT_CKPT    = ${SFT_CKPT}"
echo "[run_rft] STATS_PATH  = ${STATS_PATH}"
echo "[run_rft] CONFIG      = ${CFG}  (flag ${CFG_FLAG})"
echo "[run_rft] ROLLOUT_DIR = ${ROLLOUT_DIR}"
echo "[run_rft] GPUs        = actor:${ACTOR_GPU}  learner:${LEARNER_GPU}"
echo "[run_rft] sizing      = env_num=${ENV_NUM} ep_steps=${EP_STEPS} "\
"online_updates=${ONLINE_UPDATES} batch=${BATCH_SIZE} min_files=${MIN_FILES}"
echo "--------------------------------------------------------------"
echo "[run_rft] ACTOR   CUDA_VISIBLE_DEVICES=${ACTOR_GPU} $(printf '%q ' "${ACTOR_CMD[@]}")"
echo "--------------------------------------------------------------"
echo "[run_rft] LEARNER CUDA_VISIBLE_DEVICES=${LEARNER_GPU} $(printf '%q ' "${LEARNER_CMD[@]}")"
echo "=============================================================="

# ----------------------------------------------------------------------------
# 6. launch
# ----------------------------------------------------------------------------
ACTOR_PID=""
LEARNER_PID=""
cleanup() {
  local rc=$?
  if [[ -z "${LEARNER_PID}" && -z "${ACTOR_PID}" ]]; then return "${rc}"; fi
  echo "[run_rft] cleanup: stopping children (actor=${ACTOR_PID:-none} learner=${LEARNER_PID:-none})"
  [[ -n "${LEARNER_PID}" ]] && kill "${LEARNER_PID}" 2>/dev/null || true
  [[ -n "${ACTOR_PID}"   ]] && kill "${ACTOR_PID}"   2>/dev/null || true
  # give them a moment, then make sure the wrapped python/torchrun children are gone
  sleep 2 2>/dev/null || true
  [[ -n "${LEARNER_PID}" ]] && pkill -P "${LEARNER_PID}" 2>/dev/null || true
  [[ -n "${ACTOR_PID}"   ]] && pkill -P "${ACTOR_PID}"   2>/dev/null || true
  wait 2>/dev/null || true
  return "${rc}"
}
trap 'echo "[run_rft] interrupted -- killing children"; cleanup; exit 130' INT TERM
trap 'cleanup' EXIT

cd "${REPO_ROOT}"

# --- actor (LIBERO sim) ---
(
  CUDA_VISIBLE_DEVICES="${ACTOR_GPU}" "${ACTOR_CMD[@]}" 2>&1 | tee -a "${LOG_DIR}/actor.log"
) &
ACTOR_PID=$!
echo "[run_rft] actor pid=${ACTOR_PID}  log=${LOG_DIR}/actor.log"

sleep "${ACTOR_WARMUP_S}"

# --- learner ---
(
  CUDA_VISIBLE_DEVICES="${LEARNER_GPU}" "${LEARNER_CMD[@]}" 2>&1 | tee -a "${LOG_DIR}/learner.log"
) &
LEARNER_PID=$!
echo "[run_rft] learner pid=${LEARNER_PID}  log=${LOG_DIR}/learner.log"

# The learner is the job's clock: it returns after ONLINE_UPDATES updates.
LEARNER_RC=0
wait "${LEARNER_PID}" || LEARNER_RC=$?
LEARNER_PID=""
echo "[run_rft] learner exited (rc=${LEARNER_RC}); stopping actor."
kill "${ACTOR_PID}" 2>/dev/null || true
pkill -P "${ACTOR_PID}" 2>/dev/null || true
ACTOR_PID=""
wait 2>/dev/null || true

if [[ "${LEARNER_RC}" != "0" ]]; then
  # The actor is killed on purpose, so its exit code is meaningless -- but a
  # non-zero LEARNER exit is a real failure. No sentinel: the sweep must retry.
  echo "[run_rft] FAILED: learner exited ${LEARNER_RC} before completing ${ONLINE_UPDATES} updates."
  echo "[run_rft]         see ${LOG_DIR}/learner.log and ${LOG_DIR}/actor.log"
  trap - EXIT
  exit "${LEARNER_RC}"
fi

# sentinel used by run_rft_all_tasks.sh for skip-if-done
date '+%F %T' > "${ROLLOUT_DIR}/.rft_done"
echo "[run_rft] DONE ALGO=${ALGO} TASK_ID=${TASK_ID} (${ONLINE_UPDATES} learner updates)"
echo "[run_rft] snapshot: ${ROLLOUT_DIR}/shared/latest_rl_snapshot.pt"
echo "[run_rft] history : ${ROLLOUT_DIR}/shared/learner_update_snapshots/"
trap - EXIT
exit 0
