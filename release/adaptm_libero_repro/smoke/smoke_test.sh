#!/usr/bin/env bash
# =============================================================================
# ADAPT-M / LIBERO-Spatial reproduction -- END-TO-END SMOKE TEST
# =============================================================================
# Run this FIRST, before launching any real reproduction job. It exercises the
# whole pipeline at toy scale (minutes, not days) so that a broken path, a
# missing dataset, a wrong conda env or a missing flash-attn shows up in ~10
# minutes instead of 12 hours into a 40k-step run.
#
# Four steps, each printing PASS / FAIL. The script aborts on the FIRST failure
# with a non-zero exit code and tails the offending log.
#
#   [1] DATA   : data/prepare_libero_spatial.py  (validate layout + build stats pkl)
#   [2] SFT    : ~50 optimizer steps, 1 LIBERO task, batch 2, sdpa attention
#   [3] EVAL   : 2 closed-loop episodes with the checkpoint from [2]
#   [4] RFT    : ~20 residual-SAC learner updates on task 0, 1 env
#
# It deliberately contains NO pipeline logic of its own: every step shells out
# to the same release script a user uses for the real runs, so if the smoke
# test passes, those scripts are known-good.
#
# -----------------------------------------------------------------------------
# USAGE
# -----------------------------------------------------------------------------
#   conda activate libero-clean            # env with LIBERO + torch (no flash-attn needed)
#   export DATA_ROOT=/path/to/libero_spatial
#   bash release/adaptm_libero_repro/smoke/smoke_test.sh
#
# Quick single-step re-run after fixing something:
#   SMOKE_STEPS=3 bash .../smoke/smoke_test.sh
#
# GPUs: steps 1-3 need 1 GPU. Step 4 needs 2 (actor on GPU0, learner on GPU1).
#       With only 1 GPU visible, run  SMOKE_SKIP_RFT=1 ...  to stop after [3].
#
# -----------------------------------------------------------------------------
# ENVIRONMENT VARIABLES (all optional except DATA_ROOT)
# -----------------------------------------------------------------------------
#   DATA_ROOT     dir holding <task_name>_demo.hdf5 for LIBERO-Spatial   [required]
#   STATS_PATH    normalisation stats pkl        [default $DATA_ROOT/libero_spatial_stats.pkl]
#   QWEN_PATH     frozen Qwen3-VL-2B-Instruct    [default: repo default]
#   DINO_PATH     frozen dinov2-small            [default: repo default]
#   SMOKE_OUT     scratch dir for ckpt/logs/rollouts  [default ${TMPDIR:-/tmp}/adaptm_libero_smoke]
#   SMOKE_STEPS   comma list of steps to run, e.g. "1,2" or "4"  [default 1,2,3,4]
#   SMOKE_SKIP_RFT=1   shorthand for dropping step 4
#   SMOKE_HEAD    registry key from ../configs/heads.sh used for steps 2-4
#                 [default cvae_no_prior -- the cheapest valid Table-3 row].
#                 Any registered key works, e.g. SMOKE_HEAD=normalizing_flow.
#                 Step 4 (RFT) is SKIPPED for non-CVAE heads: the residual RL
#                 agents only build a CVAE base (see rft/README.md).
#   SMOKE_KEEP=1  do not wipe SMOKE_OUT before running
#   ATTN_IMPL     attention kernel for SFT       [default sdpa -- the whole point of the smoke test]
#   SMOKE_PREPARE_ARGS  extra args for step 1, e.g. "--task_ids 0 --allow_subset_stats"
#                       if your DATA_ROOT only holds a subset of the 10 tasks
#
# -----------------------------------------------------------------------------
# CONTRACT WITH THE RELEASE SCRIPTS  (env-var interface -- verified against the
# scripts themselves; if you rename a variable there, rename it HERE too)
# -----------------------------------------------------------------------------
#   train/sft_one_head.sh   <- HEAD (registry key) DATA_ROOT OUT_DIR STATS_PATH
#                              QWEN_PATH DINO_PATH TASK_SUBSET NPROC PER_DEVICE_BS
#                              GRAD_ACCUM MAX_STEPS SAVE_EVERY VAL_EVAL_EVERY
#                              METRICS_EVERY NUM_WORKERS ATTN_IMPL CONDA_ENV
#   eval/eval_one_head.sh   <- CKPT HEAD STATS_PATH QWEN_PATH DINO_PATH TASK_IDS
#                              N_EPISODES MAX_STEPS CHUNK_HORIZON OUT_JSON
#                              AUTO_CONDA GPU
#   rft/run_rft_one_task.sh <- ALGO TASK_ID SFT_DIR SFT_CKPT STATS_PATH QWEN_PATH
#                              DINO_PATH ROLLOUT_DIR ENV_NUM EP_STEPS
#                              ONLINE_UPDATES MIN_FILES BATCH_SIZE SKIP_CONDA
# Each script defaults anything it is not given and exits non-zero on failure.
# =============================================================================

set -euo pipefail

# --- locate the release tree (this file lives at <release>/smoke/smoke_test.sh) ---
SMOKE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_ROOT="$(cd "${SMOKE_DIR}/.." && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${RELEASE_ROOT}/../.." && pwd)}"

# Optional shared defaults written by the release (paths, conda env name).
# Sourced if present so the smoke test agrees with the real launchers.
if [[ -f "${RELEASE_ROOT}/env.sh" ]]; then
  # shellcheck disable=SC1091
  set +u; source "${RELEASE_ROOT}/env.sh"; set -u
fi

PREPARE_PY="${RELEASE_ROOT}/data/prepare_libero_spatial.py"
TRAIN_SH="${RELEASE_ROOT}/train/sft_one_head.sh"
EVAL_SH="${RELEASE_ROOT}/eval/eval_one_head.sh"
RFT_SH="${RELEASE_ROOT}/rft/run_rft_one_task.sh"

# --- knobs -------------------------------------------------------------------
DATA_ROOT="${DATA_ROOT:-}"
STATS_PATH="${STATS_PATH:-${DATA_ROOT}/libero_spatial_stats.pkl}"
QWEN_PATH="${QWEN_PATH:-/path/to/Code/ckpt_dir/Qwen3-VL-2B-Instruct}"
DINO_PATH="${DINO_PATH:-/path/to/Code/ckpt_dir/dinov2-small}"
SMOKE_OUT="${SMOKE_OUT:-${TMPDIR:-/tmp}/adaptm_libero_smoke}"
SMOKE_STEPS="${SMOKE_STEPS:-1,2,3,4}"
SMOKE_SKIP_RFT="${SMOKE_SKIP_RFT:-0}"
SMOKE_KEEP="${SMOKE_KEEP:-0}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
SMOKE_PREPARE_ARGS="${SMOKE_PREPARE_ARGS:-}"
SMOKE_HEAD="${SMOKE_HEAD:-cvae_no_prior}"   # registry key in ../configs/heads.sh
# What --head_type that key resolves to. Read from the SAME registry the launchers use, in a
# subshell so sourcing it cannot leak HEAD_* arrays into this script. Empty = registry not
# readable; step 4 then behaves as before (it runs, and run_rft_one_task.sh does the refusing).
SMOKE_HEAD_TYPE="$(bash -c 'source "$1"; head_spec "$2"' _ \
                   "${RELEASE_ROOT}/configs/heads.sh" "${SMOKE_HEAD}" 2>/dev/null \
                   | awk '{print $1}')"

# toy sizes -- these are the entire reason this runs in minutes
SMOKE_TRAIN_STEPS="${SMOKE_TRAIN_STEPS:-50}"
SMOKE_TRAIN_BS="${SMOKE_TRAIN_BS:-2}"
SMOKE_TASK="${SMOKE_TASK:-0}"          # LIBERO-Spatial task id used everywhere below
SMOKE_EVAL_EPISODES="${SMOKE_EVAL_EPISODES:-2}"
SMOKE_EVAL_MAXSTEPS="${SMOKE_EVAL_MAXSTEPS:-200}"
SMOKE_RFT_UPDATES="${SMOKE_RFT_UPDATES:-20}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY 2>/dev/null || true

LOG_DIR="${SMOKE_OUT}/logs"
SFT_DIR="${SMOKE_OUT}/sft_${SMOKE_HEAD}"
EVAL_JSON="${SMOKE_OUT}/eval_smoke.json"
ROLLOUT_DIR="${SMOKE_OUT}/rft_sac_task${SMOKE_TASK}"

# --- pretty printing ---------------------------------------------------------
C_OK=$'\033[32m'; C_BAD=$'\033[31m'; C_DIM=$'\033[2m'; C_OFF=$'\033[0m'
[[ -t 1 ]] || { C_OK=""; C_BAD=""; C_DIM=""; C_OFF=""; }
_t0_all=$(date +%s)

banner() { printf '\n%s\n== %s\n%s\n' "============================================================" "$*" "============================================================"; }
info()   { printf '%s[smoke]%s %s\n' "${C_DIM}" "${C_OFF}" "$*"; }

pass() { # pass <step-label> <seconds>
  printf '%s[PASS]%s %-28s (%ss)\n' "${C_OK}" "${C_OFF}" "$1" "$2"
}

fail() { # fail <step-label> <logfile> <message>
  local label="$1" log="$2" msg="$3"
  printf '%s[FAIL]%s %-28s -- %s\n' "${C_BAD}" "${C_OFF}" "${label}" "${msg}"
  if [[ -n "${log}" && -f "${log}" ]]; then
    printf '%s------ last 40 lines of %s ------%s\n' "${C_DIM}" "${log}" "${C_OFF}"
    tail -n 40 "${log}"
    printf '%s--------------------------------------------------%s\n' "${C_DIM}" "${C_OFF}"
  fi
  printf '\n%sSMOKE TEST FAILED at %s.%s Nothing further was run.\n' "${C_BAD}" "${label}" "${C_OFF}"
  exit 1
}

want_step() { [[ ",${SMOKE_STEPS}," == *",$1,"* ]]; }

# =============================================================================
# STEP 0 -- preflight (cheap checks, no GPU)
# =============================================================================
banner "STEP 0 / preflight"
_t0=$(date +%s)

[[ -n "${DATA_ROOT}" ]] || fail "0 preflight" "" "DATA_ROOT is not set. export DATA_ROOT=/path/to/libero_spatial"
[[ -d "${DATA_ROOT}" ]] || fail "0 preflight" "" "DATA_ROOT does not exist: ${DATA_ROOT}"

for f in "${PREPARE_PY}" "${TRAIN_SH}" "${EVAL_SH}" "${RFT_SH}"; do
  [[ -f "${f}" ]] || fail "0 preflight" "" "missing release script: ${f}"
done
[[ -d "${QWEN_PATH}" ]] || fail "0 preflight" "" "QWEN_PATH not found: ${QWEN_PATH}"
[[ -d "${DINO_PATH}" ]] || fail "0 preflight" "" "DINO_PATH not found: ${DINO_PATH}"

python -c "import torch, h5py" 2>/dev/null \
  || fail "0 preflight" "" "python cannot import torch+h5py -- wrong conda env? (expected e.g. 'libero-clean')"
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null \
  || fail "0 preflight" "" "torch.cuda.is_available() is False -- this smoke test needs a GPU (do not run on a login node)"
N_GPU=$(python -c "import torch;print(torch.cuda.device_count())" 2>/dev/null || echo 0)

if [[ "${SMOKE_SKIP_RFT}" == "1" ]]; then
  SMOKE_STEPS="$(echo ",${SMOKE_STEPS}," | sed 's/,4,/,/g; s/^,//; s/,$//')"
fi
if want_step 4 && [[ "${N_GPU}" -lt 2 ]]; then
  fail "0 preflight" "" "step 4 (RFT) needs 2 visible GPUs, found ${N_GPU}. Re-run with SMOKE_SKIP_RFT=1 to cover steps 1-3 only."
fi

if [[ "${SMOKE_KEEP}" != "1" ]]; then rm -rf "${SMOKE_OUT}"; fi
mkdir -p "${LOG_DIR}" "${SFT_DIR}" || fail "0 preflight" "" "cannot create SMOKE_OUT=${SMOKE_OUT}"

info "release root : ${RELEASE_ROOT}"
info "repo root    : ${REPO_ROOT}"
info "data root    : ${DATA_ROOT}"
info "stats path   : ${STATS_PATH}"
info "scratch out  : ${SMOKE_OUT}"
info "GPUs visible : ${N_GPU}     attn: ${ATTN_IMPL}     steps: ${SMOKE_STEPS}"
pass "0 preflight" "$(( $(date +%s) - _t0 ))"

# =============================================================================
# STEP 1 -- data check
# =============================================================================
if want_step 1; then
  banner "STEP 1 / data check + stats  (prepare_libero_spatial.py)"
  _t0=$(date +%s); LOG="${LOG_DIR}/01_data.log"
  info "log -> ${LOG}"
  # NOT --check_only: steps 2-4 all need ${STATS_PATH}, so this step must build it.
  # If your DATA_ROOT only holds a subset of the 10 tasks, pass e.g.
  #   SMOKE_PREPARE_ARGS="--task_ids ${SMOKE_TASK} --allow_subset_stats"
  # shellcheck disable=SC2086
  python "${PREPARE_PY}" \
      --data_root "${DATA_ROOT}" \
      --stats_path "${STATS_PATH}" \
      ${SMOKE_PREPARE_ARGS} > "${LOG}" 2>&1 \
    || fail "1 data check" "${LOG}" "prepare_libero_spatial.py returned non-zero"
  [[ -f "${STATS_PATH}" ]] \
    || fail "1 data check" "${LOG}" "stats pkl still missing after prepare: ${STATS_PATH}"
  pass "1 data check" "$(( $(date +%s) - _t0 ))"
fi

# =============================================================================
# STEP 2 -- tiny SFT  (~50 steps, 1 task, batch 2, sdpa)
# =============================================================================
if want_step 2; then
  banner "STEP 2 / tiny SFT  (head ${SMOKE_HEAD}, ${SMOKE_TRAIN_STEPS} steps, task ${SMOKE_TASK}, bs ${SMOKE_TRAIN_BS}, attn=${ATTN_IMPL})"
  _t0=$(date +%s); LOG="${LOG_DIR}/02_sft.log"
  info "log -> ${LOG}   ckpt dir -> ${SFT_DIR}"
  # Reuses the real training launcher; only the sizing knobs are shrunk.
  # HEAD=cvae_no_prior == the Table-3 "CVAE no prior" row, cheapest valid config.
  # NOTE: sft_one_head.sh takes HEAD (registry key) + OUT_DIR, not HEAD_TYPE/OUTPUT_DIR.
  HEAD="${SMOKE_HEAD}" \
  DATA_ROOT="${DATA_ROOT}" STATS_PATH="${STATS_PATH}" \
  QWEN_PATH="${QWEN_PATH}" DINO_PATH="${DINO_PATH}" \
  OUT_DIR="${SFT_DIR}" FORCE=1 \
  TASK_SUBSET="${SMOKE_TASK}" \
  NPROC=1 PER_DEVICE_BS="${SMOKE_TRAIN_BS}" GRAD_ACCUM=1 \
  MAX_STEPS="${SMOKE_TRAIN_STEPS}" SAVE_EVERY="${SMOKE_TRAIN_STEPS}" \
  VAL_EVAL_EVERY="${SMOKE_TRAIN_STEPS}" METRICS_EVERY="${SMOKE_TRAIN_STEPS}" \
  VAL_MAX_SAMPLES=32 \
  NUM_WORKERS=2 ATTN_IMPL="${ATTN_IMPL}" \
    bash "${TRAIN_SH}" > "${LOG}" 2>&1 \
    || fail "2 tiny SFT" "${LOG}" "sft_one_head.sh returned non-zero"

  # locate the produced checkpoint (ckpt_latest.pt, else newest ckpt_step_*.pt)
  SMOKE_CKPT="${SFT_DIR}/ckpt_latest.pt"
  if [[ ! -f "${SMOKE_CKPT}" ]]; then
    SMOKE_CKPT="$(ls -1t "${SFT_DIR}"/ckpt_step_*.pt 2>/dev/null | head -n1 || true)"
  fi
  [[ -n "${SMOKE_CKPT}" && -f "${SMOKE_CKPT}" ]] \
    || fail "2 tiny SFT" "${LOG}" "training finished but no checkpoint was written under ${SFT_DIR}"
  [[ -f "${SFT_DIR}/args.json" ]] \
    || fail "2 tiny SFT" "${LOG}" "missing ${SFT_DIR}/args.json (needed by eval + RFT)"
  info "checkpoint: ${SMOKE_CKPT} ($(du -h "${SMOKE_CKPT}" | cut -f1))"
  pass "2 tiny SFT" "$(( $(date +%s) - _t0 ))"
else
  SMOKE_CKPT="${SFT_CKPT:-${SFT_DIR}/ckpt_latest.pt}"
fi

# =============================================================================
# STEP 3 -- 2-episode closed-loop eval
# =============================================================================
if want_step 3; then
  banner "STEP 3 / eval  (${SMOKE_EVAL_EPISODES} episodes, task ${SMOKE_TASK})"
  _t0=$(date +%s); LOG="${LOG_DIR}/03_eval.log"
  [[ -f "${SMOKE_CKPT}" ]] \
    || fail "3 eval" "" "no checkpoint to evaluate: ${SMOKE_CKPT} (run step 2 first, or set SFT_CKPT=...)"
  info "log -> ${LOG}   results -> ${EVAL_JSON}"
  # NOTE: --stats_path is passed explicitly on purpose; the upstream eval default
  # points at a decommissioned filesystem.
  # NOTE: eval_one_head.sh takes HEAD (registry key) + OUT_JSON, not HEAD_TYPE/OUTPUT_JSON.
  # AUTO_CONDA=0: we are already in the sim env the smoke test told you to activate.
  CKPT="${SMOKE_CKPT}" HEAD="${SMOKE_HEAD}" \
  STATS_PATH="${STATS_PATH}" QWEN_PATH="${QWEN_PATH}" DINO_PATH="${DINO_PATH}" \
  TASK_IDS="${SMOKE_TASK}" AUTO_CONDA="${AUTO_CONDA:-0}" \
  N_EPISODES="${SMOKE_EVAL_EPISODES}" MAX_STEPS="${SMOKE_EVAL_MAXSTEPS}" \
  CHUNK_HORIZON=8 OUT_JSON="${EVAL_JSON}" \
    bash "${EVAL_SH}" > "${LOG}" 2>&1 \
    || fail "3 eval" "${LOG}" "eval_one_head.sh returned non-zero"
  [[ -f "${EVAL_JSON}" ]] \
    || fail "3 eval" "${LOG}" "eval finished but wrote no results json at ${EVAL_JSON}"
  python - "${EVAL_JSON}" <<'PY' || fail "3 eval" "${LOG}" "results json is malformed or contains no episodes"
import json, sys
d = json.load(open(sys.argv[1]))
s = json.dumps(d)
assert len(s) > 2, "empty results json"
print("[smoke] eval json keys:", list(d)[:8] if isinstance(d, dict) else type(d).__name__)
PY
  info "SR at 50 steps of training is expected to be ~0 -- this step only proves the"
  info "sim + checkpoint-loading + action-decoding path runs end to end."
  pass "3 eval" "$(( $(date +%s) - _t0 ))"
fi

# =============================================================================
# STEP 4 -- tiny residual RFT (SAC, 1 env, ~20 learner updates)
# =============================================================================
if want_step 4 && [[ -n "${SMOKE_HEAD_TYPE}" && "${SMOKE_HEAD_TYPE}" != "cvae" ]]; then
  # rl/{sac,ppo}/qwenvl_act_*_agent.py hard-construct the frozen base as QwenVLActSFTModel,
  # so rft/run_rft_one_task.sh refuses a non-CVAE SFT dir. That is correct, but it is not a
  # smoke-test failure: skip the step and say why instead of reporting a red RFT.
  banner "STEP 4 / RFT  -- SKIPPED (SMOKE_HEAD=${SMOKE_HEAD} is head_type=${SMOKE_HEAD_TYPE})"
  info "the residual RL agents only build a CVAE base (rl/{sac,ppo}/qwenvl_act_*_agent.py);"
  info "run_rft_one_task.sh refuses anything else. Re-run with the default"
  info "SMOKE_HEAD=cvae_no_prior to exercise step 4."
elif want_step 4; then
  banner "STEP 4 / RFT  (sac, task ${SMOKE_TASK}, 1 env, ${SMOKE_RFT_UPDATES} updates)"
  _t0=$(date +%s); LOG="${LOG_DIR}/04_rft.log"
  [[ -f "${SMOKE_CKPT}" ]] \
    || fail "4 RFT" "" "no checkpoint to fine-tune: ${SMOKE_CKPT} (run step 2 first)"
  info "log -> ${LOG}   rollouts -> ${ROLLOUT_DIR}"
  ALGO=sac TASK_ID="${SMOKE_TASK}" \
  SFT_DIR="${SFT_DIR}" SFT_CKPT="${SMOKE_CKPT}" \
  STATS_PATH="${STATS_PATH}" QWEN_PATH="${QWEN_PATH}" DINO_PATH="${DINO_PATH}" \
  ROLLOUT_DIR="${ROLLOUT_DIR}" SKIP_CONDA="${SKIP_CONDA:-1}" \
  ENV_NUM=1 EP_STEPS=32 \
  ONLINE_UPDATES="${SMOKE_RFT_UPDATES}" MIN_FILES=2 BATCH_SIZE=2 \
    bash "${RFT_SH}" > "${LOG}" 2>&1 \
    || fail "4 RFT" "${LOG}" "run_rft_one_task.sh returned non-zero"
  # actor must have produced rollout shards (shards/shard_actor_0_*.pkl)
  N_SHARDS=$(find "${ROLLOUT_DIR}/shards" -name 'shard_*.pkl' 2>/dev/null | wc -l)
  [[ "${N_SHARDS}" -gt 0 ]] \
    || fail "4 RFT" "${LOG}" "actor wrote no rollout shards under ${ROLLOUT_DIR} -- LIBERO env or actor failed to start"
  grep -qiE "update|critic_loss|actor_loss|step " "${LOG}" \
    || fail "4 RFT" "${LOG}" "learner produced no update log lines -- it never trained"
  info "rollout artefacts found: ${N_SHARDS}"
  pass "4 RFT" "$(( $(date +%s) - _t0 ))"
fi

# =============================================================================
banner "SMOKE TEST COMPLETE"
printf '%sAll requested steps passed%s (%ss total).\n' "${C_OK}" "${C_OFF}" "$(( $(date +%s) - _t0_all ))"
printf 'Artefacts kept in: %s\n' "${SMOKE_OUT}"
printf '\nNext: launch the real Table-3 runs, e.g.\n'
printf '  DATA_ROOT=%s OUT_ROOT=<runs> MAX_STEPS=40000 bash %s\n' \
       "${DATA_ROOT}" "${RELEASE_ROOT}/train/sft_all_heads.sh"
exit 0
