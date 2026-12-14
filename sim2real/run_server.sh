#!/usr/bin/env bash
# =============================================================================
# ADAPT-M sim2real -- ACTION SERVER LAUNCHER  (runs on the GPU host)
# =============================================================================
# Starts `python -m sim2real.action_server`: a single-threaded ZMQ REP server
# that owns the ADAPT-M checkpoint and answers one observation (jpeg frames +
# raw joint state) with one DENORMALIZED action chunk, msgpack on the wire.
# The robot host talks to it through sim2real/piper_client.py (run_client.sh).
#
# This file is a LAUNCHER ONLY -- it holds no policy logic. It resolves a task
# registry key into the instruction string the checkpoint was trained on,
# cross-checks the request against the checkpoint's own args.json, refuses to
# start when a path is wrong, and prints the exact command it runs.
#
# -----------------------------------------------------------------------------
# USAGE
# -----------------------------------------------------------------------------
#   CKPT=/runs/adaptm_handover_mic/ckpt_best.pt \
#   VLM_PATH=/path/to/InternVL2-8B \
#   INTERNVL_CODE=/path/to/InternVL/internvl_chat \
#   DINO_PATH=$REPO/ckpts/dinov2-small \
#   STATS_PATH=/data/robotwin_d405/dataset_stats.pkl \
#   TASK=task_3_handover_mic \
#     bash sim2real/run_server.sh
#
#   # a Qwen3-VL-2B checkpoint instead:
#   VLM_BACKBONE=qwen3vl VLM_PATH=$REPO/ckpts/Qwen3-VL-2B-Instruct ... bash sim2real/run_server.sh
#
#   bash sim2real/configs/tasks.sh          # list the registered task keys
#   DRY_RUN=1 ... bash sim2real/run_server.sh   # print the command, run nothing
#
# When the server prints that it is listening, prove the wire from any host
# WITHOUT powering the robot:
#   python -m sim2real.test_client --server_address tcp://<this-host>:5600
#
# -----------------------------------------------------------------------------
# ENV VARS
# -----------------------------------------------------------------------------
#   CKPT          (required) .pt written by sft/train_sft.py (payload with
#                            "trainable_state", e.g. ckpt_best.pt). Its sibling
#                            args.json is REQUIRED: sim2real/adaptm_policy.py
#                            rebuilds the head topology from it.
#   VLM_PATH      (required) frozen VLM backbone dir: InternVL2-8B by default,
#                            Qwen3-VL-2B-Instruct with VLM_BACKBONE=qwen3vl.
#                            QWEN_PATH is accepted as a deprecated alias.
#   VLM_BACKBONE  internvl8b | qwen3vl                      (default internvl8b)
#                 must match args.json's vlm_backbone when it records one.
#   INTERNVL_CODE internvl8b: the InternVL repo's internvl_chat/ dir, prepended
#                 to PYTHONPATH (the InternVL modeling code is not vendored).
#                 Unset = PYTHONPATH must already provide `internvl`.
#   DINO_PATH     (required) frozen dinov2-small dir
#   STATS_PATH    (required) normalization stats pkl this ckpt was TRAINED with.
#                            Mismatched stats denormalize into wrong physical
#                            units and the arm moves confidently to the wrong
#                            place -- there is no runtime check for this.
#   TASK          registry key from configs/tasks.sh. Required unless
#                 INSTRUCTION is set. Resolves instruction / task_id / cameras.
#   INSTRUCTION   literal instruction string; when set it overrides the registry
#                 text (the registry is still used for the banner cross-checks).
#   TASK_ID       task-embedding index                      (default 0, see below)
#   HOST          bind address                              (default 0.0.0.0)
#   PORT          ZMQ REP port                              (default 5600)
#   GPU           CUDA device index, forwarded as --gpu     (default 0)
#   ATTN_IMPL     attention kernel                          (default sdpa; the
#                 deploy default, no flash-attn required)
#   DETERMINISTIC 1 = prior mean, 0 = sample the latent     (default 1)
#                 CVAE heads only -- diffusion / flowmatch / nf sample on every
#                 call whatever this says (adaptm_policy.py warns when it is a
#                 no-op). Give test_client.py --expect_deterministic 0, or let
#                 its -1 auto default read head_type back off the wire.
#   CLIP_ACTION   1 = clip to the training action envelope  (default 1)
#   RENDER_WIDTH  optional: resize incoming frames to this before inference.
#   RENDER_HEIGHT Both must be set together; unset = frames used as received.
#   CONDA_ENV     conda env to activate                     (default adaptm; the
#                 internvl8b backbone needs an env whose transformers version the
#                 InternVL modeling code supports, see models/backbones/internvl.py)
#   AUTO_CONDA    1 = activate CONDA_ENV, 0 = leave the shell alone (default 1)
#   PYTHON_BIN    interpreter                               (default python)
#   REPO_ROOT     ADAPT-M repo root  (default: the parent of sim2real/)
#   TASKS_SH      task registry file (default: <this dir>/configs/tasks.sh)
#   ARGS_JSON     training args.json to cross-check against (default: the one
#                 next to CKPT -- which is also the one adaptm_policy.py loads,
#                 so pointing this elsewhere only changes the CHECKS, not the run)
#   LOG           if set, stdout+stderr are also teed to this file
#   DRY_RUN       1 = print the resolved command and exit    (default 0)
#
# Extra arguments are forwarded verbatim to action_server.py and, because
# argparse keeps the LAST occurrence, act as overrides:
#   bash sim2real/run_server.sh --deterministic 0
#
# -----------------------------------------------------------------------------
# TASK_ID -- the quiet failure mode
# -----------------------------------------------------------------------------
# task_id indexes the model's task-embedding table, whose size is args.json's
# num_tasks (sft/train_sft.py --num_tasks). For a per-task checkpoint
# (num_tasks == 1) the only correct value is 0, whatever id configs/tasks.sh
# lists. When the checkpoint was trained with --task_dirs, ids were remapped to
# 0..N-1 in THAT list's order, so this script reads task_dirs back out of
# args.json and uses the position of TASK in it. Everything it derives is
# printed; nothing is guessed silently.
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"          # <repo>/sim2real
REPO_ROOT="${REPO_ROOT:-$(cd "${HERE}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"

die() { echo "[error] $*" >&2; exit 2; }

# ------------------------------------------------------------- task registry
# configs/tasks.sh is the single source of truth for "task key -> instruction,
# task_id, view_mode, cameras". It is a sourced library, so `set -u` is relaxed
# around it exactly as eval/eval_one_head.sh does for configs/heads.sh.
TASKS_SH="${TASKS_SH:-${HERE}/configs/tasks.sh}"
if [[ -f "${TASKS_SH}" ]]; then
  # shellcheck disable=SC1090
  set +u; source "${TASKS_SH}"; set -u
else
  echo "[warn] task registry not found: ${TASKS_SH}" >&2
  echo "[warn]   TASK= cannot be resolved; pass INSTRUCTION='...' instead." >&2
fi

# ---------------------------------------------------------------- arguments
: "${CKPT:?set CKPT=/path/to/ckpt_best.pt (checkpoint written by sft/train_sft.py)}"
if [[ -n "${QWEN_PATH:-}" ]]; then
  [[ -z "${VLM_PATH:-}" || "${VLM_PATH}" == "${QWEN_PATH}" ]] \
    || die "VLM_PATH and its deprecated alias QWEN_PATH disagree; set VLM_PATH only"
  echo "[warn] QWEN_PATH is deprecated; use VLM_PATH" >&2
  VLM_PATH="${VLM_PATH:-${QWEN_PATH}}"
fi
: "${VLM_PATH:?set VLM_PATH=/path/to/InternVL2-8B (frozen VLM backbone dir; Qwen3-VL-2B-Instruct with VLM_BACKBONE=qwen3vl)}"
VLM_BACKBONE="${VLM_BACKBONE:-internvl8b}"
[[ "${VLM_BACKBONE}" == "internvl8b" || "${VLM_BACKBONE}" == "qwen3vl" ]] \
  || die "VLM_BACKBONE must be internvl8b or qwen3vl (got '${VLM_BACKBONE}')"
: "${DINO_PATH:?set DINO_PATH=/path/to/dinov2-small (frozen image encoder dir)}"
: "${STATS_PATH:?set STATS_PATH=/path/to/stats.pkl -- the stats this ckpt was TRAINED with}"

TASK="${TASK:-}"
INSTRUCTION="${INSTRUCTION:-}"
REG_TASK_ID=""
REG_VIEW_MODE=""
REG_CAMERAS=""

if [[ -n "${TASK}" ]]; then
  declare -F task_exists >/dev/null 2>&1 \
    || die "TASK='${TASK}' was given but ${TASKS_SH} could not be sourced."
  if ! task_exists "${TASK}"; then
    {
      echo "[error] unknown TASK='${TASK}'. Registered keys:"
      task_keys | sed 's/^/          /'
      echo "        (or bypass the registry with INSTRUCTION='...')"
    } >&2
    exit 2
  fi
  REG_TASK_ID="$(task_id "${TASK}")"
  REG_VIEW_MODE="$(task_view_mode "${TASK}")"
  REG_CAMERAS="$(task_cameras "${TASK}")"
  if [[ -z "${INSTRUCTION}" ]]; then
    INSTRUCTION="$(task_instruction "${TASK}")"
  else
    echo "[info] INSTRUCTION set explicitly -- ignoring the registry text for TASK=${TASK}"
  fi
fi

[[ -n "${INSTRUCTION}" ]] \
  || die "set TASK=<registry key from configs/tasks.sh> or INSTRUCTION='<literal text>'"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-5600}"
GPU="${GPU:-0}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
DETERMINISTIC="${DETERMINISTIC:-1}"
CLIP_ACTION="${CLIP_ACTION:-1}"
CONDA_ENV="${CONDA_ENV:-adaptm}"          # README.md section 2: `conda create -n adaptm`
DRY_RUN="${DRY_RUN:-0}"

# Was TASK_ID chosen by the caller, or are we free to derive it from args.json?
TASK_ID_EXPLICIT=0
[[ -n "${TASK_ID:-}" ]] && TASK_ID_EXPLICIT=1
TASK_ID="${TASK_ID:-0}"

[[ "${DETERMINISTIC}" == "0" || "${DETERMINISTIC}" == "1" ]] \
  || die "DETERMINISTIC must be 0 or 1 (got '${DETERMINISTIC}')"
[[ "${CLIP_ACTION}" == "0" || "${CLIP_ACTION}" == "1" ]] \
  || die "CLIP_ACTION must be 0 or 1 (got '${CLIP_ACTION}')"
[[ "${TASK_ID}" =~ ^[0-9]+$ ]] || die "TASK_ID must be a non-negative integer (got '${TASK_ID}')"
[[ "${PORT}" =~ ^[0-9]+$ ]]    || die "PORT must be an integer (got '${PORT}')"
[[ "${GPU}" =~ ^[0-9]+$ ]]     || die "GPU must be a single CUDA device index (got '${GPU}')"

RENDER_ARGS=()
RENDER_DESC="native (frames used as received)"
if [[ -n "${RENDER_WIDTH:-}" || -n "${RENDER_HEIGHT:-}" ]]; then
  [[ -n "${RENDER_WIDTH:-}" && -n "${RENDER_HEIGHT:-}" ]] \
    || die "set RENDER_WIDTH and RENDER_HEIGHT together, or neither"
  RENDER_ARGS=(--render_width "${RENDER_WIDTH}" --render_height "${RENDER_HEIGHT}")
  RENDER_DESC="${RENDER_WIDTH}x${RENDER_HEIGHT}"
fi

# ------------------------------------------------------------ path validation
[[ -f "${CKPT}" ]]       || die "CKPT not found: ${CKPT}"
[[ -f "${STATS_PATH}" ]] || die "STATS_PATH not found: ${STATS_PATH}"
[[ -d "${VLM_PATH}" ]]   || die "VLM_PATH is not a directory: ${VLM_PATH}"
if [[ -n "${INTERNVL_CODE:-}" ]]; then
  [[ -d "${INTERNVL_CODE}/internvl" ]] \
    || die "INTERNVL_CODE must be the InternVL repo's internvl_chat/ dir (no internvl/ in ${INTERNVL_CODE})"
fi
[[ -d "${DINO_PATH}" ]]  || die "DINO_PATH is not a directory: ${DINO_PATH}"
[[ -f "${HERE}/action_server.py" ]] || die "missing ${HERE}/action_server.py"

# adaptm_policy.py defaults args_path to <ckpt dir>/args.json and needs the FULL
# training arg set to rebuild the head (a missing/wrong prior_mode loads into a
# randomly initialized prior under strict=False and produces silent garbage).
ARGS_JSON="${ARGS_JSON:-$(dirname "${CKPT}")/args.json}"
[[ -f "${ARGS_JSON}" ]] || die \
  "missing ${ARGS_JSON} -- sim2real/adaptm_policy.py rebuilds the model from the
        training args.json sitting next to the checkpoint. Copy it there."

# ----------------------------------------------------------------- conda env
if [[ "${AUTO_CONDA:-1}" == "1" && "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV}" ]]; then
  export ZSH_VERSION="${ZSH_VERSION:-}"   # some site profiles reference it under `set -u`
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

# ------------------------------------------------- checkpoint cross-checks
# Read back what the checkpoint was actually trained as. The server rebuilds the
# model from args.json itself; this block only refuses inconsistent launches and
# fills in TASK_ID when the caller did not pin it. Nothing it derives is silent
# -- every value it chooses is printed with the reason.
CKPT_INFO="$("${PYTHON_BIN}" - "${ARGS_JSON}" "${TASK}" <<'PYEOF' 2>/dev/null || true
import json, sys
a = json.load(open(sys.argv[1]))
task = sys.argv[2]


def g(k):
    v = a.get(k, None)
    return "?" if v in (None, "") else str(v)


# --task_dirs remaps task ids to contiguous 0..N-1 in the order of that list
# (sft/train_sft.py --task_dirs help text), so the position in it IS the task_id.
idx = "?"
dirs = a.get("task_dirs") or ""
names = [s.strip() for s in dirs.split(",") if s.strip()]
if task and task in names:
    idx = str(names.index(task))
print(g("head_type"), g("view_mode"), g("dataset"), g("num_tasks"),
      g("chunk_size"), g("action_dim"), g("state_dim"), idx, len(names),
      g("vlm_backbone"))
PYEOF
)"
CKPT_HEAD_TYPE="?"; CKPT_VIEW_MODE="?"; CKPT_DATASET="?"; CKPT_NUM_TASKS="?"
CKPT_CHUNK="?"; CKPT_ADIM="?"; CKPT_SDIM="?"; CKPT_TASK_IDX="?"; CKPT_N_TASK_DIRS="0"
CKPT_VLM_BACKBONE="?"
if [[ -n "${CKPT_INFO}" ]]; then
  read -r CKPT_HEAD_TYPE CKPT_VIEW_MODE CKPT_DATASET CKPT_NUM_TASKS \
          CKPT_CHUNK CKPT_ADIM CKPT_SDIM CKPT_TASK_IDX CKPT_N_TASK_DIRS \
          CKPT_VLM_BACKBONE <<<"${CKPT_INFO}"
else
  echo "[warn] could not parse ${ARGS_JSON} with '${PYTHON_BIN}' -- skipping the" >&2
  echo "[warn]   task_id / view_mode cross-checks. The server still reads it itself." >&2
fi

# task_id: derive from the checkpoint when the caller did not pin it.
if [[ "${TASK_ID_EXPLICIT}" == "0" ]]; then
  if [[ "${CKPT_NUM_TASKS}" == "1" ]]; then
    TASK_ID=0
    echo "[info] args.json has num_tasks=1 (per-task checkpoint) -> TASK_ID=0"
  elif [[ "${CKPT_TASK_IDX}" != "?" ]]; then
    TASK_ID="${CKPT_TASK_IDX}"
    echo "[info] TASK='${TASK}' is entry ${CKPT_TASK_IDX} of args.json task_dirs -> TASK_ID=${TASK_ID}"
  elif [[ "${CKPT_NUM_TASKS}" =~ ^[0-9]+$ ]] && (( CKPT_NUM_TASKS > 1 )); then
    echo "[warn] MULTI-task checkpoint (num_tasks=${CKPT_NUM_TASKS}): TASK_ID falls back to 0."
    if [[ -n "${TASK}" ]]; then
      echo "[warn]   TASK='${TASK}' is not listed in args.json task_dirs, so its position there"
      echo "[warn]   could not be used. configs/tasks.sh lists task_id=${REG_TASK_ID}, but that"
      echo "[warn]   ordering only holds for a checkpoint trained with that exact task ordering."
    fi
    echo "[warn]   Set TASK_ID=<n> explicitly if 0 is wrong -- a wrong task embedding is silent."
  fi
elif [[ -n "${REG_TASK_ID}" && "${REG_TASK_ID}" != "${TASK_ID}" ]]; then
  echo "[info] TASK_ID=${TASK_ID} set explicitly (configs/tasks.sh lists ${REG_TASK_ID} for '${TASK}')"
fi

if [[ "${CKPT_NUM_TASKS}" =~ ^[0-9]+$ ]] && (( TASK_ID >= CKPT_NUM_TASKS )); then
  die "TASK_ID=${TASK_ID} is out of range: args.json has num_tasks=${CKPT_NUM_TASKS}
        (valid ids are 0..$((CKPT_NUM_TASKS - 1)))."
fi

# The backbone is part of the checkpoint: the head's input projection and its
# conditioning were trained against one VLM. adaptm_policy.py refuses a mismatch
# too; failing here saves loading the backbone first.
if [[ "${CKPT_VLM_BACKBONE}" != "?" && "${CKPT_VLM_BACKBONE}" != "${VLM_BACKBONE}" ]]; then
  die "args.json has vlm_backbone=${CKPT_VLM_BACKBONE} but VLM_BACKBONE=${VLM_BACKBONE}.
        Set VLM_BACKBONE=${CKPT_VLM_BACKBONE} and the matching VLM_PATH."
fi

# The camera COUNT and ORDER are positional and unverifiable at runtime: a
# 3view checkpoint fed 2 frames, or head/hand swapped, fails silently.
if [[ -n "${REG_VIEW_MODE}" && "${CKPT_VIEW_MODE}" != "?" && "${REG_VIEW_MODE}" != "${CKPT_VIEW_MODE}" ]]; then
  echo "[warn] view_mode mismatch: configs/tasks.sh says '${REG_VIEW_MODE}' for TASK=${TASK},"
  echo "[warn]   args.json says '${CKPT_VIEW_MODE}'. The CHECKPOINT wins -- the server derives"
  echo "[warn]   camera_names from args.json. Check your rig against the list it logs at startup."
fi

# ----------------------------------------------------------------- runtime env
# NOTE: CUDA_VISIBLE_DEVICES is deliberately NOT exported here. action_server.py
# sets it from --gpu before importing torch; masking the devices twice would make
# --gpu index into an already-masked list and open the wrong device.
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
if [[ -n "${INTERNVL_CODE:-}" ]]; then
  export PYTHONPATH="${INTERNVL_CODE}:${PYTHONPATH}"
fi
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY 2>/dev/null || true

# pyzmq + msgpack are the wire; they are not in the drop's requirements.txt.
# TODO: add `pyzmq` and `msgpack` to requirements.txt (verified
# absent 2026-07) so this check cannot fail on a correctly-installed env.
if ! "${PYTHON_BIN}" -c "import zmq, msgpack" 2>/dev/null; then
  MSG="'${PYTHON_BIN}' cannot import zmq + msgpack (env '${CONDA_DEFAULT_ENV:-<none>}'). pip install pyzmq msgpack"
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[warn] ${MSG}" >&2
  else
    die "${MSG}"
  fi
fi

# ------------------------------------------------------------------- command
CMD=(
  "${PYTHON_BIN}" -m sim2real.action_server
  --ckpt "${CKPT}"
  --vlm_backbone "${VLM_BACKBONE}"
  --vlm_path "${VLM_PATH}"
  --dino_path "${DINO_PATH}"
  --stats_path "${STATS_PATH}"
  --instruction "${INSTRUCTION}"
  --task_id "${TASK_ID}"
  --host "${HOST}"
  --port "${PORT}"
  --gpu "${GPU}"
  --attn_implementation "${ATTN_IMPL}"
  --deterministic "${DETERMINISTIC}"
  --clip_action "${CLIP_ACTION}"
  ${RENDER_ARGS[@]+"${RENDER_ARGS[@]}"}
  "$@"
)

cat <<EOF
==============================================================
[server] $(date '+%F %T')
[server] repo root   = ${REPO_ROOT}
[server] ckpt        = ${CKPT}
[server] args.json   = ${ARGS_JSON}
[server]               head_type=${CKPT_HEAD_TYPE} view_mode=${CKPT_VIEW_MODE} dataset=${CKPT_DATASET}
[server]               num_tasks=${CKPT_NUM_TASKS} chunk_size=${CKPT_CHUNK} action_dim=${CKPT_ADIM} state_dim=${CKPT_SDIM}
[server] stats       = ${STATS_PATH}
[server] vlm         = ${VLM_BACKBONE}  ${VLM_PATH}   (args.json: ${CKPT_VLM_BACKBONE})
[server] internvl    = ${INTERNVL_CODE:-<PYTHONPATH as is>}
[server] dino        = ${DINO_PATH}
[server] task        = ${TASK:-<none, INSTRUCTION given directly>}
[server] instruction = ${INSTRUCTION}
[server] task_id     = ${TASK_ID}
[server] cameras     = ${REG_CAMERAS:-<no registry entry>}   (configs/tasks.sh -- ORDER IS POSITIONAL)
[server]               the authoritative list is derived from args.json: read the server's own
[server]               startup log, and give the client the SAME list in the SAME order.
[server] bind        = tcp://${HOST}:${PORT}    gpu=${GPU}    attn=${ATTN_IMPL}
[server] sampling    = deterministic=${DETERMINISTIC}  clip_action=${CLIP_ACTION}
[server] render      = ${RENDER_DESC}
[server] conda env   = ${CONDA_DEFAULT_ENV:-<none>}
--------------------------------------------------------------
[server] $(printf '%q ' "${CMD[@]}")
==============================================================
EOF

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[server] DRY_RUN=1 -- command printed above, nothing launched."
  exit 0
fi

echo "[server] next: python -m sim2real.test_client --server_address tcp://<this-host>:${PORT}"
cd "${REPO_ROOT}"
if [[ -n "${LOG:-}" ]]; then
  mkdir -p "$(dirname "${LOG}")"
  echo "[server] log -> ${LOG}"
  "${CMD[@]}" 2>&1 | tee "${LOG}"
else
  exec "${CMD[@]}"
fi
