#!/usr/bin/env bash
# =============================================================================
# ADAPT-M sim2real -- PIPER CLIENT LAUNCHER  (runs on the ROBOT host)
# =============================================================================
# Starts `python -m sim2real.piper_client`: reads the RealSense cameras and the
# AgileX Piper joint state, asks the action server (run_server.sh) for an action
# chunk, converts it from RoboTwin units (radians, gripper 0..1) into Piper
# control units (0.001 deg ticks, raw gripper counts) and drives the arms.
#
# THIS SCRIPT MOVES A ROBOT. Read the safety block below before DRY_RUN=0.
#
# -----------------------------------------------------------------------------
# SAFETY -- how DRY_RUN works HERE
# -----------------------------------------------------------------------------
# Every other launcher in this drop uses DRY_RUN=1 to mean "print the command,
# run nothing". Here DRY_RUN is the ROBOT safety switch and defaults to 1:
#
#   DRY_RUN=1  (default) -> passes --dry_run: the loop runs for real (server
#                           round-trip, unit conversion, safety limiters) and
#                           prints every command, but NOTHING is sent to an arm.
#                           Frames come from piper_client.py's synthetic source
#                           unless you add DRY_RUN_SENSORS=hardware, which reads
#                           the real cameras and joint feedback -- still no motion.
#   DRY_RUN=0            -> LIVE. The arms move on the first server reply.
#                           Refused unless ARMS and the CAN name(s) for the arms
#                           you are driving are set EXPLICITLY -- defaults are
#                           never good enough to move hardware with.
#   PRINT_ONLY=1         -> print the resolved command and exit (this is the
#                           "DRY_RUN=1" of the other launchers).
#
# -----------------------------------------------------------------------------
# USAGE  (walk the ladder; do not skip a rung)
# -----------------------------------------------------------------------------
#   # 1. wire only, no robot, no cameras -- run this first, on any host:
#   python -m sim2real.test_client --server_address tcp://<gpu-host>:5600
#
#   # 2. dry run ON THE ROBOT HOST: real cameras, real joint feedback, real unit
#   #    conversion, no motion. DRY_RUN_SENSORS=hardware is what makes it real --
#   #    the client's own default is synthetic frames, which needs no hardware.
#   SERVER_ADDRESS=tcp://<gpu-host>:5600 STATS_PATH=/data/stats.pkl \
#   CAMERA_NAMES=head_camera,left_hand_camera,right_hand_camera CAMERA_SERIALS=<h>,<l>,<r> \
#   DRY_RUN_SENSORS=hardware MAX_STEPS=5 \
#     bash sim2real/run_client.sh
#
#   # 3. first live run: E-stop in hand, slow, short, and RECORDED
#   DRY_RUN=0 ARMS=left LEFT_CAN=can_left \
#   SERVER_ADDRESS=tcp://<gpu-host>:5600 STATS_PATH=/data/stats.pkl \
#   CAMERA_NAMES=head_camera,left_hand_camera,right_hand_camera CAMERA_SERIALS=<h>,<l>,<r> \
#   SPEED=15 MAX_STEPS=20 RECORD_DIR=/data/rollouts/run1 \
#     bash sim2real/run_client.sh
#
# -----------------------------------------------------------------------------
# ENV VARS
# -----------------------------------------------------------------------------
#   SERVER_ADDRESS  (required) tcp://<gpu-host>:<port> of run_server.sh
#   STATS_PATH      (required) the SAME stats pkl the server was launched with.
#                              INIT_POSE=stats reads qjoint_mean from it.
#   ARMS            left | right | both                      (default both)
#                   With ARMS=left the model action's [0:7] slice drives the left
#                   arm and the right arm is NOT commanded at all (an idle arm is
#                   never zero-padded -- all-zero is a real, and wrong, pose).
#                   A 7-dim policy requires exactly one arm; the client enforces it.
#   LEFT_CAN        CAN interface of the left arm            (default can_left)
#   RIGHT_CAN       CAN interface of the right arm           (default can_right)
#                   BOTH are always forwarded, whatever ARMS says: a 14-dim policy
#                   needs a 14-dim observation, so the arm that is not driven is
#                   still opened READ-ONLY to read its half of the joint state. It
#                   is never enabled and never commanded. Only the CAN name(s) of
#                   the arms that will MOVE are required to be explicit (below).
#   CAMERA_NAMES    the policy's camera_names, IN ORDER, comma separated (the
#                   list the server logs at startup and derives from args.json:
#                   1view -> head_camera;
#                   3view -> head_camera,left_hand_camera,right_hand_camera).
#                   Unset = piper_client.py's own default (head_camera alone),
#                   which is only right for a 1view policy. The client verifies
#                   this list against the server's reply before commanding.
#   CAMERA_SERIALS  one RealSense serial per camera, SAME ORDER as CAMERA_NAMES.
#                   Unset = whatever order the client's device enumeration gives,
#                   which is NOT stable across reboots. Pin it.
#   MAX_GRIPPER     gripper raw full-open count              (default 70000)
#   CHUNK_HORIZON   actions executed per server call         (default 1)
#   HZ              playback rate when CHUNK_HORIZON > 1     (default 5)
#   SPEED           Piper JointCtrl speed, percent 1..100    (default 30)
#   MAX_JOINT_DELTA per-step joint rate limit, radians       (default 0.35;
#                   0 turns the limiter OFF, it does not mean "do not move")
#   INIT_POSE       none | stats | zero                      (default stats)
#   MAX_STEPS       0 = unlimited                            (default 0)
#   RECORD_DIR      if set: one MP4 per camera + trajectory.jsonl, flushed each
#                   step, so an aborted rollout keeps everything up to the abort.
#   DRY_RUN         1 = --dry_run (no motion), 0 = LIVE      (default 1)
#   DRY_RUN_SENSORS synthetic | hardware; DRY_RUN=1 only. Unset = the client's
#                   own default (synthetic: no pyrealsense2/piper_sdk needed, so
#                   it proves the wire and the conversion, NOT your rig).
#   PRINT_ONLY      1 = print the command and exit           (default 0)
#   PYTHON_BIN      interpreter                              (default python)
#   REPO_ROOT       ADAPT-M repo root (default: the parent of sim2real/)
#
# Extra arguments are forwarded verbatim to piper_client.py and, because argparse
# keeps the LAST occurrence, act as overrides:
#   bash sim2real/run_client.sh --chunk_horizon 4
#
# -----------------------------------------------------------------------------
# WHERE THE DEFAULTS COME FROM (all rig-specific -- re-derive for your robot)
# -----------------------------------------------------------------------------
#   MAX_GRIPPER=70000  = PIPER_GRIPPER_MAX_CONTROL_YOUR_ROBOT in
#                        sim2real/robotwin_piper_utils.py (the AgileX stack uses
#                        80000 = PIPER_GRIPPER_MAX_AGX). It must match the stack
#                        the TRAINING data was recorded with, not the one you
#                        happen to be running: it is the scale factor between the
#                        model's normalized [0,1] gripper and raw counts.
#   MAX_JOINT_DELTA=0.35 rad = piper_client.py's own default rate limit.
#   SPEED=30, HZ=5     = piper_client.py's own defaults.
#   can_left/can_right = placeholder names only. TODO: put YOUR
#                        CAN interface names here (`ip link` / the piper_sdk
#                        bring-up script). If the wrong arm moves first, LEFT_CAN
#                        and RIGHT_CAN are swapped.
#   CAMERA_SERIALS     = intentionally empty. TODO: fill in your
#                        RealSense serials in the policy's camera order.
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"          # <repo>/sim2real
REPO_ROOT="${REPO_ROOT:-$(cd "${HERE}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"

die() { echo "[error] $*" >&2; exit 2; }

# Record which safety-critical variables the caller set EXPLICITLY, before any
# default is applied. Going live on a defaulted CAN name is how the wrong arm
# moves, so the live gate below requires these to be non-empty in the caller's
# environment -- not merely defaulted here.
ARMS_EXPLICIT=0;      [[ -n "${ARMS:-}" ]]      && ARMS_EXPLICIT=1
LEFT_CAN_EXPLICIT=0;  [[ -n "${LEFT_CAN:-}" ]]  && LEFT_CAN_EXPLICIT=1
RIGHT_CAN_EXPLICIT=0; [[ -n "${RIGHT_CAN:-}" ]] && RIGHT_CAN_EXPLICIT=1

# ---------------------------------------------------------------- arguments
: "${SERVER_ADDRESS:?set SERVER_ADDRESS=tcp://<gpu-host>:5600 (the run_server.sh endpoint)}"
: "${STATS_PATH:?set STATS_PATH=/path/to/stats.pkl -- the SAME pkl the server was launched with}"

ARMS="${ARMS:-both}"
LEFT_CAN="${LEFT_CAN:-can_left}"
RIGHT_CAN="${RIGHT_CAN:-can_right}"
CAMERA_NAMES="${CAMERA_NAMES:-}"
CAMERA_SERIALS="${CAMERA_SERIALS:-}"
MAX_GRIPPER="${MAX_GRIPPER:-70000}"
CHUNK_HORIZON="${CHUNK_HORIZON:-1}"
HZ="${HZ:-5}"
SPEED="${SPEED:-30}"
MAX_JOINT_DELTA="${MAX_JOINT_DELTA:-0.35}"
INIT_POSE="${INIT_POSE:-stats}"
MAX_STEPS="${MAX_STEPS:-0}"
RECORD_DIR="${RECORD_DIR:-}"
DRY_RUN="${DRY_RUN:-1}"
DRY_RUN_SENSORS="${DRY_RUN_SENSORS:-}"
PRINT_ONLY="${PRINT_ONLY:-0}"

case "${ARMS}" in
  left|right|both) ;;
  *) die "ARMS must be left|right|both (got '${ARMS}')" ;;
esac
case "${INIT_POSE}" in
  none|stats|zero) ;;
  *) die "INIT_POSE must be none|stats|zero (got '${INIT_POSE}')" ;;
esac
case "${DRY_RUN_SENSORS}" in
  ""|synthetic|hardware) ;;
  *) die "DRY_RUN_SENSORS must be synthetic|hardware (got '${DRY_RUN_SENSORS}')" ;;
esac
if [[ -n "${DRY_RUN_SENSORS}" && "${DRY_RUN}" == "0" ]]; then
  die "DRY_RUN_SENSORS only applies to a dry run; it is meaningless with DRY_RUN=0."
fi
[[ "${DRY_RUN}" == "0" || "${DRY_RUN}" == "1" ]] || die "DRY_RUN must be 0 or 1 (got '${DRY_RUN}')"
[[ "${MAX_GRIPPER}"   =~ ^[0-9]+$ ]] || die "MAX_GRIPPER must be a positive integer (got '${MAX_GRIPPER}')"
[[ "${CHUNK_HORIZON}" =~ ^[0-9]+$ && "${CHUNK_HORIZON}" != "0" ]] \
  || die "CHUNK_HORIZON must be an integer >= 1 (got '${CHUNK_HORIZON}')"
[[ "${MAX_STEPS}"     =~ ^[0-9]+$ ]] || die "MAX_STEPS must be an integer >= 0 (0 = unlimited, got '${MAX_STEPS}')"
[[ "${SPEED}"         =~ ^[0-9]+$ ]] && (( SPEED >= 1 && SPEED <= 100 )) \
  || die "SPEED is the Piper joint-speed percentage, 1..100 (got '${SPEED}')"
[[ "${HZ}"              =~ ^[0-9]+([.][0-9]+)?$ ]] || die "HZ must be a positive number (got '${HZ}')"
[[ "${MAX_JOINT_DELTA}" =~ ^[0-9]+([.][0-9]+)?$ ]] \
  || die "MAX_JOINT_DELTA must be a non-negative number of radians (got '${MAX_JOINT_DELTA}')"

[[ -f "${STATS_PATH}" ]] || die "STATS_PATH not found: ${STATS_PATH}"
[[ -f "${HERE}/piper_client.py" ]] || die "missing ${HERE}/piper_client.py"

# ----------------------------------------------------------- the live gate
# Checked before anything else that can fail, so "you did not say which arm"
# can never be masked by an unrelated error.
if [[ "${DRY_RUN}" == "0" ]]; then
  (( ARMS_EXPLICIT )) || die \
    "refusing to run LIVE with a defaulted ARMS. Set ARMS=left|right|both explicitly."
  if [[ "${ARMS}" == "left" || "${ARMS}" == "both" ]]; then
    (( LEFT_CAN_EXPLICIT )) || die \
      "refusing to drive the LEFT arm on the default CAN name '${LEFT_CAN}'. Set LEFT_CAN=<your interface>."
  fi
  if [[ "${ARMS}" == "right" || "${ARMS}" == "both" ]]; then
    (( RIGHT_CAN_EXPLICIT )) || die \
      "refusing to drive the RIGHT arm on the default CAN name '${RIGHT_CAN}'. Set RIGHT_CAN=<your interface>."
  fi
fi

# CAMERA_NAMES and CAMERA_SERIALS are paired positionally: serial[k] is the
# camera that feeds the policy's camera_names[k]. A length mismatch is always a
# configuration error, so refuse it here instead of letting one list truncate.
N_NAMES=0
N_SERIALS=0
if [[ -n "${CAMERA_NAMES}" ]]; then
  IFS=',' read -ra _CAM_NAME_ARR <<<"${CAMERA_NAMES}"; N_NAMES=${#_CAM_NAME_ARR[@]}
fi
if [[ -n "${CAMERA_SERIALS}" ]]; then
  IFS=',' read -ra _CAM_SER_ARR <<<"${CAMERA_SERIALS}"; N_SERIALS=${#_CAM_SER_ARR[@]}
fi
if (( N_NAMES > 0 && N_SERIALS > 0 && N_NAMES != N_SERIALS )); then
  die "CAMERA_NAMES has ${N_NAMES} entries but CAMERA_SERIALS has ${N_SERIALS};
        they are matched position by position, so they must be the same length."
fi

# ----------------------------------------------------------- loud warnings
if [[ -z "${CAMERA_NAMES}" ]]; then
  echo "[warn] CAMERA_NAMES is empty: piper_client.py falls back to its own default"
  echo "[warn]   (head_camera alone), which is correct ONLY for a 1view policy. The client"
  echo "[warn]   checks the list against the server's reply, so a wrong list fails loudly --"
  echo "[warn]   but set it from the server's startup log and save yourself the round trip."
fi
if [[ -z "${CAMERA_SERIALS}" ]]; then
  echo "[warn] CAMERA_SERIALS is empty: camera ORDER is whatever device enumeration returns."
  echo "[warn]   Camera order is positional -- a head/hand or left/right swap does not error,"
  echo "[warn]   it just makes the policy drive the wrong thing. Pin the serials."
fi
if [[ "${MAX_JOINT_DELTA}" =~ ^0+([.]0+)?$ ]]; then
  echo "[warn] MAX_JOINT_DELTA=${MAX_JOINT_DELTA} DISABLES the per-step rate limiter"
  echo "[warn]   (piper_client.py reads 0 as 'off'). It does NOT mean 'do not move'."
fi
if [[ "${INIT_POSE}" == "zero" ]]; then
  echo "[warn] INIT_POSE=zero moves the arms to the all-zero pose, which is OUTSIDE the"
  echo "[warn]   training distribution. 'stats' (the qjoint_mean pose from ${STATS_PATH##*/})"
  echo "[warn]   is the in-distribution start."
fi
if [[ "${DRY_RUN}" == "0" && -z "${RECORD_DIR}" ]]; then
  echo "[warn] RECORD_DIR is unset: this live rollout will leave no MP4s and no trajectory.jsonl."
  echo "[warn]   Without them a failed run cannot be split into 'the policy asked for something"
  echo "[warn]   bad' vs 'the safety layer changed what we sent'. Record every live run."
fi
if [[ "${DRY_RUN}" == "0" && "${CHUNK_HORIZON}" != "1" ]]; then
  echo "[warn] CHUNK_HORIZON=${CHUNK_HORIZON} executes ${CHUNK_HORIZON} steps open-loop between"
  echo "[warn]   observations. Keep it at 1 until a full clean run at 1 exists."
fi

# ------------------------------------------------------------- dependencies
# PRINT_ONLY=1 only assembles a command line, so a missing import is reported
# but not fatal there; anything that will actually run must have them.
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
dep_problem() { if [[ "${PRINT_ONLY}" == "1" ]]; then echo "[warn] $*" >&2; else die "$*"; fi; }

# TODO: pyzmq/msgpack are not listed in the drop's requirements.txt
# (verified absent 2026-07). Add them, plus pyrealsense2 + piper_sdk for the
# robot host, or ship a separate sim2real/requirements-robot.txt.
# cv2 belongs in this list: piper_client.py imports it at MODULE scope (JPEG encode +
# the MP4 writers), unlike pyrealsense2/piper_sdk which it imports lazily.
"${PYTHON_BIN}" -c "import zmq, msgpack, numpy, cv2" 2>/dev/null \
  || dep_problem "'${PYTHON_BIN}' cannot import zmq + msgpack + numpy + cv2. pip install pyzmq msgpack numpy opencv-python"

# pyrealsense2 / piper_sdk are imported lazily by piper_client.py, so a dry run
# works without them -- but then it exercises strictly less than it looks like.
HW_MISSING=()
"${PYTHON_BIN}" -c "import pyrealsense2" 2>/dev/null || HW_MISSING+=(pyrealsense2)
"${PYTHON_BIN}" -c "import piper_sdk"    2>/dev/null || HW_MISSING+=(piper_sdk)
if (( ${#HW_MISSING[@]} > 0 )); then
  if [[ "${DRY_RUN}" == "0" ]]; then
    dep_problem "a LIVE run needs ${HW_MISSING[*]}, and '${PYTHON_BIN}' cannot import them."
  elif [[ "${DRY_RUN_SENSORS}" == "hardware" ]]; then
    dep_problem "DRY_RUN_SENSORS=hardware reads the real cameras and joint feedback, but
        '${PYTHON_BIN}' cannot import ${HW_MISSING[*]}."
  else
    echo "[warn] not importable here: ${HW_MISSING[*]} -- so this dry run runs on synthetic" >&2
    echo "[warn]   frames. It proves the wire and the unit conversion, NOT your rig." >&2
  fi
fi

# ------------------------------------------------------------------- command
CMD=(
  "${PYTHON_BIN}" -m sim2real.piper_client
  --server_address "${SERVER_ADDRESS}"
  --stats_path "${STATS_PATH}"
  --arms "${ARMS}"
  --max_gripper "${MAX_GRIPPER}"
  --chunk_horizon "${CHUNK_HORIZON}"
  --hz "${HZ}"
  --speed "${SPEED}"
  --max_joint_delta "${MAX_JOINT_DELTA}"
  --init_pose "${INIT_POSE}"
  --max_steps "${MAX_STEPS}"
)
# BOTH CAN names are always passed, even for ARMS=left. A 14-dim policy needs a
# 14-dim observation, so piper_client.py OPENS the un-driven arm read-only to read
# its half of the state (build_arms(): needed = ["left","right"] whenever
# state_dim == 14). It never enables or commands it -- an idle arm is not
# zero-padded -- but it does need the right bus name to read it, and omitting the
# name here would leave that arm on argparse's placeholder default.
CMD+=(--left_can "${LEFT_CAN}" --right_can "${RIGHT_CAN}")
[[ -n "${CAMERA_NAMES}" ]]   && CMD+=(--camera_names "${CAMERA_NAMES}")
[[ -n "${CAMERA_SERIALS}" ]] && CMD+=(--camera_serials "${CAMERA_SERIALS}")
[[ -n "${RECORD_DIR}" ]]     && CMD+=(--record_dir "${RECORD_DIR}")
if [[ "${DRY_RUN}" == "1" ]]; then
  CMD+=(--dry_run)
  if [[ -n "${DRY_RUN_SENSORS}" ]]; then CMD+=(--dry_run_sensors "${DRY_RUN_SENSORS}"); fi
fi
CMD+=("$@")

case "${ARMS}" in
  left)  MOVES="the LEFT arm";  CANS="left=${LEFT_CAN} right=${RIGHT_CAN} (right read-only)"
         IDLE="the RIGHT arm is never enabled and never commanded (not zero-padded); it is still
           opened READ-ONLY on ${RIGHT_CAN} when the policy's state is 14-dim" ;;
  right) MOVES="the RIGHT arm"; CANS="right=${RIGHT_CAN} left=${LEFT_CAN} (left read-only)"
         IDLE="the LEFT arm is never enabled and never commanded (not zero-padded); it is still
           opened READ-ONLY on ${LEFT_CAN} when the policy's state is 14-dim" ;;
  both)  MOVES="BOTH arms";     CANS="left=${LEFT_CAN} right=${RIGHT_CAN}"; IDLE="" ;;
esac

if [[ "${DRY_RUN}" == "1" ]]; then
  MODE_DESC="DRY RUN, no motion   sensors=${DRY_RUN_SENSORS:-synthetic (piper_client.py default)}"
else
  MODE_DESC="LIVE, ${MOVES} will move"
fi

cat <<EOF
==============================================================
[client] $(date '+%F %T')
[client] mode          = ${MODE_DESC}
[client] server        = ${SERVER_ADDRESS}
[client] stats         = ${STATS_PATH}
[client] arms          = ${ARMS}   (${CANS})
[client] camera names  = ${CAMERA_NAMES:-<piper_client.py default: head_camera>}   (ORDER IS POSITIONAL)
[client] camera serials= ${CAMERA_SERIALS:-<enumeration order -- NOT pinned>}   (SAME ORDER AS ABOVE)
[client] pacing        = chunk_horizon=${CHUNK_HORIZON}  hz=${HZ}  speed=${SPEED}%  max_steps=${MAX_STEPS}
[client] safety        = max_joint_delta=${MAX_JOINT_DELTA} rad  max_gripper=${MAX_GRIPPER}  init_pose=${INIT_POSE}
[client] recording     = ${RECORD_DIR:-<off>}
--------------------------------------------------------------
[client] $(printf '%q ' "${CMD[@]}")
==============================================================
EOF

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[client] DRY RUN -- no arm is commanded. Converted Piper commands are printed only."
  echo "[client] Set DRY_RUN=0 to move ${MOVES}."
else
  echo "[client] *** LIVE: ${MOVES} (${CANS}) WILL MOVE on the first server reply. ***"
  echo "[client] *** Workspace clear, E-stop in hand. Ctrl-C stops the loop. ***"
fi
if [[ -n "${IDLE}" ]]; then echo "[client] ${IDLE}"; fi

if [[ "${PRINT_ONLY}" == "1" ]]; then
  echo "[client] PRINT_ONLY=1 -- command printed above, nothing launched."
  exit 0
fi

cd "${REPO_ROOT}"
exec "${CMD[@]}"
