#!/usr/bin/env bash
# ============================================================================
# ADAPT-M / sim2real -- REAL-ROBOT TASK REGISTRY
# ============================================================================
# Single source of truth mapping a task KEY -> the four things a real-robot
# deployment needs before it can send a single command:
#
#   TASK_INSTRUCTION[key]  the instruction the VLM is conditioned on (verbatim)
#   TASK_ID[key]           index into the model's task-embedding table
#   TASK_VIEW_MODE[key]    1view | 3view
#   TASK_CAMERAS[key]      comma list of camera names, IN POLICY ORDER
#   TASK_DESC[key]         human-readable description
#
# HOW TO USE
#   source sim2real/configs/tasks.sh
#   task_keys                            # -> default (TASK_SPEC) key order
#   task_keys_all                        # -> every registered key, sorted
#   task_exists move_can_pot && ...      # -> 0/1 exit status
#   task_instruction move_can_pot        # -> the training instruction string
#   task_id          move_can_pot        # -> task-embedding index (see WARNING)
#   task_view_mode   move_can_pot        # -> 1view
#   task_cameras     move_can_pot        # -> head_camera
#   task_desc        move_can_pot
#   view_mode_cameras 3view              # -> view_mode -> camera list, directly
#
# HOW TO ADD / REMOVE A TASK  (one-line edit, by design)
#   Add:    one `_register_task <key> <task_id> <view_mode> "<instruction>" "<desc>"`
#           line below. TASK_CAMERAS is derived from <view_mode>, never typed.
#   Remove: delete (or comment out) that one line.
#   Default order is controlled by TASK_ORDER (also one line).
#
# WHERE THE DATA COMES FROM (code-verified 2026-07; do not edit by hand)
#   instructions   datasets/dataset_multitask.py :: D405_TASK_INSTRUCTIONS
#                  -- copied VERBATIM, character for character. Paraphrasing an
#                  instruction changes the VLM conditioning and therefore the
#                  policy; it is not a cosmetic edit.
#   task ids       datasets/dataset_multitask.py :: TASK_SPEC
#   camera names   sft/train_sft.py (the `camera_names = ...` block, the ONLY
#                  place camera identity and ORDER are defined). Mirrored once,
#                  in view_mode_cameras() below.
#   view modes     datasets/dataset_multitask.py :: PKL_NAME_{1,3}VIEW --
#                  which pkl exists for a task dir is what bounds its view mode.
#
# The LIBERO branch of that same train_sft.py block (agentview / eye_in_hand) is
# deliberately NOT registered here: this folder deploys to physical PiPER arms,
# and there is no LIBERO hardware.
# ============================================================================
#
# ############################################################################
# # WARNING -- task_id is a property of the CHECKPOINT, not of the task.      #
# ############################################################################
# The ids below are the indices of datasets/dataset_multitask.py::TASK_SPEC,
# i.e. they are correct ONLY for a MULTI-TASK checkpoint trained over exactly
# that 5-entry ordering (train_sft.py default: --num_tasks 5, no --task_dirs).
#
#   * For a PER-TASK checkpoint (`num_tasks == 1` in the checkpoint's args.json)
#     the correct task_id is ALWAYS 0, whatever this table says. A per-task
#     model has a one-entry embedding table; any other id is out of range or
#     silently wrong.
#   * If the checkpoint was trained with `--task_dirs a,b,c`, train_sft.py
#     remaps task_id to a contiguous 0..N-1 following THAT list's order (see
#     RoboTwin5TaskDataset.__init__, the `spec = [(i, td, td) ...]` branch).
#     This table cannot know that order. Read args.json.
#
# The checkpoint's args.json is authoritative for `num_tasks`, `task_dirs` and
# `view_mode`; this registry is the training-DATA side of the same facts and is
# meant for launcher defaults and for cross-checking. When the two disagree,
# args.json wins and the run should be stopped, not patched.
#
# ############################################################################
# # WARNING -- the instruction below is the --clean_prompt 1 instruction.     #
# ############################################################################
# sft/train_sft.py declares `--clean_prompt` with default 0. With clean_prompt=0
# the dataset feeds the VLM `ts["query"]` -- the long scoring/rating template
# baked into each task's pkl -- and NOT the short sentence registered here (see
# RoboTwin5TaskDataset.__getitem__). Deploying a clean_prompt=0 checkpoint with
# these short instructions conditions the backbone on text it never saw during
# training, and the failure is silent: the action head still emits a plausible
# chunk.
#   With the default InternVL2-8B backbone (`--internvl_prompt robotwin`), the
#   server builds the RoboTwin rating template itself from this instruction and
#   the current joint state, so the short instruction below is what it needs.
#   TODO (qwen3vl, or --internvl_prompt verbatim): if you deploy a checkpoint
#   trained with `--clean_prompt 0`,
#   pass the exact `ts["query"]` string from that task's pkl via
#   run_server.sh's INSTRUCTION= (which overrides TASK=), or re-train with
#   `--clean_prompt 1`. The pkl query template is data, not code, so it cannot
#   be registered in this file.
# ============================================================================

# NOTE: this file is a SOURCED LIBRARY, so it deliberately does NOT
# `set -euo pipefail` (that would leak shell options into whatever sourced it).
# Every executable script in this folder does set them.
#
# Guard against double-sourcing (associative arrays are not re-declarable
# cleanly under `set -u` in some bash builds).
if [[ -n "${ADAPTM_TASKS_SH_LOADED:-}" ]]; then
  return 0 2>/dev/null || exit 0
fi
ADAPTM_TASKS_SH_LOADED=1

if [[ -z "${BASH_VERSION:-}" ]]; then
  echo "[tasks.sh] ERROR: must be sourced from bash (associative arrays)." >&2
  return 1 2>/dev/null || exit 1
fi
if (( ${BASH_VERSINFO[0]} < 4 )); then
  echo "[tasks.sh] ERROR: bash >= 4 required (found ${BASH_VERSION})." >&2
  return 1 2>/dev/null || exit 1
fi

# ---------------------------------------------------------------------------
# Declare the five registry maps.
#
# The map name TASK_ID collides with run_server.sh's TASK_ID environment
# variable, and the array names are fixed by the sim2real contract, so the
# collision is handled here rather than renamed away:
#   * TASK_ID already an associative array  -> nothing to do (re-source).
#   * TASK_ID an exported scalar (the run_server.sh case) -> bash converts it
#     in place and keeps the old value at key "0"; `${TASK_ID}` still reads it
#     back, and "0" is not a valid task key, so lookups are unaffected. Every
#     accessor and every key listing below goes through TASK_INSTRUCTION, so a
#     stray TASK_ID[0] can never appear as a task.
#   * TASK_ID an INDEXED array -> `declare -gA` hard-fails ("cannot convert
#     indexed to associative array") and would abort the caller's `set -e`
#     under a confusing message. Refuse loudly instead.
# ---------------------------------------------------------------------------
_tasks_declare_map() {
  local name="${1:-}" decl flags
  if decl="$(declare -p "${name}" 2>/dev/null)"; then
    flags="${decl#declare -}"
    flags="${flags%% *}"
    if [[ "${flags}" == *a* ]]; then
      echo "[tasks.sh] ERROR: shell variable '${name}' already exists as an indexed array;" >&2
      echo "[tasks.sh]        it cannot be converted to the registry map of the same name." >&2
      echo "[tasks.sh]        Unset it (or rename your variable) before sourcing tasks.sh." >&2
      return 1
    fi
  fi
  declare -gA "${name}"
}

_tasks_declare_map TASK_INSTRUCTION || return 1 2>/dev/null || exit 1
_tasks_declare_map TASK_ID          || return 1 2>/dev/null || exit 1
_tasks_declare_map TASK_VIEW_MODE   || return 1 2>/dev/null || exit 1
_tasks_declare_map TASK_CAMERAS     || return 1 2>/dev/null || exit 1
_tasks_declare_map TASK_DESC        || return 1 2>/dev/null || exit 1

# ---------------------------------------------------------------------------
# view_mode_cameras <view_mode> -- echo the comma-separated camera names for a
# view mode, IN THE ORDER THE POLICY EXPECTS THEM.
#
# Mirrors sft/train_sft.py's `camera_names` block exactly. The order is
# positional and cannot be recovered at runtime: the action head stacks the
# per-camera ResNet features in this order, so swapping two cameras produces a
# confidently wrong action chunk and no error anywhere. Every consumer (server
# camera-key resolution, client capture order) must use this order.
# ---------------------------------------------------------------------------
view_mode_cameras() {
  case "${1:-}" in
    1view) printf '%s' "head_camera" ;;
    3view) printf '%s' "head_camera,left_hand_camera,right_hand_camera" ;;
    *)
      echo "[tasks.sh] ERROR: unknown view_mode '${1:-}' (expected 1view|3view)." >&2
      return 1
      ;;
  esac
}

# _register_task <key> <task_id> <view_mode> <instruction> [desc]
# One row of the registry. TASK_CAMERAS is DERIVED from <view_mode> so the
# camera list can never drift out of sync with view_mode_cameras().
_register_task() {
  if (( $# < 4 )); then
    echo "[tasks.sh] ERROR: _register_task needs <key> <task_id> <view_mode> <instruction> [desc]" >&2
    return 1
  fi
  local key="$1" tid="$2" vm="$3" instr="$4" desc="${5:-}"
  local cams
  cams="$(view_mode_cameras "${vm}")" || return 1
  TASK_INSTRUCTION[${key}]="${instr}"
  TASK_ID[${key}]="${tid}"
  TASK_VIEW_MODE[${key}]="${vm}"
  TASK_CAMERAS[${key}]="${cams}"
  TASK_DESC[${key}]="${desc}"
}

# ---------------------------------------------------------------------------
# THE DEFAULT 5-TASK ROBOTWIN LAYOUT (datasets/dataset_multitask.py::TASK_SPEC)
#
# The task_id column is TASK_SPEC's first field. Note that it is NOT the number
# in the directory name: task_7_place_phone_stand has task_id 1, and there is no
# task dir numbered 8. The directory prefix is the upstream RoboTwin task index;
# the task_id is the position in TASK_SPEC. Getting these two confused points the
# task embedding at another task and is not detectable at runtime.
#
# view_mode: the D405 dirs ship BOTH a 1view and a 3view pkl
# (PKL_NAME_1VIEW / PKL_NAME_3VIEW), so view mode is a training choice, not a
# task property. The value registered here is train_sft.py's own default
# (--view_mode 1view). Override per checkpoint from its args.json.
# ---------------------------------------------------------------------------

_register_task task_0_beat_block_hammer 0 1view \
  "Grab the hammer and hit the block." \
  "TASK_SPEC row 0. Pick up the hammer and strike the block."

_register_task task_7_place_phone_stand 1 1view \
  "Move the flat phone onto the small plastic phone stand." \
  "TASK_SPEC row 1. Pick-and-place of a flat phone onto a stand."

_register_task task_4_move_can_pot 2 1view \
  "Grab the cylindrical sauce can and move it beside the kitchen pot for boiling and cooking." \
  "TASK_SPEC row 2. Pick-and-place of a sauce can next to a pot."

_register_task task_9_stack_bowls_two 3 1view \
  "Pick the blue bowl, then stack the small bowl with brown edge on it." \
  "TASK_SPEC row 3. Two-bowl stack; two sequential grasps."

_register_task task_3_handover_mic 4 1view \
  "Use one arm to pick up the metal head microphone and give it to the other." \
  "TASK_SPEC row 4. BIMANUAL: the instruction itself specifies an arm-to-arm handover, so both arms must be enabled on the client."

# ---------------------------------------------------------------------------
# THE REMAINING D405 TASK DIRS
#
# These are in ALL_D405_TASK_DIRS and have an instruction in
# D405_TASK_INSTRUCTIONS, but they are NOT in TASK_SPEC, so the default 5-task
# ordering assigns them no id at all. Registered with task_id 0, which is the
# correct value for the only well-defined case: a per-task checkpoint
# (num_tasks == 1), or a --task_dirs run that lists this task first.
#   TODO: if you train a multi-task checkpoint that includes any of
#   these, replace the 0 below with the position of the task in your
#   `--task_dirs` list (train_sft.py remaps ids to 0..N-1 in that order).
# ---------------------------------------------------------------------------

_register_task task_1_blocks_ranking_rgb 0 1view \
  "Position red block first, green block second, and blue block third in a row from left to right." \
  "[not in the default 5-task ordering] Three-block ordering task; long horizon."

_register_task task_2_handover_block 0 1view \
  "Take the red block and move it to the pad." \
  "[not in the default 5-task ordering] Move a red block onto a pad."

_register_task task_5_pick_dual_bottles 0 1view \
  "Pick the red-capped bottle in one arm and the bottle with rounded neck in the other." \
  "[not in the default 5-task ordering] BIMANUAL: the instruction assigns one bottle to each arm."

_register_task task_6_place_empty_cup 0 1view \
  "Use an arm to drop the blue rounded-bottom cup on the round coaster with light streaks." \
  "[not in the default 5-task ordering] Place a cup on a coaster."

# Every task above is a RoboTwin SIMULATION task. That is the whole point: the
# policy is trained in sim and run zero-shot on the real arm, so there is no
# real-robot training data anywhere in this release and no task here is backed by
# real-robot recordings.

# Deterministic iteration order for anything that sweeps tasks: the five
# TASK_SPEC rows, in TASK_SPEC order (so index i of this list == task_id i for a
# default multi-task checkpoint). Keys listed here MUST exist in the registry.
# One-line edit to reorder/extend.
TASK_ORDER=(
  task_0_beat_block_hammer
  task_7_place_phone_stand
  task_4_move_can_pot
  task_9_stack_bowls_two
  task_3_handover_mic
)

# --------------------------- accessor helpers ------------------------------

# Convenience spellings accepted everywhere a key is taken. The CANONICAL keys
# are the dataset DIRECTORY names above (what `--task_dirs` takes and what
# D405_TASK_INSTRUCTIONS is keyed by); these aliases are the TASK_SPEC short
# names plus the obvious directory-suffix spellings, so a user typing the
# short form does not hit "unknown task".
declare -gA TASK_ALIASES=(
  [beat_block_hammer]=task_0_beat_block_hammer
  [blocks_ranking_rgb]=task_1_blocks_ranking_rgb
  [handover_block]=task_2_handover_block
  [handover_mic]=task_3_handover_mic
  [move_can_pot]=task_4_move_can_pot
  [pick_dual_bottles]=task_5_pick_dual_bottles
  [place_empty_cup]=task_6_place_empty_cup
  [place_phone_stand]=task_7_place_phone_stand
  [stack_bowls_two]=task_9_stack_bowls_two
)

# task_canon <key> -- echo the canonical registry key for <key> (identity if none).
task_canon() {
  local k="${1:-}"
  printf '%s' "${TASK_ALIASES[${k}]:-${k}}"
}

# task_keys -- echo the ordered list of default (TASK_SPEC) tasks.
task_keys() { printf '%s\n' "${TASK_ORDER[@]}"; }

# task_keys_all -- echo every registered key, sorted.
task_keys_all() { printf '%s\n' "${!TASK_INSTRUCTION[@]}" | sort; }

# task_exists <key> -- exit 0 if the key (or an alias of it) is registered.
task_exists() { local k; k="$(task_canon "${1:-}")"; [[ -n "${TASK_INSTRUCTION[${k}]+x}" ]]; }

# _task_unknown <key> -- shared error message for the strict accessors.
_task_unknown() {
  {
    echo "[tasks.sh] ERROR: unknown task '${1:-}'."
    echo "[tasks.sh] Registered tasks: $(task_keys_all | tr '\n' ' ')"
    echo "[tasks.sh] Aliases: ${!TASK_ALIASES[*]}"
  } >&2
}

# task_instruction <key> -- echo the VERBATIM training instruction; fail loudly.
# There is no default: a wrong instruction is a wrong policy, so an unknown task
# must stop the launcher rather than fall back to the key name.
task_instruction() {
  local key; key="$(task_canon "${1:-}")"
  if [[ -z "${TASK_INSTRUCTION[${key}]+x}" ]]; then _task_unknown "${1:-}"; return 1; fi
  printf '%s' "${TASK_INSTRUCTION[${key}]}"
}

# task_id <key> -- echo the task-embedding index. See the WARNING at the top of
# this file: this is only valid for a multi-task checkpoint trained on the
# TASK_SPEC ordering; for a per-task checkpoint the answer is always 0.
task_id() {
  local key; key="$(task_canon "${1:-}")"
  if [[ -z "${TASK_ID[${key}]+x}" ]]; then _task_unknown "${1:-}"; return 1; fi
  printf '%s' "${TASK_ID[${key}]}"
}

# task_view_mode <key> -- echo 1view|3view for the task's training data.
task_view_mode() {
  local key; key="$(task_canon "${1:-}")"
  if [[ -z "${TASK_VIEW_MODE[${key}]+x}" ]]; then _task_unknown "${1:-}"; return 1; fi
  printf '%s' "${TASK_VIEW_MODE[${key}]}"
}

# task_cameras <key> -- echo the comma-separated camera names IN POLICY ORDER.
task_cameras() {
  local key; key="$(task_canon "${1:-}")"
  if [[ -z "${TASK_CAMERAS[${key}]+x}" ]]; then _task_unknown "${1:-}"; return 1; fi
  printf '%s' "${TASK_CAMERAS[${key}]}"
}

# task_desc <key> -- echo the human-readable description (empty if none).
task_desc() { local k; k="$(task_canon "${1:-}")"; printf '%s' "${TASK_DESC[${k}]:-}"; }

# Run directly (`bash sim2real/configs/tasks.sh`) to print the registry.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "ADAPT-M sim2real real-robot task registry"
  echo "default order (TASK_SPEC, task_id == list position): ${TASK_ORDER[*]}"
  echo
  while read -r k; do
    printf '  %-25s task_id=%-3s view=%-6s cameras=%s\n' \
      "${k}" "${TASK_ID[$k]}" "${TASK_VIEW_MODE[$k]}" "${TASK_CAMERAS[$k]}"
    printf '  %-25s   instruction: "%s"\n' "" "${TASK_INSTRUCTION[$k]}"
    printf '  %-25s   %s\n' "" "${TASK_DESC[$k]:-}"
  done < <(task_keys_all)
  echo
  echo "  aliases: ${!TASK_ALIASES[*]}"
  echo
  echo "  reminder: task_id above is the TASK_SPEC index. A per-task checkpoint"
  echo "  (num_tasks == 1 in its args.json) always uses task_id 0, and a"
  echo "  --task_dirs checkpoint uses the position in ITS list. args.json wins."
  echo "  reminder: these instructions are the --clean_prompt 1 strings; a"
  echo "  checkpoint trained with --clean_prompt 0 saw the pkl scoring template"
  echo "  instead and must be launched with INSTRUCTION= set to that template."
fi
