"""Unit conversion between RoboTwin/model action space and AgileX Piper control units.

This is the sim -> real unit layer for `sim2real/`. It is deliberately pure numpy: no
torch, no zmq, no robot SDK, so it imports (and self-tests) on the robot host, on the GPU
host, and in CI alike. Every other file in `sim2real/` routes its numbers through here.

Units summary (memorise this, every bug in a sim2real stack lives here):

  * model / sim space  -- what the policy emits and consumes:
      joint angles in RADIANS, gripper NORMALIZED to [0, 1] (0 = closed, 1 = open).
  * Piper control space -- what `JointCtrl` / `GripperCtrl` accept:
      joints in 0.001-DEGREE INTEGER TICKS, gripper in RAW COUNTS 0..gripper_max.

  Actions are ABSOLUTE JOINT TARGETS, never deltas. Applying an action twice is a no-op,
  not a double move.

Vector layout (matches `datasets/dataset_multitask.py`, action_dim = state_dim = 14):

    single arm (7):   [j1 j2 j3 j4 j5 j6, gripper]
    bimanual  (14):   [L j1..j6, L gripper, R j1..j6, R gripper]
                       ^0    ^5   ^6         ^7   ^12  ^13

Silent saturation, declared up front: the gripper converters clip to [0, 1] (model side)
and to [0, gripper_max] (raw side) WITHOUT reporting. A gripper value outside [0, 1] means
the policy or the de-normalization is wrong and should be caught upstream, not here. The
JOINT clamp does report -- see `clip_piper_joint_cmd`, whose `n_clipped` the client and the
server are required to log every time it is non-zero.

Usage:
    # dependency-free smoke test (round-trips + limit clamp); exits non-zero on failure
    python sim2real/robotwin_piper_utils.py
"""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np

# No repo-root sys.path bootstrap here on purpose: this module imports nothing from the
# repo, so `python sim2real/robotwin_piper_utils.py` and `python -m
# sim2real.robotwin_piper_utils` both already work with numpy alone.

ArrayLike = Union[float, Sequence[float], np.ndarray]

# 1 radian = 180/pi degrees = 180000/pi ticks, because a Piper tick is 0.001 degree.
RAD_TO_PIPER_JOINT = 180.0 * 1000.0 / np.pi
PIPER_JOINT_TO_RAD = np.pi / (180.0 * 1000.0)

# Gripper full-open raw count. RIG-SPECIFIC: it depends on which control stack recorded the
# training demos and which one drives the arm now, and the two disagree.
#   70000 -- the `control_your_robot` stack used for the RoboTwin demo export
#   80000 -- the AgileX (AGX) `piper_sdk` stack
# Passing the wrong one rescales every gripper command by 8/7 (or 7/8), which reads on
# hardware as "the gripper never quite closes" rather than as a unit bug.
# TODO: confirm which maximum your training data was collected with, and
# re-derive it from the Piper URDF/SDK for your own rig.
PIPER_GRIPPER_MAX_CONTROL_YOUR_ROBOT = 70000
PIPER_GRIPPER_MAX_AGX = 80000

# AgileX Piper mechanical joint limits in RAW control units (0.001 deg), joint_1..joint_6.
# From the robot vendor's mechanical spec. A sim-trained policy can emit poses that are
# perfectly legal in the sim URDF but outside the real arm's envelope; commanding those is
# how a first live run ends in a hard stop.
# RIG-SPECIFIC. TODO: re-derive from the Piper URDF/SDK for your own rig.
PIPER_JOINT_LIMITS_RAW = (
    (-150000, 150000),   # joint_1  +/-150 deg
    (0, 180000),         # joint_2  0..180 deg
    (-170000, 0),        # joint_3  -170..0 deg
    (-100000, 100000),   # joint_4  +/-100 deg
    (-65000, 65000),     # joint_5  +/-65 deg
    (-100000, 130000),   # joint_6  -100..130 deg
)

LEFT_ARM_SLICE = slice(0, 6)
LEFT_GRIPPER_INDEX = 6
RIGHT_ARM_SLICE = slice(7, 13)
RIGHT_GRIPPER_INDEX = 13

N_ARM_JOINTS = 6
SINGLE_ARM_DIM = 7
BIMANUAL_DIM = 14

# Worst-case error of a rad -> tick -> rad round trip: half a tick, i.e. 0.0005 deg.
# Everything downstream of this file inherits that floor; it is ~11x smaller than the
# self-test tolerance below, so the self-test is a real check and not a tautology.
MAX_JOINT_QUANTIZATION_RAD = 0.5 * PIPER_JOINT_TO_RAD
ROUND_TRIP_TOL_RAD = 1e-4


# --------------------------------------------------------------------------- internals
def _as_1d_float(values: ArrayLike, what: str) -> np.ndarray:
    """Coerce to a 1-D float64 vector, rejecting >1-D input.

    float64 (not float32) because the rad -> tick multiply spans ~6 significant digits and
    we round to an integer immediately after; float32 there would cost a tick or two.

    >1-D is a hard error rather than a silent `.reshape(-1)`: flattening a (2, 7) chunk
    into 14 values would be read as a bimanual action and would drive the wrong arm.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim > 1:
        raise ValueError(f"{what}: expected a scalar or 1-D vector, got shape {arr.shape}")
    return np.atleast_1d(arr)


def _validate_action_dim(action: np.ndarray, what: str) -> int:
    dim = int(action.shape[0])
    if dim not in (SINGLE_ARM_DIM, BIMANUAL_DIM):
        raise ValueError(
            f"{what}: expected action dim {SINGLE_ARM_DIM} (single arm) or "
            f"{BIMANUAL_DIM} (bimanual), got {dim}"
        )
    return dim


def _validate_gripper_max(gripper_max: int) -> float:
    gm = float(gripper_max)
    if not np.isfinite(gm) or gm <= 0.0:
        raise ValueError(
            f"gripper_max must be a positive count (e.g. "
            f"{PIPER_GRIPPER_MAX_CONTROL_YOUR_ROBOT} or {PIPER_GRIPPER_MAX_AGX}), "
            f"got {gripper_max!r}"
        )
    return gm


# ------------------------------------------------------------------ joints (rad <-> tick)
def robotwin_joint_to_piper_joint(joint_rad: ArrayLike) -> np.ndarray:
    """RoboTwin joint radians -> Piper `JointCtrl` raw units (0.001 degree ticks).

    Returns int32. Does NOT apply the mechanical limits -- call `clip_piper_joint_cmd`
    before sending anything to the arm.
    """
    joint_rad = _as_1d_float(joint_rad, "robotwin_joint_to_piper_joint")
    return np.rint(joint_rad * RAD_TO_PIPER_JOINT).astype(np.int32)


def piper_joint_to_robotwin_joint(joint_raw: ArrayLike) -> np.ndarray:
    """Piper raw joints (0.001 degree ticks) -> RoboTwin joint radians (float32)."""
    joint_raw = _as_1d_float(joint_raw, "piper_joint_to_robotwin_joint")
    return (joint_raw * PIPER_JOINT_TO_RAD).astype(np.float32)


# ---------------------------------------------------------------- gripper (norm <-> raw)
def robotwin_gripper_to_piper(
    gripper_open: ArrayLike,
    gripper_max: int = PIPER_GRIPPER_MAX_CONTROL_YOUR_ROBOT,
) -> np.ndarray:
    """Normalized gripper opening [0, 1] -> Piper raw gripper counts [0, gripper_max].

    Shape-preserving: a scalar in gives a 0-d int32 array out (so `int(...)` works), a
    vector in gives a vector out.

    Input outside [0, 1] is SILENTLY saturated. That is deliberate -- it keeps a single
    out-of-range sample from spamming the control loop -- but it also means an
    accumulating de-normalization bug will not announce itself here. `test_client.py`
    reports the fraction of chunk entries outside the training envelope; that is where
    such a bug is meant to surface.
    """
    gm = _validate_gripper_max(gripper_max)
    norm = np.clip(np.asarray(gripper_open, dtype=np.float64), 0.0, 1.0)
    return np.rint(norm * gm).astype(np.int32)


def piper_gripper_to_robotwin(
    gripper_raw: ArrayLike,
    gripper_max: int = PIPER_GRIPPER_MAX_CONTROL_YOUR_ROBOT,
) -> np.ndarray:
    """Piper raw gripper counts -> normalized opening [0, 1] (float32).

    Shape-preserving, same convention as `robotwin_gripper_to_piper`. Values above
    `gripper_max` (the encoder can read slightly past full open) are silently clipped to 1.
    """
    gm = _validate_gripper_max(gripper_max)
    raw = np.asarray(gripper_raw, dtype=np.float64)
    return np.clip(raw / gm, 0.0, 1.0).astype(np.float32)


# ------------------------------------------------------------------------ whole actions
def robotwin_action_to_piper_action(
    action: ArrayLike,
    gripper_max: int = PIPER_GRIPPER_MAX_CONTROL_YOUR_ROBOT,
) -> np.ndarray:
    """RoboTwin action (7 or 14 dim) -> Piper raw control units, same width, int32.

    7  -> [j1..j6 ticks, gripper counts]
    14 -> [L j1..j6 ticks, L gripper counts, R j1..j6 ticks, R gripper counts]

    Raises ValueError on any other width: silently reinterpreting the width is exactly how
    a 7-dim single-arm policy ends up driving joints 1..6 of the wrong arm.
    """
    action = _as_1d_float(action, "robotwin_action_to_piper_action")
    dim = _validate_action_dim(action, "robotwin_action_to_piper_action")

    if dim == SINGLE_ARM_DIM:
        joints = robotwin_joint_to_piper_joint(action[:N_ARM_JOINTS])
        gripper = robotwin_gripper_to_piper(action[N_ARM_JOINTS], gripper_max=gripper_max)
        return np.concatenate([joints, np.atleast_1d(gripper)]).astype(np.int32)

    out = np.empty(BIMANUAL_DIM, dtype=np.int32)
    out[LEFT_ARM_SLICE] = robotwin_joint_to_piper_joint(action[LEFT_ARM_SLICE])
    out[LEFT_GRIPPER_INDEX] = robotwin_gripper_to_piper(
        action[LEFT_GRIPPER_INDEX], gripper_max=gripper_max)
    out[RIGHT_ARM_SLICE] = robotwin_joint_to_piper_joint(action[RIGHT_ARM_SLICE])
    out[RIGHT_GRIPPER_INDEX] = robotwin_gripper_to_piper(
        action[RIGHT_GRIPPER_INDEX], gripper_max=gripper_max)
    return out


def piper_action_to_robotwin_action(
    action: ArrayLike,
    gripper_max: int = PIPER_GRIPPER_MAX_CONTROL_YOUR_ROBOT,
) -> np.ndarray:
    """Piper raw command/state (7 or 14 dim) -> RoboTwin action units, float32.

    Exact inverse of `robotwin_action_to_piper_action` up to tick quantization
    (<= MAX_JOINT_QUANTIZATION_RAD per joint). This is the direction the client uses to
    turn the arms' measured pose into the policy's `state` vector.
    """
    action = _as_1d_float(action, "piper_action_to_robotwin_action")
    dim = _validate_action_dim(action, "piper_action_to_robotwin_action")

    if dim == SINGLE_ARM_DIM:
        joints = piper_joint_to_robotwin_joint(action[:N_ARM_JOINTS])
        gripper = piper_gripper_to_robotwin(action[N_ARM_JOINTS], gripper_max=gripper_max)
        return np.concatenate([joints, np.atleast_1d(gripper)]).astype(np.float32)

    out = np.empty(BIMANUAL_DIM, dtype=np.float32)
    out[LEFT_ARM_SLICE] = piper_joint_to_robotwin_joint(action[LEFT_ARM_SLICE])
    out[LEFT_GRIPPER_INDEX] = piper_gripper_to_robotwin(
        action[LEFT_GRIPPER_INDEX], gripper_max=gripper_max)
    out[RIGHT_ARM_SLICE] = piper_joint_to_robotwin_joint(action[RIGHT_ARM_SLICE])
    out[RIGHT_GRIPPER_INDEX] = piper_gripper_to_robotwin(
        action[RIGHT_GRIPPER_INDEX], gripper_max=gripper_max)
    return out


# ------------------------------------------------------------------------ safety clamp
def clip_piper_joint_cmd(cmd6: ArrayLike) -> tuple[np.ndarray, int]:
    """Clamp a 6-dim RAW Piper joint command to `PIPER_JOINT_LIMITS_RAW`.

    Returns (clamped_int32_6, n_clipped), where `n_clipped` is how many of the six entries
    the clamp actually changed. Callers MUST surface a non-zero `n_clipped` -- on a
    sim2real run it means the policy asked for a pose the real arm cannot reach, which is
    the earliest visible symptom of the visual/geometry gap. A silent clamp turns that
    alarm into "the arm behaves a bit oddly".

    Float input is rounded to the nearest tick first, so `n_clipped` counts limit
    violations only and never rounding.
    """
    cmd = _as_1d_float(cmd6, "clip_piper_joint_cmd")
    if cmd.shape[0] != N_ARM_JOINTS:
        raise ValueError(f"clip_piper_joint_cmd: expected {N_ARM_JOINTS} joint values, "
                         f"got {cmd.shape[0]}")
    cmd = np.rint(cmd).astype(np.int64)
    lo = np.asarray([lim[0] for lim in PIPER_JOINT_LIMITS_RAW], dtype=np.int64)
    hi = np.asarray([lim[1] for lim in PIPER_JOINT_LIMITS_RAW], dtype=np.int64)
    out = np.clip(cmd, lo, hi)
    return out.astype(np.int32), int(np.count_nonzero(out != cmd))


# --------------------------------------------------------------------- bimanual split
def split_bimanual_action(action14: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """14-dim bimanual action -> (left_7, right_7), both float32.

    Note the discontiguous layout: the left arm is dims 0..6 and the right arm is dims
    7..13, so the right block is NOT `action[6:13]`. Getting this off by one silently
    feeds the left gripper into the right arm's joint_1.
    """
    action14 = _as_1d_float(action14, "split_bimanual_action")
    if action14.shape[0] != BIMANUAL_DIM:
        raise ValueError(f"split_bimanual_action: expected {BIMANUAL_DIM}-dim action, "
                         f"got {action14.shape[0]}")
    left = np.concatenate(
        [action14[LEFT_ARM_SLICE], action14[LEFT_GRIPPER_INDEX:LEFT_GRIPPER_INDEX + 1]])
    right = np.concatenate(
        [action14[RIGHT_ARM_SLICE], action14[RIGHT_GRIPPER_INDEX:RIGHT_GRIPPER_INDEX + 1]])
    return left.astype(np.float32), right.astype(np.float32)


def merge_bimanual_action(left7: ArrayLike, right7: ArrayLike) -> np.ndarray:
    """(left_7, right_7) -> 14-dim bimanual action, float32. Inverse of the split."""
    left7 = _as_1d_float(left7, "merge_bimanual_action(left)")
    right7 = _as_1d_float(right7, "merge_bimanual_action(right)")
    if left7.shape[0] != SINGLE_ARM_DIM or right7.shape[0] != SINGLE_ARM_DIM:
        raise ValueError(
            f"merge_bimanual_action: expected two {SINGLE_ARM_DIM}-dim actions, got "
            f"{left7.shape[0]} and {right7.shape[0]}")

    out = np.empty(BIMANUAL_DIM, dtype=np.float32)
    out[LEFT_ARM_SLICE] = left7[:N_ARM_JOINTS]
    out[LEFT_GRIPPER_INDEX] = left7[N_ARM_JOINTS]
    out[RIGHT_ARM_SLICE] = right7[:N_ARM_JOINTS]
    out[RIGHT_GRIPPER_INDEX] = right7[N_ARM_JOINTS]
    return out


# ------------------------------------------------------------------------- self-test
def _joint_grid() -> np.ndarray:
    """Angles spanning each joint's mechanical range, in radians.

    Sampling the actual envelope (rather than a few arbitrary angles) means the round-trip
    error is measured where the arm can really go, including the asymmetric joints 2/3/6.
    """
    samples = []
    for lo_raw, hi_raw in PIPER_JOINT_LIMITS_RAW:
        samples.append(np.linspace(lo_raw, hi_raw, 33) * PIPER_JOINT_TO_RAD)
    return np.concatenate(samples)


def _selftest() -> None:
    print("[utils] units: model = rad + gripper[0,1]  |  piper = 0.001deg ticks + raw counts")
    print(f"[utils] RAD_TO_PIPER_JOINT = {RAD_TO_PIPER_JOINT:.6f} ticks/rad, "
          f"quantization floor = {MAX_JOINT_QUANTIZATION_RAD:.3e} rad")

    # 1. joint round trip over the whole mechanical envelope
    grid = _joint_grid()
    round_trip = piper_joint_to_robotwin_joint(robotwin_joint_to_piper_joint(grid))
    max_err = float(np.max(np.abs(round_trip.astype(np.float64) - grid)))
    print(f"[utils] joint rad->raw->rad over {grid.size} angles: max |err| = "
          f"{max_err:.3e} rad (tol {ROUND_TRIP_TOL_RAD:.1e})")
    assert max_err < ROUND_TRIP_TOL_RAD, f"joint round trip error {max_err} rad too large"

    # 2. gripper round trip, both stacks
    for gripper_max in (PIPER_GRIPPER_MAX_CONTROL_YOUR_ROBOT, PIPER_GRIPPER_MAX_AGX):
        norm = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0])
        raw = robotwin_gripper_to_piper(norm, gripper_max=gripper_max)
        back = piper_gripper_to_robotwin(raw, gripper_max=gripper_max)
        err = float(np.max(np.abs(back.astype(np.float64) - norm)))
        print(f"[utils] gripper[0,1]->raw->[0,1] @ max={gripper_max}: "
              f"raw={raw.tolist()}  max |err| = {err:.3e}")
        assert err < 1.0 / gripper_max, f"gripper round trip error {err} exceeds one count"
    # out-of-range input saturates silently, by design (documented above)
    assert int(robotwin_gripper_to_piper(-0.5)) == 0
    assert int(robotwin_gripper_to_piper(1.5)) == PIPER_GRIPPER_MAX_CONTROL_YOUR_ROBOT
    print("[utils] gripper saturation: -0.5 -> 0, 1.5 -> "
          f"{PIPER_GRIPPER_MAX_CONTROL_YOUR_ROBOT} (silent, by design)")

    # 3. full 14-dim action round trip
    rng = np.random.default_rng(0)  # fixed seed: the self-test must be reproducible
    lo = np.asarray([lim[0] for lim in PIPER_JOINT_LIMITS_RAW]) * PIPER_JOINT_TO_RAD
    hi = np.asarray([lim[1] for lim in PIPER_JOINT_LIMITS_RAW]) * PIPER_JOINT_TO_RAD
    left = np.concatenate([rng.uniform(lo, hi), [0.3]])
    right = np.concatenate([rng.uniform(lo, hi), [0.9]])
    action14 = merge_bimanual_action(left, right)
    raw14 = robotwin_action_to_piper_action(action14)
    back14 = piper_action_to_robotwin_action(raw14)
    joint_dims = [i for i in range(BIMANUAL_DIM)
                  if i not in (LEFT_GRIPPER_INDEX, RIGHT_GRIPPER_INDEX)]
    err14 = float(np.max(np.abs(back14.astype(np.float64) - action14.astype(np.float64))[joint_dims]))
    print(f"[utils] 14-dim action rad->raw->rad: max joint |err| = {err14:.3e} rad")
    assert err14 < ROUND_TRIP_TOL_RAD, f"14-dim round trip error {err14} rad too large"

    # 4. split/merge must be an exact identity (no arithmetic, only indexing)
    split_l, split_r = split_bimanual_action(action14)
    assert np.array_equal(merge_bimanual_action(split_l, split_r), action14)
    # compare against the float32 values, not the python literals: the merge stores into a
    # float32 buffer, so 0.3 comes back as 0.30000001192... and an == on floats would fail.
    assert split_l[N_ARM_JOINTS] == np.float32(0.3)
    assert split_r[N_ARM_JOINTS] == np.float32(0.9)
    print("[utils] split/merge bimanual: exact identity, grippers land on dims 6 and 13")

    # 5. mechanical clamp counts what it changed
    over = np.asarray([200000, -50000, 50000, 0, 0, 0])  # j1 over, j2 under, j3 over
    clamped, n_clipped = clip_piper_joint_cmd(over)
    print(f"[utils] clip_piper_joint_cmd({over.tolist()}) -> {clamped.tolist()} "
          f"n_clipped={n_clipped}")
    assert n_clipped == 3, f"expected 3 clamped joints, got {n_clipped}"
    assert clamped.tolist() == [150000, 0, 0, 0, 0, 0]
    in_range, n_ok = clip_piper_joint_cmd([0, 90000, -90000, 0, 0, 0])
    assert n_ok == 0 and in_range.tolist() == [0, 90000, -90000, 0, 0, 0]
    print("[utils] clip_piper_joint_cmd: in-envelope command passes through, n_clipped=0")

    # 6. width validation is a hard error, not a reinterpretation
    for bad in (np.zeros(6), np.zeros(13), np.zeros((2, 7))):
        try:
            robotwin_action_to_piper_action(bad)
        except ValueError:
            continue
        raise AssertionError(f"shape {np.shape(bad)} should have been rejected")
    print("[utils] bad action widths (6, 13, 2x7) all rejected with ValueError")

    print("[utils] self-test PASSED")


if __name__ == "__main__":
    _selftest()
