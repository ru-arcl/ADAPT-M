#!/usr/bin/env python3
"""Robot-host client for the ADAPT-M action server: cameras + PiPER arms <-> ZMQ REQ/msgpack.

One step of the loop:
  1. read one frame per camera (RealSense) and the RAW joint state of every arm that the
     policy's state vector covers (radians + gripper normalized to [0, 1]);
  2. send {"images": {<camera_name>: jpeg bytes}, "state": [float]*state_dim} to the server;
  3. receive a DENORMALIZED action chunk (absolute joint targets, same units as the state);
  4. execute --chunk_horizon steps of that chunk through the safety layer and drive the arms.

Units (see sim2real/robotwin_piper_utils.py, which owns every conversion):
  model / sim space : joints in RADIANS, gripper NORMALIZED [0, 1]
  PiPER control     : joints in 0.001-degree integer ticks, gripper in raw counts 0..gripper_max
Actions are ABSOLUTE joint targets, never deltas.

Action layout (7-d single arm / 14-d bimanual):
  [j1..j6, gripper]  /  [L j1..j6, L gripper(6), R j1..j6, R gripper(13)]
With --arms left on a 14-d policy the [0:7] slice drives the left arm and NOTHING is sent to
the right arm -- an un-driven arm is never zero-padded into a command. The right arm is still
*read*, because a 14-d policy needs a 14-d observation and half of it cannot be invented.

Safety layer, every hit counted and printed (never silent):
  * --max_joint_delta  per-command rate limit (rad) on joint dims only, against the measured
    pose for the first step of a chunk and against the previously APPLIED command afterwards.
    Counted per step as n_rate_limited. `--max_joint_delta 0` turns it OFF and warns at
    startup that it did;
  * clip_piper_joint_cmd() mechanical clamp on the raw command before every JointCtrl,
    counted per step as n_joint_clamped;
  * gripper clamped to [0, --max_gripper], and speed/effort clamped to the SDK's accepted
    bands: warned per occurrence (they carry no per-step counter because, with a consistent
    --max_gripper, the gripper clamp is unreachable -- see PiperArm.send).
There is no keyboard override, no teleop fallback and no replay of recorded actions: what the
policy asks for (after the declared limiters) is what the arms get.

Usage (robot host):
    # 1. wire + unit-conversion smoke test -- no cameras, no arms, nothing moves:
    python -m sim2real.piper_client \
        --server_address tcp://<gpu-host>:5600 \
        --stats_path /path/to/dataset_stats_all_task.pkl \
        --camera_names head_camera,left_hand_camera,right_hand_camera \
        --dry_run --max_steps 3

    # 2. real cameras + real joint feedback, still nothing moves:
    python -m sim2real.piper_client \
        --server_address tcp://<gpu-host>:5600 --stats_path /path/stats.pkl \
        --camera_names head_camera,left_hand_camera,right_hand_camera \
        --camera_serials <s_head>,<s_left>,<s_right> \
        --left_can can_left --right_can can_right \
        --dry_run --dry_run_sensors hardware --max_steps 5

    # 3. live -- THE ARMS MOVE. E-stop in hand, workspace clear:
    python -m sim2real.piper_client \
        --server_address tcp://<gpu-host>:5600 --stats_path /path/stats.pkl \
        --camera_names head_camera,left_hand_camera,right_hand_camera \
        --camera_serials <s_head>,<s_left>,<s_right> \
        --arms both --left_can can_left --right_can can_right \
        --speed 15 --chunk_horizon 1 --max_steps 20 --record_dir /data/rollouts/run1

Robot-host dependencies: numpy, pyzmq, msgpack, opencv-python, pyrealsense2 (cameras),
piper_sdk (arms). The last two are imported lazily, so the --dry_run smoke test above runs
on a laptop with neither installed.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
    import msgpack
    import zmq
except ImportError as exc:  # pragma: no cover - environment problem, not a code path
    raise ImportError(
        "sim2real/piper_client.py needs opencv-python, msgpack and pyzmq on the robot host: "
        "pip install opencv-python msgpack pyzmq"
    ) from exc

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sim2real.robotwin_piper_utils import (  # noqa: E402
    LEFT_GRIPPER_INDEX,
    PIPER_GRIPPER_MAX_CONTROL_YOUR_ROBOT,
    RIGHT_GRIPPER_INDEX,
    clip_piper_joint_cmd,
    merge_bimanual_action,
    piper_action_to_robotwin_action,
    robotwin_action_to_piper_action,
)

# --------------------------------------------------------------------------- constants
# piper_sdk API constants. Values are the AgileX SDK's documented argument codes as used by
# C_PiperInterface_V2.MotionCtrl_2 / GripperCtrl / EnableArm.
# TODO: re-check these against the piper_sdk version installed on your robot host.
PIPER_INTERFACE_CLASS_NAME = "C_PiperInterface_V2"
PIPER_CTRL_MODE_CAN = 0x01          # MotionCtrl_2 arg 1: take commands from the CAN bus
PIPER_MOVE_MODE_JOINT = 0x01        # MotionCtrl_2 arg 2: joint-space move (absolute targets)
PIPER_GRIPPER_ENABLE_CODE = 0x01    # GripperCtrl arg 3: gripper enabled
PIPER_GRIPPER_SET_ZERO_OFF = 0x00   # GripperCtrl arg 4: do NOT re-zero the gripper
PIPER_ENABLE_ALL_MOTORS = 7         # EnableArm(7): enable all six joints
PIPER_JOINT_SPEED_RANGE = (1, 100)  # MotionCtrl_2 move_spd_rate_ctrl is a percentage
# Gripper effort band accepted by GripperCtrl. Rig-specific (gripper model + payload).
# TODO: confirm the effort limits of your gripper before raising --gripper_effort.
PIPER_GRIPPER_EFFORT_RANGE = (500, 3000)
# --gripper_effort default: the low end of PIPER_GRIPPER_EFFORT_RANGE plus headroom, i.e. the
# weakest setting that still closes on a light object. Deliberately not the middle of the band:
# a first commissioning run should crush nothing.
# TODO: tune this for the payload of your task and record the value you used.
DEFAULT_GRIPPER_EFFORT = 1000

# RealSense auto-exposure needs a few frames before the image is usable; the first frames of a
# freshly started pipeline are dark and would be an off-distribution observation.
REALSENSE_WARMUP_FRAMES = 10

# Camera-name aliases accepted by sim2real/action_server.py. Kept here so the client can prove,
# from the server's reply, that every camera it sends was resolved to the camera the policy
# expects -- camera ORDER is positional and a wrong mapping fails silently.
CAMERA_ALIAS_GROUPS = (
    ("head", "head_camera", "front"),
    ("left", "left_camera", "left_hand_camera"),
    ("right", "right_camera", "right_hand_camera"),
)

# Arbitrary per-camera offset burned into the synthetic dry-run frames, so the frames sent for
# different cameras are distinguishable on the wire. Carries no scene information whatsoever.
SYNTHETIC_FRAME_CHANNEL_STEP = 40

STOPPED_MAX_STEPS = "max_steps"
STOPPED_KEYBOARD = "keyboard_interrupt"
STOPPED_ERROR = "error"


def log(msg: str) -> None:
    print(f"[client] {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"[warn] {msg}", flush=True)


def error(msg: str) -> None:
    print(f"[error] {msg}", flush=True)


# --------------------------------------------------------------------------- camera names
def _alias_key(name: str) -> str:
    """Canonical key of a camera name: the alias group it belongs to, or the name itself."""
    for group in CAMERA_ALIAS_GROUPS:
        if name in group:
            return group[0]
    return name


def match_camera_names(sent: Sequence[str], server: Sequence[str]) -> Dict[str, str]:
    """Map each server-side camera name to the key this client sent for it.

    Raises RuntimeError if the correspondence is not 1:1. The server orders images by its own
    `camera_names`, so an exact/aliased name match is what guarantees that the frame from
    serial i reaches the policy slot the operator intended.
    """
    mapping: Dict[str, str] = {}
    for cam in server:
        candidates = [s for s in sent if _alias_key(s) == _alias_key(cam)]
        if len(candidates) != 1:
            raise RuntimeError(
                f"camera name mismatch: server expects {list(server)}, client sends {list(sent)}; "
                f"{cam!r} matched {candidates}. Fix --camera_names (and the serial order with it)."
            )
        mapping[cam] = candidates[0]
    unused = [s for s in sent if s not in mapping.values()]
    if unused:
        warn(f"cameras {unused} are sent but unused by the policy -- drop them from --camera_names")
    return mapping


# --------------------------------------------------------------------------- cameras
def encode_jpeg(image_bgr: np.ndarray, quality: int) -> bytes:
    """BGR uint8 HWC -> JPEG bytes.

    cv2.imencode expects BGR and writes a normal (RGB-correct) JPEG, so the server may decode
    with PIL without a channel swap. Feeding an RGB array here silently swaps R and B for the
    policy, which looks like "sim2real does not transfer" rather than like a bug.
    """
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode failed to JPEG-encode a frame")
    return buf.tobytes()


def synthetic_frame(width: int, height: int, index: int) -> np.ndarray:
    """Deterministic placeholder frame for --dry_run_sensors synthetic. Contains no scene."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[..., 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    img[..., 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    img[..., 2] = np.uint8((index * SYNTHETIC_FRAME_CHANNEL_STEP) % 256)
    return img


class CameraRig:
    """One RealSense color stream per camera name, in exactly --camera_names order."""

    def __init__(self, camera_names: Sequence[str], serials: Optional[Sequence[str]],
                 capture_wh: Tuple[int, int], fps: int, use_hardware: bool,
                 send_wh: Optional[Tuple[int, int]] = None):
        self.camera_names = list(camera_names)
        self.use_hardware = bool(use_hardware)
        self.capture_wh = capture_wh
        self.send_wh = send_wh
        self.pipelines: List[object] = []

        if not self.use_hardware:
            warn("cameras are SYNTHETIC (--dry_run_sensors synthetic): the frames carry no scene, "
                 "so the returned actions validate the wire and the unit conversion ONLY, never "
                 "the policy's behavior.")
            return

        import pyrealsense2 as rs  # lazy: absent on a laptop running the dry-run smoke test

        if serials is None or len(serials) != len(self.camera_names):
            detected = [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]
            raise ValueError(
                f"--camera_serials must list one serial per camera, in --camera_names order "
                f"({self.camera_names}). Detected RealSense devices: {detected}. The order is not "
                f"discoverable at runtime, so it has to be stated explicitly."
            )
        w, h = capture_wh
        for name, serial in zip(self.camera_names, serials):
            pipeline = rs.pipeline()
            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, int(fps))
            pipeline.start(cfg)
            self.pipelines.append(pipeline)
            log(f"camera {name} <- RealSense {serial} ({w}x{h}@{fps})")
        for _ in range(REALSENSE_WARMUP_FRAMES):
            self.read()

    def read(self) -> List[np.ndarray]:
        """One BGR frame per camera, in --camera_names order."""
        if not self.use_hardware:
            w, h = self.capture_wh
            frames = [synthetic_frame(w, h, i) for i in range(len(self.camera_names))]
        else:
            frames = []
            for name, pipeline in zip(self.camera_names, self.pipelines):
                fs = pipeline.wait_for_frames()
                color = fs.get_color_frame()
                if color is None:
                    raise RuntimeError(f"camera {name}: no color frame in the RealSense frameset")
                frames.append(np.asanyarray(color.get_data()))
        if self.send_wh is not None:
            w, h = self.send_wh
            frames = [f if (f.shape[1], f.shape[0]) == (w, h)
                      else cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in frames]
        return frames

    def close(self) -> None:
        for pipeline in self.pipelines:
            try:
                pipeline.stop()
            except Exception as exc:  # noqa: BLE001 - shutdown must not mask the real error
                warn(f"RealSense pipeline.stop() failed: {exc}")


# --------------------------------------------------------------------------- arms
class PiperArm:
    """One AgileX PiPER arm on one CAN interface.

    `dry_run=True` opens the bus read-only: state is read, the arm is NOT enabled and no
    JointCtrl/GripperCtrl is ever issued. `use_hardware=False` does not touch piper_sdk at all
    and reports the explicitly supplied `synthetic_state` instead.
    """

    def __init__(self, name: str, can_name: str, gripper_max: int, dry_run: bool,
                 use_hardware: bool, feedback_timeout_s: float, enable_timeout_s: float,
                 synthetic_state: Optional[np.ndarray] = None):
        self.name = name
        self.can_name = can_name
        self.gripper_max = int(gripper_max)
        self.dry_run = bool(dry_run)
        self.use_hardware = bool(use_hardware)
        self._iface = None
        self._synthetic_state = None

        if not self.use_hardware:
            # Invariant: an arm that piper_sdk never opened must never be driven.
            if not self.dry_run:
                raise ValueError(f"arm {name}: cannot be driven while piper_sdk is not opened")
            if synthetic_state is None:
                raise ValueError(f"arm {name}: synthetic state required when the arm is not opened")
            self._synthetic_state = np.asarray(synthetic_state, dtype=np.float32).reshape(-1)
            if self._synthetic_state.shape[0] != 7:
                raise ValueError(f"arm {name}: synthetic state must be 7-d, got "
                                 f"{self._synthetic_state.shape[0]}")
            warn(f"arm {name}: piper_sdk NOT opened, reporting a SYNTHETIC joint state "
                 f"{np.round(self._synthetic_state, 4).tolist()}")
            return

        import piper_sdk  # lazy: absent on a laptop running the dry-run smoke test

        iface_cls = getattr(piper_sdk, PIPER_INTERFACE_CLASS_NAME, None)
        if iface_cls is None:
            raise ImportError(
                f"piper_sdk has no {PIPER_INTERFACE_CLASS_NAME}; installed names: "
                f"{[n for n in dir(piper_sdk) if n.startswith('C_Piper')]}. "
                f"TODO: set PIPER_INTERFACE_CLASS_NAME to your SDK's interface class."
            )
        self._iface = iface_cls(can_name)
        self._iface.ConnectPort()
        self._wait_for_feedback(feedback_timeout_s)
        if self.dry_run:
            log(f"arm {name} ({can_name}): connected READ-ONLY (--dry_run: motors not enabled)")
        else:
            self._enable(enable_timeout_s)
            log(f"arm {name} ({can_name}): connected and ENABLED -- this arm will move")

    # -- feedback ----------------------------------------------------------
    @staticmethod
    def _feedback_token(msg) -> Optional[tuple]:
        """A value that changes on every fresh CAN frame, used to prove the bus is alive."""
        hz = getattr(msg, "Hz", None)
        ts = getattr(msg, "time_stamp", None)
        if hz is None and ts is None:
            return None
        return (float(hz or 0.0), ts)

    def _wait_for_feedback(self, timeout_s: float) -> None:
        start = time.time()
        first = self._feedback_token(self._iface.GetArmJointMsgs())
        if first is None:
            raise RuntimeError(
                f"arm {self.name} ({self.can_name}): piper_sdk joint messages expose neither .Hz "
                f"nor .time_stamp, so a live bus cannot be distinguished from a dead one. "
                f"TODO: adapt PiperArm._feedback_token to your SDK version."
            )
        while True:
            token = self._feedback_token(self._iface.GetArmJointMsgs())
            if token[0] > 0.0 or token != first:
                return
            if time.time() - start > timeout_s:
                raise TimeoutError(
                    f"arm {self.name}: no joint feedback on {self.can_name} after {timeout_s:.1f}s "
                    f"(is the CAN interface up and the arm powered?)"
                )
            time.sleep(0.05)

    def _enable(self, timeout_s: float) -> None:
        start = time.time()
        while True:
            low = self._iface.GetArmLowSpdInfoMsgs()
            enabled = [getattr(low, f"motor_{i}").foc_status.driver_enable_status
                       for i in range(1, 7)]
            if all(enabled):
                return
            self._iface.EnableArm(PIPER_ENABLE_ALL_MOTORS)
            if time.time() - start > timeout_s:
                raise TimeoutError(
                    f"arm {self.name}: motors {[i + 1 for i, e in enumerate(enabled) if not e]} "
                    f"did not enable on {self.can_name} within {timeout_s:.1f}s"
                )
            time.sleep(0.5)

    def read_state(self) -> np.ndarray:
        """(7,) float32 in MODEL units: [j1..j6 rad, gripper 0..1]."""
        if not self.use_hardware:
            return self._synthetic_state.copy()
        joint = self._iface.GetArmJointMsgs().joint_state
        gripper = self._iface.GetArmGripperMsgs().gripper_state
        raw7 = np.asarray([joint.joint_1, joint.joint_2, joint.joint_3,
                           joint.joint_4, joint.joint_5, joint.joint_6,
                           gripper.grippers_angle], dtype=np.float32)
        return piper_action_to_robotwin_action(raw7, gripper_max=self.gripper_max)

    def send(self, cmd7_model: np.ndarray, speed: int, gripper_effort: int,
             verbose: bool) -> Tuple[np.ndarray, int]:
        """Drive this arm to an absolute 7-d target given in MODEL units.

        Returns (applied7_model_units, n_joint_clamped). The applied vector is decoded back from
        the raw command that actually went out, so the caller's rate-limit reference and the
        recorded trajectory describe what the hardware was told, not what the policy asked for.

        Three limiters can change the command here, and every one of them logs when it fires:
        the mechanical joint clamp (counted and returned as n_joint_clamped), the gripper
        clamp to [0, gripper_max], and the speed/effort clips to the SDK's accepted bands.
        """
        raw7 = robotwin_action_to_piper_action(cmd7_model, gripper_max=self.gripper_max)
        joints_raw, n_clamped = clip_piper_joint_cmd(raw7[:6])
        gripper_requested = int(raw7[6])
        gripper_raw = int(np.clip(gripper_requested, 0, self.gripper_max))
        speed_requested, effort_requested = int(speed), int(gripper_effort)
        speed = int(np.clip(speed_requested, *PIPER_JOINT_SPEED_RANGE))
        effort = int(np.clip(effort_requested, *PIPER_GRIPPER_EFFORT_RANGE))

        if n_clamped:
            warn(f"arm {self.name}: {n_clamped} joint(s) CLAMPED to the PiPER mechanical limits "
                 f"(the policy asked for a pose outside the real arm's envelope)")
        if gripper_raw != gripper_requested:
            # robotwin_action_to_piper_action already saturates the gripper into
            # [0, gripper_max] using this same gripper_max, so this branch is unreachable
            # while that invariant holds. If it ever fires the two maxima have diverged and
            # every grasp command is mis-scaled -- which is a bug, not something to absorb.
            warn(f"arm {self.name}: gripper command {gripper_requested} CLAMPED to {gripper_raw} "
                 f"(valid range [0, {self.gripper_max}]). This should be unreachable -- the "
                 f"unit layer and this arm disagree about gripper_max; stop and check "
                 f"--max_gripper against robotwin_piper_utils.")
        if speed != speed_requested:
            warn(f"arm {self.name}: speed {speed_requested} CLAMPED to {speed} "
                 f"(GripperCtrl/MotionCtrl_2 accept {PIPER_JOINT_SPEED_RANGE} percent)")
        if effort != effort_requested:
            warn(f"arm {self.name}: gripper effort {effort_requested} CLAMPED to {effort} "
                 f"(PIPER_GRIPPER_EFFORT_RANGE = {PIPER_GRIPPER_EFFORT_RANGE})")
        if verbose or self.dry_run:
            tag = "dry-run" if self.dry_run else "live"
            log(f"[{tag}] {self.name}({self.can_name}) <- joints={joints_raw.tolist()} "
                f"gripper={gripper_raw} speed={speed}")

        if not self.dry_run:
            self._iface.MotionCtrl_2(PIPER_CTRL_MODE_CAN, PIPER_MOVE_MODE_JOINT, speed)
            self._iface.JointCtrl(*[int(v) for v in joints_raw])
            self._iface.GripperCtrl(gripper_raw, effort,
                                    PIPER_GRIPPER_ENABLE_CODE, PIPER_GRIPPER_SET_ZERO_OFF)

        applied_raw = np.concatenate([joints_raw.astype(np.float32),
                                      np.asarray([gripper_raw], dtype=np.float32)])
        applied = piper_action_to_robotwin_action(applied_raw, gripper_max=self.gripper_max)
        return applied, int(n_clamped)


# --------------------------------------------------------------------------- safety
def rate_limit_joints(target: np.ndarray, reference: np.ndarray, max_delta: float,
                      gripper_indices: Sequence[int],
                      commanded_indices: Sequence[int]) -> Tuple[np.ndarray, int]:
    """Cap |target - reference| on the commanded JOINT dims. Returns (limited, n_limited).

    Gripper dims are excluded: they are normalized to [0, 1], so a rad-valued limit is
    meaningless there and would keep the gripper from ever fully closing. Dims belonging to an
    arm that is read but not driven are excluded too -- they are never sent anywhere, so
    limiting them would only inflate the reported count.
    """
    target = np.asarray(target, dtype=np.float32).reshape(-1).copy()
    if max_delta <= 0:
        return target, 0
    reference = np.asarray(reference, dtype=np.float32).reshape(-1)
    if reference.shape != target.shape:
        raise ValueError(f"rate-limit reference {reference.shape} != target {target.shape}")
    gripper = set(gripper_indices)
    joint_idx = [i for i in commanded_indices if i not in gripper]
    delta = target[joint_idx] - reference[joint_idx]
    n_limited = int((np.abs(delta) > max_delta).sum())
    target[joint_idx] = reference[joint_idx] + np.clip(delta, -max_delta, max_delta)
    return target, n_limited


def gripper_indices_for(dim: int) -> Tuple[int, ...]:
    if dim == 7:
        return (LEFT_GRIPPER_INDEX,)
    if dim == 14:
        return (LEFT_GRIPPER_INDEX, RIGHT_GRIPPER_INDEX)
    raise ValueError(f"expected a 7-d or 14-d vector, got {dim}-d")


# --------------------------------------------------------------------------- recording
class Recorder:
    """One MP4 per camera + trajectory.jsonl, written incrementally into --record_dir.

    Streaming instead of buffering matters here: the interesting rollouts are exactly the ones
    aborted with Ctrl-C or an E-stop, and everything up to the abort must already be on disk.
    """

    def __init__(self, out_dir: Path, camera_names: Sequence[str], fps: float):
        self.dir = Path(out_dir).expanduser().resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.camera_names = list(camera_names)
        self.fps = float(fps)
        self.writers: List[Optional[object]] = []
        self.n_frames = 0
        self.traj_path = self.dir / "trajectory.jsonl"
        if self.traj_path.exists():
            raise FileExistsError(
                f"{self.traj_path} already exists -- pass a fresh --record_dir instead of "
                f"overwriting a previous rollout"
            )
        self.traj = open(self.traj_path, "w", encoding="utf-8")
        log(f"recording -> {self.dir} (one MP4 per camera + trajectory.jsonl, flushed per step)")

    def _open_writers(self, frames: Sequence[np.ndarray]) -> None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        for name, frame in zip(self.camera_names, frames):
            h, w = frame.shape[:2]
            path = self.dir / f"{name}.mp4"
            writer = cv2.VideoWriter(str(path), fourcc, self.fps, (w, h))
            if not writer.isOpened():
                warn(f"cv2.VideoWriter could not open {path}; {name} will NOT be recorded")
                writer = None
            self.writers.append(writer)

    def write_frames(self, frames: Sequence[np.ndarray]) -> None:
        if not self.writers:
            self._open_writers(frames)
        for writer, frame in zip(self.writers, frames):
            if writer is not None:
                writer.write(frame)
        self.n_frames += 1

    def log_row(self, row: dict) -> None:
        self.traj.write(json.dumps(row) + "\n")
        self.traj.flush()

    def close(self) -> None:
        for writer in self.writers:
            if writer is not None:
                writer.release()
        if not self.traj.closed:
            self.traj.close()
        # Name the cameras whose MP4 never opened. Reporting a flat "N frames per camera"
        # would claim video that is not on disk, and the missing view is exactly the one an
        # operator would go looking for after a bad rollout.
        recorded = [n for n, w in zip(self.camera_names, self.writers) if w is not None]
        dropped = [n for n, w in zip(self.camera_names, self.writers) if w is None]
        log(f"recording closed: {self.n_frames} step(s) -> {self.dir}; "
            f"video written for {recorded or '<none>'}")
        if dropped:
            warn(f"NO video was written for {dropped} (cv2.VideoWriter never opened). "
                 f"trajectory.jsonl is complete, the MP4s are not.")


# --------------------------------------------------------------------------- stats
def load_qjoint_mean(stats_path: Path) -> np.ndarray:
    """qjoint_mean from the training stats pickle.

    rl/common/sac_io.py::NormStats does the same load, but importing it pulls in torch, which
    the robot host has no reason to install; the pickle itself is plain numpy.
    """
    with open(stats_path, "rb") as f:
        stats = pickle.load(f)
    if "qjoint_mean" not in stats:
        raise KeyError(f"{stats_path} has no 'qjoint_mean' (keys: {sorted(stats.keys())})")
    return np.asarray(stats["qjoint_mean"], dtype=np.float32).reshape(-1)


# --------------------------------------------------------------------------- cli
def csv_list(value: str) -> List[str]:
    items = [v.strip() for v in str(value).split(",") if v.strip()]
    if not items:
        raise argparse.ArgumentTypeError("expected a non-empty comma-separated list")
    return items


def csv_floats(value: str) -> np.ndarray:
    try:
        return np.asarray([float(v) for v in csv_list(value)], dtype=np.float32)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected comma-separated floats, got {value!r}") from exc


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ADAPT-M sim2real client: RealSense + AgileX PiPER against the action server.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--server_address", required=True, help="e.g. tcp://<gpu-host>:5600")
    p.add_argument("--timeout_ms", type=int, default=120000,
                   help="ZMQ send/recv timeout. Generous: the first request pays the server's "
                        "CUDA warm-up.")
    p.add_argument("--stats_path", type=Path, default=None,
                   help="training stats pickle; supplies qjoint_mean for --init_pose stats and "
                        "the policy's state_dim")
    p.add_argument("--state_dim", type=int, default=0,
                   help="0 = infer from len(qjoint_mean) in --stats_path")

    p.add_argument("--camera_names", type=csv_list, default=["head_camera"],
                   help="the policy's camera_names IN ORDER (args.json view_mode: 1view -> "
                        "head_camera; 3view -> head_camera,left_hand_camera,right_hand_camera)."
                        " Verified against the server's reply before the first command is sent.")
    p.add_argument("--camera_serials", type=csv_list, default=None,
                   help="one RealSense serial per camera, SAME order as --camera_names")
    # 640x480 @ 30 fps is the RealSense D4xx color stream mode every device supports; it is a
    # capture setting only -- the policy resizes internally, so it does not have to match
    # training. TODO: pin these to the mode your training recordings used.
    p.add_argument("--capture_width", type=int, default=640, help="RealSense color stream width")
    p.add_argument("--capture_height", type=int, default=480, help="RealSense color stream height")
    p.add_argument("--camera_fps", type=int, default=30, help="RealSense color stream FPS")
    p.add_argument("--send_width", type=int, default=320,
                   help="frames are resized to send_width x send_height (cv2 INTER_AREA) before "
                        "JPEG encoding; default 320x240. 0 = send at capture resolution. Resizing "
                        "to a training size belongs on the server (--render_width/--render_height).")
    p.add_argument("--send_height", type=int, default=240)
    p.add_argument("--jpeg_quality", type=int, default=85)

    p.add_argument("--arms", choices=["left", "right", "both"], default="both",
                   help="which arms are DRIVEN. A 14-d state is always read from both arms.")
    p.add_argument("--left_can", default="can_left", help="CAN interface of the left arm")
    p.add_argument("--right_can", default="can_right", help="CAN interface of the right arm")
    p.add_argument("--max_gripper", type=int, default=PIPER_GRIPPER_MAX_CONTROL_YOUR_ROBOT,
                   help="raw gripper full-open counts; must match the stack the training data "
                        "was collected with (control_your_robot 70000 / AgileX 80000)")

    p.add_argument("--chunk_horizon", type=int, default=1,
                   help="how many steps of each returned chunk to execute. 1 = re-query the "
                        "server every step (closed loop, the safe default).")
    p.add_argument("--hz", type=float, default=5.0,
                   help="pacing WITHIN a chunk when --chunk_horizon > 1; ignored when it is 1 "
                        "(then the loop rate is the server round trip)")
    p.add_argument("--speed", type=int, default=30, help="JointCtrl speed, percent")
    p.add_argument("--gripper_effort", type=int, default=DEFAULT_GRIPPER_EFFORT,
                   help=f"GripperCtrl effort, clipped into PIPER_GRIPPER_EFFORT_RANGE "
                        f"{PIPER_GRIPPER_EFFORT_RANGE}")
    p.add_argument("--max_joint_delta", type=float, default=0.35,
                   help="per-command joint rate limit in rad (0 = off). Reference: the measured "
                        "pose for chunk step 0, the previously applied command afterwards.")

    p.add_argument("--init_pose", choices=["none", "stats", "zero"], default="stats",
                   help="stats = move each driven arm to ITS OWN slice of qjoint_mean (the "
                        "training-distribution mean pose); zero = all-zero joints, outside the "
                        "training distribution; none = start from wherever the arms are")
    p.add_argument("--init_speed", type=int, default=20,
                   help="JointCtrl speed for the init move (kept below --speed: it is the one "
                        "deliberately large motion of the run)")
    p.add_argument("--init_settle", type=float, default=2.0,
                   help="seconds to wait after the init command before the first observation")

    p.add_argument("--max_steps", type=int, default=0,
                   help="server queries before stopping; 0 = until Ctrl-C")
    p.add_argument("--record_dir", type=Path, default=None,
                   help="write one MP4 per camera + trajectory.jsonl here (streamed per step)")
    p.add_argument("--record_fps", type=float, default=10.0,
                   help="FPS stamped into the MP4s; affects playback speed only, not the data")

    p.add_argument("--dry_run", action="store_true",
                   help="never issue a motion command: arms are not enabled, JointCtrl/GripperCtrl "
                        "are printed instead of sent")
    p.add_argument("--dry_run_sensors", choices=["synthetic", "hardware"], default="synthetic",
                   help="--dry_run only: 'synthetic' needs no pyrealsense2/piper_sdk at all; "
                        "'hardware' reads the real cameras and the real joint feedback (still no "
                        "motion)")
    p.add_argument("--dry_run_state", type=csv_floats, default=None,
                   help="--dry_run --dry_run_sensors synthetic: the RAW state to report, "
                        "state_dim comma-separated floats. Default: qjoint_mean.")
    p.add_argument("--feedback_timeout_s", type=float, default=3.0,
                   help="how long to wait for the first CAN joint message before declaring the "
                        "bus dead. Raise it if your bring-up is slow; it never shortens a wait.")
    p.add_argument("--enable_timeout_s", type=float, default=5.0,
                   help="how long to wait for all six motors to report driver_enable_status "
                        "before giving up. A timeout is an error, never a partial enable.")
    p.add_argument("--verbose", action="store_true", help="print every arm command, not just a "
                                                          "per-step summary")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- setup helpers
def resolve_state_dim(args: argparse.Namespace, qjoint_mean: Optional[np.ndarray]) -> int:
    if args.state_dim > 0:
        state_dim = int(args.state_dim)
    elif qjoint_mean is not None:
        state_dim = int(qjoint_mean.shape[0])
        log(f"state_dim={state_dim} inferred from qjoint_mean in {args.stats_path}")
    else:
        raise ValueError("state_dim is unknown: pass --stats_path (preferred) or --state_dim")
    if state_dim not in (7, 14):
        raise ValueError(f"state_dim={state_dim}: this client only knows the 7-d single-arm and "
                         f"14-d bimanual PiPER layouts")
    if qjoint_mean is not None and qjoint_mean.shape[0] != state_dim:
        raise ValueError(f"--state_dim {state_dim} disagrees with len(qjoint_mean)="
                         f"{qjoint_mean.shape[0]} in {args.stats_path}")
    return state_dim


def driven_arm_names(arms: str) -> List[str]:
    return ["left", "right"] if arms == "both" else [arms]


def build_arms(args: argparse.Namespace, state_dim: int, use_hardware: bool,
               synthetic_state: Optional[np.ndarray]) -> Dict[str, PiperArm]:
    """Open every arm the policy's STATE covers (reading is not moving), driven or not."""
    driven = driven_arm_names(args.arms)
    if state_dim == 14:
        needed = ["left", "right"]
        if len(driven) == 1:
            log(f"--arms {args.arms}: the {driven[0]} arm is driven; the other arm is read for the "
                f"14-d observation and receives NO command (never zero-padded)")
    else:
        if args.arms == "both":
            raise ValueError("state_dim=7 describes a single arm: pass --arms left or --arms right")
        needed = list(driven)

    can_names = {"left": args.left_can, "right": args.right_can}
    arms: Dict[str, PiperArm] = {}
    for name in needed:
        can_name = (can_names[name] or "").strip()
        if not can_name:
            raise ValueError(f"arm {name} is required (state_dim={state_dim}, --arms {args.arms}) "
                             f"but --{name}_can is empty")
        slice_ = slice(0, 7) if (name == "left" or state_dim == 7) else slice(7, 14)
        arms[name] = PiperArm(
            name=name,
            can_name=can_name,
            gripper_max=args.max_gripper,
            # An arm that is read but not driven must never be enabled or commanded.
            dry_run=bool(args.dry_run) or (name not in driven),
            use_hardware=use_hardware,
            feedback_timeout_s=args.feedback_timeout_s,
            enable_timeout_s=args.enable_timeout_s,
            synthetic_state=None if use_hardware else synthetic_state[slice_],
        )
    return arms


def read_state(arms: Dict[str, PiperArm], state_dim: int) -> np.ndarray:
    if state_dim == 7:
        return next(iter(arms.values())).read_state()
    return merge_bimanual_action(arms["left"].read_state(), arms["right"].read_state())


def action_slices(action_dim: int, driven: Sequence[str]) -> Dict[str, slice]:
    """Which slice of the action vector drives which arm."""
    if action_dim == 7:
        if len(driven) != 1:
            raise ValueError(f"the policy returns a 7-d action but --arms selects {list(driven)}; "
                             f"pass --arms left or --arms right")
        return {driven[0]: slice(0, 7)}
    if action_dim == 14:
        return {name: (slice(0, 7) if name == "left" else slice(7, 14)) for name in driven}
    raise ValueError(f"unsupported action_dim={action_dim} (expected 7 or 14)")


def state_slice_for_action(action_dim: int, state_dim: int, driven: Sequence[str]) -> slice:
    """Slice of the measured state that lines up dim-for-dim with the action vector.

    Only two pairings are meaningful for this arm layout: the action covers the same arms as the
    state (14/14 or 7/7), or a single-arm policy is driving one arm of a bimanual observation.
    """
    if action_dim == state_dim:
        return slice(0, state_dim)
    if action_dim == 7 and state_dim == 14:
        return slice(0, 7) if driven[0] == "left" else slice(7, 14)
    raise ValueError(f"action_dim={action_dim} cannot be paired with state_dim={state_dim}: the "
                     f"checkpoint's action and state layouts disagree")


def move_to_init_pose(args: argparse.Namespace, arms: Dict[str, PiperArm], state_dim: int,
                      qjoint_mean: Optional[np.ndarray]) -> None:
    if args.init_pose == "none":
        log("init pose: none -- starting from the arms' current pose")
        return
    driven = driven_arm_names(args.arms)
    if args.init_pose == "stats":
        if qjoint_mean is None:
            raise ValueError("--init_pose stats needs --stats_path (qjoint_mean is the target pose)")
        target = qjoint_mean.astype(np.float32)
        log(f"init pose: qjoint_mean from {args.stats_path} (training-distribution mean pose)")
    else:
        target = np.zeros(state_dim, dtype=np.float32)
        warn("init pose: ZERO. The all-zero pose is not where the training episodes start, so the "
             "first observation is off-distribution and the first action may be a large swing.")

    for name in driven:
        arm = arms[name]
        sl = slice(0, 7) if (name == "left" or state_dim == 7) else slice(7, 14)
        cmd7 = target[sl]
        current = arm.read_state()
        max_delta = float(np.max(np.abs(cmd7[:6] - current[:6])))
        log(f"init pose {name}: max |dq| = {max_delta:.3f} rad -> "
            f"{np.round(cmd7, 4).tolist()} at speed {args.init_speed}")
        # Deliberately NOT rate-limited: this single, operator-supervised move is meant to cover
        # the whole distance at a reduced speed. Rate-limiting it would leave the arm part-way
        # and silently report an init pose it never reached.
        arm.send(cmd7, args.init_speed, args.gripper_effort, verbose=True)
    if args.init_settle > 0:
        time.sleep(args.init_settle)


# --------------------------------------------------------------------------- main loop
def run(args: argparse.Namespace) -> int:
    qjoint_mean = load_qjoint_mean(args.stats_path) if args.stats_path is not None else None
    state_dim = resolve_state_dim(args, qjoint_mean)
    driven = driven_arm_names(args.arms)
    use_hardware = (not args.dry_run) or args.dry_run_sensors == "hardware"

    if args.dry_run:
        log(f"DRY RUN: no motion command will be issued (sensors={args.dry_run_sensors})")
    else:
        log(f"LIVE: the {' and '.join(driven)} arm(s) WILL MOVE on the first server reply")

    # A disabled limiter must announce itself here, not only in run_client.sh: this module is
    # also run directly (`python -m sim2real.piper_client ... --max_joint_delta 0`).
    if args.max_joint_delta <= 0:
        warn(f"--max_joint_delta {args.max_joint_delta} DISABLES the per-step joint rate limit. "
             f"Every joint target the policy emits is passed straight to the arm, subject only "
             f"to the mechanical clamp, so a single off-distribution chunk can command a "
             f"full-speed swing across the workspace.")
    else:
        log(f"rate limit: |dq| <= {args.max_joint_delta} rad per command (joint dims only; "
            f"gripper dims are normalized [0,1] and are never rate-limited)")

    synthetic_state = None
    if not use_hardware:
        if args.dry_run_state is not None:
            synthetic_state = args.dry_run_state
        elif qjoint_mean is not None:
            synthetic_state = qjoint_mean.astype(np.float32)
            warn("no hardware: reporting qjoint_mean as the joint state")
        else:
            synthetic_state = np.zeros(state_dim, dtype=np.float32)
            warn("no hardware and no --stats_path: reporting an ALL-ZERO joint state, which is "
                 "outside the training distribution -- the actions are wire checks, nothing more")
        if synthetic_state.shape[0] != state_dim:
            raise ValueError(f"--dry_run_state has {synthetic_state.shape[0]} values, expected "
                             f"state_dim={state_dim}")

    send_wh = None
    if args.send_width > 0 and args.send_height > 0:
        send_wh = (args.send_width, args.send_height)
    elif args.send_width > 0 or args.send_height > 0:
        raise ValueError("--send_width and --send_height must be set together")

    log(f"cameras (policy order): {args.camera_names}")
    rig = CameraRig(args.camera_names, args.camera_serials,
                    (args.capture_width, args.capture_height), args.camera_fps,
                    use_hardware=use_hardware, send_wh=send_wh)
    arms = build_arms(args, state_dim, use_hardware, synthetic_state)
    recorder = Recorder(args.record_dir, args.camera_names, args.record_fps) \
        if args.record_dir is not None else None

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
    sock.setsockopt(zmq.SNDTIMEO, args.timeout_ms)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(args.server_address)

    stopped_by = STOPPED_ERROR
    step = 0
    totals = {"n_rate_limited": 0, "n_joint_clamped": 0, "server_n_clipped": 0}
    try:
        # use_bin_type=True is the default only from msgpack 1.0 on. Stating it keeps the
        # jpeg payloads below on the msgpack *bin* type on an older msgpack, where the
        # default would send them as *raw* and the server (unpackb(raw=False)) would try to
        # utf-8-decode them into a str and reject the frame. Same flag as test_client.py.
        sock.send(msgpack.packb({"ping": True}, use_bin_type=True))
        pong = msgpack.unpackb(sock.recv(), raw=False)
        if not pong.get("ok"):
            raise RuntimeError(f"server did not answer the health check: {pong}")
        log(f"server alive at {args.server_address}")

        move_to_init_pose(args, arms, state_dim, qjoint_mean)

        camera_check_done = False
        arm_slices: Dict[str, slice] = {}
        commanded_idx: List[int] = []
        state_to_action: Optional[slice] = None  # how the action vector lines up with the state
        while True:
            frames = rig.read()
            state = read_state(arms, state_dim)
            request = {
                "images": {name: encode_jpeg(frame, args.jpeg_quality)
                           for name, frame in zip(args.camera_names, frames)},
                "state": [float(v) for v in state],
            }
            t0 = time.time()
            sock.send(msgpack.packb(request, use_bin_type=True))
            reply = msgpack.unpackb(sock.recv(), raw=False)
            round_trip_ms = (time.time() - t0) * 1000.0
            if "error" in reply:
                raise RuntimeError(f"server error: {reply['error']}")

            chunk = np.asarray(reply["action_chunk"], dtype=np.float32)
            if chunk.ndim != 2:
                raise RuntimeError(f"action_chunk has shape {chunk.shape}, expected (chunk_size, "
                                   f"action_dim)")
            if not np.all(np.isfinite(chunk)):
                raise RuntimeError("action_chunk contains non-finite values")
            action_dim = int(chunk.shape[1])

            if not camera_check_done:
                # Both checks run BEFORE the first command leaves the client, so a mis-configured
                # camera order or arm selection stops the run instead of moving the wrong arm.
                mapping = match_camera_names(args.camera_names, list(reply["camera_names"]))
                log("camera mapping (policy order): " +
                    ", ".join(f"{cam} <- {sent}" for cam, sent in mapping.items()))
                arm_slices = action_slices(action_dim, driven)
                commanded_idx = sorted(i for sl in arm_slices.values()
                                       for i in range(sl.start, sl.stop))
                state_to_action = state_slice_for_action(action_dim, state_dim, driven)
                log(f"head_type={reply.get('head_type')} action_dim={action_dim} "
                    f"chunk_size={chunk.shape[0]} instruction={reply.get('instruction')!r}")
                log("action slices: " + ", ".join(
                    f"{name}=[{sl.start}:{sl.stop}]" for name, sl in arm_slices.items()))
                camera_check_done = True

            horizon = max(1, min(int(args.chunk_horizon), chunk.shape[0]))
            if horizon < args.chunk_horizon and step == 0:
                warn(f"--chunk_horizon {args.chunk_horizon} > chunk_size {chunk.shape[0]}; "
                     f"executing {horizon} step(s) per query")
            period = 0.0 if args.hz <= 0 else 1.0 / float(args.hz)
            if horizon > 1 and period == 0.0 and step == 0:
                warn("--hz <= 0 with --chunk_horizon > 1: chunk steps are issued back to back")

            # Rate-limit reference: the measured pose for chunk step 0, then the command that was
            # actually applied for the steps after it.
            reference = state[state_to_action].copy()
            grip_idx = gripper_indices_for(action_dim)

            applied_steps: List[Dict[str, Optional[List[float]]]] = []
            n_rate_limited = 0
            n_joint_clamped = 0
            interrupted = False
            try:
                for k in range(horizon):
                    t_step = time.time()
                    target, n_lim = rate_limit_joints(chunk[k], reference, args.max_joint_delta,
                                                      grip_idx, commanded_idx)
                    n_rate_limited += n_lim
                    if n_lim:
                        warn(f"step {step}.{k}: rate-limited {n_lim} joint(s) to |dq| <= "
                             f"{args.max_joint_delta} rad")
                    applied_row: Dict[str, Optional[List[float]]] = {"left": None, "right": None}
                    for name in driven:
                        sl = arm_slices[name]
                        applied7, n_clamp = arms[name].send(target[sl], args.speed,
                                                            args.gripper_effort, args.verbose)
                        n_joint_clamped += n_clamp
                        target[sl] = applied7
                        applied_row[name] = [float(v) for v in applied7]
                    applied_steps.append(applied_row)
                    reference = target
                    if k < horizon - 1 and period > 0:
                        time.sleep(max(0.0, period - (time.time() - t_step)))
            except KeyboardInterrupt:
                # Finish the bookkeeping first: commands that already went out must appear in the
                # log, otherwise an aborted chunk leaves the arms somewhere the record cannot explain.
                interrupted = True

            server_n_clipped = int(reply.get("n_clipped", 0) or 0)
            totals["n_rate_limited"] += n_rate_limited
            totals["n_joint_clamped"] += n_joint_clamped
            totals["server_n_clipped"] += server_n_clipped
            server_ms = float(reply.get("elapsed_ms") or 0.0)
            log(f"step {step} | rt={round_trip_ms:.0f}ms server={server_ms:.0f}ms "
                f"| chunk{tuple(chunk.shape)} applied={len(applied_steps)} "
                f"| rate_limited={n_rate_limited} "
                f"joint_clamped={n_joint_clamped} server_clipped={server_n_clipped}")

            if recorder is not None:
                recorder.write_frames(frames)
                recorder.log_row({
                    "step_id": step,
                    "timestamp": time.time(),
                    "qpos": [float(v) for v in state],            # RAW model units, as sent
                    "action_chunk": chunk.astype(float).tolist(),  # denormalized, as received
                    "applied": applied_steps,                      # per arm, model units, as sent
                    "round_trip_ms": round_trip_ms,
                    "server_elapsed_ms": reply.get("elapsed_ms"),
                    "server_n_clipped": server_n_clipped,
                    "n_rate_limited": n_rate_limited,
                    "n_joint_clamped": n_joint_clamped,
                    "instruction": reply.get("instruction"),
                })

            step += 1
            if interrupted:
                raise KeyboardInterrupt
            if args.max_steps > 0 and step >= args.max_steps:
                stopped_by = STOPPED_MAX_STEPS
                break
    except KeyboardInterrupt:
        stopped_by = STOPPED_KEYBOARD
        print()
        log("Ctrl-C received, stopping")
    except Exception as exc:  # noqa: BLE001 - the reason is recorded, then re-raised context-free
        stopped_by = STOPPED_ERROR
        error(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        log(f"stopped_by={stopped_by} after {step} step(s) | totals: "
            f"rate_limited={totals['n_rate_limited']} joint_clamped={totals['n_joint_clamped']} "
            f"server_clipped={totals['server_n_clipped']}")
        if recorder is not None:
            # Last line of the JSONL, so an aborted rollout is distinguishable from a finished one.
            recorder.log_row({"stopped_by": stopped_by, "steps": step, **totals})
            recorder.close()
        rig.close()
        sock.close(0)
        ctx.term()
    return 0 if stopped_by in (STOPPED_MAX_STEPS, STOPPED_KEYBOARD) else 1


def main() -> int:
    args = parse_args()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
