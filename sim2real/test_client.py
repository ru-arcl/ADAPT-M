#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hardware-free correctness gate for the sim2real action server.

Speaks the exact same ZMQ REQ / msgpack wire as `sim2real/piper_client.py`, but reads no
cameras and drives no arms, so it can be run from any machine that can reach the GPU host.
It answers the three questions you want answered *before* an arm is powered:

  1. does the wire work end to end (ping, request schema, reply schema, shapes, finiteness)?
  2. is the policy output physically plausible (inside the training envelope from --stats_path,
     inside the Piper mechanical joint limits after the sim->real conversion)?
  3. how big is the FIRST command? `||action_chunk[0] - state||` is the single most useful
     pre-flight number: a large value means the arm's very first move is a big swing.

The same frames are sent on every request on purpose. On a CVAE checkpoint, with the server's
default `--deterministic 1`, the reply must then be identical every time; a drifting chunk
means the server carries hidden state (an accidental history buffer) or is still sampling its
prior. The diffusion / flow-matching / normalizing-flow heads sample intrinsically and cannot
be made deterministic, so `--expect_deterministic` defaults to `-1` (auto) and skips that check
for them, based on the `head_type` the server reports.

Exit code is 0 only if every check passes, 1 otherwise, so this is usable as a CI/pre-flight
gate in front of `run_client.sh`.

Needs only pyzmq + msgpack + numpy + pillow (no torch, no GPU, no robot). pyzmq and msgpack
are NOT in the repo's requirements.txt, which covers training only: `pip install pyzmq msgpack`.

Usage:
    # 1. wire only -- synthetic frames, zero state (validates the WIRE, NOT the POLICY)
    python -m sim2real.test_client --server_address tcp://127.0.0.1:5600

    # 2. real correctness check -- one image per camera, named after the camera
    #    (e.g. head_camera.jpg / left_hand_camera.jpg / right_hand_camera.jpg)
    python -m sim2real.test_client \
        --server_address tcp://<gpu-host>:5600 \
        --image_dir /path/to/one_frame_per_camera \
        --stats_path /path/to/dataset_stats_all_task.pkl \
        --state mean \
        --n_requests 3
"""

import argparse
import io
import pickle
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Pure-numpy unit layer. Imported so the mechanical-limit check below runs the EXACT
# conversion piper_client.py will run on the real arm -- no second copy of the math.
# NOTE: we deliberately do NOT import rl/common/sac_io.py::NormStats for the stats: it
# imports torch and monkey-patches torch.load at module load, and this test must stay
# runnable in a light env with no torch.
from sim2real.robotwin_piper_utils import (
    LEFT_ARM_SLICE,
    LEFT_GRIPPER_INDEX,
    PIPER_GRIPPER_MAX_CONTROL_YOUR_ROBOT,
    RIGHT_ARM_SLICE,
    RIGHT_GRIPPER_INDEX,
    clip_piper_joint_cmd,
    robotwin_action_to_piper_action,
)

# --- wire contract (must match sim2real/action_server.py) -------------------------------
REQUIRED_REPLY_KEYS = ("action", "action_chunk", "raw_action_chunk", "instruction",
                       "task_id", "head_type", "camera_names", "n_clipped", "elapsed_ms")

# Camera-key aliases the server resolves. Mirrors action_server.py's table; kept here only to
# build the discovery request below, never to rename anything the user passed.
SERVER_CAMERA_ALIASES = {
    "head_camera": ("head", "head_camera", "front"),
    "left_hand_camera": ("left", "left_camera", "left_hand_camera"),
    "right_hand_camera": ("right", "right_camera", "right_hand_camera"),
}
# LIBERO camera names are NOT in the alias table and must be sent under their exact names
# (sft/train_sft.py:285 -- dataset == "libero_spatial" -> ["agentview", "eye_in_hand"]).
LIBERO_CAMERA_NAMES = ("agentview", "eye_in_hand")
# What we send when we cannot learn the policy's camera_names beforehand: one frame per
# canonical name, so whichever subset the policy asks for resolves. Extra keys are ignored
# by the server; the reply tells us the real camera_names and we narrow to them afterwards.
DISCOVERY_CAMERA_KEYS = tuple(SERVER_CAMERA_ALIASES) + LIBERO_CAMERA_NAMES

# --- test-only constants ----------------------------------------------------------------
# Synthetic frame size. Only the aspect ratio is meaningful (the policy resizes to its own
# head_image_size internally); 640x480 just matches the usual RealSense colour stream so the
# request payload size is representative of a real run.
DEFAULT_SYNTHETIC_WH = (640, 480)
SYNTHETIC_JPEG_QUALITY = 90
# The first request pays model warm-up + CUDA context creation on the server (tens of seconds
# for a 2B backbone), so the default receive timeout is deliberately generous.
DEFAULT_TIMEOUT_MS = 180000
# train_sft.py --state_dim default (RoboTwin bimanual: [L j1..j6, L grip, R j1..j6, R grip]).
DEFAULT_STATE_DIM = 14
# Repeatability tolerance on the denormalized chunk, in radians. GPU kernels are not bitwise
# deterministic across calls, but ~1e-3 rad (0.06 deg) is far below anything mechanically
# meaningful, while a still-sampling prior moves joint dims by O(0.1 rad).
REPEATABILITY_TOL_RAD = 1e-3
# Heads whose sampling is INTRINSIC. The server's --deterministic 1 only replaces the CVAE
# latent draw with the prior mean (adaptm_policy.py::_use_prior_mean); the diffusion,
# flow-matching and normalizing-flow heads draw a fresh base sample on every call
# (models/qwenvl_{diffusion,flowmatch,nf}_model.py::predict_action), so identical inputs
# legitimately give different chunks and the repeatability check below cannot apply.
SAMPLING_HEAD_TYPES = ("diffusion", "flowmatch", "nf")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")


def _import_wire():
    """Import pyzmq + msgpack lazily, matching action_server.py::_import_wire.

    They are deployment-only dependencies (the training env does not have them), so keeping
    them out of the module import path lets check_sim2real.py import this module anywhere.
    """
    try:
        import msgpack
        import zmq
    except ImportError as exc:
        raise SystemExit(f"[error] {exc}. the test client needs: pip install pyzmq msgpack")
    return zmq, msgpack


class CheckLog:
    """Collects every check result so the run reports all of them, then exits non-zero."""

    def __init__(self):
        self.failed = []

    def ok(self, name, detail=""):
        print(f"[ok  ] {name}" + (f" -- {detail}" if detail else ""))

    def fail(self, name, detail):
        self.failed.append(name)
        print(f"[FAIL] {name} -- {detail}")

    def skip(self, name, why):
        print(f"[skip] {name} -- {why}")


# ----------------------------------------------------------------------------------------
# frames
# ----------------------------------------------------------------------------------------
def _encode_jpeg(rgb_hwc):
    buf = io.BytesIO()
    Image.fromarray(rgb_hwc, mode="RGB").save(buf, format="JPEG", quality=SYNTHETIC_JPEG_QUALITY)
    return buf.getvalue()


def synthetic_frame(camera_key, wh):
    """A deterministic, camera-specific test pattern (no RNG state, no wall clock).

    The seed is crc32 of the camera key, so the frame sent for a given camera is identical
    across requests, across runs and regardless of which other cameras were sent.
    """
    w, h = wh
    seed = zlib.crc32(camera_key.encode("utf-8"))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.empty((h, w, 3), np.float32)
    img[..., 0] = 255.0 * xx / max(w - 1, 1)
    img[..., 1] = 255.0 * yy / max(h - 1, 1)
    img[..., 2] = float(seed % 256)
    # A per-camera block, so a dumped frame is visually attributable to its camera key.
    bh, bw = max(h // 4, 1), max(w // 4, 1)
    by, bx = int((seed >> 8) % max(h - bh, 1)), int(seed % max(w - bw, 1))
    img[by:by + bh, bx:bx + bw, :] = 255.0 - img[by:by + bh, bx:bx + bw, :]
    return _encode_jpeg(img.astype(np.uint8))


def load_image_dir(image_dir):
    """dir -> {filename stem (lowercased): jpeg bytes}, sorted by name.

    The stem IS the camera key on the wire, so name the files after the policy's cameras
    (head_camera.jpg, ...) or after an alias the server accepts (head.jpg, wrist.jpg, ...).
    """
    d = Path(image_dir).expanduser()
    if not d.is_dir():
        raise NotADirectoryError(f"--image_dir is not a directory: {d}")
    paths = sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise FileNotFoundError(f"no {'/'.join(IMAGE_SUFFIXES)} files in {d}")
    out = {}
    for p in paths:
        key = p.stem.lower()
        if key in out:
            raise ValueError(f"two files map to camera key {key!r} in {d}; stems must be unique")
        if p.suffix.lower() in (".jpg", ".jpeg"):
            out[key] = p.read_bytes()
        else:
            # The wire carries JPEG bytes; re-encode anything else rather than hoping the
            # server's decoder accepts it.
            with Image.open(p) as im:
                out[key] = _encode_jpeg(np.asarray(im.convert("RGB")))
            print(f"[test] re-encoded {p.name} to jpeg for the wire")
    return out


# ----------------------------------------------------------------------------------------
# stats / state
# ----------------------------------------------------------------------------------------
def load_stats(stats_path):
    with open(stats_path, "rb") as f:
        stats = pickle.load(f)
    out = {}
    for k in ("action_mean", "action_std", "qjoint_mean", "qjoint_std", "action_min", "action_max"):
        if k in stats:
            out[k] = np.asarray(stats[k], np.float32)
    return out


def parse_state(spec, stats, state_dim_fallback):
    """--state -> (state vector, human-readable description of where it came from)."""
    spec = (spec or "").strip()
    if spec.lower() == "mean":
        if not stats or "qjoint_mean" not in stats:
            raise ValueError("--state mean needs --stats_path with a 'qjoint_mean' key")
        return stats["qjoint_mean"].astype(np.float32).copy(), "qjoint_mean from --stats_path"
    if spec:
        vec = np.asarray([float(x) for x in spec.split(",")], np.float32)
        return vec, "--state"
    dim = int(stats["qjoint_mean"].shape[0]) if (stats and "qjoint_mean" in stats) else state_dim_fallback
    src = "zeros (length from --stats_path qjoint_mean)" if (stats and "qjoint_mean" in stats) \
        else f"zeros (length from --state_dim={state_dim_fallback})"
    return np.zeros(dim, np.float32), src


# ----------------------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------------------
def is_absolute_joint_action(camera_names, action_dim):
    """True when the action is an absolute Piper joint target and the sim->real check applies.

    RoboTwin/Piper actions are absolute joint targets (7-d single arm, 14-d bimanual). LIBERO
    actions are 7-d end-effector DELTAS, so the mechanical-limit and first-step-jump checks
    are meaningless there; the camera names are the only discriminator on the wire.
    """
    if set(camera_names or ()) & set(LIBERO_CAMERA_NAMES):
        return False
    return action_dim in (7, 14)


def resolve_camera_keys(sent_keys, camera_names):
    """Replay the server's alias resolution locally.

    Returns ({camera name: [keys we sent that it accepts]}, [keys nothing consumed]). Two keys
    matching one camera is ambiguous -- which one wins is the server's alias order, not ours.
    """
    matched, used = {}, set()
    for cam in camera_names:
        accepted = set(SERVER_CAMERA_ALIASES.get(cam, ())) | {cam}
        hits = [k for k in sent_keys if k in accepted]
        matched[cam] = hits
        used.update(hits)
    return matched, [k for k in sent_keys if k not in used]


def piper_reachability(chunk, gripper_max):
    """How much of the chunk the real client would have to clamp. Reports, never modifies.

    Returns (n_joint_clamped, n_joint_entries, n_gripper_out_of_range).
    """
    n_joint_clamped = 0
    n_gripper_oob = 0
    action_dim = chunk.shape[1]
    grip_idx = [LEFT_GRIPPER_INDEX] if action_dim == 7 else [LEFT_GRIPPER_INDEX, RIGHT_GRIPPER_INDEX]
    arm_slices = [LEFT_ARM_SLICE] if action_dim == 7 else [LEFT_ARM_SLICE, RIGHT_ARM_SLICE]
    for step in chunk:
        raw = robotwin_action_to_piper_action(step, gripper_max=gripper_max)
        for sl in arm_slices:
            _, n = clip_piper_joint_cmd(raw[sl])
            n_joint_clamped += int(n)
        # robotwin_gripper_to_piper silently saturates to [0,1]; count it here so it is visible.
        n_gripper_oob += int(np.sum((step[grip_idx] < 0.0) | (step[grip_idx] > 1.0)))
    n_joint_entries = chunk.shape[0] * sum(sl.stop - sl.start for sl in arm_slices)
    return n_joint_clamped, n_joint_entries, n_gripper_oob


def print_per_dim_table(chunks, stats):
    """min/max per action dim over every chunk received, against the training envelope."""
    stacked = np.concatenate(chunks, axis=0)            # (n_requests * chunk_size, action_dim)
    lo = stats.get("action_min") if stats else None
    hi = stats.get("action_max") if stats else None
    have_env = lo is not None and hi is not None and lo.shape[0] == stacked.shape[1]
    header = "        dim        min        max"
    if have_env:
        header += " |  train_min  train_max |  out%"
    print(f"[test] per-dim range over {len(chunks)} x {chunks[0].shape} denormalized chunk(s)")
    print(header)
    n_out_total = 0
    for d in range(stacked.shape[1]):
        col = stacked[:, d]
        line = f"        {d:3d}  {col.min():9.4f}  {col.max():9.4f}"
        if have_env:
            n_out = int(np.sum((col < lo[d]) | (col > hi[d])))
            n_out_total += n_out
            line += f" | {lo[d]:10.4f} {hi[d]:10.4f} | {100.0 * n_out / col.size:5.1f}"
        print(line)
    if have_env:
        frac = n_out_total / stacked.size
        print(f"[test] outside [action_min, action_max]: {n_out_total}/{stacked.size} "
              f"entries ({100.0 * frac:.2f}%)")
        return frac
    return None


# ----------------------------------------------------------------------------------------
# request loop
# ----------------------------------------------------------------------------------------
def build_images(camera_keys, image_bytes_by_stem, wh):
    """{camera key: jpeg bytes} for one request. Raises if a needed frame is missing."""
    if image_bytes_by_stem is None:
        return {k: synthetic_frame(k, wh) for k in camera_keys}
    missing = [k for k in camera_keys if k not in image_bytes_by_stem]
    if missing:
        raise KeyError(f"no image file for camera(s) {missing}; "
                       f"--image_dir provides {sorted(image_bytes_by_stem)}")
    return {k: image_bytes_by_stem[k] for k in camera_keys}


def send_request(sock, msgpack, payload):
    t0 = time.time()
    sock.send(msgpack.packb(payload, use_bin_type=True))
    reply = msgpack.unpackb(sock.recv(), raw=False)
    return reply, (time.time() - t0) * 1000.0


def main():
    ap = argparse.ArgumentParser(
        description="hardware-free wire + sanity test for sim2real/action_server.py")
    ap.add_argument("--server_address", default="tcp://127.0.0.1:5600",
                    help="ZMQ address of the action server (default: %(default)s)")
    ap.add_argument("--image_dir", default="",
                    help="directory with one image per camera, filename stem == camera name "
                         "(or a server-accepted alias). Omit to send synthetic frames, which "
                         "validate the WIRE only, not the POLICY.")
    ap.add_argument("--state", default="",
                    help="comma-separated RAW state (radians + gripper 0..1). Default: zeros. "
                         "Pass 'mean' to use qjoint_mean from --stats_path, i.e. the mean "
                         "training pose -- the only state for which the first-step jump below "
                         "is meaningful without a robot.")
    ap.add_argument("--state_dim", type=int, default=DEFAULT_STATE_DIM,
                    help="length of the default zero state when --stats_path is not given "
                         "(default: %(default)s, the trainer's --state_dim default)")
    ap.add_argument("--n_requests", type=int, default=3)
    ap.add_argument("--stats_path", default="",
                    help="dataset stats pickle; enables the training-envelope report")
    ap.add_argument("--camera_names", default="",
                    help="comma list of camera keys to send, in policy order. Default: send "
                         "one frame per canonical camera name and let the server pick.")
    ap.add_argument("--chunk_size", type=int, default=0,
                    help="assert the reply's chunk_size (0 = infer from the first reply and "
                         "only check that every reply agrees)")
    ap.add_argument("--action_dim", type=int, default=0,
                    help="assert the reply's action_dim (0 = infer from the first reply)")
    ap.add_argument("--max_gripper", type=int, default=PIPER_GRIPPER_MAX_CONTROL_YOUR_ROBOT,
                    help="gripper raw-count maximum used for the sim->real conversion check; "
                         "must match the client's --max_gripper (default: %(default)s, the "
                         "control_your_robot stack; AgileX is PIPER_GRIPPER_MAX_AGX=80000). "
                         "TODO: set this to the stack the training data was "
                         "collected with -- it is not recoverable from the checkpoint.")
    ap.add_argument("--expect_deterministic", type=int, choices=[-1, 0, 1], default=-1,
                    help="require identical chunks for identical inputs. -1 (default) = auto: "
                         "required for a cvae head (the server's --deterministic 1 default), "
                         "skipped for the intrinsically sampling heads (%s), read back from the "
                         "reply's head_type. 1 / 0 force the check on / off."
                         % ", ".join(SAMPLING_HEAD_TYPES))
    ap.add_argument("--timeout_ms", type=int, default=DEFAULT_TIMEOUT_MS)
    ap.add_argument("--image_size", default="x".join(str(v) for v in DEFAULT_SYNTHETIC_WH),
                    help="WxH of the synthetic frames (default: %(default)s)")
    args = ap.parse_args()

    if args.n_requests < 1:
        ap.error("--n_requests must be >= 1")
    try:
        syn_w, syn_h = (int(v) for v in args.image_size.lower().split("x"))
    except (ValueError, TypeError):
        ap.error(f"--image_size must be WxH, got {args.image_size!r}")

    checks = CheckLog()

    stats = load_stats(args.stats_path) if args.stats_path else None
    if stats is not None:
        print(f"[test] stats {args.stats_path} keys={sorted(stats)}")

    state, state_src = parse_state(args.state, stats, args.state_dim)
    print(f"[test] state ({state.shape[0]}-d, RAW units) from {state_src}")
    if not args.state.strip():
        print("[warn] the default all-zero state is outside the training distribution; the "
              "first-step jump reported below is measured against a pose the robot is not in")

    images_by_stem = None
    if args.image_dir:
        images_by_stem = load_image_dir(args.image_dir)
        print(f"[test] loaded {len(images_by_stem)} frame(s) from {args.image_dir}: "
              f"{sorted(images_by_stem)}")
    else:
        print("[warn] no --image_dir: sending SYNTHETIC frames. This validates the WIRE only, "
              "NOT the POLICY -- the actions returned are meaningless. Re-run with real or "
              "RoboTwin-rendered frames before trusting any number below.")

    zmq, msgpack = _import_wire()
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
    sock.setsockopt(zmq.SNDTIMEO, args.timeout_ms)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(args.server_address)
    print(f"[test] connected {args.server_address} (timeout {args.timeout_ms} ms)")

    exit_code = 1
    try:
        # --- ping ------------------------------------------------------------------------
        try:
            ping_reply, ping_ms = send_request(sock, msgpack, {"ping": True})
        except zmq.Again:
            checks.fail("ping", f"no reply within {args.timeout_ms} ms -- server not running "
                                f"at {args.server_address}, or still loading the checkpoint")
            raise SystemExit(1)
        if ping_reply.get("ok") is True:
            checks.ok("ping", f"{ping_ms:.0f} ms")
        else:
            checks.fail("ping", f"expected {{'ok': True}}, got {ping_reply!r}")

        # --- which camera keys to send ----------------------------------------------------
        used_discovery = False
        if args.camera_names.strip():
            camera_keys = [c.strip() for c in args.camera_names.split(",") if c.strip()]
            key_src = "--camera_names"
        elif images_by_stem is not None:
            camera_keys = sorted(images_by_stem)
            key_src = "--image_dir filename stems"
        elif isinstance(ping_reply.get("camera_names"), list):
            # Not guaranteed by the wire contract (ping only owes us {"ok": true}), but if the
            # server volunteers its camera order, use it instead of the discovery superset.
            camera_keys = [str(c) for c in ping_reply["camera_names"]]
            key_src = "ping reply"
        else:
            camera_keys = list(DISCOVERY_CAMERA_KEYS)
            key_src = "discovery superset (the reply's camera_names narrows it)"
            used_discovery = True
        print(f"[test] image keys ({key_src}), in the order sent: {camera_keys}")
        sent_keys_first = list(camera_keys)

        # --- request loop -----------------------------------------------------------------
        chunks, raw_chunks, replies, round_trips = [], [], [], []
        shape_ref = None
        for i in range(args.n_requests):
            try:
                images = build_images(camera_keys, images_by_stem, (syn_w, syn_h))
            except KeyError as exc:
                checks.fail("images", str(exc))
                break
            try:
                reply, rt_ms = send_request(sock, msgpack,
                                            {"images": images, "state": state.tolist()})
            except zmq.Again:
                checks.fail(f"request[{i}]", f"no reply within {args.timeout_ms} ms; the REQ "
                                             f"socket cannot recover, aborting")
                break
            if "error" in reply:
                checks.fail(f"request[{i}]", f"server error: {reply['error']}")
                continue

            missing = [k for k in REQUIRED_REPLY_KEYS if k not in reply]
            if missing:
                checks.fail(f"reply[{i}] schema", f"missing key(s) {missing}")
                continue

            chunk = np.asarray(reply["action_chunk"], np.float32)
            raw_chunk = np.asarray(reply["raw_action_chunk"], np.float32)
            if chunk.ndim != 2:
                checks.fail(f"reply[{i}] action_chunk",
                            f"expected a (chunk_size, action_dim) 2-D array, got shape {chunk.shape}")
                continue
            if shape_ref is None:
                shape_ref = chunk.shape
            replies.append(reply)
            chunks.append(chunk)
            raw_chunks.append(raw_chunk)
            round_trips.append(rt_ms)
            print(f"[test] request[{i}] round_trip={rt_ms:7.1f} ms  server={reply['elapsed_ms']:7.1f} ms  "
                  f"chunk={chunk.shape}  n_clipped={reply['n_clipped']}  head={reply['head_type']}")
            if i == 0:
                print(f"       instruction={reply['instruction']!r}  task_id={reply['task_id']}")
                print(f"       policy camera order = {reply['camera_names']}")
                if images_by_stem is None and args.camera_names.strip() == "" \
                        and list(reply["camera_names"]) != camera_keys:
                    # Request 0 exercised the alias path; the rest use the exact names.
                    camera_keys = [str(c) for c in reply["camera_names"]]
                    print(f"[test] narrowed image keys to the policy camera order: {camera_keys}")

        if not chunks:
            checks.fail("requests", "no usable reply received")
            raise SystemExit(1)
        if len(chunks) == args.n_requests:
            checks.ok("requests", f"{len(chunks)}/{args.n_requests} answered, median round trip "
                                  f"{np.median(round_trips):.0f} ms")

        chunk_size, action_dim = shape_ref
        camera_names = [str(c) for c in replies[0]["camera_names"]]

        # --- which frame ended up on which camera -----------------------------------------
        matched, unconsumed = resolve_camera_keys(sent_keys_first, camera_names)
        ambiguous = {c: h for c, h in matched.items() if len(h) > 1}
        if ambiguous:
            print(f"[warn] ambiguous camera keys {ambiguous}: more than one key we sent is a "
                  f"valid alias for the same camera, so which frame the policy saw is decided "
                  f"by the server's alias order, not by you. Send exactly one key per camera.")
        if unconsumed and not used_discovery:
            print(f"[warn] frames {unconsumed} were sent but match none of the policy's cameras "
                  f"{camera_names}; they were ignored. Check the filenames.")
        if images_by_stem is not None:
            print("[warn] the physical camera -> key mapping is NOT verifiable from here: with "
                  "two views swapped the policy still answers, it just drives the wrong arm. "
                  "Confirm the mapping by eye against the training frames.")

        # --- shape ------------------------------------------------------------------------
        shape_errs = []
        for i, (c, rc, rep) in enumerate(zip(chunks, raw_chunks, replies)):
            if c.shape != shape_ref:
                shape_errs.append(f"reply[{i}] action_chunk {c.shape} != {shape_ref}")
            if rc.shape != shape_ref:
                shape_errs.append(f"reply[{i}] raw_action_chunk {rc.shape} != {shape_ref}")
            a0 = np.asarray(rep["action"], np.float32)
            if a0.shape != (action_dim,):
                shape_errs.append(f"reply[{i}] action {a0.shape} != ({action_dim},)")
            elif not np.array_equal(a0, c[0]):
                shape_errs.append(f"reply[{i}] action != action_chunk[0] "
                                  f"(max abs diff {np.abs(a0 - c[0]).max():.3e})")
        if args.chunk_size and chunk_size != args.chunk_size:
            shape_errs.append(f"chunk_size {chunk_size} != --chunk_size {args.chunk_size}")
        if args.action_dim and action_dim != args.action_dim:
            shape_errs.append(f"action_dim {action_dim} != --action_dim {args.action_dim}")
        if shape_errs:
            checks.fail("shape", "; ".join(shape_errs))
        else:
            checks.ok("shape", f"(chunk_size, action_dim) = ({chunk_size}, {action_dim}) on every "
                               f"reply, action == action_chunk[0]")

        # --- finiteness -------------------------------------------------------------------
        nonfinite = sum(int((~np.isfinite(a)).sum()) for a in chunks + raw_chunks)
        if nonfinite:
            checks.fail("finite", f"{nonfinite} non-finite value(s) in the returned chunks")
        else:
            checks.ok("finite", f"{sum(a.size for a in chunks + raw_chunks)} values checked")

        # --- repeatability ----------------------------------------------------------------
        # `expect_deterministic == -1` resolves against the head the server actually loaded:
        # only the CVAE head can be made deterministic. Forcing 1 on a sampling head would
        # fail a correctly-behaving server, so auto is the default.
        reply_head_type = str(replies[0].get("head_type", "") or "?")
        if args.expect_deterministic < 0:
            expect_deterministic = int(reply_head_type not in SAMPLING_HEAD_TYPES)
            why = (f"auto: head_type={reply_head_type} samples on every call"
                   if not expect_deterministic else f"auto: head_type={reply_head_type}")
        else:
            expect_deterministic = args.expect_deterministic
            why = f"--expect_deterministic {expect_deterministic}"

        if len(chunks) < 2:
            checks.skip("repeatability", "needs --n_requests >= 2")
        else:
            drift = max(float(np.abs(c - chunks[0]).max()) for c in chunks[1:])
            detail = f"max |chunk[k] - chunk[0]| = {drift:.3e} over identical inputs"
            if expect_deterministic and drift > REPEATABILITY_TOL_RAD:
                checks.fail("repeatability", detail + f" > {REPEATABILITY_TOL_RAD:g} ({why}); the "
                            "server is sampling (--deterministic 0) or carries hidden state "
                            "between requests. Pass --expect_deterministic 0 if sampling is "
                            "intended.")
            elif expect_deterministic:
                checks.ok("repeatability", detail + f" ({why})")
            else:
                checks.skip("repeatability", detail + f" ({why})")

        # --- server-side clipping ---------------------------------------------------------
        n_clipped = [int(r["n_clipped"]) for r in replies]
        if max(n_clipped) > 0:
            print(f"[warn] server clipped the action into the training envelope on "
                  f"{sum(1 for n in n_clipped if n)}/{len(n_clipped)} request(s) "
                  f"(max {max(n_clipped)} entries): the policy is off-distribution -- check the "
                  f"camera framing, the camera ORDER, and the init pose before running live")

        # --- ranges vs the training envelope ----------------------------------------------
        if stats is None:
            checks.skip("training envelope", "pass --stats_path to compare against action_min/max")
            print_per_dim_table(chunks, None)
        elif "action_min" not in stats or "action_max" not in stats:
            checks.skip("training envelope", f"{args.stats_path} has no action_min/action_max")
            print_per_dim_table(chunks, None)
        elif stats["action_min"].shape[0] != action_dim:
            checks.fail("training envelope",
                        f"stats action_min is {stats['action_min'].shape[0]}-d but the policy "
                        f"returns {action_dim}-d actions -- wrong --stats_path for this ckpt")
            print_per_dim_table(chunks, None)
        else:
            frac_out = print_per_dim_table(chunks, stats)
            checks.ok("training envelope", f"{100.0 * frac_out:.2f}% of entries outside "
                                           f"[action_min, action_max]")

        # --- sim->real: would the real client have to clamp? -------------------------------
        if not is_absolute_joint_action(camera_names, action_dim):
            checks.skip("piper joint limits",
                        f"action_dim={action_dim}, cameras={camera_names}: not a 7/14-d absolute "
                        f"Piper joint target (LIBERO actions are end-effector deltas)")
        else:
            tot_clamped = tot_entries = tot_grip = 0
            for c in chunks:
                n_c, n_e, n_g = piper_reachability(c, args.max_gripper)
                tot_clamped += n_c
                tot_entries += n_e
                tot_grip += n_g
            detail = (f"{tot_clamped}/{tot_entries} joint targets outside the Piper mechanical "
                      f"limits, {tot_grip} gripper value(s) outside [0,1] "
                      f"(gripper_max={args.max_gripper})")
            # Reported, never a hard failure: with synthetic frames the policy output is
            # meaningless by construction, and on the real rig the client clamps anyway.
            if tot_clamped or tot_grip:
                print(f"[warn] the real client would clamp part of this chunk: {detail}")
            checks.ok("piper joint limits", detail)

        # --- the pre-flight number: how big is the first command? -------------------------
        if not is_absolute_joint_action(camera_names, action_dim):
            checks.skip("first-step jump", "action is not an absolute joint target")
        elif state.shape[0] != action_dim:
            checks.skip("first-step jump",
                        f"state is {state.shape[0]}-d but the action is {action_dim}-d")
        else:
            delta = chunks[0][0] - state
            joint_idx = [i for i in range(action_dim)
                         if i not in (LEFT_GRIPPER_INDEX, RIGHT_GRIPPER_INDEX)]
            j_delta = np.abs(delta[joint_idx])
            worst = joint_idx[int(np.argmax(j_delta))]
            print(f"[test] first-step jump ||action_chunk[0] - state||_2 = {np.linalg.norm(delta):.4f}")
            print(f"       largest joint move: dim {worst} by {j_delta.max():.4f} rad "
                  f"({np.degrees(j_delta.max()):.1f} deg)")
            print(f"       gripper delta(s): "
                  f"{np.round(delta[[i for i in range(action_dim) if i not in joint_idx]], 4).tolist()}")
            print("[test] compare the largest joint move against the client's --max_joint_delta "
                  "(default 0.35 rad): anything above it means the first command is rate-limited, "
                  "which usually means the state you sent is not where the policy expects the arm")
            checks.ok("first-step jump", f"max joint delta {j_delta.max():.4f} rad on dim {worst}")

        exit_code = 1 if checks.failed else 0
    except SystemExit:
        pass
    finally:
        sock.close(0)
        ctx.term()

    print("=" * 72)
    if checks.failed:
        print(f"[test] RESULT: FAIL ({len(checks.failed)} check(s)): {checks.failed}")
    else:
        print("[test] RESULT: PASS" + ("" if args.image_dir else
              " -- WIRE ONLY (synthetic frames; this says nothing about policy quality)"))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
