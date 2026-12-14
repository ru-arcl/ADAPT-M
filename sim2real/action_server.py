"""ADAPT-M real-robot action server: one observation in, one action chunk out.

Runs on the GPU host. Loads an ADAPT-M checkpoint through
`sim2real.adaptm_policy.AdaptMPolicy` and answers one ZMQ REQ/REP request per observation
over msgpack. The policy is STATELESS: every request is an independent forward pass on the
CURRENT timestep only (camera frames + joint state) -- there is no rolling history buffer.
Each reply carries a whole `chunk_size`-step action chunk; the client decides how much of it
to execute open-loop before re-querying.

This server speaks MODEL/SIM units only: joint angles in RADIANS, gripper NORMALIZED [0, 1],
and every action is an ABSOLUTE joint target (never a delta). It does not know anything about
PiPER control units -- that conversion lives on the robot host
(`sim2real/robotwin_piper_utils.py`, used by `sim2real/piper_client.py`).

Wire protocol (ZMQ REP, msgpack):

  IN   {"ping": true}                                          -> {"ok": true}
  IN   {"images": {"<camera>": <raw jpeg bytes>, ...},         # keys cover policy.camera_names
        "state":  [float] * state_dim}                         # RAW units (rad + gripper 0..1)
  OUT  {"action":           [float] * action_dim,              # == action_chunk[0]
        "action_chunk":     [[float] * action_dim] * chunk_size,   # DENORMALIZED physical units
        "raw_action_chunk": [[float] * action_dim] * chunk_size,   # normalized (debug)
        "instruction":      str,
        "task_id":          int,
        "head_type":        str,
        "camera_names":     [str],     # the order the images were consumed in
        "n_clipped":        int,       # entries the policy clipped to the training envelope
        "elapsed_ms":       float}
  OUT  {"error": "<Type>: <message>"}  on any failure. A reply is ALWAYS sent (even for a
                                       malformed request) so the REQ/REP state machine stays
                                       usable; the traceback is printed server-side.

Camera ORDER is positional and cannot be validated at runtime: the k-th image handed to the
policy must be `policy.camera_names[k]` (which comes from the checkpoint's args.json). Requests
are keyed by camera NAME, reordered here, and the resolved mapping is logged on the first
request. A camera that cannot be resolved is an error -- never a blank substitute frame, which
would turn a wiring mistake into a plausible-looking but meaningless rollout.

The server only starts answering after the checkpoint is loaded (tens of seconds), so a `ping`
that times out during startup is expected, not a failure.

Extra deploy-only dependencies, not in requirements.txt:  pip install pyzmq msgpack

Usage:
    python -m sim2real.action_server \
        --ckpt /path/to/ckpt_step_XXXXXXX.pt \
        --vlm_path /path/to/InternVL2-8B \
        --dino_path /path/to/dinov2-small \
        --stats_path /path/to/dataset_stats_all_task.pkl \
        --instruction "Pick the blue bowl, then stack the small bowl with brown edge on it." \
        --task_id 0 --gpu 0 --port 5600

    (normally launched through sim2real/run_server.sh, which resolves the instruction and
     task_id from sim2real/configs/tasks.sh and prints a config banner.)

    The VLM backbone defaults to InternVL2-8B (--vlm_backbone internvl8b); a Qwen3-VL-2B
    checkpoint is served with --vlm_backbone qwen3vl --vlm_path /path/to/Qwen3-VL-2B-Instruct.
    --qwen_path is still accepted as a deprecated alias of --vlm_path.
"""

import argparse
import io
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# numpy-only modules: safe to import before CUDA_VISIBLE_DEVICES is set (see main()).
from sim2real.adaptm_policy import add_vlm_cli_args, resolve_vlm_cli_args  # noqa: E402
from sim2real.robotwin_piper_utils import LEFT_GRIPPER_INDEX, RIGHT_GRIPPER_INDEX  # noqa: E402

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 5600

# Request map keys this server understands. Anything else is ignored (with a one-time warning):
# the instruction and task_id are owned by the server CLI, not by the client, so that a whole
# rollout cannot silently change task mid-run.
REQUEST_KEYS = ("ping", "images", "state")

# Extra request keys accepted for each canonical camera name. The canonical name -- whatever
# the checkpoint's args.json produced, see AdaptMPolicy.camera_names -- is ALWAYS accepted;
# these aliases exist so the robot host may key its frames by its own rig vocabulary without
# knowing the training-time names. Names not listed here (e.g. LIBERO's "agentview" /
# "eye_in_hand") have no aliases and must be sent under their exact name.
CAMERA_ALIASES = {
    "head_camera": ("head", "head_camera", "front"),
    "left_hand_camera": ("left", "left_camera", "left_hand_camera"),
    "right_hand_camera": ("right", "right_camera", "right_hand_camera"),
}

# Tolerance for a one-time WARNING on the incoming state only; nothing is modified. Gripper
# dims are normalized [0, 1] in model space, so a value well outside that range almost always
# means the client skipped piper_gripper_to_robotwin() and is sending raw PiPER counts.
GRIPPER_RANGE_MARGIN = 0.05


def _import_wire():
    """Import pyzmq + msgpack lazily.

    They are deployment-only dependencies (the training env does not have them), and keeping
    them out of the module import path lets check_sim2real.py and the docs tooling import this
    module on a training-only machine.
    """
    try:
        import msgpack
        import zmq
    except ImportError as exc:
        raise SystemExit(f"[error] {exc}. the action server needs: pip install pyzmq msgpack")
    return zmq, msgpack


def accepted_request_keys(camera_name):
    """Every request key that resolves to `camera_name`, in precedence order (exact name first)."""
    keys = [camera_name]
    keys += [a for a in CAMERA_ALIASES.get(camera_name, ()) if a != camera_name]
    return keys


def resolve_camera_key(camera_name, images_field):
    """Return the request key supplying `camera_name`, or None if the request has no such image."""
    for key in accepted_request_keys(camera_name):
        if key in images_field:
            return key
    return None


def decode_image(buf, camera_name):
    """Decode raw encoded image bytes (jpeg/png) into an RGB PIL image, or raise."""
    if not isinstance(buf, (bytes, bytearray, memoryview)):
        raise TypeError(f"images[{camera_name!r}] must be raw encoded image bytes, "
                        f"got {type(buf).__name__}")
    raw = bytes(buf)
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception as exc:
        raise ValueError(f"images[{camera_name!r}]: cannot decode {len(raw)} bytes ({exc})") from exc
    return img.convert("RGB")


def prepare_images(images_field, camera_names, render_wh=None):
    """Decode the request's images and put them in policy camera order.

    Returns (list[PIL.Image] in `camera_names` order, {camera_name: request_key}).
    Raises on a missing/undecodable camera -- there is deliberately no blank-frame fallback.
    """
    if not isinstance(images_field, dict):
        raise TypeError(f"'images' must be a map of camera name -> encoded bytes, "
                        f"got {type(images_field).__name__}")
    images, mapping = [], {}
    for name in camera_names:
        key = resolve_camera_key(name, images_field)
        if key is None:
            raise KeyError(f"request has no image for camera {name!r}; request keys "
                           f"{sorted(images_field)}, accepted spellings "
                           f"{accepted_request_keys(name)}")
        img = decode_image(images_field[key], name)
        if render_wh is not None and img.size != render_wh:
            # The action head's image branch resizes to head_image_size internally (so only
            # aspect ratio survives), and so does the InternVL tiling (the aspect ratio picks
            # the tile grid). The Qwen processor, however, tiles the image at its NATIVE
            # resolution (datasets/dataset_multitask.py hands the un-resized PIL to
            # build_collate_fn), so with qwen3vl a 640x480 camera frame gives the VLM a
            # different token layout than the training frames did. BILINEAR matches
            # torchvision.transforms.Resize on PIL inputs, which is what training used.
            img = img.resize(render_wh, Image.BILINEAR)
        images.append(img)
        mapping[name] = key
    return images, mapping


def _gripper_indices(state_dim):
    """Model-space gripper dims for the two supported layouts; () for anything else.

    7 = single arm [j1..j6, grip], 14 = bimanual [L j1..j6, L grip, R j1..j6, R grip].
    """
    if state_dim == 7:
        return (LEFT_GRIPPER_INDEX,)
    if state_dim == 14:
        return (LEFT_GRIPPER_INDEX, RIGHT_GRIPPER_INDEX)
    return ()


def serve_forever(policy, sock, msgpack, instruction, task_id, render_wh=None):
    """Blocking single-threaded REP loop. Returns session counters on Ctrl-C."""
    gripper_idx = _gripper_indices(policy.state_dim)
    n_served = n_failed = 0
    total_clipped = 0
    total_ms = 0.0
    logged_mapping = False
    warned_gripper = False
    warned_keys = set()

    try:
        while True:
            payload = sock.recv()
            replied = False
            try:
                msg = msgpack.unpackb(payload, raw=False)
                if not isinstance(msg, dict):
                    raise TypeError(f"expected a msgpack map, got {type(msg).__name__}")

                if msg.get("ping"):
                    sock.send(msgpack.packb({"ok": True}))
                    continue

                unknown = sorted(k for k in msg if k not in REQUEST_KEYS and k not in warned_keys)
                if unknown:
                    warned_keys.update(unknown)
                    print(f"[warn] ignoring unrecognized request key(s) {unknown}: instruction and "
                          f"task_id come from this server's CLI, not from the request", flush=True)
                for field in ("images", "state"):
                    if field not in msg:
                        raise KeyError(f"request is missing required field {field!r}; "
                                       f"got keys {sorted(msg)}")

                t0 = time.perf_counter()
                images, mapping = prepare_images(msg["images"], policy.camera_names, render_wh)

                state = np.asarray(msg["state"], dtype=np.float32).reshape(-1)
                if state.shape[0] != policy.state_dim:
                    raise ValueError(f"state has {state.shape[0]} dims, policy expects "
                                     f"{policy.state_dim}")
                if not np.isfinite(state).all():
                    raise ValueError("state contains non-finite values")
                if not warned_gripper:
                    off = [i for i in gripper_idx
                           if not (-GRIPPER_RANGE_MARGIN <= float(state[i]) <= 1.0 + GRIPPER_RANGE_MARGIN)]
                    if off:
                        warned_gripper = True
                        print(f"[warn] state dim(s) {off} = {[round(float(state[i]), 4) for i in off]} "
                              f"lie outside the normalized gripper range [0, 1]; the policy was "
                              f"trained on gripper in [0, 1] -- is the client sending RAW PiPER "
                              f"counts? (see robotwin_piper_utils.piper_gripper_to_robotwin)",
                              flush=True)

                out = policy.predict(images=images, state=state,
                                     instruction=instruction, task_id=task_id)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                chunk = np.asarray(out["action_chunk"], dtype=np.float32)
                raw_chunk = np.asarray(out["raw_action_chunk"], dtype=np.float32)
                expected = (policy.chunk_size, policy.action_dim)
                if chunk.shape != expected:
                    raise RuntimeError(f"policy returned action_chunk{chunk.shape}, expected "
                                       f"{expected}: the checkpoint disagrees with its args.json")
                if not np.isfinite(chunk).all():
                    # A NaN reaching the client would be converted to an integer joint command.
                    raise RuntimeError("policy returned non-finite actions; refusing to reply "
                                       "with a command")
                n_clipped = int(out["n_clipped"])

                sock.send(msgpack.packb({
                    "action": chunk[0].tolist(),
                    "action_chunk": chunk.tolist(),
                    "raw_action_chunk": raw_chunk.tolist(),
                    "instruction": instruction,
                    "task_id": int(task_id),
                    "head_type": policy.head_type,
                    "camera_names": list(policy.camera_names),
                    "n_clipped": n_clipped,
                    "elapsed_ms": elapsed_ms,
                }))
                replied = True

                n_served += 1
                total_ms += elapsed_ms
                total_clipped += n_clipped
                if not logged_mapping:
                    # The single most useful line in this log: which physical stream fed which
                    # positional camera slot. A swap here is silent and ruins the rollout.
                    logged_mapping = True
                    print("[server] camera mapping: " + ", ".join(
                        f"{i}:{name} <- request[{key!r}]"
                        for i, (name, key) in enumerate(mapping.items())), flush=True)
                print(f"[server] #{n_served} served | chunk={tuple(chunk.shape)} | "
                      f"{elapsed_ms:.0f}ms | n_clipped={n_clipped} | action[0]="
                      f"{np.array2string(chunk[0], precision=4, suppress_small=True, max_line_width=200)}",
                      flush=True)
                if n_clipped:
                    print(f"[warn] clipped {n_clipped}/{chunk.size} action entries into the "
                          f"training [action_min, action_max] envelope: the policy is "
                          f"off-distribution (check camera framing and the init pose)", flush=True)

            except Exception as exc:  # keep the REP state machine consistent: always reply once
                n_failed += 1
                traceback.print_exc()
                print(f"[error] request {n_served + n_failed} failed: "
                      f"{type(exc).__name__}: {exc}", flush=True)
                if not replied:
                    sock.send(msgpack.packb({"error": f"{type(exc).__name__}: {exc}"}))
    except KeyboardInterrupt:
        print("\n[server] keyboard interrupt, shutting down", flush=True)

    return {
        "n_served": n_served,
        "n_failed": n_failed,
        "n_clipped": total_clipped,
        "mean_ms": total_ms / n_served if n_served else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description="ADAPT-M action server (ZMQ REP + msgpack)")
    ap.add_argument("--ckpt", required=True,
                    help="ADAPT-M checkpoint (.pt) written by sft/train_sft.py; its args.json "
                         "must sit next to it")
    add_vlm_cli_args(ap)
    ap.add_argument("--dino_path", required=True, help="local DINOv2 dir used by the action head")
    ap.add_argument("--stats_path", required=True,
                    help="dataset stats pickle: action_mean/std, qjoint_mean/std, action_min/max")
    ap.add_argument("--instruction", required=True,
                    help="language instruction, verbatim as trained. Checkpoints trained with "
                         "--clean_prompt 0 saw the dataset's long scoring template (ts['query'] "
                         "in datasets/dataset_multitask.py), NOT the short instruction.")
    ap.add_argument("--task_id", type=int, default=0,
                    help="task-embedding index. For a per-task checkpoint (num_tasks == 1) this "
                         "is always 0; other values only mean something for a multi-task ckpt "
                         "trained with that exact task ordering.")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--gpu", type=int, default=0,
                    help="physical GPU index; exported as CUDA_VISIBLE_DEVICES before torch loads")
    ap.add_argument("--attn_implementation", default="sdpa",
                    help="sdpa keeps the deploy host free of flash-attn; outputs match within "
                         "numerical noise (see sft/eval_libero_spatial.py)")
    ap.add_argument("--deterministic", type=int, choices=(0, 1), default=1,
                    help="1 = use the prior mean instead of sampling the latent. CVAE heads "
                         "only: the diffusion / flow-matching / normalizing-flow heads draw a "
                         "fresh base sample every call and cannot be made deterministic; "
                         "adaptm_policy.py says so out loud at startup rather than pretending")
    ap.add_argument("--clip_action", type=int, choices=(0, 1), default=1,
                    help="1 = clip the denormalized chunk into the training [action_min, action_max]; "
                         "the count is reported per request as n_clipped, never silently")
    ap.add_argument("--render_width", type=int, default=None,
                    help="resize incoming frames to this width before inference. TODO: "
                         "set this pair to the resolution of the frames in your training pkl "
                         "(a property of the dataset export, not recorded in the checkpoint); "
                         "leave unset to consume frames at their native size.")
    ap.add_argument("--render_height", type=int, default=None,
                    help="resize incoming frames to this height before inference (see --render_width)")
    args = resolve_vlm_cli_args(ap, ap.parse_args())

    if (args.render_width is None) != (args.render_height is None):
        ap.error("--render_width and --render_height must be given together")
    if args.render_width is not None and (args.render_width <= 0 or args.render_height <= 0):
        ap.error("--render_width/--render_height must be positive")
    render_wh = (args.render_width, args.render_height) if args.render_width is not None else None

    for flag, path in (("--ckpt", args.ckpt), ("--vlm_path", args.vlm_path),
                       ("--dino_path", args.dino_path), ("--stats_path", args.stats_path)):
        if not Path(path).exists():
            raise SystemExit(f"[error] {flag} does not exist: {path}")

    # CUDA_VISIBLE_DEVICES only takes effect if it is set BEFORE torch initializes CUDA, hence
    # the lazy import of AdaptMPolicy (which imports torch) below. After the mask, device
    # "cuda" IS the requested physical GPU.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # HF fork warning on every processor call

    zmq, msgpack = _import_wire()
    from sim2real.adaptm_policy import AdaptMPolicy  # noqa: E402  (torch is imported inside it)

    print(f"[server] loading policy from {args.ckpt} (gpu {args.gpu})", flush=True)
    t_load = time.time()
    policy = AdaptMPolicy(
        ckpt_path=args.ckpt,
        vlm_path=args.vlm_path,
        dino_path=args.dino_path,
        stats_path=args.stats_path,
        device="cuda",
        attn_implementation=args.attn_implementation,
        deterministic=bool(args.deterministic),
        clip_action=bool(args.clip_action),
        vlm_backbone=args.vlm_backbone,
        internvl_max_tiles=args.internvl_max_tiles,
        internvl_prompt=args.internvl_prompt,
        seed=args.seed,
    )
    print(f"[server] policy ready in {time.time() - t_load:.1f}s", flush=True)

    bar = "-" * 68
    print(f"[server] {bar}")
    print(f"[server] vlm_backbone  = {policy.vlm_backbone}   ({args.vlm_path})")
    print(f"[server] head_type     = {policy.head_type}")
    print(f"[server] cameras       = {list(policy.camera_names)}  (POSITIONAL: image k must be camera k)")
    print(f"[server] chunk_size    = {policy.chunk_size}   action_dim = {policy.action_dim}   "
          f"state_dim = {policy.state_dim}")
    print(f"[server] instruction   = {args.instruction!r}")
    print(f"[server] task_id       = {args.task_id}")
    print(f"[server] deterministic = {bool(args.deterministic)}   clip_action = {bool(args.clip_action)}"
          f"   attn = {args.attn_implementation}")
    print(f"[server] render size   = "
          f"{'native (as received)' if render_wh is None else '%dx%d' % render_wh}")
    print(f"[server] units         = joints in radians, gripper [0,1], ABSOLUTE targets; the "
          f"PiPER unit conversion happens on the client")
    for name in policy.camera_names:
        print(f"[server] request keys accepted for {name!r}: {accepted_request_keys(name)}")
    print(f"[server] {bar}", flush=True)

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    try:
        sock.bind(f"tcp://{args.host}:{args.port}")
    except zmq.ZMQError as exc:
        raise SystemExit(f"[error] cannot bind tcp://{args.host}:{args.port}: {exc}")
    print(f"[server] listening on tcp://{args.host}:{args.port} (msgpack REP, single-threaded)",
          flush=True)

    try:
        session = serve_forever(policy, sock, msgpack, args.instruction, args.task_id, render_wh)
    finally:
        sock.close(0)
        ctx.term()

    print(f"[server] session: served={session['n_served']} failed={session['n_failed']} "
          f"mean_latency={session['mean_ms']:.0f}ms total_clipped={session['n_clipped']}",
          flush=True)
    return 1 if session["n_failed"] and session["n_served"] == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
