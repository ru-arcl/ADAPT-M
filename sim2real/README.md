# `sim2real/` — deploying an ADAPT-M policy on a real AgileX PiPER

This folder is the real-robot half of the release. `release/adaptm_libero_repro/` holds the
**simulation** launchers; this folder takes a checkpoint produced by `sft/train_sft.py` and
runs it on hardware. [§7](#7-what-was-deliberately-left-out) lists what it deliberately
leaves out.

> **Status — what is self-testable here, and what is not.**
> The unit-conversion layer and the offline config/stats checks carry their own tests and run
> with nothing attached: rung 0 and rung 1 of §4 need neither GPU, network, nor robot.
> The wire protocol and the checkpoint-loading path have tests too (`test_client.py`,
> `check_sim2real.py --build_model 1`), but they are not self-contained — they need a running
> server and the frozen backbones on disk, so they are something *you* run in rungs 1–2, not
> something this folder can assert about your checkpoint.
> The **hardware** path (`pyrealsense2` + `piper_sdk`) has not been run against a physical arm
> as part of this release — no PiPER was attached to the packaging machine.
> Treat your first live run as a commissioning run and walk the whole ladder in §4.

---

## 1. Architecture

Two processes on two hosts, coupled by one ZMQ REQ/REP socket:

```
  ROBOT HOST                                     GPU HOST
  ──────────                                     ────────
  sim2real/piper_client.py                       sim2real/action_server.py
    RealSense frames ─┐                            │
    PiPER joint state ┴─► msgpack REQ ────────────►│ AdaptMPolicy.predict()
                                                   │   InternVL2-8B (frozen)
                                                   │   DINOv2-small (frozen)
                                                   │   CVAE / diffusion / flow-matching
                                                   │   / normalizing-flow head
    arms ◄── robotwin_piper_utils ◄── msgpack REP ─┘   -> (chunk_size, action_dim)
```

* **The server speaks sim units only** — joint angles in radians, gripper normalized `[0,1]`,
  actions are **absolute joint targets, never deltas**. It knows nothing about PiPER.
* **The client owns the sim→real conversion** (`robotwin_piper_utils.py`) and every safety
  limiter. This split is deliberate: the unit layer is the part most likely to be wrong on a
  new rig, and it is the part you can test with `numpy` alone.
* **The policy is stateless.** Every request is an independent forward pass on the current
  timestep. There is no history buffer, so a dropped frame costs one step, not an episode.

**VLM backbone.** The default is **InternVL2-8B** (`--vlm_backbone internvl8b`, `VLM_BACKBONE`
in `run_server.sh`). On the server, each frame is converted to RGB and tiled into 448×448
tiles (InternVL dynamic tiling, at most three tiles per image plus a thumbnail when there is
more than one; a 4:3 frame is a single tile), and the prompt is the RoboTwin rating template
built from the instruction and the current joint state, with one `<image>` per camera in the
order head, left, right. **Qwen3-VL-2B** is the optional alternative
(`--vlm_backbone qwen3vl`): the instruction goes through the Qwen chat template with the
un-resized frames. A checkpoint whose `args.json` records `vlm_backbone` must be deployed with
that backbone; the server refuses a mismatch. `--vlm_path` / `VLM_PATH` is the frozen backbone
directory (`--qwen_path` / `QWEN_PATH` still work as deprecated aliases).

## 2. Files

| file | what it is |
|---|---|
| `robotwin_piper_utils.py` | the sim→real unit layer: rad ↔ 0.001-deg ticks, gripper `[0,1]` ↔ raw counts, the 7/14-dim `robotwin_action_to_piper_action` conversion, and the PiPER mechanical joint clamp. Pure numpy. **`python sim2real/robotwin_piper_utils.py` runs its own round-trip self-test.** |
| `adaptm_policy.py` | loads `ckpt` + its sibling `args.json`, rebuilds the exact head topology that was trained, and turns one observation into one denormalized action chunk |
| `action_server.py` | ZMQ REP server (GPU host), msgpack wire |
| `piper_client.py` | ZMQ REQ client (robot host): cameras, joint state, conversion, safety limiters, recording |
| `test_client.py` | hardware-free correctness gate — talks the real wire with no robot attached |
| `check_sim2real.py` | offline pre-flight: no GPU, no robot, no server |
| `configs/tasks.sh` | sourced registry: task key → instruction / task_id / view_mode / camera order |
| `run_server.sh`, `run_client.sh` | launchers, in the same style as `release/adaptm_libero_repro/*` |

## 3. Extra dependencies

The top-level `requirements.txt` does not cover deployment. On top of it:

```bash
# GPU host (server)
pip install pyzmq msgpack

# robot host (client) — a separate, much smaller env; it never loads the model
pip install pyzmq msgpack numpy opencv-python pyrealsense2
pip install piper_sdk        # AgileX; see the vendor's instructions for your CAN setup
```

The robot host needs **no** torch, no transformers, and no checkpoint.

For the default InternVL2-8B backbone the server env also needs the InternVL modeling code,
which is not vendored here and not shipped inside the checkpoint: put the InternVL repo's
`internvl_chat/` directory on `PYTHONPATH` (`run_server.sh` does this when `INTERNVL_CODE` is
set), and use a `transformers` version that code supports (4.44/4.45; it does not run on the
4.57 that Qwen3-VL needs) — see `release/adaptm_libero_repro/BACKBONES.md` §3–4. A
Qwen3-VL-2B checkpoint runs in the main env.

## 4. The commissioning ladder

Do not skip a rung. Each one fails loudly and cheaply if something is wrong.

**Rung 0 — units, no GPU, no network, no robot.**
```bash
python sim2real/robotwin_piper_utils.py
```
Round-trips radians → PiPER ticks → radians and asserts the error is below the quantization
floor, checks the gripper mapping at both `gripper_max` conventions, and checks that the
mechanical clamp reports the right number of clipped joints.

**Rung 1 — the checkpoint, offline.**
```bash
# fast: args.json coverage + stats sanity + checkpoint key inventory, no model built
python sim2real/check_sim2real.py \
    --ckpt /runs/<task>/ckpt_best.pt \
    --stats_path /data/<your>_stats.pkl

# thorough: also instantiate the model and diff the key sets (needs the frozen backbones)
python sim2real/check_sim2real.py \
    --ckpt /runs/<task>/ckpt_best.pt --stats_path /data/<your>_stats.pkl \
    --build_model 1 --vlm_path /ckpts/InternVL2-8B --dino_path /ckpts/dinov2-small
```
Both forms take `--vlm_backbone` (default `internvl8b`, 4096-d conditioning; `qwen3vl` for a
Qwen3-VL-2B checkpoint, 2048-d) and fail if `args.json` records a different backbone.
This is the check that catches the failure mode that produces a *confidently wrong* robot:
a checkpoint rebuilt with the wrong latent prior loads under `strict=False` into a randomly
initialized prior and produces plausible-looking garbage.

The **fast** form needs no backbones and no GPU: it reads the checkpoint's key names and tensor
shapes and compares them against `args.json` — which prior submodule the weights actually
encode, whether the optional submodules (`use_vq`, `use_res_z`, `z_film`, `task_classifier`)
are present or absent as the flags claim, and whether every shape-critical `args.json` key is
forwarded by `adaptm_policy.py`. The **thorough** form (`--build_model 1`) additionally
instantiates the model and lets `AdaptMPolicy.load_ckpt_into` do the real `state_dict` diff,
which raises on any unexpected key or any missing trainable parameter.

**Rung 2 — the server, from any host, no robot.**
```bash
# GPU host
CKPT=/runs/<task>/ckpt_best.pt VLM_PATH=/ckpts/InternVL2-8B \
INTERNVL_CODE=/path/to/InternVL/internvl_chat DINO_PATH=... STATS_PATH=... \
TASK=task_3_handover_mic bash sim2real/run_server.sh
# (Qwen3-VL-2B checkpoint: VLM_BACKBONE=qwen3vl VLM_PATH=/ckpts/Qwen3-VL-2B-Instruct ...)

# anywhere
python -m sim2real.test_client --server_address tcp://<gpu-host>:5600 \
    --image_dir /data/reference_frames --stats_path /data/<your>_stats.pkl
```
`--image_dir` should hold **real frames from the training distribution** (a sim render or a
recorded rollout), one per camera, named after the camera. Without it the test validates the
*wire* but not the *policy*, and says so. Look at the printed first-step jump
`‖action_chunk[0] − state‖`: a large value means your very first live command will be a big
swing.

`--deterministic` (server) and `--expect_deterministic` (test client) apply to the **CVAE**
head only: it swaps the latent draw for the prior mean. With InternVL2-8B the conditioning
vector is read off a short sampled decode, so `--deterministic 1` also re-seeds the RNG
(`--seed`, default 0) before every request; identical observations then give identical
chunks. The `diffusion` / `flowmatch` / `nf`
heads sample on every call and cannot be pinned, so the server logs that `--deterministic` is
a no-op and `test_client.py` skips its repeatability check — its `--expect_deterministic -1`
default reads `head_type` back off the wire. Forcing `--expect_deterministic 1` on one of
those heads fails a server that is behaving correctly.

**Rung 3 — dry run, real cameras and real joint state, no motion.**
```bash
SERVER_ADDRESS=tcp://<gpu-host>:5600 STATS_PATH=/data/<your>_stats.pkl \
CAMERA_NAMES=head_camera,left_hand_camera,right_hand_camera CAMERA_SERIALS=<h>,<l>,<r> \
DRY_RUN_SENSORS=hardware MAX_STEPS=5 \
  bash sim2real/run_client.sh          # DRY_RUN defaults to 1
```
`DRY_RUN_SENSORS=hardware` is what makes this rung real. Without it the client's own default
is **synthetic** frames and a synthetic joint state, which exercises the wire and the unit
conversion but touches neither camera nor arm. `CAMERA_NAMES` must be the policy's camera list
in the policy's order — take it from the server's startup log — and `CAMERA_SERIALS` is matched
to it position by position.

With the flag set, the whole loop runs — cameras, joint feedback, round trip, conversion, rate
limiter, clamp — and prints every command that *would* have gone to an arm. Nothing moves.

**Rung 4 — first live run.** E-stop in hand, slow, short, recorded.
```bash
DRY_RUN=0 ARMS=left LEFT_CAN=can_left \
SERVER_ADDRESS=tcp://<gpu-host>:5600 STATS_PATH=/data/<your>_stats.pkl \
CAMERA_NAMES=head_camera,left_hand_camera,right_hand_camera CAMERA_SERIALS=<h>,<l>,<r> \
SPEED=15 MAX_STEPS=20 RECORD_DIR=/data/rollouts/run1 \
  bash sim2real/run_client.sh
```
`ARMS` and the CAN name of every arm it selects must be set explicitly; `run_client.sh` refuses
to go live on a defaulted CAN name rather than guess which arm is which.

Set `RIGHT_CAN` here too even though only the left arm moves: a 14-dim policy needs a 14-dim
observation, so the client opens the other arm **read-only** to read its half of the joint
state. That arm is never enabled and never commanded — but its bus name still has to be right,
or the run stops at "no joint feedback on `can_right`".

## 5. The sim→real conversion, in one place

| quantity | sim / model space | PiPER control space | conversion |
|---|---|---|---|
| arm joints | radians | integer **0.001 degree** ticks | `× 180000/π`, rounded |
| gripper | normalized `[0,1]` | raw counts `0..gripper_max` | `× gripper_max`, rounded |
| action semantics | absolute joint target | absolute joint target | none — **never integrate deltas** |
| bimanual layout | `[L j1..j6, L grip, R j1..j6, R grip]` | same 14-wide layout | indices **6** and **13** are the grippers |

`gripper_max` is **70000** for the `control_your_robot` stack and **80000** for the AgileX
stack. It is a `--max_gripper` parameter, not a constant, because it must match whichever
convention the *training data* was recorded in. Getting it wrong rescales every gripper command
by 8/7 (+14 %) or 7/8 (−12.5 %), which reads on hardware as "the gripper never quite closes"
rather than as a unit bug.

`PIPER_JOINT_LIMITS_RAW` in `robotwin_piper_utils.py` is the mechanical envelope used by the
clamp. It is rig-specific.
Re-derive these limits from the PiPER URDF/SDK for your arm revision, and set
`--max_gripper` to the convention your training data was recorded with.

## 6. Safety limiters — all of them are counted, none of them are silent

| limiter | where | default | reported as |
|---|---|---|---|
| action clipped to the training envelope (`action_min/max` from the stats pickle) | server | on | `n_clipped` in the reply and in `trajectory.jsonl` |
| per-step joint rate limit — vs. the **measured** pose for step 0 of a chunk, vs. the previously **applied** command for the steps after it | client | 0.35 rad | `n_rate_limited`, printed and logged |
| PiPER mechanical joint clamp | client | always | `n_joint_clamped`, printed and logged |
| gripper clipped to `[0, max_gripper]`; `speed` and `gripper_effort` clipped to the SDK's bands | client | always | a `[warn]` line naming the arm and both values, per occurrence |

Every one of these overwrites the policy's output. That is the right trade on hardware, but it
means the counts should be reported with every rollout. The three counters are
in `trajectory.jsonl`, one row per step, flushed every step so an aborted run keeps everything
up to the abort; the gripper/speed/effort clips have no counter because with a consistent
`--max_gripper` they are unreachable — if one fires it is a bug and the warning says so.

`--max_joint_delta 0` **disables** the rate limiter (it does not mean "do not move"). Both
`piper_client.py` and `run_client.sh` say so out loud at startup rather than running silently
without it.

## 7. What was deliberately left out

This folder deliberately does not contain:

* **Human overrides of the policy's output**, such as a key that latches the gripper or a
  per-action confirmation prompt. A rollout recorded with either is not autonomous. There is
  no keyboard listener at all — stop a run with `MAX_STEPS` or Ctrl-C, both of which are
  recorded in the trajectory log so an aborted run is distinguishable from a completed one.
* **Silent fallbacks**, such as a zeroed task embedding for an unknown instruction or
  untiled frames when an import fails. Both would let a badly conditioned policy keep serving
  actions; here they are hard errors.
* **Zero-padding an unselected arm**, which would command the idle arm to the all-zero
  pose — a real, and usually violent, motion. With `ARMS=left` the right arm is simply never commanded.
* **Hard-coded paths, IPs, camera serials and CAN names.** Everything is a parameter.

## 8. Known gaps

These cannot be closed by code; they need a physical calibration on your rig.

| gap | why it matters |
|---|---|
| **camera extrinsics / FOV** | the policy was trained from one specific mounting height and angle. A different viewpoint is the single most common cause of a sim2real failure that looks like "the method does not transfer". |
| **camera order** | positional and unverifiable at runtime. The server logs the order it consumed; pin `CAMERA_SERIALS` to match it. |
| **visual domain gap** | sim renders vs. RealSense images. |
| **joint sign / order** | this code assumes RoboTwin `joint_1..6` maps 1:1 onto PiPER `joint_1..6` with no sign flips. Verify it per joint on your arm. |
| **gripper calibration** | see §5. |
| **control rate** | the training data was recorded at a fixed sim cadence; the real cadence is set by `CHUNK_HORIZON` / `HZ` / round-trip latency. Match it to the simulator's control cadence. |
