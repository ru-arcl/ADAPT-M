#!/usr/bin/env python3
"""Offline pre-flight checks for the sim2real/ deployment folder.

No GPU, no robot, no server, no network. Everything here runs against the source files,
the checkpoint's args.json, the checkpoint's KEY SET (never its weights) and the norm-stats
pickle, so it can be run on a laptop before anything is powered on.

What it answers:
  1. does every file in sim2real/ parse (python + bash), and is the folder complete
  2. does the sim->real unit layer round-trip, saturate and clamp the way it claims to
  3. is every shape/topology-critical args.json key forwarded into the model constructor by
     adaptm_policy.py -- or at least demonstrably read by it  (the check that catches the
     `prior_mode` class of bug: a key that is silently dropped rebuilds the ckpt into a
     randomly-initialized submodule under strict=False and the policy emits confident garbage)
  4. is the checkpoint's trainable_state consistent with args.json (submodule signature and
     tensor shapes), and -- optionally -- does AdaptMPolicy load it without key errors
  5. does the norm-stats pickle carry the keys/shapes the deployment will index into

Usage:
    # code-only checks (sections 1-2); sections 3-5 are skipped
    python sim2real/check_sim2real.py

    # full pre-flight for one checkpoint
    python sim2real/check_sim2real.py \
        --ckpt /path/to/run/ckpt_step_0040000.pt \
        --stats_path /path/to/dataset_stats_all_task.pkl

    # additionally rebuild the policy on CPU (slow; needs the frozen backbones on disk)
    python sim2real/check_sim2real.py \
        --ckpt /path/to/run/ckpt_step_0040000.pt \
        --stats_path /path/to/dataset_stats_all_task.pkl \
        --build_model 1 \
        --vlm_path /path/to/InternVL2-8B \
        --dino_path /path/to/dinov2-small

    The VLM backbone defaults to InternVL2-8B (--vlm_backbone internvl8b, 4096-d
    conditioning); pass --vlm_backbone qwen3vl for a Qwen3-VL-2B checkpoint (2048-d).
    --qwen_path is accepted as a deprecated alias of --vlm_path.

Exit code 0 = PASS, 1 = FAIL (same contract as the drop's top-level check_local.py).
"""

import argparse
import ast
import json
import pickle
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_SIM2REAL_DIR = _HERE.parent

# This module imports NO torch and NO numpy at module scope: sections 1 and 3 must work in a
# bare python with nothing installed. numpy is imported inside section 2/5, torch inside
# section 4, and each import failure degrades that section only.


# ----------------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------------

# The folder's shipping layout (sim2real/README.md section 2 "Files", plus README/__init__).
EXPECTED_FILES = (
    "README.md",
    "__init__.py",
    "robotwin_piper_utils.py",
    "adaptm_policy.py",
    "action_server.py",
    "piper_client.py",
    "test_client.py",
    "check_sim2real.py",
    "configs/tasks.sh",
    "run_server.sh",
    "run_client.sh",
)

# One PiPER joint tick is 0.001 deg = pi/180000 rad = 1.745e-5 rad, and
# robotwin_joint_to_piper_joint() rounds to the nearest tick, so a rad -> raw -> rad round
# trip loses at most half a tick (8.7e-6 rad). 1e-4 rad (0.0057 deg) is ~11x that margin.
ROUNDTRIP_TOL_RAD = 1e-4

# How far past a mechanical limit the clamp test pushes a joint. 10000 raw units = 10 deg:
# far enough that no rounding can hide it, small enough to stay a plausible policy output.
CLAMP_TEST_MARGIN_RAW = 10000

# VLM conditioning width per backbone registry key. Source: models/detr/modeling_action_head.py
# (proj_hidden_state_2048 / proj_hidden_state_4096) and models/backbones/:
# internvl8b = InternVL2-8B/InternLM2-7B (4096), qwen3vl = Qwen3-VL-2B (2048).
VLM_HIDDEN_SIZES = {"internvl8b": 4096, "qwen3vl": 2048}

# The deployment's default backbone (sim2real/adaptm_policy.py DEFAULT_VLM_BACKBONE).
DEFAULT_VLM_BACKBONE = "internvl8b"

# DINOv2 hidden widths (HF facebook/dinov2-{small,base,large}). models/dino_backbone.py reads
# the real value off the loaded backbone at runtime, so this table only EXPLAINS an observed
# conditioning width -- it never decides a FAIL.
DINOV2_HIDDEN_SIZES = (384, 768, 1024)

# models/detr/backbone.py: num_channels = 512 for resnet18/34.
RESNET18_CHANNELS = 512

# sft/train_sft.py head dispatch.
HEAD_MODEL_CLASSES = {
    "cvae": "QwenVLActSFTModel",
    "diffusion": "QwenVLDiffusionSFTModel",
    "flowmatch": "QwenVLFlowMatchSFTModel",
    "nf": "QwenVLNFSFTModel",
}

# Top-level attribute names each wrapper can contribute to trainable_state (the trainer saves
# named_parameters() with requires_grad=True only). Source: models/qwenvl_act_model.py,
# models/qwenvl_diffusion_model.py, models/qwenvl_flowmatch_model.py,
# models/qwenvl_nf_model.py.
HEAD_TOP_PREFIXES = {
    "cvae": {"action_head", "task_embed", "task_classifier", "z_residual_mlp", "res_scale",
             "_vq_module"},
    "diffusion": {"cond_proj", "task_embed", "diff_head"},
    "flowmatch": {"cond_proj", "task_embed", "fm_head"},
    "nf": {"cond_proj", "task_embed", "nf_head"},
}

# models/heads/flowloss.py: the rational-quadratic-spline coupling emits 3K-1 parameters per
# ACTIVE dim, with K = FlowLoss's spline_num_bins. sft/train_sft.py exposes no --nf_spline_*
# flag, so every checkpoint produced by this repo uses the default.
NF_SPLINE_NUM_BINS = 8


# ----------------------------------------------------------------------------------------
# args.json key classification
#
# Derived by reading how sft/train_sft.py::main hands args.json's keys to the three model
# constructors, and what those constructors then build (models/qwenvl_act_model.py,
# models/qwenvl_diffusion_model.py, models/qwenvl_flowmatch_model.py,
# models/detr/modeling_action_head.py::ACTWithDistributionPlan2).
#
# Kept INDEPENDENT of sim2real/adaptm_policy.py's own tables on purpose: a checker that only
# re-reads the module's declaration cannot catch a key the module forgot about. The two
# lists are cross-compared in section 3 and any divergence is reported.
# ----------------------------------------------------------------------------------------

def _head_type(a):
    return str(a.get("head_type", "cvae"))


def _is_cvae(a):
    return _head_type(a) == "cvae"


def _is_nf(a):
    return _head_type(a) == "nf"


def _prior_active(a):
    """CVAE with a learnable prior: use_task_prior=0 installs a parameter-free N(0,I) module."""
    return _is_cvae(a) and bool(int(a.get("use_task_prior", 1) or 0))


def _prior_is(mode):
    return lambda a: _prior_active(a) and str(a.get("prior_mode", "transformer")) == mode


def _flag_on(key):
    return lambda a: _is_cvae(a) and bool(int(a.get(key, 0) or 0))


# How a key reaches the model. "kwarg": it is passed straight into the model constructor.
# "derived": it never is, by construction -- it selects the model class, derives camera_names,
# or picks a preprocessing/prompt convention, so the loader consumes it some other way.
KWARG = "kwarg"
DERIVED = "derived"

# (key, why it is shape/topology critical, gate telling whether it is ACTIVE for this ckpt,
#  channel)
TOPOLOGY_KEYS = (
    ("head_type", "selects the model class (cvae/diffusion/flowmatch/nf)", lambda a: True, DERIVED),
    ("dataset", "selects the camera_names branch in sft/train_sft.py", lambda a: True, DERIVED),
    ("view_mode", "camera_names -> one image backbone per camera, and the POSITIONAL camera order",
     lambda a: a.get("dataset", "robotwin") != "libero_spatial", DERIVED),
    ("chunk_size", "action_head.query_embed rows (num_queries)", lambda a: True, KWARG),
    ("action_dim", "action_head.action_head / encoder_proj width", lambda a: True, KWARG),
    ("state_dim", "action_head.input_proj_robot_qpose input width", lambda a: True, KWARG),
    ("hidden_dim", "width of the whole action head", lambda a: True, KWARG),
    ("num_tasks", "task_embed rows", lambda a: True, KWARG),
    ("task_emb_dim", "task_embed width", lambda a: True, KWARG),
    ("image_encoder", "dinov2 joiners vs resnet18 backbones -> input_proj in-channels",
     lambda a: True, KWARG),
    ("vlm_backbone", "vlm_hidden_size -> proj_hidden_state_2048 vs _4096, and the state-cond prior width",
     lambda a: True, KWARG),
    ("use_task_prior", "0 replaces prior_latent_proj with a parameter-free N(0,I) module",
     _is_cvae, KWARG),
    ("prior_mode", "table/mog/state_cond each install a DIFFERENT prior_latent_proj submodule",
     _prior_active, KWARG),
    ("mog_K", "prior mu/logvar tables have num_tasks*K rows", _prior_is("mog"), KWARG),
    ("state_cond_hidden", "state-cond prior MLP width", _prior_is("state_cond"), KWARG),
    ("state_cond_no_task", "state-cond prior input width (drops task_emb_dim when 1)",
     _prior_is("state_cond"), KWARG),
    ("task_cls_weight", ">0 instantiates the task_classifier Linear (extra state-dict keys)",
     _is_cvae, KWARG),
    ("z_film", "adds the z_film FiLM MLP inside the action head", _is_cvae, KWARG),
    ("use_res_z", "replaces latent_out_proj and adds z_residual_mlp + res_scale", _is_cvae, KWARG),
    ("res_hidden", "z_residual_mlp width", _flag_on("use_res_z"), KWARG),
    ("use_vq", "replaces latent_out_proj with the VQ codebook module", _is_cvae, KWARG),
    ("vq_K", "VQ codebook rows", _flag_on("use_vq"), KWARG),
    ("nf_depth", "number of coupling layers -> nf_head.layers.<0..depth-1>", _is_nf, KWARG),
    ("nf_width", "conditioner MLP width -> every Linear inside a coupling layer", _is_nf, KWARG),
    ("nf_num_res_blocks", "res_blocks.<0..n-1> inside each coupling conditioner", _is_nf, KWARG),
    # With coupling_type=affine the mask is a BUFFER, so it is absent from trainable_state and
    # a wrong mask_type produces NO key or shape mismatch at all -- it silently swaps which
    # dimensions each coupling transforms. That is why it is listed as topology-critical even
    # though section 4 cannot verify it from the checkpoint. With coupling_type=rqs it also
    # changes the conditioner's output width (num_active*(3K-1)).
    ("nf_mask_type", "which dims each coupling transforms; also the rqs conditioner width",
     _is_nf, KWARG),
    ("nf_coupling_type", "affine vs rqs: different coupling class and a different "
                         "conditioner final_layer.linear width", _is_nf, KWARG),
    ("nf_learned_base_scale", "1 adds the nf_head.log_base_scale parameter", _is_nf, KWARG),
)

# (key, why it changes the ACTIONS without changing any shape, value that is a no-op if the
#  key is ignored, gate, channel). The no-op values are the sft/train_sft.py argparse
# defaults, which equal the corresponding model-constructor defaults.
BEHAVIOR_KEYS = (
    ("head_image_size", "Resize((n,n)) applied to the action head's image tensor at train time",
     224, lambda a: True, DERIVED),
    ("no_task_emb", "1 zeroes the task embedding fed to the head; predict_action must do the same",
     0, _is_cvae, KWARG),
    ("clean_prompt", "1 = trained on the short D405 instruction instead of the pkl scoring template, "
                     "so the deploy instruction string must match",
     0, lambda a: a.get("dataset", "robotwin") == "robotwin", DERIVED),
    ("task_dirs", "filters the dataset AND remaps task_id to contiguous 0..N-1: the deploy --task_id "
                  "must be the REMAPPED id, not the id in configs/tasks.sh",
     None, lambda a: a.get("dataset", "robotwin") == "robotwin", DERIVED),
    ("task_subset", "(libero) keeps the original LIBERO task ids", None,
     lambda a: a.get("dataset", "robotwin") == "libero_spatial", DERIVED),
    ("diffusion_steps", "DDPM training schedule length (DiffLoss.train_diffusion)", 100,
     lambda a: _head_type(a) == "diffusion", KWARG),
    ("diffusion_infer_steps", "DDIM sampling steps at inference", 20,
     lambda a: _head_type(a) == "diffusion", KWARG),
    ("fm_infer_steps", "Euler ODE steps at inference", 10,
     lambda a: _head_type(a) == "flowmatch", KWARG),
    # The NF row has no *_infer_steps analogue: sampling is one inverse pass
    # (models/heads/flowloss.py::inverse_flow). nf_s_bound is its only pure-numerics knob:
    # log_scale = s_bound * tanh(raw) in models/heads/flow_layers.py::AffineCouplingAdaLN._st,
    # so it changes no shape but rescales every coupling's Jacobian -- rebuilding with the
    # wrong value denormalizes the inverse pass and the actions come out wrong.
    ("nf_s_bound", "affine coupling log-scale bound: log_scale = s_bound * tanh(raw)", 2.0,
     _is_nf, KWARG),
)

# Re-supplied by the deployment CLI, so NOT forwarding them is correct.
DEPLOY_SUPPLIED_KEYS = frozenset({
    "qwen_path", "vlm_path", "dino_path", "stats_path", "data_root", "output_dir",
    "attn_implementation",
})

# Loss weights, optimizer, IO and logging knobs: they leave no trace in a loaded checkpoint
# (init-std keys are overwritten by the ckpt, loss weights are only used by the trainer).
# nf_noise_sigma belongs here rather than in BEHAVIOR_KEYS: models/heads/flowloss.py's
# FlowLoss.forward adds the noise only under `if self.training`, and the deployment runs the
# model in eval() and only ever calls predict_action(), so its deploy-time effect is nil.
TRAINING_ONLY_KEYS = frozenset({
    "nf_noise_sigma",
    "kl_weight", "kl_anneal_steps", "free_bits", "cond_dropout_p",
    "task_infonce_weight", "infonce_temp", "prior_sep_weight", "mog_entropy_weight",
    "task_emb_init_std", "prior_mu_init_std", "vq_commit_weight",
    "metrics_every", "per_device_batch_size", "val_split_ratio", "val_eval_every",
    "val_max_samples", "max_step_ckpts", "grad_accum_steps", "num_workers",
    "lr", "weight_decay", "warmup_steps", "max_steps", "log_every", "save_every",
    "grad_clip", "seed", "smoke_test",
})


# ----------------------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------------------

class Report:
    """Section headers + [ok  ]/[warn]/[skip]/[FAIL] lines, mirroring check_local.py."""

    def __init__(self):
        self.failures = []
        self.warnings = []

    def hdr(self, title):
        print(f"\n=== {title} ===")

    def ok(self, msg):
        print(f"  [ok  ] {msg}")

    def warn(self, msg):
        print(f"  [warn] {msg}")
        self.warnings.append(msg)

    def skip(self, msg):
        print(f"  [skip] {msg}")

    def fail(self, msg):
        print(f"  [FAIL] {msg}")
        self.failures.append(msg)

    def expect(self, cond, ok_msg, fail_msg):
        if cond:
            self.ok(ok_msg)
        else:
            self.fail(fail_msg)
        return bool(cond)


# ----------------------------------------------------------------------------------------
# 1. every sim2real file parses
# ----------------------------------------------------------------------------------------

def section_1_parse(rep):
    rep.hdr("1. sim2real/ files parse")

    missing = [f for f in EXPECTED_FILES if not (_SIM2REAL_DIR / f).exists()]
    if missing:
        rep.fail(f"missing from the folder: {missing}")
    else:
        rep.ok(f"all {len(EXPECTED_FILES)} expected files present")

    py_files = sorted(p for p in _SIM2REAL_DIR.rglob("*.py") if "__pycache__" not in p.parts)
    n_bad = 0
    for p in py_files:
        try:
            compile(p.read_text(encoding="utf-8"), str(p), "exec")
        except (SyntaxError, ValueError) as e:
            n_bad += 1
            rep.fail(f"{p.relative_to(_SIM2REAL_DIR)} does not compile: {e}")
    if not n_bad:
        rep.ok(f"{len(py_files)}/{len(py_files)} python files compile")

    sh_files = sorted(_SIM2REAL_DIR.rglob("*.sh"))
    if not sh_files:
        rep.warn("no .sh launchers found")
    else:
        try:
            n_bad_sh = 0
            for p in sh_files:
                r = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True, timeout=30)
                if r.returncode != 0:
                    n_bad_sh += 1
                    rep.fail(f"{p.relative_to(_SIM2REAL_DIR)} is not valid bash: {r.stderr.strip()}")
            if not n_bad_sh:
                rep.ok(f"{len(sh_files)}/{len(sh_files)} shell files parse (bash -n)")
        except (OSError, subprocess.SubprocessError) as e:
            rep.skip(f"bash -n unavailable ({e}); shell files not syntax-checked")


# ----------------------------------------------------------------------------------------
# 2. sim <-> real unit conversion
# ----------------------------------------------------------------------------------------

def section_2_units(rep):
    rep.hdr("2. robotwin <-> piper unit conversion")
    try:
        import numpy as np
    except ImportError as e:
        rep.fail(f"numpy is not importable ({e}); it is a hard requirement (requirements.txt)")
        return
    try:
        from sim2real import robotwin_piper_utils as rpu
    except Exception as e:  # noqa: BLE001 - any import-time error is a real failure here
        rep.fail(f"cannot import sim2real.robotwin_piper_utils: {e!r}")
        return

    lo_raw = np.asarray([lo for lo, _ in rpu.PIPER_JOINT_LIMITS_RAW], dtype=np.int64)
    hi_raw = np.asarray([hi for _, hi in rpu.PIPER_JOINT_LIMITS_RAW], dtype=np.int64)

    # 2a. rad -> raw -> rad over the arm's full mechanical envelope (17 poses per joint).
    grid_rad = np.linspace(lo_raw * rpu.PIPER_JOINT_TO_RAD, hi_raw * rpu.PIPER_JOINT_TO_RAD, 17)
    worst = 0.0
    for row in grid_rad:
        back = rpu.piper_joint_to_robotwin_joint(rpu.robotwin_joint_to_piper_joint(row))
        worst = max(worst, float(np.max(np.abs(back - row))))
    rep.expect(worst < ROUNDTRIP_TOL_RAD,
               f"joint round trip rad->raw->rad: worst error {worst:.2e} rad "
               f"< {ROUNDTRIP_TOL_RAD:.0e} over the full joint envelope",
               f"joint round trip error {worst:.2e} rad exceeds {ROUNDTRIP_TOL_RAD:.0e} rad")

    # 2b. gripper round trip + the documented silent saturation, for both stacks' maxima.
    for name, gmax in (("control_your_robot", rpu.PIPER_GRIPPER_MAX_CONTROL_YOUR_ROBOT),
                       ("agx", rpu.PIPER_GRIPPER_MAX_AGX)):
        tol = 1.0 / float(gmax)  # one raw count, the quantization floor of this conversion
        errs = []
        for v in (0.0, 0.5, 1.0):
            raw = rpu.robotwin_gripper_to_piper(v, gripper_max=gmax)
            back = float(rpu.piper_gripper_to_robotwin(raw, gripper_max=gmax))
            errs.append(abs(back - v))
        low = int(rpu.robotwin_gripper_to_piper(-0.3, gripper_max=gmax))
        high = int(rpu.robotwin_gripper_to_piper(1.7, gripper_max=gmax))
        if max(errs) < tol and low == 0 and high == int(gmax):
            rep.ok(f"gripper round trip {name} (max={gmax}): worst error {max(errs):.2e} "
                   f"< 1 raw count, and out-of-range input saturates to [0, {gmax}]")
        else:
            rep.fail(f"gripper {name} (max={gmax}): round-trip errors {errs}, "
                     f"clip(-0.3)={low} (want 0), clip(1.7)={high} (want {gmax})")

    # 2c. mechanical clamp: 3 joints deliberately out of range, 3 inside.
    mid = ((lo_raw + hi_raw) // 2).astype(np.int64)
    cmd = mid.copy()
    cmd[0] = hi_raw[0] + CLAMP_TEST_MARGIN_RAW
    cmd[2] = lo_raw[2] - CLAMP_TEST_MARGIN_RAW
    cmd[4] = hi_raw[4] + CLAMP_TEST_MARGIN_RAW
    clamped, n_clipped = rpu.clip_piper_joint_cmd(cmd)
    clamped = np.asarray(clamped, dtype=np.int64)
    in_range = bool(np.all(clamped >= lo_raw) and np.all(clamped <= hi_raw))
    untouched = bool(np.array_equal(clamped[[1, 3, 5]], mid[[1, 3, 5]]))
    if n_clipped == 3 and in_range and untouched:
        rep.ok("clip_piper_joint_cmd reports n_clipped=3 on 3 out-of-range joints, "
               "leaves the in-range joints untouched, and the result is inside the limits")
    else:
        rep.fail(f"clip_piper_joint_cmd: n_clipped={n_clipped} (want 3), "
                 f"result_in_range={in_range}, in_range_joints_untouched={untouched}")
    _, n_zero = rpu.clip_piper_joint_cmd(mid)
    rep.expect(n_zero == 0,
               "clip_piper_joint_cmd reports n_clipped=0 on an in-range command",
               f"clip_piper_joint_cmd clipped an in-range command (n_clipped={n_zero})")

    # 2d. full action round trip, both widths, plus the width guard.
    # An arbitrary in-envelope pose; the conversion is pose-independent, this just has to be
    # a pose the real arm could hold so the numbers in a failure message mean something.
    joints = (0.35 * (lo_raw + hi_raw) * rpu.PIPER_JOINT_TO_RAD).astype(np.float32)
    a7 = np.concatenate([joints, [0.5]]).astype(np.float32)
    a14 = np.concatenate([joints, [0.0], joints, [1.0]]).astype(np.float32)
    for a in (a7, a14):
        back = rpu.piper_action_to_robotwin_action(rpu.robotwin_action_to_piper_action(a))
        err = float(np.max(np.abs(np.asarray(back, dtype=np.float64) - a)))
        rep.expect(err < ROUNDTRIP_TOL_RAD,
                   f"{a.shape[0]}-dim action round trip: worst error {err:.2e}",
                   f"{a.shape[0]}-dim action round trip error {err:.2e} "
                   f"exceeds {ROUNDTRIP_TOL_RAD:.0e}")
    try:
        rpu.robotwin_action_to_piper_action(np.zeros(10, dtype=np.float32))
        rep.fail("robotwin_action_to_piper_action accepted a 10-dim action (want ValueError)")
    except ValueError:
        rep.ok("robotwin_action_to_piper_action rejects a non-7/14-dim action")

    left, right = rpu.split_bimanual_action(a14)
    merged = rpu.merge_bimanual_action(left, right)
    rep.expect(bool(np.array_equal(np.asarray(merged, dtype=np.float32), a14)),
               "split_bimanual_action / merge_bimanual_action round-trip exactly",
               "merge_bimanual_action(split_bimanual_action(a14)) != a14")


# ----------------------------------------------------------------------------------------
# 3. args.json -> model constructor forwarding
# ----------------------------------------------------------------------------------------

def _static_string_literals(py_path):
    """Every string literal in a module except docstrings / bare string statements.

    Coarse by design: a key mentioned inside any non-docstring string counts as "referenced".
    That makes it usable as evidence that a key IS consumed somewhere, and unusable as
    evidence that it is not -- so it can produce false OKs and never a false FAIL.
    """
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return None
    doc_ids = {id(n.value) for n in ast.walk(tree)
               if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
               and isinstance(n.value.value, str)}
    return {n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc_ids}


def _referenced_identifiers(py_path):
    """Every identifier a module mentions: names, attribute names and imported symbols.

    Used to check that the head dispatch covers this ckpt's head_type. It deliberately does
    NOT look for a call: adaptm_policy.py resolves the class into a variable first
    (`model_cls = self._model_class(head_type)` -> `model_cls(**kwargs)`), so the class name
    never appears as a call target.
    """
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return set()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.alias):
            names.add(node.name.split(".")[-1])
            if node.asname:
                names.add(node.asname)
    return names


def _policy_key_channels(rep, head_type):
    """(kwarg_keys_or_None, referenced_keys, source_label, policy_module_or_None).

    `kwarg_keys` is the exact set of args.json keys adaptm_policy.py hands to the model
    constructor -- taken from its own `forwarded_arg_keys(head_type)`, which is an answer,
    not a guess. `referenced_keys` is the coarse static scan (every non-docstring string
    literal in the module): it is the evidence that a key which is NOT a constructor kwarg is
    nevertheless consumed somewhere (head dispatch, camera_names, the prompt convention).
    Returns None on a hard failure.
    """
    policy_py = _SIM2REAL_DIR / "adaptm_policy.py"
    if not policy_py.exists():
        rep.fail("sim2real/adaptm_policy.py is missing; cannot audit args.json handling")
        return None
    referenced = _static_string_literals(policy_py)
    if referenced is None:
        rep.fail("sim2real/adaptm_policy.py does not parse; cannot audit args.json handling")
        return None
    module = None
    try:
        from sim2real import adaptm_policy as module  # noqa: PLC0415 - kept out of module scope
    except Exception as e:  # noqa: BLE001
        rep.warn(f"could not import sim2real.adaptm_policy ({e!r}); falling back to the static "
                 f"scan alone, which cannot tell a constructor kwarg from a mention")
    if module is not None and hasattr(module, "forwarded_arg_keys"):
        try:
            kwargs = set(module.forwarded_arg_keys(head_type))
        except Exception as e:  # noqa: BLE001
            rep.fail(f"adaptm_policy.forwarded_arg_keys({head_type!r}) raised {e!r}: the module "
                     f"does not know this head_type")
            return None
        return kwargs, referenced, "adaptm_policy.forwarded_arg_keys()", module
    return None, referenced, "static string-literal scan only (coarse)", module


def section_3_forwarding(rep, train_args, args_path):
    rep.hdr("3. args.json -> AdaptMPolicy constructor forwarding")
    if train_args is None:
        rep.skip("no --ckpt / --args_path given, so there is no args.json to audit")
        return

    head_type = _head_type(train_args)
    rep.ok(f"args.json: {args_path} ({len(train_args)} keys, head_type={head_type}, "
           f"dataset={train_args.get('dataset', 'robotwin')}, "
           f"prior_mode={train_args.get('prior_mode', 'transformer')}, "
           f"use_task_prior={train_args.get('use_task_prior', 1)})")

    if head_type not in HEAD_MODEL_CLASSES:
        rep.fail(f"args.json head_type={head_type!r} is not one of {sorted(HEAD_MODEL_CLASSES)}")
        return

    want_class = HEAD_MODEL_CLASSES[head_type]
    identifiers = _referenced_identifiers(_SIM2REAL_DIR / "adaptm_policy.py")
    rep.expect(want_class in identifiers,
               f"adaptm_policy.py's head dispatch names {want_class} (the class this ckpt needs)",
               f"adaptm_policy.py never mentions {want_class}; a head_type={head_type} "
               f"checkpoint cannot be rebuilt by it")

    channels = _policy_key_channels(rep, head_type)
    if channels is None:
        return
    kwarg_keys, referenced, source, module = channels
    rep.ok(f"handling audited from: {source}")
    if kwarg_keys is not None:
        print(f"         constructor kwargs from args.json: "
              f"{sorted(k for k in kwarg_keys if k in train_args)}")

    # Without forwarded_arg_keys() there is no way to tell a constructor kwarg from a mere
    # mention, so the KWARG verdict is simply unavailable and must not be reported as a miss.
    precise = kwarg_keys is not None

    def channel_of(key):
        """'kwarg' if passed to the constructor, 'derived' if only read, None if ignored."""
        if precise and key in kwarg_keys:
            return KWARG
        return DERIVED if key in referenced else None

    behavior = {k: (why, neutral, gate, chan) for k, why, neutral, gate, chan in BEHAVIOR_KEYS}
    topology = {k: (why, gate, chan) for k, why, gate, chan in TOPOLOGY_KEYS}

    for key, (why, gate, want_chan) in topology.items():
        if key not in train_args:
            continue                      # older run predating the flag: constructor default applies
        got_chan = channel_of(key)
        if not gate(train_args):
            rep.ok(f"{key:<22s} inactive for this config ({why})")
        elif got_chan == KWARG:
            rep.ok(f"{key:<22s} forwarded to the model constructor (topology: {why})")
        elif got_chan == DERIVED and want_chan == DERIVED:
            rep.ok(f"{key:<22s} read by adaptm_policy.py, not a constructor kwarg by design ({why})")
        elif got_chan == DERIVED and not precise:
            rep.ok(f"{key:<22s} referenced by adaptm_policy.py (whether it reaches the "
                   f"constructor is not decidable from the static scan)")
        elif got_chan == DERIVED:
            rep.warn(f"{key:<22s} SHAPE/TOPOLOGY-CRITICAL: adaptm_policy.py mentions it but does "
                     f"not pass it to the model constructor -- {why}. Verify by hand.")
        else:
            rep.fail(f"{key:<22s} SHAPE/TOPOLOGY-CRITICAL and ACTIVE (= {train_args[key]!r}) but "
                     f"adaptm_policy.py never uses it -- {why}. The checkpoint would load into a "
                     f"differently-shaped or randomly-initialized submodule under strict=False.")

    for key, (why, neutral, gate, want_chan) in behavior.items():
        if key not in train_args:
            continue
        got_chan = channel_of(key)
        if got_chan == KWARG:
            rep.ok(f"{key:<22s} forwarded to the model constructor (behavior: {why})")
        elif got_chan == DERIVED and want_chan == DERIVED:
            rep.ok(f"{key:<22s} read by adaptm_policy.py, not a constructor kwarg by design ({why})")
        elif not gate(train_args):
            continue                      # e.g. fm_infer_steps on a cvae checkpoint
        elif got_chan == DERIVED and not precise:
            rep.ok(f"{key:<22s} referenced by adaptm_policy.py (whether it reaches the "
                   f"constructor is not decidable from the static scan)")
        elif got_chan == DERIVED:
            rep.warn(f"{key:<22s} = {train_args[key]!r}: mentioned by adaptm_policy.py but not "
                     f"passed to the constructor -- {why}. Verify by hand.")
        elif train_args[key] == neutral:
            rep.ok(f"{key:<22s} unused by adaptm_policy.py, but its value {train_args[key]!r} "
                   f"is the no-op default")
        else:
            rep.fail(f"{key:<22s} = {train_args[key]!r} (non-default) is never used by "
                     f"adaptm_policy.py -- {why}")

    known = set(topology) | set(behavior) | DEPLOY_SUPPLIED_KEYS | TRAINING_ONLY_KEYS
    unclassified = sorted(k for k in train_args if k not in known)
    if unclassified:
        rep.warn(f"args.json keys this checker does not classify: {unclassified} -- "
                 f"TODO: add each to TOPOLOGY_KEYS / BEHAVIOR_KEYS / "
                 f"TRAINING_ONLY_KEYS after checking what the constructor does with it")

    # Cross-check the two independent notions of "critical". A divergence means either this
    # checker or adaptm_policy.py is out of date with the model code.
    declared = set(getattr(module, "TOPOLOGY_CRITICAL_ARG_KEYS", ()) or ()) if module else set()
    if declared:
        only_here = sorted(set(topology) - declared)
        only_there = sorted(declared - set(topology))
        if only_here or only_there:
            rep.warn(f"topology-key lists diverge: only in check_sim2real.py {only_here}, "
                     f"only in adaptm_policy.TOPOLOGY_CRITICAL_ARG_KEYS {only_there}")
        else:
            rep.ok("check_sim2real.py and adaptm_policy.py agree on the topology-critical key set")


# ----------------------------------------------------------------------------------------
# 4. checkpoint key set vs args.json
# ----------------------------------------------------------------------------------------

def _shape_of(sd, key):
    t = sd.get(key)
    if t is None:
        return None
    try:
        return tuple(int(x) for x in t.shape)
    except (AttributeError, TypeError):
        return None


def _detect_prior_signature(sd):
    """Which prior submodule the CHECKPOINT actually contains, from its key names alone."""
    prefix = "action_head.prior_latent_proj."
    sub = {k[len(prefix):] for k in sd if k.startswith(prefix)}
    if not sub:
        # models/qwenvl_act_model.py::_ZeroPriorProj has no parameters.
        return "use_task_prior=0", sub
    if "pi_logits" in sub:
        return "mog", sub
    if any(s.startswith("mu_table") for s in sub):
        return "table", sub
    if any(s.startswith("net.") for s in sub):
        return "state_cond", sub
    if "weight" in sub:
        return "transformer", sub
    return "unknown", sub


def _child_indices(sd, prefix):
    """Sorted integer child indices directly under `prefix` (e.g. 'nf_head.layers.')."""
    out = set()
    for k in sd:
        if k.startswith(prefix):
            head = k[len(prefix):].split(".", 1)[0]
            if head.isdigit():
                out.add(int(head))
    return sorted(out)


def _nf_conditioner_out_width(coupling_type, mask_type, target_channels, layer_idx):
    """Expected nf_head.layers.<i>.conditioner.final_layer.linear out-features, or None.

    affine (models/heads/flow_layers.py::CouplingConditioner): 2*C -- shift and log_scale for
    every channel, masked afterwards.
    rqs (models/heads/spline_coupling.py::RQSCouplingAdaLN): num_active*(3K-1), and num_active
    is decided by THIS layer's mask -- make_alternating_masks gives ceil(C/2) on even layers
    and floor(C/2) on odd ones, make_permutation_masks always gives C//2.
    """
    if coupling_type == "affine":
        return 2 * target_channels
    if coupling_type != "rqs":
        return None
    if mask_type == "alternating":
        num_active = (target_channels + 1) // 2 if layer_idx % 2 == 0 else target_channels // 2
    elif mask_type == "permutation":
        num_active = target_channels // 2
    else:
        return None
    return num_active * (3 * NF_SPLINE_NUM_BINS - 1)


def _check_nf_head(rep, sd, train_args):
    """Structural audit of an `nf` checkpoint's nf_head against args.json.

    Everything here is read off tensor shapes and the key set, so it needs no backbones. The
    two nf_* knobs it CANNOT verify are nf_mask_type and nf_s_bound under affine coupling:
    the coupling masks are registered buffers (absent from trainable_state) and s_bound is a
    plain python float used inside the forward pass. They are reported, not checked.
    """
    layers = _child_indices(sd, "nf_head.layers.")
    if not layers:
        rep.fail("head_type=nf but the ckpt has no nf_head.layers.* keys: this is not a "
                 "normalizing-flow checkpoint (models/heads/flowloss.py builds one coupling "
                 "layer per --nf_depth)")
        return
    if layers != list(range(len(layers))):
        rep.warn(f"nf_head.layers indices are not contiguous 0..N-1: {layers}")
    if "nf_depth" in train_args:
        rep.expect(len(layers) == int(train_args["nf_depth"]),
                   f"nf_depth          = {train_args['nf_depth']:<6} matches "
                   f"{len(layers)} nf_head.layers.* coupling layers",
                   f"nf_depth = {train_args['nf_depth']} but the ckpt has {len(layers)} "
                   f"coupling layers: rebuilding from this args.json would load the flow into "
                   f"a different number of layers")
    else:
        rep.skip(f"nf_depth absent from args.json; ckpt has {len(layers)} coupling layers")

    l0 = f"nf_head.layers.{layers[0]}."
    blocks = _child_indices(sd, l0 + "conditioner.res_blocks.")
    if not blocks:
        rep.warn(f"{l0}conditioner.res_blocks.* absent: cannot verify nf_num_res_blocks")
    elif "nf_num_res_blocks" in train_args:
        rep.expect(len(blocks) == int(train_args["nf_num_res_blocks"]),
                   f"nf_num_res_blocks = {train_args['nf_num_res_blocks']:<6} matches "
                   f"{len(blocks)} res block(s) per conditioner",
                   f"nf_num_res_blocks = {train_args['nf_num_res_blocks']} but the ckpt's "
                   f"conditioner has {len(blocks)} res block(s)")

    # input_proj: (nf_width, chunk_size*action_dim). One tensor pins both the conditioner
    # width and the flow's data dimension, and neither can be confused with the other.
    ip_key = l0 + "conditioner.input_proj.weight"
    ip = _shape_of(sd, ip_key)
    if ip is None:
        rep.warn(f"{ip_key} absent: cannot verify nf_width / chunk_size x action_dim")
    else:
        _check_dim(rep, sd, ip_key, 0, "nf_width", train_args)
        if {"chunk_size", "action_dim"} <= set(train_args):
            want_c = int(train_args["chunk_size"]) * int(train_args["action_dim"])
            rep.expect(ip[1] == want_c,
                       f"chunk_size x action_dim = {train_args['chunk_size']}x"
                       f"{train_args['action_dim']} matches the flow's data width {ip[1]}",
                       f"chunk_size x action_dim = {train_args['chunk_size']}x"
                       f"{train_args['action_dim']} implies {want_c} flow channels, ckpt has "
                       f"{ip[1]}")

    # coupling_type leaves its signature in the conditioner's output width.
    fl_key = l0 + "conditioner.final_layer.linear.weight"
    fl = _shape_of(sd, fl_key)
    coupling = str(train_args.get("nf_coupling_type", "affine"))
    mask_type = str(train_args.get("nf_mask_type", "alternating"))
    if fl is None:
        rep.warn(f"{fl_key} absent: cannot verify nf_coupling_type")
    elif ip is None:
        rep.warn(f"{ip_key} absent: cannot interpret the conditioner output width {fl[0]}")
    else:
        want_w = _nf_conditioner_out_width(coupling, mask_type, ip[1], layers[0])
        if want_w is None:
            rep.warn(f"unrecognized nf_coupling_type={coupling!r} / nf_mask_type={mask_type!r}; "
                     f"conditioner output width {fl[0]} not interpreted")
        elif fl[0] == want_w:
            detail = (f"= 2 x {ip[1]} (shift + log_scale per channel)" if coupling == "affine"
                      else f"= {want_w // (3 * NF_SPLINE_NUM_BINS - 1)} active dims x "
                           f"(3*{NF_SPLINE_NUM_BINS}-1) spline params, mask={mask_type}")
            rep.ok(f"nf_coupling_type  = {coupling:<6} matches the conditioner output width "
                   f"{fl[0]} {detail}")
        else:
            other = _nf_conditioner_out_width(
                "rqs" if coupling == "affine" else "affine", mask_type, ip[1], layers[0])
            hint = (f" -- {'rqs' if coupling == 'affine' else 'affine'} would give {other}"
                    if other is not None else "")
            rep.fail(f"nf_coupling_type = {coupling!r} implies a conditioner output width of "
                     f"{want_w}, ckpt has {fl[0]}{hint}. args.json does not describe this "
                     f"checkpoint's flow.")

    # learned_base_scale: presence of the parameter must match the flag.
    if "nf_learned_base_scale" in train_args:
        wanted = bool(int(train_args["nf_learned_base_scale"] or 0))
        present = "nf_head.log_base_scale" in sd
        if wanted == present:
            rep.ok(f"nf_learned_base_scale = {train_args['nf_learned_base_scale']!r}: "
                   f"nf_head.log_base_scale {'present' if present else 'absent'} in the ckpt, "
                   f"as expected")
        else:
            rep.fail(f"nf_learned_base_scale = {train_args['nf_learned_base_scale']!r} but "
                     f"nf_head.log_base_scale is {'present' if present else 'absent'} in the ckpt")

    # What the checkpoint CANNOT answer. Only warn when args.json cannot answer it either.
    if "nf_mask_type" in train_args and "nf_s_bound" in train_args:
        print(f"         note: nf_mask_type={mask_type} and nf_s_bound="
              f"{train_args['nf_s_bound']} are taken on trust from args.json -- the coupling "
              f"masks are registered buffers (never saved) and s_bound is a plain float, so "
              f"neither leaves a trace in trainable_state. adaptm_policy.py forwards both.")
    else:
        rep.warn("nf_mask_type / nf_s_bound missing from args.json AND unverifiable from the "
                 "checkpoint (the masks are buffers, s_bound is a float): the constructor "
                 "defaults (alternating, 2.0) will be used. TODO: confirm the "
                 "values this checkpoint was trained with.")


def _check_dim(rep, sd, key, axis, args_key, train_args):
    """Compare one axis of one checkpoint tensor against one args.json value."""
    shp = _shape_of(sd, key)
    if shp is None:
        rep.warn(f"{key} absent from trainable_state: cannot verify {args_key}")
        return
    if args_key not in train_args:
        rep.skip(f"{args_key} absent from args.json; ckpt says {key}{shp}")
        return
    want = int(train_args[args_key])
    got = shp[axis]
    if got == want:
        rep.ok(f"{args_key:<16s} = {want:<6d} matches {key}{shp}[{axis}]")
    else:
        rep.fail(f"{args_key} = {want} but the ckpt's {key}{shp}[{axis}] = {got}: args.json does "
                 f"not describe this checkpoint")


def section_4_ckpt(rep, ckpt_path, train_args, opts):
    rep.hdr("4. checkpoint key set vs args.json")
    if ckpt_path is None:
        rep.skip("no --ckpt given")
        return
    try:
        import torch
    except ImportError as e:
        rep.skip(f"torch is not importable ({e}); the checkpoint cannot be opened offline here")
        return

    try:
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    except Exception as e:  # noqa: BLE001
        rep.fail(f"torch.load({ckpt_path}) failed: {e!r}")
        return
    if not isinstance(payload, dict) or "trainable_state" not in payload:
        rep.fail(f"{ckpt_path} has no 'trainable_state' entry "
                 f"(top-level keys: {sorted(payload) if isinstance(payload, dict) else type(payload)})")
        return
    sd = payload["trainable_state"]
    rep.ok(f"loaded {ckpt_path.name}: step={payload.get('step', '?')}, {len(sd)} trainable tensors")

    tops = {}
    for k in sd:
        tops[k.split(".")[0]] = tops.get(k.split(".")[0], 0) + 1
    print(f"         top-level prefixes: {dict(sorted(tops.items(), key=lambda kv: -kv[1]))}")

    if train_args is None:
        rep.skip("no args.json, so the key set cannot be cross-checked against a config")
        return
    head_type = _head_type(train_args)

    # The backbone the deployment will build (--vlm_backbone) vs the one args.json records.
    recorded = train_args.get("vlm_backbone")
    if recorded in (None, ""):
        rep.warn(f"args.json records no vlm_backbone; the deployment will build "
                 f"--vlm_backbone {opts.vlm_backbone} ({VLM_HIDDEN_SIZES[opts.vlm_backbone]}-d). "
                 f"Make sure that is the backbone this checkpoint was trained with.")
    else:
        rep.expect(str(recorded) == opts.vlm_backbone,
                   f"vlm_backbone = {recorded} (args.json) matches --vlm_backbone",
                   f"args.json has vlm_backbone={recorded!r} but --vlm_backbone is "
                   f"{opts.vlm_backbone!r}: AdaptMPolicy refuses this; deploy with "
                   f"--vlm_backbone {recorded}")

    # "Unexpected key" check that needs no backbones: every top-level prefix must belong to
    # the wrapper this head_type builds.
    allowed = HEAD_TOP_PREFIXES.get(head_type, set())
    foreign = {p: h for h, ps in HEAD_TOP_PREFIXES.items() if h != head_type for p in ps
               if p in tops and p not in allowed}
    unknown = sorted(set(tops) - allowed - set(foreign))
    if foreign:
        rep.fail(f"args.json says head_type={head_type} but the ckpt carries {sorted(foreign)} "
                 f"keys, which only {sorted(set(foreign.values()))} builds: args.json does not "
                 f"belong to this checkpoint")
    if unknown:
        rep.warn(f"unrecognized top-level prefixes {unknown} for head_type={head_type} "
                 f"(expected {sorted(allowed)}) -- TODO: confirm they are legitimate "
                 f"trainable parameters of this wrapper")
    if not foreign and not unknown:
        rep.ok(f"every top-level prefix belongs to the {head_type} wrapper")

    # ---- structural checks that need NO backbone weights ------------------------------
    if head_type == "cvae":
        detected, sub = _detect_prior_signature(sd)
        expected = "use_task_prior=0" if not _prior_active(train_args) \
            else str(train_args.get("prior_mode", "transformer"))
        if detected == expected:
            rep.ok(f"prior submodule signature = {detected} (matches args.json)")
        elif detected == "unknown":
            rep.warn(f"unrecognized prior_latent_proj key set {sorted(sub)}; expected {expected}")
        else:
            rep.fail(f"prior submodule signature says {detected} but args.json says {expected} "
                     f"(prior_latent_proj keys: {sorted(sub)}). Rebuilding from this args.json "
                     f"would load the ckpt into the WRONG prior -- this is the prior_mode bug.")

        for key, axis, args_key in (
            ("action_head.query_embed.weight", 0, "chunk_size"),
            ("action_head.query_embed.weight", 1, "hidden_dim"),
            ("action_head.action_head.weight", 0, "action_dim"),
            ("action_head.input_proj_robot_qpose.weight", 1, "state_dim"),
            ("task_embed.weight", 0, "num_tasks"),
            ("task_embed.weight", 1, "task_emb_dim"),
        ):
            _check_dim(rep, sd, key, axis, args_key, train_args)

        # input_proj in-channels tell which image encoder the ckpt was trained with.
        ip = _shape_of(sd, "action_head.input_proj.weight")
        enc = str(train_args.get("image_encoder", "dinov2"))
        if ip is None:
            rep.warn("action_head.input_proj.weight absent: cannot verify image_encoder")
        elif enc == "resnet18":
            rep.expect(ip[1] == RESNET18_CHANNELS,
                       f"image_encoder=resnet18 matches input_proj in-channels {ip[1]}",
                       f"image_encoder=resnet18 expects {RESNET18_CHANNELS} in-channels, ckpt has {ip[1]}")
        elif ip[1] in DINOV2_HIDDEN_SIZES:
            rep.ok(f"image_encoder=dinov2 matches input_proj in-channels {ip[1]}")
        else:
            rep.warn(f"image_encoder={enc} but input_proj in-channels = {ip[1]}, which is neither "
                     f"a DINOv2 width {DINOV2_HIDDEN_SIZES} nor resnet18's {RESNET18_CHANNELS}")

        # Optional submodules: presence in the ckpt must match the flag in args.json.
        for args_key, probe, label in (
            ("task_cls_weight", "task_classifier.weight", "task_classifier"),
            ("use_res_z", "res_scale", "z_residual_mlp + res_scale"),
            ("use_vq", "_vq_module.codebook.weight", "VQ codebook"),
            ("z_film", "action_head.z_film.0.weight", "z_film FiLM MLP"),
        ):
            if args_key not in train_args:
                continue
            wanted = float(train_args[args_key]) > 0 if args_key == "task_cls_weight" \
                else bool(int(train_args[args_key] or 0))
            present = probe in sd
            if wanted == present:
                rep.ok(f"{args_key:<16s} = {train_args[args_key]!r}: {label} "
                       f"{'present' if present else 'absent'} in the ckpt, as expected")
            else:
                rep.fail(f"{args_key} = {train_args[args_key]!r} but {label} is "
                         f"{'present' if present else 'absent'} in the ckpt ({probe})")

        if bool(int(train_args.get("use_vq", 0) or 0)) and "vq_K" in train_args:
            _check_dim(rep, sd, "_vq_module.codebook.weight", 0, "vq_K", train_args)
        if str(train_args.get("prior_mode", "")) == "mog" and _prior_active(train_args):
            pi = _shape_of(sd, "action_head.prior_latent_proj.pi_logits")
            if pi is not None and "mog_K" in train_args:
                rep.expect(pi[1] == int(train_args["mog_K"]),
                           f"mog_K = {train_args['mog_K']} matches pi_logits{pi}[1]",
                           f"mog_K = {train_args['mog_K']} but pi_logits{pi}[1] = {pi[1]}")

    else:  # diffusion / flowmatch / nf -- the cond_proj + task_embed wrappers
        for key, axis, args_key in (
            ("task_embed.weight", 0, "num_tasks"),
            ("task_embed.weight", 1, "task_emb_dim"),
            ("cond_proj.0.weight", 0, "hidden_dim"),
        ):
            _check_dim(rep, sd, key, axis, args_key, train_args)

        if head_type == "nf":
            # The NF head has no single "output layer" whose width encodes chunk_size x
            # action_dim: the flow maps R^C -> R^C, so C shows up as the conditioner's INPUT
            # width instead, and the output width identifies the coupling type.
            _check_nf_head(rep, sd, train_args)
        else:
            head_prefix = "diff_head" if head_type == "diffusion" else "fm_head"
            # models/heads/diffloss.py doubles out_channels for the VLB term; flowmatchloss does not.
            multiplier = 2 if head_type == "diffusion" else 1
            final = _shape_of(sd, f"{head_prefix}.net.final_layer.linear.weight")
            if final is None:
                rep.warn(f"{head_prefix}.net.final_layer.linear.weight absent: cannot verify "
                         f"chunk_size x action_dim")
            elif "chunk_size" in train_args and "action_dim" in train_args:
                want = multiplier * int(train_args["chunk_size"]) * int(train_args["action_dim"])
                rep.expect(final[0] == want,
                           f"chunk_size x action_dim = {train_args['chunk_size']}x{train_args['action_dim']} "
                           f"matches {head_prefix} output width {final[0]}",
                           f"chunk_size x action_dim = {train_args['chunk_size']}x{train_args['action_dim']} "
                           f"implies {want} output channels, ckpt has {final[0]}")

        # cond_in = vlm_hidden + state_dim + task_emb_dim + dino_channels * num_cameras
        cond = _shape_of(sd, "cond_proj.0.weight")
        n_cam = len(_camera_names(train_args))
        if cond is not None and {"state_dim", "task_emb_dim"} <= set(train_args):
            vlm_hidden = VLM_HIDDEN_SIZES.get(
                str(train_args.get("vlm_backbone") or opts.vlm_backbone))
            rest = cond[1] - int(train_args["state_dim"]) - int(train_args["task_emb_dim"])
            hit = (vlm_hidden is not None
                   and any(rest - vlm_hidden == d * n_cam for d in DINOV2_HIDDEN_SIZES))
            if hit:
                rep.ok(f"cond_proj input width {cond[1]} is consistent with {n_cam} camera(s) "
                       f"({_camera_names(train_args)}) and vlm_hidden={vlm_hidden}")
            else:
                rep.warn(f"cond_proj input width {cond[1]} leaves {rest} for "
                         f"vlm_hidden + dino_channels*num_cameras; not explained by "
                         f"vlm_hidden={vlm_hidden} and {n_cam} camera(s) with a DINOv2 width in "
                         f"{DINOV2_HIDDEN_SIZES}. Check view_mode / vlm_backbone / the DINOv2 variant.")

    # ---- optional: rebuild the policy for real (needs the frozen backbones on disk) -----
    if not opts.build_model:
        rep.skip("real state_dict diff not run: pass --build_model 1 --vlm_path ... --dino_path ... "
                 "to instantiate AdaptMPolicy on CPU and let it do the strict key check")
        return
    for label, path in (("--vlm_path", opts.vlm_path), ("--dino_path", opts.dino_path),
                        ("--stats_path", opts.stats_path)):
        if not path or not Path(path).exists():
            rep.skip(f"--build_model 1 needs an existing {label}; skipping the real state_dict diff")
            return
    try:
        from sim2real.adaptm_policy import AdaptMPolicy
    except Exception as e:  # noqa: BLE001
        rep.fail(f"--build_model 1 but sim2real.adaptm_policy is not importable: {e!r}")
        return
    print("         building the policy on CPU; this loads the frozen backbones and is slow ...")
    try:
        policy = AdaptMPolicy(
            ckpt_path=str(ckpt_path),
            vlm_path=str(opts.vlm_path),
            vlm_backbone=opts.vlm_backbone,
            dino_path=str(opts.dino_path),
            stats_path=str(opts.stats_path),
            args_path=str(opts.args_path) if opts.args_path else None,
            device="cpu",
        )
    except Exception as e:  # noqa: BLE001 - a load-time key mismatch is exactly what we test for
        rep.fail(f"AdaptMPolicy failed to rebuild this checkpoint: {type(e).__name__}: {e}")
        return
    rep.ok(f"AdaptMPolicy rebuilt the checkpoint with no key errors: head_type={policy.head_type}, "
           f"camera_names={policy.camera_names}, chunk_size={policy.chunk_size}, "
           f"action_dim={policy.action_dim}, state_dim={policy.state_dim}")


# ----------------------------------------------------------------------------------------
# 5. norm-stats pickle
# ----------------------------------------------------------------------------------------

def _camera_names(train_args):
    """Camera order implied by args.json. Copied from sft/train_sft.py::main."""
    if train_args is None:
        return []
    if train_args.get("dataset", "robotwin") == "libero_spatial":
        return ["agentview", "eye_in_hand"]
    view_mode = train_args.get("view_mode", "1view")
    if view_mode == "1view":
        return ["head_camera"]
    if view_mode == "3view":
        return ["head_camera", "left_hand_camera", "right_hand_camera"]
    return []


def section_5_stats(rep, stats_path, train_args):
    rep.hdr("5. norm-stats pickle")
    if stats_path is None:
        rep.skip("no --stats_path given")
        return
    try:
        import numpy as np
    except ImportError as e:
        rep.fail(f"numpy is not importable ({e}); cannot validate the stats pickle")
        return
    try:
        with open(stats_path, "rb") as f:
            stats = pickle.load(f)
    except Exception as e:  # noqa: BLE001
        rep.fail(f"cannot read {stats_path}: {e!r}")
        return
    if not isinstance(stats, dict):
        rep.fail(f"{stats_path} holds a {type(stats).__name__}, expected a dict")
        return
    rep.ok(f"{stats_path} loaded, keys = {sorted(stats)}")

    # Keys every head needs (datasets/dataset_multitask.py normalization,
    # rl/common/sac_io.py::NormStats, sft/infer.py::predict).
    required = ("action_mean", "action_std", "qjoint_mean", "qjoint_std")
    # Additionally needed by the diffusion / flow-matching / NF constructors (they build the
    # per-dim action_scale buffer from them at CONSTRUCTION time, and it is a buffer, so the
    # checkpoint does not carry it) and by the server's --clip_action envelope.
    range_keys = ("action_min", "action_max")

    missing = [k for k in required if k not in stats]
    if missing:
        rep.fail(f"missing required stats keys {missing}")
        return
    rep.ok(f"required keys present: {list(required)}")

    head_type = _head_type(train_args) if train_args else None
    missing_range = [k for k in range_keys if k not in stats]
    if not missing_range:
        rep.ok(f"range keys present: {list(range_keys)}")
    elif head_type in ("diffusion", "flowmatch", "nf"):
        rep.fail(f"head_type={head_type} needs {missing_range} to build its action_scale buffer "
                 f"(models/qwenvl_{head_type}_model.py)")
    else:
        rep.warn(f"{missing_range} absent: the server's default --clip_action 1 envelope cannot be "
                 f"applied; run the server with --clip_action 0 or regenerate the stats")

    arrays = {}
    for k in list(required) + [k for k in range_keys if k in stats]:
        arr = np.asarray(stats[k], dtype=np.float64).reshape(-1)
        arrays[k] = arr
        if not np.all(np.isfinite(arr)):
            rep.fail(f"{k} contains NaN/Inf at indices {np.flatnonzero(~np.isfinite(arr)).tolist()}")
    if all(np.all(np.isfinite(a)) for a in arrays.values()):
        rep.ok("all stats entries are finite")

    bad_std = np.flatnonzero(arrays["action_std"] <= 0.0).tolist()
    rep.expect(not bad_std,
               f"action_std > 0 on all {arrays['action_std'].shape[0]} dims",
               f"action_std <= 0 at dims {bad_std}: denormalization would collapse those dims")
    bad_qstd = np.flatnonzero(arrays["qjoint_std"] <= 0.0).tolist()
    if bad_qstd:
        rep.warn(f"qjoint_std <= 0 at dims {bad_qstd}: those state dims are constant in the "
                 f"training data; the +1e-6 epsilon keeps the division finite but the normalized "
                 f"value will be huge if the real robot's value differs")

    if train_args is None:
        rep.skip("no args.json: stats widths not cross-checked against action_dim / state_dim")
        return
    for keys, args_key in ((("action_mean", "action_std") + tuple(k for k in range_keys if k in stats),
                            "action_dim"),
                           (("qjoint_mean", "qjoint_std"), "state_dim")):
        if args_key not in train_args:
            continue
        want = int(train_args[args_key])
        for k in keys:
            n = arrays[k].shape[0]
            if n == want:
                rep.ok(f"{k:<12s} has {n} dims == {args_key}")
            elif n > want:
                rep.warn(f"{k} has {n} dims > {args_key}={want}: the deployment must take the "
                         f"LEADING {want} dims (sft/eval_libero_spatial.py slices [:7] the same way)")
            else:
                rep.fail(f"{k} has {n} dims < {args_key}={want}: the model cannot be denormalized "
                         f"with these stats")


# ----------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Offline pre-flight checks for the sim2real deployment folder.")
    p.add_argument("--ckpt", default=None,
                   help="ADAPT-M checkpoint (.pt). Enables sections 3 and 4.")
    p.add_argument("--args_path", default=None,
                   help="training args.json; default <ckpt dir>/args.json")
    p.add_argument("--stats_path", default=None,
                   help="dataset stats pickle. Enables section 5.")
    p.add_argument("--vlm_backbone", default=DEFAULT_VLM_BACKBONE, choices=sorted(VLM_HIDDEN_SIZES),
                   help="backbone the deployment builds (default internvl8b = InternVL2-8B, "
                        "4096-d; qwen3vl = Qwen3-VL-2B, 2048-d). Checked against args.json.")
    p.add_argument("--vlm_path", default=None,
                   help="frozen VLM backbone dir (only for --build_model 1)")
    p.add_argument("--qwen_path", default=None, help="deprecated alias of --vlm_path")
    p.add_argument("--dino_path", default=None, help="frozen DINOv2 dir (only for --build_model 1)")
    p.add_argument("--build_model", type=int, default=0, choices=[0, 1],
                   help="1: also rebuild the policy on CPU and let AdaptMPolicy run its strict "
                        "state-dict check (slow, needs the backbones on disk)")
    opts = p.parse_args()
    if opts.qwen_path:
        if opts.vlm_path and opts.vlm_path != opts.qwen_path:
            p.error("--vlm_path and its deprecated alias --qwen_path disagree")
        print("[warn] --qwen_path is deprecated; use --vlm_path")
        opts.vlm_path = opts.vlm_path or opts.qwen_path
    return opts


def main():
    opts = parse_args()
    rep = Report()

    ckpt_path = Path(opts.ckpt).resolve() if opts.ckpt else None
    if ckpt_path is not None and not ckpt_path.exists():
        print(f"[error] --ckpt {ckpt_path} does not exist")
        return 1
    stats_path = Path(opts.stats_path).resolve() if opts.stats_path else None
    if stats_path is not None and not stats_path.exists():
        print(f"[error] --stats_path {stats_path} does not exist")
        return 1

    args_path = None
    train_args = None
    if opts.args_path:
        args_path = Path(opts.args_path).resolve()
    elif ckpt_path is not None:
        args_path = ckpt_path.parent / "args.json"
    if args_path is not None:
        if args_path.exists():
            try:
                train_args = json.loads(args_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                print(f"[error] cannot read {args_path}: {e}")
                return 1
        else:
            print(f"[warn] no args.json at {args_path}: sections 3-4 lose their reference config")

    print(f"[check] sim2real dir : {_SIM2REAL_DIR}")
    print(f"[check] ckpt         : {ckpt_path}")
    print(f"[check] args.json    : {args_path if train_args is not None else None}")
    print(f"[check] stats        : {stats_path}")
    print(f"[check] vlm_backbone : {opts.vlm_backbone} ({VLM_HIDDEN_SIZES[opts.vlm_backbone]}-d)")

    section_1_parse(rep)
    section_2_units(rep)
    section_3_forwarding(rep, train_args, args_path)
    section_4_ckpt(rep, ckpt_path, train_args, opts)
    section_5_stats(rep, stats_path, train_args)

    print("\n" + "=" * 72)
    if rep.warnings:
        print(f"{len(rep.warnings)} warning(s) -- read them before a live rollout:")
        for w in rep.warnings:
            print(f"  - {w}")
    if rep.failures:
        print("VERDICT: FAIL")
        for f in rep.failures:
            print(f"  - {f}")
        return 1
    print("VERDICT: PASS - the offline checks pass. They cover code, units, config forwarding "
          "and stats;")
    print("         they cannot verify camera order, joint sign mapping or the visual domain "
          "gap: do that on the rig (see sim2real/README.md).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
