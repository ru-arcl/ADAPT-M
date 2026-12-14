"""ADAPT-M checkpoint loader + single-observation inference for real-robot deployment.

One observation in (a list of PIL frames, a RAW joint state, an instruction) -> one
DENORMALIZED action chunk out, in physical units (radians + gripper 0..1). Everything
robot-specific (CAN buses, cameras, unit conversion) lives elsewhere; this file only
knows about the checkpoint.

Why this file exists instead of `sft/infer.py`:
  `sft/infer.py::load_model` rebuilds the model from a handful of `args.json` keys and
  hard-codes the rest (it never forwards `prior_mode`, `state_cond_no_task`, `use_vq`,
  `z_film`, ...). A checkpoint trained with `--prior_mode state_cond` then gets loaded
  into a freshly *randomly initialized* transformer prior under `strict=False`, and the
  policy silently emits garbage — on a real arm that is a collision, not a bad number.
  So here: forward the FULL argument set from `args.json`, and treat any state-dict key
  mismatch as a hard error.

Units (see sim2real/robotwin_piper_utils.py for the conversion to PiPER control units):
  model / sim space = joint angles in RADIANS, gripper NORMALIZED [0, 1].
  Actions are ABSOLUTE joint targets, never deltas.

VLM backbone (--vlm_backbone):
  internvl8b (default)  InternVL2-8B, frozen. Each frame is tiled into 448x448 tiles
                        (InternVL dynamic tiling, at most --internvl_max_tiles tiles plus a
                        thumbnail when there is more than one tile; ImageNet normalization),
                        and the prompt is the RoboTwin rating template built from the
                        instruction and the current joint state (--internvl_prompt robotwin).
                        Needs the InternVL repo on PYTHONPATH and a transformers version the
                        InternVL modeling code supports (see models/backbones/internvl.py).
  qwen3vl               Qwen3-VL-2B-Instruct, frozen: AutoProcessor chat template on the
                        un-resized frames, instruction used verbatim.
  A checkpoint whose args.json records `vlm_backbone` must be deployed with that backbone.

Usage:
    # one-shot smoke prediction (no robot, no server, needs a GPU + the backbones)
    python -m sim2real.adaptm_policy \
        --ckpt /path/to/run/ckpt_step_0040000.pt \
        --vlm_path /path/to/InternVL2-8B \
        --dino_path /path/to/dinov2-small \
        --stats_path /path/to/dataset_stats_all_task.pkl \
        --image /tmp/head.jpg --image /tmp/left.jpg --image /tmp/right.jpg \
        --instruction "Use one arm to pick up the metal head microphone and give it to the other." \
        --state "0,0,0,0,0,0,0,0,0,0,0,0,0,0" \
        --task_id 0

    # Qwen3-VL-2B checkpoint instead
    python -m sim2real.adaptm_policy --vlm_backbone qwen3vl \
        --vlm_path /path/to/Qwen3-VL-2B-Instruct ...
"""

import argparse
import contextlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# NOTE: this module deliberately imports NO torch / torchvision / transformers at module
# scope. `sim2real/action_server.py` must be able to `import` it *before* it sets
# CUDA_VISIBLE_DEVICES for --gpu, and the first torch import is what freezes the visible
# device list. Every heavy import happens inside AdaptMPolicy.__init__.


# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

# Normalization epsilon. Same value and same placement as the training pipeline:
#   datasets/dataset_multitask.py: (qpos_raw - qjoint_mean) / (qjoint_std + 1e-6)
#   rl/common/sac_io.py::NormStats: a_norm * (action_std + 1e-6) + action_mean
# Changing it changes the policy's inputs, so it is pinned here, not re-derived.
NORM_EPS = 1e-6

# sft/train_sft.py --head_image_size default. Only used when args.json predates the flag.
DEFAULT_HEAD_IMAGE_SIZE = 224

# VLM backbones this loader can deploy (registry keys of models/backbones/registry.py).
# The default is InternVL2-8B; Qwen3-VL-2B is the optional alternative.
VLM_BACKBONES = ("internvl8b", "qwen3vl")
DEFAULT_VLM_BACKBONE = "internvl8b"

# InternVL2-8B image input: 448x448 tiles (config force_image_size=448), ImageNet
# normalization, bicubic resize, dynamic tiling with a thumbnail, at most 3 tiles per image.
INTERNVL_IMAGE_SIZE = 448
INTERNVL_MAX_TILES = 3
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# --internvl_prompt choices. "robotwin": the RoboTwin rating template below, built from the
# instruction and the current joint state. "verbatim": the instruction string as given
# (one "<image>\n" per camera is prepended when it carries no placeholder).
INTERNVL_PROMPTS = ("robotwin", "verbatim")
DEFAULT_INTERNVL_PROMPT = "robotwin"

# RoboTwin rating template (data_process/robotwin/pipeline: `prompt` + `position_prompt`),
# followed by the action question. The joint state is written as integers: arm joints in
# radians x 300, the two grippers ([0, 1]) x 999, truncated toward zero.
ROBOTWIN_RATING_PROMPT = (
    "Based on whether the robot arm's gripper successfully grasps the object and the distance "
    "between the robot arm's endpoint and the target position in the image, provide a "
    "comprehensive rating, where a higher score indicates better task completion (max score {}). "
    "Please rate the completion of the robot arm with gripper follows instruction: {}"
)
ROBOTWIN_POSITION_PROMPT = (
    "The current position state of the robotic arm's end and gripper is as follows: "
    "{{left arm end state: {}, {}, {}, {}, {}, {}, {}, right arm end state: {}, {}, {}, {}, {}, "
    "{}, {}}}."
)
ROBOTWIN_ACTION_PROMPT = "What action should the robot take to get better completion of instruction: {}?"
ROBOTWIN_MAX_SCORE = 900
ROBOTWIN_JOINT_SCALE = 300
ROBOTWIN_GRIPPER_SCALE = 999
ROBOTWIN_GRIPPER_DIMS = (6, 13)

# Keys the norm-stats pickle must carry for any head.
REQUIRED_STATS_KEYS = ("action_mean", "action_std", "qjoint_mean", "qjoint_std")
# Additionally required for clip_action, and for the diffusion / flow-matching / NF heads
# (their constructors build the per-dim action_scale buffer out of action_min/max).
RANGE_STATS_KEYS = ("action_min", "action_max")

# State-dict keys the checkpoint legitimately does not contain. sft/train_sft.py's
# save_trainable() stores ONLY `named_parameters()` with requires_grad=True, so the frozen
# VLM ("qwen." / "vlm."), the frozen DINOv2 joiners ("action_head.backbones" for the CVAE
# head, "dino_joiners." for diffusion / flow-matching / NF) and every registered buffer are
# absent by construction. For the NF head that also covers the flow's non-learnable tensors:
# the coupling masks ("nf_head.layers.*.mask") and the fixed Glow orthogonal mixing matrices
# ("nf_head.orth_mix_*") are buffers, deterministically rebuilt by the constructor
# (models/heads/flowloss.py seeds the QR with 0xD07D), so they are re-derived, not loaded.
EXPECTED_MISSING_PREFIXES = ("qwen.", "vlm.", "action_head.backbones", "dino_joiners.")


def _as_bool(v):
    """args.json stores the 0/1 int flags argparse produced; train_sft casts with bool(int(...))."""
    return bool(int(v))


# args.json key -> (constructor kwarg, coercion). Every entry mirrors, one-for-one, how
# sft/train_sft.py::main builds the model. If a key is absent from args.json the kwarg is
# simply not passed: for every key below the trainer's argparse default and the model
# constructor's default are identical, so omitting it reproduces the training-time value.
COMMON_ARG_KEYS = {
    "chunk_size":    ("chunk_size", int),
    "action_dim":    ("action_dim", int),
    "state_dim":     ("state_dim", int),
    "hidden_dim":    ("hidden_dim", int),
    "num_tasks":     ("num_tasks", int),
    "task_emb_dim":  ("task_emb_dim", int),
    "image_encoder": ("image_encoder", str),
    "vlm_backbone":  ("vlm_backbone", str),
}

CVAE_ARG_KEYS = {
    "use_task_prior":       ("use_task_prior", _as_bool),
    "prior_mode":           ("prior_mode", str),
    "kl_weight":            ("kl_weight", float),
    "task_cls_weight":      ("task_cls_weight", float),
    "task_infonce_weight":  ("task_infonce_weight", float),
    "infonce_temp":         ("infonce_temp", float),
    "prior_sep_weight":     ("prior_sep_weight", float),
    "task_emb_init_std":    ("task_emb_init_std", float),
    "prior_mu_init_std":    ("prior_mu_init_std", float),
    "state_cond_hidden":    ("state_cond_hidden", int),
    "state_cond_no_task":   ("state_cond_no_task", _as_bool),
    "mog_K":                ("mog_K", int),
    "mog_entropy_weight":   ("mog_entropy_weight", float),
    "no_task_emb":          ("no_task_emb", _as_bool),
    "free_bits":            ("free_bits", float),
    "cond_dropout_p":       ("cond_dropout_p", float),
    "use_res_z":            ("use_res_z", _as_bool),
    "res_hidden":           ("res_hidden", int),
    "use_vq":               ("use_vq", _as_bool),
    "vq_K":                 ("vq_K", int),
    "vq_commit_weight":     ("vq_commit_weight", float),
    "z_film":               ("z_film", _as_bool),
}

DIFFUSION_ARG_KEYS = {
    "diffusion_steps":       ("train_steps", int),
    "diffusion_infer_steps": ("infer_steps", int),
}

FLOWMATCH_ARG_KEYS = {
    "fm_infer_steps": ("infer_steps", int),
}

# Normalizing-flow head. Unlike the diffusion / flow-matching step-count knobs, EVERY key
# here is a constructor argument of models/qwenvl_nf_model.py::QwenVLNFSFTModel that reaches
# models/heads/flowloss.py::FlowLoss.__init__ and decides either a parameter SHAPE or the
# arithmetic of the inverse pass — there is no "infer_steps" analogue to leave out, because
# the NF samples in a single inverse pass.
#
# Deliberately NOT here: `nf_noise_sigma`. It is training-only — FlowLoss.forward adds
# `noise_sigma * randn_like(target)` only under `if self.training`, and this module runs the
# model in eval() and never calls forward(), only predict_action(). Passing it would change
# nothing at deploy time; sft/eval_libero_spatial.py::build_model omits it for the same
# reason, and the two loaders must not disagree about what the deploy-time config is.
NF_ARG_KEYS = {
    "nf_depth":              ("nf_depth", int),
    "nf_width":              ("nf_width", int),
    "nf_num_res_blocks":     ("nf_num_res_blocks", int),
    "nf_mask_type":          ("nf_mask_type", str),
    "nf_coupling_type":      ("nf_coupling_type", str),
    "nf_s_bound":            ("nf_s_bound", float),
    "nf_learned_base_scale": ("nf_learned_base_scale", _as_bool),
}

HEAD_ARG_KEYS = {
    "cvae":      dict(COMMON_ARG_KEYS, **CVAE_ARG_KEYS),
    "diffusion": dict(COMMON_ARG_KEYS, **DIFFUSION_ARG_KEYS),
    "flowmatch": dict(COMMON_ARG_KEYS, **FLOWMATCH_ARG_KEYS),
    "nf":        dict(COMMON_ARG_KEYS, **NF_ARG_KEYS),
}

# args.json keys that are NOT forwarded because the deployment supplies its own value.
# They are all filesystem paths from the training cluster, or the attention kernel (the
# deploy host usually lacks flash-attn); none of them changes the state-dict topology.
DEPLOY_SUPPLIED_ARG_KEYS = (
    "qwen_path", "vlm_path", "dino_path", "stats_path", "data_root", "output_dir",
    "attn_implementation",
)

# args.json keys consumed indirectly rather than forwarded verbatim: head_type picks the
# model class, dataset+view_mode give camera_names, head_image_size sizes the head-image
# transform, clean_prompt tells us which prompt string the ckpt was trained on, and
# task_dirs/task_subset define what a given task_id MEANS for this checkpoint.
DERIVED_ARG_KEYS = ("head_type", "dataset", "view_mode", "head_image_size",
                    "clean_prompt", "task_dirs", "task_subset")

# Keys that change the model's structure or a tensor SHAPE. A mismatch on any of these
# either changes the state-dict key set (caught by the strict check in load_ckpt_into) or
# silently swaps a submodule for a differently-parameterized one. check_sim2real.py uses
# these to flag anything present in args.json but not forwarded.
#
# NOT listed, because they change behavior without changing any shape (they are forwarded
# regardless): kl_weight, free_bits, cond_dropout_p, no_task_emb, the *_weight losses,
# diffusion_steps / diffusion_infer_steps / fm_infer_steps, nf_s_bound.
# NOT listed either, because it is training-only and therefore not forwarded at all:
# nf_noise_sigma (see NF_ARG_KEYS).
_TOPOLOGY_CRITICAL_COMMON = (
    "head_type", "dataset", "view_mode",
    "chunk_size", "action_dim", "state_dim", "hidden_dim", "num_tasks", "task_emb_dim",
    "image_encoder", "vlm_backbone",
)
_TOPOLOGY_CRITICAL_CVAE = (
    "use_task_prior", "prior_mode", "state_cond_hidden", "state_cond_no_task", "mog_K",
    "task_cls_weight",   # >0 instantiates the nn.Linear task_classifier on mu_q
    "use_res_z", "res_hidden", "use_vq", "vq_K", "z_film",
)
_TOPOLOGY_CRITICAL_NF = (
    "nf_depth",              # number of coupling layers -> nf_head.layers.<0..depth-1>.*
    "nf_width",              # conditioner MLP width -> every Linear inside a coupling layer
    "nf_num_res_blocks",     # res_blocks.<0..n-1> per conditioner
    # nf_mask_type does not change any parameter shape under coupling_type=affine (the mask
    # is a BUFFER, so it is absent from the checkpoint and silently rebuilt) — which is
    # exactly why it belongs here: a mismatch swaps which dimensions each coupling transforms
    # and cannot be caught by any key/shape check, only by wrong actions. Under
    # coupling_type=rqs it does change shapes as well (the conditioner emits
    # num_active*(3K-1) params, and num_active depends on the mask).
    "nf_mask_type",
    # affine vs rqs: different coupling class AND a different final_layer.linear width
    # (2*C for affine, num_active*(3K-1) for rqs -- models/heads/spline_coupling.py).
    "nf_coupling_type",
    "nf_learned_base_scale",  # 1 adds the nf_head.log_base_scale parameter (C,)
)
# Union over all heads. Use topology_critical_arg_keys(head_type) for a precise answer:
# the CVAE-only knobs are not constructor arguments of the diffusion / flow-matching / NF
# wrappers at all, so reporting them as "not forwarded" for those heads is a false alarm.
TOPOLOGY_CRITICAL_ARG_KEYS = (_TOPOLOGY_CRITICAL_COMMON + _TOPOLOGY_CRITICAL_CVAE
                              + _TOPOLOGY_CRITICAL_NF)


def forwarded_arg_keys(head_type: str):
    """args.json keys this module forwards into the model constructor, for `head_type`."""
    if head_type not in HEAD_ARG_KEYS:
        raise ValueError(f"unknown head_type {head_type!r}; expected one of {sorted(HEAD_ARG_KEYS)}")
    return set(HEAD_ARG_KEYS[head_type])


def topology_critical_arg_keys(head_type: str):
    """Shape/topology-critical args.json keys that apply to `head_type`."""
    if head_type not in HEAD_ARG_KEYS:
        raise ValueError(f"unknown head_type {head_type!r}; expected one of {sorted(HEAD_ARG_KEYS)}")
    keys = set(_TOPOLOGY_CRITICAL_COMMON)
    if head_type == "cvae":
        keys |= set(_TOPOLOGY_CRITICAL_CVAE)
    elif head_type == "nf":
        keys |= set(_TOPOLOGY_CRITICAL_NF)
    return keys


# --------------------------------------------------------------------------------------
# args.json / camera order / stats
# --------------------------------------------------------------------------------------

def load_train_args(ckpt_path, args_path=None) -> dict:
    """Read the training run's args.json (written by sft/train_sft.py as vars(args))."""
    if args_path is None:
        args_path = Path(ckpt_path).resolve().parent / "args.json"
    args_path = Path(args_path)
    if not args_path.exists():
        raise FileNotFoundError(
            f"no args.json next to the checkpoint ({args_path}). It records prior_mode / "
            f"use_vq / z_film / ... — rebuilding the model without it would load the ckpt "
            f"into the wrong submodules. Pass --args_path explicitly."
        )
    with open(args_path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_camera_names(train_args: dict):
    """Camera order the policy expects, copied from sft/train_sft.py::main.

    The order is POSITIONAL: head_image[:, i] is fed to action_head.backbones[i]. Nothing
    at runtime can detect a permuted camera list, so callers must keep this order.
    """
    dataset = train_args.get("dataset", "robotwin")
    if dataset == "libero_spatial":
        return ["agentview", "eye_in_hand"]
    view_mode = train_args.get("view_mode", "1view")
    if view_mode == "1view":
        return ["head_camera"]
    if view_mode == "3view":
        return ["head_camera", "left_hand_camera", "right_hand_camera"]
    raise ValueError(f"unknown view_mode {view_mode!r} in args.json (expected 1view/3view)")


def resolve_vlm_backbone(train_args: dict, requested: str) -> str:
    """The backbone to build: `requested`, which must agree with args.json when it records one."""
    requested = str(requested)
    if requested not in VLM_BACKBONES:
        raise ValueError(f"unknown vlm_backbone {requested!r}; expected one of {list(VLM_BACKBONES)}")
    recorded = train_args.get("vlm_backbone")
    if recorded not in (None, "") and str(recorded) != requested:
        raise ValueError(
            f"this checkpoint was trained with vlm_backbone={recorded!r} (args.json) but "
            f"vlm_backbone={requested!r} was requested. The action head's input projection and "
            f"its conditioning are backbone-specific; pass --vlm_backbone {recorded} and the "
            f"matching --vlm_path."
        )
    return requested


# --------------------------------------------------------------------------------------
# InternVL2-8B input: prompt + 448x448 tiles
# --------------------------------------------------------------------------------------

def format_state_for_prompt(state):
    """14-d raw joint state -> the integers written into the RoboTwin rating prompt."""
    state = np.asarray(state, dtype=np.float32).reshape(-1)
    if state.shape[0] != 14:
        raise ValueError(f"the RoboTwin prompt needs a 14-dim bimanual state, got {state.shape[0]}")
    return [int(float(v) * (ROBOTWIN_GRIPPER_SCALE if i in ROBOTWIN_GRIPPER_DIMS
                            else ROBOTWIN_JOINT_SCALE))
            for i, v in enumerate(state)]


def build_robotwin_prompt(instruction: str, state, num_images: int) -> str:
    """The InternVL prompt: one <image> line per camera, rating template, state, question."""
    return ("<image>\n" * int(num_images)
            + ROBOTWIN_RATING_PROMPT.format(ROBOTWIN_MAX_SCORE, instruction)
            + "\n"
            + ROBOTWIN_POSITION_PROMPT.format(*format_state_for_prompt(state))
            + " "
            + ROBOTWIN_ACTION_PROMPT.format(instruction))


def _find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=INTERNVL_MAX_TILES,
                       image_size=INTERNVL_IMAGE_SIZE, use_thumbnail=True):
    """InternVL dynamic tiling (internvl/train/dataset.py::dynamic_preprocess).

    Picks the tile grid (i x j, min_num <= i*j <= max_num) whose aspect ratio is closest to the
    image's, resizes the image to that grid and cuts it into image_size x image_size tiles;
    with use_thumbnail and more than one tile, a whole-image thumbnail is appended. A 4:3
    camera frame (640x480, 320x240) gives a single tile.
    """
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1)
        for j in range(1, n + 1) if min_num <= i * j <= max_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    target_aspect_ratio = _find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))
    tiles = []
    for i in range(blocks):
        box = ((i % (target_width // image_size)) * image_size,
               (i // (target_width // image_size)) * image_size,
               ((i % (target_width // image_size)) + 1) * image_size,
               ((i // (target_width // image_size)) + 1) * image_size)
        tiles.append(resized_img.crop(box))
    if use_thumbnail and len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size)))
    return tiles


# --------------------------------------------------------------------------------------
# Shared CLI flags for the VLM backbone (adaptm_policy.py and action_server.py)
# --------------------------------------------------------------------------------------

def add_vlm_cli_args(ap):
    ap.add_argument("--vlm_path", default=None,
                    help="frozen VLM backbone dir, e.g. /path/to/InternVL2-8B "
                         "(or /path/to/Qwen3-VL-2B-Instruct with --vlm_backbone qwen3vl)")
    ap.add_argument("--qwen_path", default=None,
                    help="deprecated alias of --vlm_path, kept so older commands still run")
    ap.add_argument("--vlm_backbone", default=DEFAULT_VLM_BACKBONE, choices=VLM_BACKBONES,
                    help="frozen VLM backbone (default internvl8b = InternVL2-8B; qwen3vl = "
                         "Qwen3-VL-2B). Must match args.json's vlm_backbone when it records one.")
    ap.add_argument("--internvl_max_tiles", type=int, default=INTERNVL_MAX_TILES,
                    help="internvl8b only: max 448x448 tiles per image for dynamic tiling")
    ap.add_argument("--internvl_prompt", default=DEFAULT_INTERNVL_PROMPT, choices=INTERNVL_PROMPTS,
                    help="internvl8b only: 'robotwin' builds the RoboTwin rating prompt from "
                         "--instruction and the joint state; 'verbatim' sends --instruction as is")
    ap.add_argument("--seed", type=int, default=0,
                    help="internvl8b + CVAE + deterministic=1: the RNG seed set before every "
                         "request, so the sampled VLM decode repeats on identical observations")


def resolve_vlm_cli_args(ap, args):
    """Fold the deprecated --qwen_path into --vlm_path; error if neither is given."""
    if args.qwen_path:
        if args.vlm_path and args.vlm_path != args.qwen_path:
            ap.error("--vlm_path and its deprecated alias --qwen_path disagree; pass --vlm_path only")
        print("[warn] --qwen_path is deprecated; use --vlm_path", flush=True)
        args.vlm_path = args.vlm_path or args.qwen_path
    if not args.vlm_path:
        ap.error("--vlm_path is required: the frozen VLM backbone dir "
                 "(InternVL2-8B by default, Qwen3-VL-2B-Instruct with --vlm_backbone qwen3vl)")
    if args.internvl_max_tiles < 1:
        ap.error("--internvl_max_tiles must be >= 1")
    return args


def load_norm_stats(stats_path, need_range: bool) -> dict:
    """Load the dataset stats pickle and validate it.

    rl/common/sac_io.py::NormStats is not reused here for two reasons: it does not expose
    action_min / action_max (needed for the clip_action safety envelope and by the
    diffusion / flow-matching / NF constructors), and importing it monkey-patches torch.load
    process-wide. The formulas below are byte-identical to NormStats'.
    """
    with open(stats_path, "rb") as f:
        stats = pickle.load(f)
    keys = list(REQUIRED_STATS_KEYS) + (list(RANGE_STATS_KEYS) if need_range else [])
    missing = [k for k in keys if k not in stats]
    if missing:
        raise KeyError(f"{stats_path}: stats pickle is missing {missing} (has {sorted(stats)})")
    out = {k: np.asarray(stats[k], dtype=np.float32).reshape(-1) for k in keys}
    if not np.all(np.isfinite(np.concatenate(list(out.values())))):
        raise ValueError(f"{stats_path}: stats contain NaN/Inf")
    if np.any(out["action_std"] <= 0.0):
        raise ValueError(f"{stats_path}: action_std has non-positive entries; denormalization "
                         f"would collapse those dims")
    return out


def _slice_stat(vec, n, name, stats_path):
    """Take the leading n dims of a stats vector (sft/eval_libero_spatial.py does the same
    with stats[...][:7] for its 7-d LIBERO policy against 14-d RoboTwin-shaped stats)."""
    if vec.shape[0] < n:
        raise ValueError(f"{stats_path}: {name} has {vec.shape[0]} dims, model needs {n}")
    return vec[:n].copy()


# --------------------------------------------------------------------------------------
# Deterministic latent
# --------------------------------------------------------------------------------------

@contextlib.contextmanager
def prior_mean_instead_of_sample():
    """Make the CVAE head use the prior MEAN instead of drawing z ~ N(mu_p, sigma_p).

    ACTWithDistributionPlan2.forward calls the module-level
    `models.detr.modeling_action_head.reparametrize(mu_p, logvar_p)` on the inference
    branch (actions=None), so returning `mu` from that function is exactly "use the mean".

    Scoped to a context manager on purpose: patching the module attribute globally (as an
    import-time side effect) would leak into every other importer in the process — the RL
    steering code and the trainer both call the same function and DO need real sampling.
    The patch is not thread-safe; the action server's request loop is single-threaded.
    """
    import models.detr.modeling_action_head as mah
    original = mah.reparametrize
    mah.reparametrize = lambda mu, logvar: mu
    try:
        yield
    finally:
        mah.reparametrize = original


# --------------------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------------------

class AdaptMPolicy:
    """A loaded ADAPT-M checkpoint: observation -> denormalized action chunk."""

    def __init__(self, ckpt_path, vlm_path=None, dino_path=None, stats_path=None,
                 args_path=None,
                 device="cuda",
                 attn_implementation="sdpa",
                 deterministic=True,
                 clip_action=True,
                 vlm_backbone=DEFAULT_VLM_BACKBONE,
                 qwen_path=None,
                 internvl_max_tiles=INTERNVL_MAX_TILES,
                 internvl_prompt=DEFAULT_INTERNVL_PROMPT,
                 seed=0):
        import torch
        import torchvision.transforms as T_v

        # qwen_path: deprecated alias of vlm_path.
        if vlm_path and qwen_path and str(vlm_path) != str(qwen_path):
            raise ValueError("vlm_path and its deprecated alias qwen_path disagree")
        vlm_path = vlm_path or qwen_path
        for name, value in (("vlm_path", vlm_path), ("dino_path", dino_path),
                            ("stats_path", stats_path)):
            if not value:
                raise ValueError(f"AdaptMPolicy needs {name}")
        if internvl_prompt not in INTERNVL_PROMPTS:
            raise ValueError(f"internvl_prompt must be one of {INTERNVL_PROMPTS}, "
                             f"got {internvl_prompt!r}")

        self._torch = torch
        self.ckpt_path = str(ckpt_path)
        self.stats_path = str(stats_path)
        self.device = str(device)
        self.deterministic = bool(deterministic)
        self.clip_action = bool(clip_action)
        self.internvl_max_tiles = int(internvl_max_tiles)
        self.internvl_prompt = str(internvl_prompt)
        self.seed = int(seed)

        self.train_args = load_train_args(ckpt_path, args_path)
        if "head_type" not in self.train_args:
            raise KeyError(
                "args.json has no 'head_type'; it selects the model class "
                "(QwenVLActSFTModel / QwenVLDiffusionSFTModel / QwenVLFlowMatchSFTModel / "
                "QwenVLNFSFTModel) and cannot be guessed from the checkpoint."
            )
        self._head_type = str(self.train_args["head_type"])
        self._camera_names = resolve_camera_names(self.train_args)
        self.head_image_size = int(self.train_args.get("head_image_size", DEFAULT_HEAD_IMAGE_SIZE))
        self.vlm_backbone = resolve_vlm_backbone(self.train_args, vlm_backbone)

        # diffusion / flowmatch / nf build their per-dim action_scale buffer from
        # action_min/max, so those stats are mandatory for them regardless of clip_action.
        need_range = self.clip_action or self._head_type in ("diffusion", "flowmatch", "nf")
        stats = load_norm_stats(stats_path, need_range=need_range)

        kwargs, absent = self._build_model_kwargs(vlm_path, dino_path, stats_path,
                                                  attn_implementation)
        for key in absent:
            if key == "vlm_backbone":
                print(f"[policy] args.json has no 'vlm_backbone' -> using the requested "
                      f"--vlm_backbone {self.vlm_backbone}")
                continue
            print(f"[policy] [warn] args.json has no '{key}' -> using the constructor default "
                  f"(identical to sft/train_sft.py's argparse default for that flag)")

        model_cls = self._model_class(self._head_type)
        print(f"[policy] building {self._head_type} head: {model_cls.__name__} "
              f"(vlm_backbone={self.vlm_backbone})")
        # Print exactly what came out of args.json (paths omitted — they are deploy-supplied).
        # This line is the audit trail for "was the model rebuilt as it was trained?".
        shown = {k: v for k, v in sorted(kwargs.items())
                 if k not in ("qwen_path", "dino_path", "stats_path", "camera_names")}
        print(f"[policy] forwarded from args.json: {shown}")
        model = model_cls(**kwargs)
        model = model.to(self.device)
        model.eval()

        self.model = model
        self.step = self.load_ckpt_into(model, self.ckpt_path)

        # Shapes are read back off the built model, not off args.json, so that anything the
        # constructor decided (e.g. a head that clamps a dimension) wins.
        self._chunk_size = int(model.chunk_size)
        self._action_dim = int(model.action_dim)
        self._state_dim = int(model.state_dim)
        self.num_tasks = int(kwargs.get("num_tasks", getattr(model, "num_tasks", 1)))

        self.qjoint_mean = _slice_stat(stats["qjoint_mean"], self._state_dim, "qjoint_mean", stats_path)
        self.qjoint_std = _slice_stat(stats["qjoint_std"], self._state_dim, "qjoint_std", stats_path)
        self.action_mean = _slice_stat(stats["action_mean"], self._action_dim, "action_mean", stats_path)
        self.action_std = _slice_stat(stats["action_std"], self._action_dim, "action_std", stats_path)
        if need_range:
            self.action_min = _slice_stat(stats["action_min"], self._action_dim, "action_min", stats_path)
            self.action_max = _slice_stat(stats["action_max"], self._action_dim, "action_max", stats_path)
        else:
            self.action_min = self.action_max = None

        # Head-image transform: EXACTLY datasets/dataset_multitask.py's head_image_tf.
        # Resize + ToTensor only -> float in [0, 1]. No ImageNet normalization here: the
        # action head applies transforms.Normalize(imagenet) itself
        # (models/detr/modeling_action_head.py, ACTWithDistributionPlan2.forward).
        # No 180-degree rotation either: that flip is a LIBERO/OpenVLA-only convention
        # (sft/eval_libero_spatial.py::obs_to_inputs does `[::-1, ::-1]`) and must NOT be
        # applied to RoboTwin or real-camera frames.
        self._head_tf = T_v.Compose([
            T_v.Resize((self.head_image_size, self.head_image_size)),
            T_v.ToTensor(),
        ])

        if self.vlm_backbone == "qwen3vl":
            from transformers import AutoProcessor
            print(f"[policy] loading Qwen processor from {vlm_path}")
            self.processor = AutoProcessor.from_pretrained(vlm_path)
        else:
            # InternVL: the backbone owns the tokenizer; the images are tiled here.
            from torchvision.transforms.functional import InterpolationMode
            self.processor = None
            self._internvl_tf = T_v.Compose([
                T_v.Resize((INTERNVL_IMAGE_SIZE, INTERNVL_IMAGE_SIZE),
                           interpolation=InterpolationMode.BICUBIC),
                T_v.ToTensor(),
                T_v.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
            if self.internvl_prompt == "robotwin" and self._state_dim != 14:
                raise ValueError(
                    f"--internvl_prompt robotwin writes a 14-dim bimanual state into the prompt; "
                    f"this checkpoint has state_dim={self._state_dim}. Use --internvl_prompt "
                    f"verbatim with the prompt the checkpoint was trained on.")

        self._log_banner()

    # ---------------------------------------------------------------- construction

    @staticmethod
    def _model_class(head_type: str):
        from models.qwenvl_act_model import QwenVLActSFTModel
        from models.qwenvl_diffusion_model import QwenVLDiffusionSFTModel
        from models.qwenvl_flowmatch_model import QwenVLFlowMatchSFTModel
        from models.qwenvl_nf_model import QwenVLNFSFTModel
        table = {
            "cvae": QwenVLActSFTModel,
            "diffusion": QwenVLDiffusionSFTModel,
            "flowmatch": QwenVLFlowMatchSFTModel,
            "nf": QwenVLNFSFTModel,
        }
        if head_type not in table:
            raise ValueError(f"unknown head_type {head_type!r}; expected one of {sorted(table)}")
        return table[head_type]

    def _build_model_kwargs(self, vlm_path, dino_path, stats_path, attn_implementation):
        """Full args.json -> constructor kwargs. Returns (kwargs, keys_absent_from_args_json)."""
        kwargs = {
            # `qwen_path` is the constructors' (historical) name for the VLM checkpoint dir.
            "qwen_path": str(vlm_path),
            "dino_path": str(dino_path),
            "camera_names": list(self._camera_names),
            "attn_implementation": str(attn_implementation),
        }
        # The diffusion / flow-matching / NF constructors read the stats pickle themselves at
        # CONSTRUCTION time to build their action_scale buffer; the CVAE one has no stats_path
        # argument. action_scale is a registered buffer, so it is NOT in the checkpoint
        # (save_trainable stores parameters only) — if stats_path were omitted here the
        # constructor would fall back to all-ones (models/qwenvl_nf_model.py prints
        # "[NF] WARNING: no stats_path") and predict_action would return actions off by the
        # per-dim scale, with no key mismatch to catch it.
        if self._head_type in ("diffusion", "flowmatch", "nf"):
            kwargs["stats_path"] = str(stats_path)

        absent = []
        for json_key, (kwarg, coerce) in HEAD_ARG_KEYS[self._head_type].items():
            if json_key in self.train_args and self.train_args[json_key] is not None:
                kwargs[kwarg] = coerce(self.train_args[json_key])
            else:
                absent.append(json_key)
        # Validated against args.json in resolve_vlm_backbone(); this also covers an args.json
        # that does not record the key (the constructors' own default is qwen3vl).
        kwargs["vlm_backbone"] = self.vlm_backbone
        return kwargs, sorted(absent)

    @staticmethod
    def load_ckpt_into(model, ckpt_path):
        """Load `trainable_state` and REFUSE anything that does not line up exactly.

        sft/train_sft.py::save_trainable stores only `named_parameters()` with
        requires_grad=True, so the legitimate misses are the frozen backbones and the
        registered buffers. Anything else — an unexpected key, or a trainable parameter the
        checkpoint has no value for — means the model was rebuilt with a different topology
        (the classic case: `prior_mode` not forwarded, so a randomly initialized transformer
        prior silently stands in for the trained state-conditional one). That is a hard
        error here, not a warning, because on real hardware it is indistinguishable from a
        working policy until the arm moves.
        """
        import torch
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "trainable_state" not in payload:
            raise RuntimeError(
                f"{ckpt_path}: no 'trainable_state' in the checkpoint (keys={sorted(payload)}); "
                f"expected a file written by sft/train_sft.py::save_trainable"
            )
        sd = payload["trainable_state"]
        missing, unexpected = model.load_state_dict(sd, strict=False)

        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        bad_missing = [k for k in missing
                       if k in trainable and not k.startswith(EXPECTED_MISSING_PREFIXES)]
        if unexpected or bad_missing:
            raise RuntimeError(
                "checkpoint / model topology mismatch — the model was NOT rebuilt with the "
                "training-time configuration.\n"
                f"  ckpt:           {ckpt_path}\n"
                f"  unexpected ({len(unexpected)}): {sorted(unexpected)[:20]}"
                f"{' ...' if len(unexpected) > 20 else ''}\n"
                f"  missing trainable ({len(bad_missing)}): {sorted(bad_missing)[:20]}"
                f"{' ...' if len(bad_missing) > 20 else ''}\n"
                "  Check that args.json really belongs to this checkpoint (prior_mode, "
                "use_vq, use_res_z, z_film, task_cls_weight, num_tasks, action_dim, "
                "view_mode all change the key set)."
            )
        step = payload.get("step", -1)
        print(f"[policy] loaded {len(sd)} trainable tensors from {ckpt_path} (step={step}); "
              f"{len(missing)} frozen/buffer keys left at their initialized values")
        return step

    def _log_banner(self):
        print(f"[policy] vlm_backbone={self.vlm_backbone} "
              f"head_type={self._head_type} chunk_size={self._chunk_size} "
              f"action_dim={self._action_dim} state_dim={self._state_dim} "
              f"num_tasks={self.num_tasks}")
        print(f"[policy] camera order (POSITIONAL — the caller must send frames in this order): "
              f"{self._camera_names}")
        # task_id is an index into this checkpoint's own embedding table. Print the training
        # task list so an operator can tell whether task_id N still means what they think.
        task_order = self.train_args.get("task_dirs") or self.train_args.get("task_subset")
        if self.num_tasks == 1:
            print("[policy] num_tasks=1 -> the only valid task_id is 0")
        else:
            print(f"[policy] task_id indexes the training task order: "
                  f"{task_order if task_order else 'default order (datasets/dataset_multitask.py TASK_SPEC or LIBERO ids)'}")
        print(f"[policy] head image {self.head_image_size}x{self.head_image_size}, ToTensor->[0,1], "
              f"no ImageNet norm (head does it), no 180deg rotation (LIBERO-only convention)")
        if self._head_type == "cvae":
            prior_mode = self.train_args.get("prior_mode", "transformer")
            use_task_prior = self.train_args.get("use_task_prior", 1)
            print(f"[policy] cvae prior: use_task_prior={use_task_prior} prior_mode={prior_mode}")
            if self.deterministic:
                print("[policy] deterministic=1 -> z = prior mean (reparametrize patched for "
                      "the forward pass only)")
                if str(prior_mode) == "mog":
                    print("[policy] [warn] prior_mode=mog still SAMPLES which mixture component "
                          "to use (models/qwenvl_act_model.py::_MoGPriorProj.forward); "
                          "deterministic=1 only removes the within-component Gaussian noise")
            else:
                print("[policy] deterministic=0 -> z sampled from the prior (actions vary "
                      "between identical observations)")
        elif self.deterministic:
            print(f"[policy] [warn] deterministic=1 has NO effect on the {self._head_type} head: "
                  f"its sampler starts from fresh Gaussian noise every call "
                  f"(models/qwenvl_{self._head_type}_model.py::predict_action). Repeated calls "
                  f"on one observation will differ.")
        if self._head_type == "nf":
            # These decide the flow's parameter shapes and the arithmetic of the inverse pass;
            # they are forwarded from args.json (NF_ARG_KEYS) and printed so an operator can
            # compare them against the training log's "[NF] FlowLoss ..." line.
            print(f"[policy] nf flow: depth={self.train_args.get('nf_depth', 8)} "
                  f"width={self.train_args.get('nf_width', 512)} "
                  f"num_res_blocks={self.train_args.get('nf_num_res_blocks', 2)} "
                  f"mask={self.train_args.get('nf_mask_type', 'alternating')} "
                  f"coupling={self.train_args.get('nf_coupling_type', 'affine')} "
                  f"s_bound={self.train_args.get('nf_s_bound', 2.0)} "
                  f"learned_base_scale={self.train_args.get('nf_learned_base_scale', 0)}")
            print("[policy] nf sampling is ONE inverse pass (models/heads/flowloss.py::"
                  "inverse_flow), so there is no *_infer_steps knob to trade latency against "
                  "quality — the only sampling knob is the base-noise temperature, fixed at 1.0 "
                  "in QwenVLNFSFTModel.predict_action")
            print("[policy] nf_noise_sigma is training-only (FlowLoss.forward gates it on "
                  "self.training) and is deliberately not forwarded here")
            print("[policy] nf_* defaults are the paper's normalizing-flow configuration; a "
                  "checkpoint trained with other values must pass them here or the flow is "
                  "rebuilt with the wrong shapes")
        if self.clip_action:
            print("[policy] clip_action=1 -> denormalized actions clipped into the training "
                  "envelope [action_min, action_max]; every clipped entry is counted in n_clipped")
        else:
            print("[policy] [warn] clip_action=0 -> raw policy output is sent to the robot")
        clean_prompt = int(self.train_args.get("clean_prompt", 0) or 0)
        on_robotwin = self.train_args.get("dataset", "robotwin") == "robotwin"
        if self.vlm_backbone == "internvl8b":
            print(f"[policy] vlm_backbone=internvl8b: each frame -> dynamic 448x448 tiles "
                  f"(max {self.internvl_max_tiles}, + thumbnail when >1), bicubic, ImageNet "
                  f"norm; a 4:3 frame is one tile, so only the aspect ratio of the incoming "
                  f"frame matters")
            if self.internvl_prompt == "robotwin":
                print("[policy] internvl prompt = RoboTwin rating template built from the "
                      "instruction + the current joint state (joints x300, grippers x999)")
                if on_robotwin and clean_prompt:
                    print("[policy] [warn] args.json has clean_prompt=1 (trained on the short "
                          "instruction) but --internvl_prompt robotwin sends the rating "
                          "template; use --internvl_prompt verbatim")
            else:
                print("[policy] internvl prompt = --instruction verbatim")
            print("[policy] the InternVL conditioning is read off a short SAMPLED decode "
                  "(do_sample, temperature 0.5, 4 new tokens; models/backbones/internvl.py)")
            if self.deterministic and self._head_type == "cvae":
                print(f"[policy] deterministic=1 -> the RNG is re-seeded with seed={self.seed} "
                      f"for every request, so identical observations give identical chunks")
        elif on_robotwin and not clean_prompt:
            print("[policy] [warn] this ckpt was trained with clean_prompt=0, i.e. on the "
                  "dataset pkl's long scoring-template `query` string, not on a short "
                  "instruction. Feeding a short instruction at deploy time is off-distribution. "
                  "TODO: the exact template is per-step inside the training pkl and "
                  "is not recoverable from args.json — either re-train with --clean_prompt 1 or "
                  "reproduce the template in the caller's --instruction.")
        if self.vlm_backbone == "qwen3vl":
            # The action head resizes every frame to head_image_size, so its branch is
            # resolution-invariant. The Qwen branch is NOT: the processor's patch grid (hence
            # the visual token count, hence the conditioning vector) depends on the incoming
            # frame size. action_server.py's --render_width/--render_height exist to match
            # training.
            print("[policy] TODO: the training frame resolution is not recorded in "
                  "args.json; read it off the training pkl and pin the server's "
                  "--render_width/--render_height to it so the Qwen visual token count matches.")

    # ---------------------------------------------------------------- properties

    @property
    def camera_names(self):
        return list(self._camera_names)

    @property
    def chunk_size(self) -> int:
        return self._chunk_size

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def state_dim(self) -> int:
        return self._state_dim

    @property
    def head_type(self) -> str:
        return self._head_type

    # ---------------------------------------------------------------- inference

    def _vlm_inputs(self, pil_images, instruction, state) -> dict:
        """VLM-branch inputs for predict_action, for the selected backbone."""
        torch = self._torch
        if self.vlm_backbone == "qwen3vl":
            # The UN-resized PIL images plus the instruction, chat template applied with
            # add_generation_prompt=True — datasets/dataset_multitask.py::build_collate_fn.
            content = [{"type": "image", "image": im} for im in pil_images] \
                      + [{"type": "text", "text": instruction}]
            messages = [{"role": "user", "content": content}]
            text = self.processor.apply_chat_template(messages, tokenize=False,
                                                      add_generation_prompt=True)
            proc = self.processor(text=[text], images=pil_images, padding=True,
                                  return_tensors="pt")
            image_grid_thw = proc.get("image_grid_thw", None)
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.to(self.device)
            return {
                "pixel_values": proc["pixel_values"].to(self.device, dtype=torch.bfloat16),
                "input_ids": proc["input_ids"].to(self.device),
                "attention_mask": proc["attention_mask"].to(self.device),
                "image_grid_thw": image_grid_thw,
            }

        # internvl8b: per camera, dynamic 448x448 tiles in camera order; one prompt with one
        # <image> placeholder per camera; per-image tile counts in num_patches_list.
        tiles, counts = [], []
        for im in pil_images:
            patches = dynamic_preprocess(im, image_size=INTERNVL_IMAGE_SIZE,
                                         max_num=self.internvl_max_tiles, use_thumbnail=True)
            tiles.extend(self._internvl_tf(p) for p in patches)
            counts.append(len(patches))
        if self.internvl_prompt == "robotwin":
            prompt = build_robotwin_prompt(instruction, state, len(pil_images))
        else:
            prompt = instruction if "<image>" in instruction \
                else "<image>\n" * len(pil_images) + instruction
        return {
            "pixel_values": torch.stack(tiles, dim=0).to(self.device, dtype=torch.bfloat16),
            "input_ids": None,
            "attention_mask": None,
            "image_grid_thw": None,
            "prompts": [prompt],
            "num_patches_list": [counts],
        }

    @contextlib.contextmanager
    def _seeded_rng(self):
        """Seed torch's RNG for one request, then restore the previous RNG state."""
        torch = self._torch
        devices = [torch.cuda.current_device()] \
            if (torch.cuda.is_available() and self.device.startswith("cuda")) else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.seed)
            yield

    def predict(self, images, state, instruction, task_id=0) -> dict:
        """One observation -> one action chunk.

        images:      list[PIL.Image], len == len(camera_names), in camera_names ORDER.
        state:       (state_dim,) RAW units — joint angles in radians, gripper in [0, 1].
        instruction: the natural-language prompt (or the training-time query template).
        task_id:     index into the checkpoint's task embedding table. For a per-task
                     checkpoint (num_tasks == 1) the only valid value is 0.

        returns {"action_chunk":     (chunk_size, action_dim) float32, DENORMALIZED physical units,
                 "raw_action_chunk": (chunk_size, action_dim) float32, normalized (debug),
                 "n_clipped":        int, entries changed by the clip_action envelope}
        """
        torch = self._torch

        if len(images) != len(self._camera_names):
            raise ValueError(f"expected {len(self._camera_names)} images in order "
                             f"{self._camera_names}, got {len(images)}")
        instruction = str(instruction)
        if not instruction.strip():
            raise ValueError("empty instruction: the prompt is the policy's task conditioning, "
                             "an empty string is not a valid observation")
        task_id = int(task_id)
        if not (0 <= task_id < self.num_tasks):
            raise ValueError(f"task_id={task_id} out of range for this checkpoint "
                             f"(num_tasks={self.num_tasks}); a per-task ckpt always wants 0")

        state = np.asarray(state, dtype=np.float32).reshape(-1)
        if state.shape[0] != self._state_dim:
            raise ValueError(f"state has {state.shape[0]} dims, model expects {self._state_dim}")
        if not np.all(np.isfinite(state)):
            raise ValueError(f"state contains NaN/Inf: {state.tolist()}")

        pil_images = [im.convert("RGB") if im.mode != "RGB" else im for im in images]

        # (1, num_cam, 3, H, W) float32 in [0, 1] — same tensor the trainer's collate builds.
        head_image = torch.stack([self._head_tf(im) for im in pil_images], dim=0) \
                          .unsqueeze(0).to(self.device, dtype=torch.float32)

        vlm_inputs = self._vlm_inputs(pil_images, instruction, state)

        qpos_norm = (state - self.qjoint_mean) / (self.qjoint_std + NORM_EPS)
        qpos = torch.from_numpy(qpos_norm).unsqueeze(0).to(self.device, dtype=torch.float32)
        tid = torch.tensor([task_id], dtype=torch.long, device=self.device)

        use_prior_mean = self.deterministic and self._head_type == "cvae"
        # The InternVL conditioning comes from a sampled decode; with deterministic=1 on a CVAE
        # head the RNG is re-seeded per request (and restored afterwards) so the whole chunk is
        # repeatable. The diffusion / flow-matching / NF heads stay stochastic, as documented.
        reseed = use_prior_mean and self.vlm_backbone == "internvl8b"
        with torch.no_grad():
            with (prior_mean_instead_of_sample() if use_prior_mean
                  else contextlib.nullcontext()), \
                 (self._seeded_rng() if reseed else contextlib.nullcontext()):
                a_hat = self.model.predict_action(
                    head_image=head_image,
                    qpos=qpos,
                    task_id=tid,
                    **vlm_inputs,
                )

        raw_chunk = a_hat[0].float().cpu().numpy().astype(np.float32)
        if raw_chunk.shape != (self._chunk_size, self._action_dim):
            raise RuntimeError(f"model returned {raw_chunk.shape}, expected "
                               f"{(self._chunk_size, self._action_dim)}")
        if not np.all(np.isfinite(raw_chunk)):
            raise RuntimeError("model produced NaN/Inf — refusing to hand it to the robot")

        chunk = raw_chunk * (self.action_std + NORM_EPS) + self.action_mean

        n_clipped = 0
        if self.clip_action:
            clipped = np.clip(chunk, self.action_min, self.action_max)
            n_clipped = int(np.count_nonzero(clipped != chunk))
            if n_clipped:
                print(f"[policy] [warn] clipped {n_clipped}/{chunk.size} action values into the "
                      f"training envelope — the policy is off-distribution (check camera "
                      f"framing, init pose, instruction)")
            chunk = clipped

        return {
            "action_chunk": chunk.astype(np.float32),
            "raw_action_chunk": raw_chunk,
            "n_clipped": n_clipped,
        }


# --------------------------------------------------------------------------------------
# CLI (single-observation smoke test)
# --------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Load an ADAPT-M checkpoint and predict ONE action chunk (no robot).")
    ap.add_argument("--ckpt", required=True)
    add_vlm_cli_args(ap)
    ap.add_argument("--dino_path", required=True, help="local dinov2-small directory")
    ap.add_argument("--stats_path", required=True, help="dataset stats pickle used for training")
    ap.add_argument("--args_path", default=None, help="default: <ckpt dir>/args.json")
    ap.add_argument("--image", action="append", required=True,
                    help="one image path per camera, IN THE POLICY'S CAMERA ORDER; repeat the flag")
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--state", required=True,
                    help="comma-separated RAW state, length state_dim (radians + gripper 0..1)")
    ap.add_argument("--task_id", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--attn_implementation", default="sdpa",
                    choices=["sdpa", "eager", "flash_attention_2"])
    ap.add_argument("--deterministic", type=int, default=1, choices=[0, 1])
    ap.add_argument("--clip_action", type=int, default=1, choices=[0, 1])
    args = resolve_vlm_cli_args(ap, ap.parse_args())

    from PIL import Image

    policy = AdaptMPolicy(
        ckpt_path=args.ckpt,
        vlm_path=args.vlm_path,
        dino_path=args.dino_path,
        stats_path=args.stats_path,
        args_path=args.args_path,
        device=args.device,
        attn_implementation=args.attn_implementation,
        deterministic=bool(args.deterministic),
        clip_action=bool(args.clip_action),
        vlm_backbone=args.vlm_backbone,
        internvl_max_tiles=args.internvl_max_tiles,
        internvl_prompt=args.internvl_prompt,
        seed=args.seed,
    )

    if len(args.image) != len(policy.camera_names):
        ap.error(f"--image passed {len(args.image)} time(s); this checkpoint needs "
                 f"{len(policy.camera_names)}, in order {policy.camera_names}")
    for cam, path in zip(policy.camera_names, args.image):
        print(f"[policy] camera {cam!r} <- {path}")
    pil_images = [Image.open(p).convert("RGB") for p in args.image]

    state = np.array([float(x) for x in args.state.split(",")], dtype=np.float32)
    out = policy.predict(pil_images, state, args.instruction, task_id=args.task_id)

    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    print(f"[policy] action_chunk {out['action_chunk'].shape} (denormalized, absolute joint "
          f"targets in radians; gripper dims normalized [0,1]) n_clipped={out['n_clipped']}")
    print(out["action_chunk"])
    jump = float(np.linalg.norm(out["action_chunk"][0] - state[:policy.action_dim]))
    print(f"[policy] first-step jump ||action_chunk[0] - state|| = {jump:.4f} "
          f"(a large value means the first command is a big swing)")


if __name__ == "__main__":
    main()
