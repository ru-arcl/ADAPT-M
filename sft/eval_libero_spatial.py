"""LIBERO-Spatial evaluation for trained Qwen3-VL + action-head SFT ckpts.

Usage:
    python eval_libero_spatial.py \
        --ckpt /path/to/ckpt_step_NNNNNNN.pt \
        --head_type {cvae,diffusion,flowmatch,nf} \
        --use_task_prior 0|1   (only relevant for cvae) \
        --prior_mode {transformer,table,state_cond,mog}  (cvae only; MUST match training) \
        --state_cond_no_task 0|1   (prior_mode=state_cond only; 1 = p(z|o), ADAPT-M) \
        --stats_path /path/to/libero_spatial_stats.pkl \
        [--n_episodes_per_task 50] [--max_steps 200]

The prior flags default to transformer / 0 -- the values this script used to
hard-code -- so older commands behave exactly as before.

Output: JSON summary in <ckpt_dir>/eval_libero_spatial.json with per-task and
overall success rate.

Notes:
- Builds the model with attn_implementation="sdpa" so eval env can lack
  flash_attn. Inference outputs should match flash-attn within numerical noise.
- Action chunking horizon = chunk_size (8); each model call yields 8 actions.
- LIBERO images are rotated 180° at load (OpenVLA convention).
"""

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import torchvision.transforms as T_v
from transformers import AutoProcessor

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# LIBERO's benchmark.get_task_init_states() does torch.load() without weights_only=False,
# which fails on torch>=2.6. Patch torch.load to default to weights_only=False so LIBERO's
# init_state pickles (containing numpy arrays) load correctly.
_ORIG_TORCH_LOAD = torch.load
def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIG_TORCH_LOAD(*args, **kwargs)
torch.load = _torch_load_compat

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[1]  # ADAPT-M-main package root
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from models.qwenvl_act_model import QwenVLActSFTModel
from models.qwenvl_diffusion_model import QwenVLDiffusionSFTModel
from models.qwenvl_flowmatch_model import QwenVLFlowMatchSFTModel
from models.qwenvl_nf_model import QwenVLNFSFTModel
from datasets.dataset_libero_spatial import LIBERO_SPATIAL_TASKS


def build_model(head_type: str, use_task_prior: int,
                qwen_path: str, dino_path: str, stats_path: str,
                attn_impl: str = "sdpa",
                prior_mode: str = "transformer",
                state_cond_no_task: int = 0,
                state_cond_hidden: int = 256,
                mog_K: int = 4,
                nf_depth: int = 8,
                nf_width: int = 512,
                nf_num_res_blocks: int = 2,
                nf_mask_type: str = "alternating",
                nf_coupling_type: str = "affine",
                nf_s_bound: float = 2.0,
                nf_learned_base_scale: int = 0):
    """Rebuild the SFT policy for evaluation.

    `prior_mode` / `state_cond_no_task` MUST match what the checkpoint was trained
    with (see release/adaptm_libero_repro/configs/heads.sh): they decide which prior
    submodule is instantiated, and a mismatch loads the checkpoint with the wrong
    (or a randomly initialised) prior. Defaults reproduce the historical behaviour
    of this script, which hard-coded prior_mode="transformer".

    The `nf_*` arguments matter for the same reason: unlike the diffusion / flow-matching
    step counts (which do not change any parameter shape and are therefore hard-coded
    below), the flow's depth / width / coupling type / mask type DECIDE the head's
    parameter set. A mismatch loads the checkpoint into a differently-shaped flow.
    Defaults are the trainer's defaults.
    """
    camera_names = ["agentview", "eye_in_hand"]
    common = dict(
        qwen_path=qwen_path,
        camera_names=camera_names,
        chunk_size=8,
        action_dim=7,
        state_dim=7,
        hidden_dim=512,
        num_tasks=10,
        task_emb_dim=384,
        image_encoder="dinov2",
        dino_path=dino_path,
    )
    if head_type == "cvae":
        return QwenVLActSFTModel(
            **common,
            use_task_prior=bool(use_task_prior),
            prior_mode=prior_mode,
            state_cond_no_task=bool(int(state_cond_no_task)),
            state_cond_hidden=int(state_cond_hidden),
            mog_K=int(mog_K),
            kl_weight=10.0,
            attn_implementation=attn_impl,
        ).cuda()
    if head_type == "diffusion":
        return QwenVLDiffusionSFTModel(
            **common,
            train_steps=100,
            infer_steps=20,
            stats_path=stats_path,
            attn_implementation=attn_impl,
        ).cuda()
    if head_type == "flowmatch":
        return QwenVLFlowMatchSFTModel(
            **common,
            infer_steps=10,
            stats_path=stats_path,
            attn_implementation=attn_impl,
        ).cuda()
    if head_type == "nf":
        return QwenVLNFSFTModel(
            **common,
            nf_depth=int(nf_depth),
            nf_width=int(nf_width),
            nf_num_res_blocks=int(nf_num_res_blocks),
            nf_mask_type=nf_mask_type,
            nf_coupling_type=nf_coupling_type,
            nf_s_bound=float(nf_s_bound),
            nf_learned_base_scale=bool(int(nf_learned_base_scale)),
            stats_path=stats_path,
            attn_implementation=attn_impl,
        ).cuda()
    raise ValueError(head_type)


def load_ckpt_into(model, ckpt_path: str):
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload["trainable_state"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # All Qwen/DINO params are missing from the saved trainable_state (expected — they are frozen).
    # Any UNEXPECTED key is a real problem.
    if len(unexpected) > 0:
        print(f"[ckpt] WARNING unexpected keys: {unexpected[:10]}{'...' if len(unexpected) > 10 else ''}")
    print(f"[ckpt] loaded step={payload.get('step', '?')} trainable_keys={len(sd)} from {ckpt_path}")
    return payload.get("step", -1)


def _name_to_prompt(task_name: str) -> str:
    return task_name.replace("_", " ")


HEAD_IMAGE_TF = T_v.Compose([T_v.Resize((224, 224)), T_v.ToTensor()])


def obs_to_inputs(processor, obs, prompt: str, qpos_norm, device):
    """Build model input dict from a LIBERO observation."""
    agent_rgb = np.asarray(obs["agentview_image"], dtype=np.uint8)[::-1, ::-1].copy()
    wrist_rgb = np.asarray(obs["robot0_eye_in_hand_image"], dtype=np.uint8)[::-1, ::-1].copy()
    pil_images = [Image.fromarray(agent_rgb), Image.fromarray(wrist_rgb)]
    head_image = torch.stack([HEAD_IMAGE_TF(im) for im in pil_images], dim=0).unsqueeze(0).to(device)

    content = [{"type": "image", "image": im} for im in pil_images] + [{"type": "text", "text": prompt}]
    messages = [[{"role": "user", "content": content}]]
    text = processor.apply_chat_template(messages[0], tokenize=False, add_generation_prompt=True)
    proc = processor(text=[text], images=pil_images, padding=True, return_tensors="pt")
    return {
        "pixel_values": proc["pixel_values"].to(device, dtype=torch.bfloat16),
        "input_ids": proc["input_ids"].to(device),
        "attention_mask": proc["attention_mask"].to(device),
        "image_grid_thw": proc.get("image_grid_thw").to(device) if proc.get("image_grid_thw") is not None else None,
        "head_image": head_image.float(),
        "qpos": torch.from_numpy(qpos_norm).float().unsqueeze(0).to(device),
    }


def eval_one_task(model, processor, task_id: int, task, task_suite,
                  stats: dict, n_episodes: int, max_steps: int,
                  chunk_horizon: int):
    """Returns (n_success, episodes_run)."""
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env_args = {"bddl_file_name": bddl, "camera_heights": 256, "camera_widths": 256}
    env = OffScreenRenderEnv(**env_args)
    env.seed(0)

    init_states = task_suite.get_task_init_states(task_id)
    n_init = init_states.shape[0]
    n_episodes = min(n_episodes, n_init)
    print(f"[task {task_id} {task.name}] running {n_episodes} episodes (max init = {n_init})")

    prompt = _name_to_prompt(task.name)
    qj_mean = stats["qjoint_mean"][:7]
    qj_std  = stats["qjoint_std"][:7] + 1e-6
    a_mean  = stats["action_mean"][:7]
    a_std   = stats["action_std"][:7] + 1e-6

    n_success = 0
    for ep in range(n_episodes):
        env.reset()
        env.set_init_state(init_states[ep])
        # warm-up steps as in regenerate to let env settle
        dummy_a = [0, 0, 0, 0, 0, 0, -1]
        for _ in range(10):
            obs, _, _, _ = env.step(dummy_a)

        success = False
        t0 = time.time()
        step_count = 0
        while step_count < max_steps:
            qpos_raw = np.asarray(obs["robot0_joint_pos"], dtype=np.float32)
            qpos_norm = (qpos_raw - qj_mean) / qj_std
            inputs = obs_to_inputs(processor, obs, prompt, qpos_norm, device="cuda")
            with torch.no_grad():
                if hasattr(model, "predict_action"):
                    chunk_norm = model.predict_action(
                        pixel_values=inputs["pixel_values"],
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        image_grid_thw=inputs["image_grid_thw"],
                        head_image=inputs["head_image"],
                        qpos=inputs["qpos"],
                        task_id=torch.tensor([task_id], device="cuda", dtype=torch.long),
                    )
                else:
                    raise RuntimeError(f"model has no predict_action; head_type={type(model).__name__}")
            # (1, chunk_size, 7), z-normalized → real units
            chunk_norm = chunk_norm[0].float().cpu().numpy()
            chunk = chunk_norm * a_std + a_mean

            for k in range(min(chunk_horizon, chunk.shape[0])):
                action = chunk[k].tolist()
                obs, reward, done, info = env.step(action)
                step_count += 1
                if done:
                    success = True
                    break
                if step_count >= max_steps:
                    break
            if success:
                break
        dt = time.time() - t0
        print(f"  ep={ep:02d} success={success} steps={step_count} dt={dt:.1f}s")
        if success:
            n_success += 1

    env.close()
    return n_success, n_episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--head_type", required=True, choices=["cvae", "diffusion", "flowmatch", "nf"])
    # NF: these change the head's PARAMETER SHAPES, so they must match training.
    ap.add_argument("--nf_depth", type=int, default=8)
    ap.add_argument("--nf_width", type=int, default=512)
    ap.add_argument("--nf_num_res_blocks", type=int, default=2)
    ap.add_argument("--nf_mask_type", choices=["alternating", "permutation"], default="alternating")
    ap.add_argument("--nf_coupling_type", choices=["affine", "rqs"], default="affine")
    ap.add_argument("--nf_s_bound", type=float, default=2.0)
    ap.add_argument("--nf_learned_base_scale", type=int, default=0)
    ap.add_argument("--use_task_prior", type=int, default=0)
    # Must match training (configs/heads.sh). Default = the value this script
    # used to hard-code, so existing eval commands are unaffected.
    ap.add_argument("--prior_mode", choices=["transformer", "table", "state_cond", "mog"],
                    default="transformer",
                    help="CVAE latent prior used at TRAINING time; must match the ckpt.")
    ap.add_argument("--state_cond_no_task", type=int, default=0,
                    help="1 = state-cond prior takes (vlm_z, qpos) only, i.e. p(z|o) (ADAPT-M adaptive prior).")
    ap.add_argument("--state_cond_hidden", type=int, default=256)
    ap.add_argument("--mog_K", type=int, default=4)
    ap.add_argument("--stats_path", default="/path/to/dataset/LIBERO_data_no_noops/libero_spatial_stats.pkl")
    ap.add_argument("--qwen_path", default="/path/to/Code/ckpt_dir/Qwen3-VL-2B-Instruct")
    ap.add_argument("--dino_path", default="/path/to/Code/ckpt_dir/dinov2-small")
    ap.add_argument("--n_episodes_per_task", type=int, default=50)
    ap.add_argument("--max_steps", type=int, default=200)
    ap.add_argument("--chunk_horizon", type=int, default=8)
    ap.add_argument("--task_ids", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--output_json", default=None)
    args = ap.parse_args()

    task_ids = [int(t) for t in args.task_ids.split(",")]

    print(f"[eval] loading stats from {args.stats_path}")
    with open(args.stats_path, "rb") as f:
        stats = pickle.load(f)

    print(f"[eval] building {args.head_type} model")
    model = build_model(args.head_type, args.use_task_prior,
                        args.qwen_path, args.dino_path, args.stats_path,
                        prior_mode=args.prior_mode,
                        state_cond_no_task=args.state_cond_no_task,
                        state_cond_hidden=args.state_cond_hidden,
                        mog_K=args.mog_K,
                        nf_depth=args.nf_depth,
                        nf_width=args.nf_width,
                        nf_num_res_blocks=args.nf_num_res_blocks,
                        nf_mask_type=args.nf_mask_type,
                        nf_coupling_type=args.nf_coupling_type,
                        nf_s_bound=args.nf_s_bound,
                        nf_learned_base_scale=args.nf_learned_base_scale)
    step = load_ckpt_into(model, args.ckpt)
    model.eval()

    print(f"[eval] loading Qwen3-VL processor")
    processor = AutoProcessor.from_pretrained(args.qwen_path)

    print(f"[eval] loading libero_spatial benchmark")
    task_suite = benchmark.get_benchmark_dict()["libero_spatial"]()

    results = {}
    total_success = total_eps = 0
    overall_t0 = time.time()
    for tid in task_ids:
        task = task_suite.get_task(tid)
        n_s, n_eps = eval_one_task(
            model, processor, tid, task, task_suite, stats,
            args.n_episodes_per_task, args.max_steps, args.chunk_horizon,
        )
        results[f"task_{tid}_{task.name}"] = {
            "task_id": tid,
            "n_success": n_s,
            "n_episodes": n_eps,
            "success_rate": n_s / max(n_eps, 1),
        }
        total_success += n_s
        total_eps += n_eps
        print(f"[task {tid}] success={n_s}/{n_eps} = {n_s/max(n_eps,1)*100:.1f}%")

    overall = {
        "ckpt": args.ckpt,
        "ckpt_step": int(step) if isinstance(step, int) else step,
        "head_type": args.head_type,
        "use_task_prior": args.use_task_prior,
        "n_episodes_per_task": args.n_episodes_per_task,
        "max_steps": args.max_steps,
        "chunk_horizon": args.chunk_horizon,
        "elapsed_sec": time.time() - overall_t0,
        "overall_success_rate": total_success / max(total_eps, 1),
        "total_success": total_success,
        "total_episodes": total_eps,
        "per_task": results,
    }

    out = args.output_json or os.path.join(os.path.dirname(args.ckpt), "eval_libero_spatial.json")
    with open(out, "w") as f:
        json.dump(overall, f, indent=2)
    print(f"\n[eval done] overall success_rate = {overall['overall_success_rate']*100:.2f}% "
          f"({total_success}/{total_eps}) in {overall['elapsed_sec']:.0f}s")
    print(f"[eval] saved → {out}")


if __name__ == "__main__":
    main()
