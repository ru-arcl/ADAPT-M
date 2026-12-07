"""Inference helper: load a trained QwenVL-ACT SFT ckpt and predict action chunks.

Usage:
    python -m sft.infer \
        --ckpt /path/to/ckpt_step_XXXXXXX.pt \
        --image /some/image.jpg \
        --task_id 0 \
        --qpos "0,0,0,0,0,0,0,0,0,0,0,0,0,0"
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import torchvision.transforms as T
from transformers import AutoProcessor

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[1]  # ADAPT-M-main package root
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from models.qwenvl_act_model import QwenVLActSFTModel


def load_model(ckpt_path, qwen_path, dino_path, args_path=None):
    """Load model + restore trainable weights from ckpt."""
    if args_path is None:
        args_path = Path(ckpt_path).parent / "args.json"
    import json
    with open(args_path) as f:
        train_args = json.load(f)

    # This helper builds ONE wrapper: the CVAE head. A diffusion / flowmatch / nf checkpoint
    # would load under strict=False with every head tensor silently dropped and predict from a
    # randomly initialised head, so refuse it instead.
    # TODO: dispatch on head_type here as sim2real/adaptm_policy.py does.
    head_type = str(train_args.get("head_type", "cvae"))
    if head_type != "cvae":
        raise ValueError(
            f"{args_path} has head_type={head_type!r}; sft/infer.py only builds "
            f"QwenVLActSFTModel (the CVAE head). Use sim2real/adaptm_policy.py::AdaptMPolicy, "
            f"which dispatches on head_type, or sft/eval_libero_spatial.py --head_type "
            f"{head_type}."
        )

    camera_names = ["head_camera"] if train_args["view_mode"] == "1view" else \
                   ["head_camera", "left_hand_camera", "right_hand_camera"]

    model = QwenVLActSFTModel(
        qwen_path=qwen_path,
        camera_names=camera_names,
        chunk_size=train_args["chunk_size"],
        action_dim=train_args["action_dim"],
        state_dim=train_args["state_dim"],
        hidden_dim=train_args["hidden_dim"],
        num_tasks=train_args["num_tasks"],
        task_emb_dim=train_args["task_emb_dim"],
        image_encoder=train_args.get("image_encoder", "dinov2"),
        dino_path=dino_path,
        use_task_prior=bool(train_args.get("use_task_prior", 1)),
    ).cuda().eval()

    sd_blob = torch.load(ckpt_path, map_location="cpu")
    trainable = sd_blob["trainable_state"]
    msg = model.load_state_dict(trainable, strict=False)
    missing = [n for n in msg.missing_keys if not n.startswith("qwen.") and not n.startswith("action_head.backbones")]
    if missing:
        print(f"[warn] missing keys (non-backbone): {missing[:5]}{'...' if len(missing)>5 else ''}")
    print(f"[infer] loaded ckpt step={sd_blob.get('step','?')} view={train_args['view_mode']} "
          f"use_task_prior={train_args.get('use_task_prior',1)}")
    return model, train_args


def predict(model, processor, stats, pil_images, prompt, qpos_raw, task_id, head_image_size=224):
    """One-shot action prediction.
    pil_images: list of PIL.Image
    qpos_raw: np.ndarray (state_dim,) — raw (un-normalized)
    Returns: actions un-normalized (chunk_size, action_dim) numpy
    """
    tf = T.Compose([T.Resize((head_image_size, head_image_size)), T.ToTensor()])
    head_image = torch.stack([tf(im) for im in pil_images], dim=0).unsqueeze(0).cuda()  # (1, N, 3, H, W)

    qjoint_mean = stats["qjoint_mean"].astype(np.float32)
    qjoint_std = stats["qjoint_std"].astype(np.float32)
    qpos_norm = (qpos_raw.astype(np.float32) - qjoint_mean) / (qjoint_std + 1e-6)
    qpos = torch.from_numpy(qpos_norm).unsqueeze(0).cuda()                              # (1, state_dim)

    msgs = [[{"role": "user", "content": [{"type": "image", "image": im} for im in pil_images] + [{"type": "text", "text": prompt}]}]]
    text = processor.apply_chat_template(msgs[0], tokenize=False, add_generation_prompt=True)
    proc = processor(text=[text], images=pil_images, padding=True, return_tensors="pt")
    pixel_values = proc["pixel_values"].cuda().to(torch.bfloat16)
    input_ids = proc["input_ids"].cuda()
    attention_mask = proc["attention_mask"].cuda()
    image_grid_thw = proc.get("image_grid_thw", None)
    if image_grid_thw is not None:
        image_grid_thw = image_grid_thw.cuda()

    tid = torch.tensor([task_id], dtype=torch.long).cuda()
    with torch.no_grad():
        a_hat = model.predict_action(pixel_values, input_ids, attention_mask, image_grid_thw,
                                     head_image, qpos, tid)
    a_hat = a_hat[0].float().cpu().numpy()                                              # (chunk_size, action_dim)

    # un-normalize action
    a_mean = stats["action_mean"].astype(np.float32)
    a_std = stats["action_std"].astype(np.float32)
    action = a_hat * (a_std + 1e-6) + a_mean
    return action


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--qwen_path", default="/path/to/Code/ckpt_dir/Qwen3-VL-2B-Instruct")
    p.add_argument("--dino_path", default="/path/to/Code/ckpt_dir/dinov2-small")
    p.add_argument("--stats_path",
                   default="/path/to/Code/Dataset/robotwin_internvl_data_D405_filterd/dataset_stats_all_task.pkl")
    p.add_argument("--image", action="append", required=True,
                   help="image path; pass once per camera (1 or 3)")
    p.add_argument("--prompt", required=True)
    p.add_argument("--qpos", required=True,
                   help="comma-separated raw joint state, length state_dim")
    p.add_argument("--task_id", type=int, required=True)
    args = p.parse_args()

    model, train_args = load_model(args.ckpt, args.qwen_path, args.dino_path)
    processor = AutoProcessor.from_pretrained(args.qwen_path)
    with open(args.stats_path, "rb") as f:
        stats = pickle.load(f)

    pil_images = [Image.open(p).convert("RGB") for p in args.image]
    qpos = np.array([float(x) for x in args.qpos.split(",")], dtype=np.float32)

    action = predict(model, processor, stats, pil_images, args.prompt, qpos, args.task_id)
    print("predicted action chunk shape:", action.shape)
    np.set_printoptions(precision=4, suppress=True)
    print(action)


if __name__ == "__main__":
    main()
