"""End-to-end smoke for SAC agent: load SFT ckpt → build agent →
forward (sac loss path) + backward + soft_update_target. No env, dummy batch."""
import json, os, sys, torch
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]  # ADAPT-M-main package root
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rl.sac.qwenvl_act_sac_agent import QwenVLActSACAgent, SACConfig

# Override via env to smoke-test any SFT base (e.g. a LIBERO ckpt with ACTION_DIM=7).
SFT_DIR = os.environ.get("SFT_DIR", "/path/to/Code/ckpt_dir/internvla_sft_qwen3vl/0523_5task_1view")
SFT_CKPT = os.environ.get("SFT_CKPT", f"{SFT_DIR}/ckpt_step_0040000.pt")
SFT_ARGS = os.environ.get("SFT_ARGS", f"{SFT_DIR}/args.json")
ACTION_DIM = int(os.environ.get("ACTION_DIM", "14"))
STATE_DIM = int(os.environ.get("STATE_DIM", "14"))
CHUNK = int(os.environ.get("RL_CHUNK", "2"))
print(f"[smoke] SFT_DIR={SFT_DIR} action_dim={ACTION_DIM} state_dim={STATE_DIM} chunk={CHUNK}")

cfg = SACConfig(chunk_size=CHUNK, action_dim=ACTION_DIM, state_dim=STATE_DIM, learn_alpha=False,
                bc_weight_init=0.5, residual_scale=0.1)
print("[smoke] building agent...")
agent = QwenVLActSACAgent(
    sft_args_path=SFT_ARGS, sft_ckpt_path=SFT_CKPT,
    qwen_path="/path/to/Code/ckpt_dir/Qwen3-VL-2B-Instruct",
    dino_path="/path/to/Code/ckpt_dir/dinov2-small",
    sac_cfg=cfg, task_id_for_rl=0,
).cuda()
print("[smoke] agent built. n_train_params(residual+critic+alpha)=",
      sum(p.numel() for p in agent.residual_policy.parameters()) +
      sum(p.numel() for p in agent.qf1.parameters()) +
      sum(p.numel() for p in agent.qf2.parameters()))

# Build a dummy batch matching learner's _decode_and_collate output
from transformers import AutoProcessor
from PIL import Image
import numpy as np
processor = AutoProcessor.from_pretrained("/path/to/Code/ckpt_dir/Qwen3-VL-2B-Instruct")

B = 2
chunk_size = cfg.chunk_size
action_dim = cfg.action_dim
qpos_dim = cfg.state_dim
H, W = 224, 224
img = Image.new("RGB", (W, H), (128, 128, 128))
pils = [[img] for _ in range(B)]  # 1 cam each

def proc_batch(pl):
    texts = [processor.apply_chat_template(
        [{"role": "user",
          "content": [{"type": "image", "image": im} for im in pls] +
                     [{"type": "text", "text": "Grab the hammer and hit the block."}]}],
        tokenize=False, add_generation_prompt=True) for pls in pl]
    return processor(text=texts, images=[im for pls in pl for im in pls],
                     padding=True, return_tensors="pt")

pr = proc_batch(pils)
nxt = proc_batch(pils)
device = "cuda"
batch = dict(
    pixel_values=pr["pixel_values"].cuda().to(torch.bfloat16),
    input_ids=pr["input_ids"].cuda(),
    attention_mask=pr["attention_mask"].cuda(),
    image_grid_thw=pr.get("image_grid_thw").cuda() if pr.get("image_grid_thw") is not None else None,
    next_pixel_values=nxt["pixel_values"].cuda().to(torch.bfloat16),
    next_input_ids=nxt["input_ids"].cuda(),
    next_attention_mask=nxt["attention_mask"].cuda(),
    next_image_grid_thw=nxt.get("image_grid_thw").cuda() if nxt.get("image_grid_thw") is not None else None,
    head_image=torch.randn(B, 1, 3, H, W).cuda().float().clamp_(0, 1),
    next_head_image=torch.randn(B, 1, 3, H, W).cuda().float().clamp_(0, 1),
    qpos=torch.randn(B, qpos_dim).cuda().float(),
    next_qpos=torch.randn(B, qpos_dim).cuda().float(),
    action_chunk_data=torch.randn(B, chunk_size, action_dim).cuda().float(),
    rewards=torch.zeros(B, chunk_size).cuda().float(),
    terminals=torch.zeros(B, chunk_size).cuda().float(),
    masks=torch.ones(B, chunk_size).cuda().float(),
    mc_returns=torch.zeros(B).cuda().float(),
    task_id=torch.zeros(B, dtype=torch.long).cuda(),
)
print("[smoke] running forward...")
out = agent(bc_weight_override=0.5, **batch)
print(f"[smoke] loss={out['loss'].item():.4f}  critic_loss={out['critic_loss'].item():.4f}  "
      f"actor_loss={out['actor_loss'].item():.4f}  bc_loss={out['bc_loss'].item():.4f}  "
      f"alpha={out['alpha'].item():.4f}")

print("[smoke] backward...")
out["loss"].backward()
print("[smoke] soft_update_target...")
agent.soft_update_target()

# Verify only trainable params got gradients
n_grad = 0
for n, p in agent.named_parameters():
    if p.grad is not None:
        n_grad += 1
print(f"[smoke] params with grad: {n_grad}")
# Verify base_model has no grad
n_base = sum(1 for p in agent.base_model.parameters() if p.grad is not None)
print(f"[smoke] base_model params with grad: {n_base} (should be 0)")
print("[smoke] OK")
