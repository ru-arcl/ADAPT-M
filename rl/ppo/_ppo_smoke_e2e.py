"""End-to-end smoke for PPO agent: load SFT ckpt → build agent →
forward (PPO loss path) + backward. No env, dummy batch."""
import sys, torch
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]  # ADAPT-M-main package root
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rl.ppo.qwenvl_act_ppo_agent import QwenVLActPPOAgent, PPOConfig

# Override SFT_DIR via env if needed; default = 3view 5task ckpt requested by user
import os as _os
SFT_DIR = _os.environ.get("SFT_DIR",
    "/path/to/Code/ckpt_dir/internvla_sft_qwen3vl/0523_5task_3view")
SFT_CKPT = _os.environ.get("SFT_CKPT", f"{SFT_DIR}/ckpt_latest.pt")
SFT_ARGS = _os.environ.get("SFT_ARGS", f"{SFT_DIR}/args.json")
ACTION_DIM = int(_os.environ.get("ACTION_DIM", "14"))
STATE_DIM = int(_os.environ.get("STATE_DIM", "14"))
CHUNK = int(_os.environ.get("RL_CHUNK", "2"))

print(f"[smoke] SFT_DIR={SFT_DIR} action_dim={ACTION_DIM} state_dim={STATE_DIM} chunk={CHUNK}")
cfg = PPOConfig(chunk_size=CHUNK, action_dim=ACTION_DIM, state_dim=STATE_DIM,
                bc_weight_init=0.5, residual_scale=0.1,
                clip_eps=0.2, value_clip_eps=0.2, vf_coef=0.5, ent_coef=0.0)
print("[smoke] building agent...")
agent = QwenVLActPPOAgent(
    sft_args_path=SFT_ARGS, sft_ckpt_path=SFT_CKPT,
    qwen_path="/path/to/Code/ckpt_dir/Qwen3-VL-2B-Instruct",
    dino_path="/path/to/Code/ckpt_dir/dinov2-small",
    ppo_cfg=cfg, task_id_for_rl=0,
).cuda()
print("[smoke] agent built. n_train_params(residual+value)=",
      sum(p.numel() for p in agent.residual_policy.parameters()) +
      sum(p.numel() for p in agent.value_head.parameters()))

from transformers import AutoProcessor
from PIL import Image
processor = AutoProcessor.from_pretrained("/path/to/Code/ckpt_dir/Qwen3-VL-2B-Instruct")

B = 2
chunk_size = cfg.chunk_size
action_dim = cfg.action_dim
qpos_dim = cfg.state_dim
view_mode = agent.sft_args.get("view_mode", "1view")
num_cam = 1 if view_mode == "1view" else 3
H_, W_ = 224, 224
img = Image.new("RGB", (W_, H_), (128, 128, 128))
pils = [[img] * num_cam for _ in range(B)]

def proc_batch(pl):
    texts = [processor.apply_chat_template(
        [{"role": "user",
          "content": [{"type": "image", "image": im} for im in pls] +
                     [{"type": "text", "text": "Grab the hammer and hit the block."}]}],
        tokenize=False, add_generation_prompt=True) for pls in pl]
    return processor(text=texts, images=[im for pls in pl for im in pls],
                     padding=True, return_tensors="pt")

pr = proc_batch(pils)
device = "cuda"
batch = dict(
    pixel_values=pr["pixel_values"].cuda().to(torch.bfloat16),
    input_ids=pr["input_ids"].cuda(),
    attention_mask=pr["attention_mask"].cuda(),
    image_grid_thw=pr.get("image_grid_thw").cuda() if pr.get("image_grid_thw") is not None else None,
    head_image=torch.rand(B, num_cam, 3, H_, W_).cuda().float(),
    qpos=torch.randn(B, qpos_dim).cuda().float(),
    action_chunk_data=torch.randn(B, chunk_size, action_dim).cuda().float(),
    u_old=torch.randn(B, chunk_size * action_dim).cuda().float(),
    log_pi_old=torch.randn(B).cuda().float(),
    value_old=torch.randn(B).cuda().float(),
    advantages=torch.randn(B).cuda().float(),
    returns=torch.randn(B).cuda().float(),
    task_id=torch.zeros(B, dtype=torch.long).cuda(),
)

print("[smoke] running get_batch_action_and_stats (rollout-side)...")
roll = agent.get_batch_action_and_stats(
    pixel_values=batch["pixel_values"], input_ids=batch["input_ids"],
    attention_mask=batch["attention_mask"], image_grid_thw=batch["image_grid_thw"],
    head_image=batch["head_image"], qpos=batch["qpos"], task_id=batch["task_id"],
    deterministic=False,
)
print(f"[smoke] rollout: action {tuple(roll['action'].shape)}, "
      f"log_pi {tuple(roll['log_pi'].shape)}, value {tuple(roll['value'].shape)}, "
      f"u {tuple(roll['u'].shape)}")

print("[smoke] running training forward...")
out = agent(bc_weight_override=0.5, **batch)
print(f"[smoke] loss={out['loss'].item():.4f}  "
      f"policy={out['policy_loss'].item():.4f}  "
      f"value={out['value_loss'].item():.4f}  "
      f"entropy={out['entropy'].item():.4f}  "
      f"bc={out['bc_loss'].item():.4f}  "
      f"approx_kl={out['approx_kl'].item():.4f}  "
      f"clip_frac={out['clip_frac'].item():.4f}")

print("[smoke] backward...")
out["loss"].backward()
n_grad = sum(1 for p in agent.parameters() if p.grad is not None)
n_base = sum(1 for p in agent.base_model.parameters() if p.grad is not None)
print(f"[smoke] params with grad: {n_grad}; base_model params with grad: {n_base} (should be 0)")
print("[smoke] OK")
