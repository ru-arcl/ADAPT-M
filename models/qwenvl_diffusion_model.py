"""VLM (frozen) + DDPM diffusion action head — alternative to CVAE.

Action targets are RESCALED per-dim to [-1, 1] internally (DDPM + clip_denoised
needs targets bounded; z-score normalized data with gripper dims at ±5 doesn't
work). The wrapper learns on / outputs rescaled values; predict_action undoes
the scale before returning to the caller.

Architecture:
- Frozen VLM (default Qwen3-VL-2B) → pooled prompt hidden state z_vlm (B, D_vlm)
- Frozen DINOv2 over head_image → pooled image features (B, D_img × num_cam)
- Conditioning: concat(z_vlm, qpos, task_emb, img_pooled) → projected to cond_dim
- Diffusion head: SimpleMLPAdaLN (from models.heads.diffloss) predicts noise over
  flattened action chunk (chunk_size × action_dim).

Same forward / predict_action API as QwenVLActSFTModel so train_sft can swap.
"""

import math
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.heads.diffloss import DiffLoss

from models.vlm_action_model_base import VLMActionModelBase, resolve_vlm_path


class QwenVLDiffusionSFTModel(VLMActionModelBase):
    """Frozen VLM + frozen DINOv2 + trainable DDPM action head."""

    def __init__(self,
                 qwen_path: str,
                 camera_names,
                 chunk_size: int = 10,
                 action_dim: int = 14,
                 state_dim: int = 14,
                 hidden_dim: int = 512,        # cond + diff head width
                 num_tasks: int = 5,
                 task_emb_dim: int = 384,
                 image_encoder: str = "dinov2",
                 dino_path: str = "/path/to/Code/ckpt_dir/dinov2-small",
                 train_steps: int = 100,
                 infer_steps: int = 20,
                 diff_depth: int = 6,
                 diff_width: int = 512,
                 stats_path: str = None,
                 action_scale_margin: float = 1.05,  # 5% safety margin on per-dim max abs
                 attn_implementation: str = "flash_attention_2",  # eval env can pass "sdpa"
                 vlm_backbone: str = "qwen3vl",      # backbone registry key ("qwen3vl" | "internvl8b")
                 vlm_path: Optional[str] = None):    # overrides qwen_path (nicer name for non-Qwen backbones)
        super().__init__()

        # Frozen VLM backbone; also sets legacy aliases self.qwen / self.qwen_hidden_size.
        self._setup_vlm(
            model_path=resolve_vlm_path(qwen_path, vlm_path),
            vlm_backbone=vlm_backbone,
            attn_implementation=attn_implementation,
        )

        # Frozen DINOv2 image encoder (one joiner; we apply it per-camera).
        self.image_encoder = image_encoder
        if image_encoder == "dinov2":
            self._setup_frozen_dino(camera_names, dino_path, hidden_dim, tag="Diff")
        else:
            raise NotImplementedError(f"image_encoder={image_encoder} not supported for diffusion head yet")

        self.num_cameras = len(camera_names)
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)
        target_channels = self.chunk_size * self.action_dim

        # Conditioning vector
        cond_in = self.vlm_hidden_size + state_dim + task_emb_dim + self.dino_num_channels * self.num_cameras
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_in, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.task_embed = nn.Embedding(num_tasks, task_emb_dim)
        nn.init.normal_(self.task_embed.weight, mean=0.0, std=0.02)

        # Diffusion head (predicts noise over flattened action chunk)
        self.train_steps = int(train_steps)
        self.infer_steps = int(infer_steps)
        self.diff_head = DiffLoss(
            target_channels=target_channels,
            z_channels=hidden_dim,
            depth=diff_depth,
            width=diff_width,
            num_sampling_steps=str(self.infer_steps),
        )
        print(f"[Diff] DiffLoss target_channels={target_channels} z_channels={hidden_dim} "
              f"depth={diff_depth} width={diff_width} infer_steps={self.infer_steps}")

        # placeholder so train_sft's CVAE-side hooks degrade gracefully
        self.use_task_prior = False

        # Per-dim action scale: divides z-norm input by max|z-norm| so model
        # operates on [-1, 1] targets (essential for clip_denoised in DDIM).
        if stats_path is not None:
            import pickle
            import numpy as _np
            stats = pickle.load(open(stats_path, "rb"))
            am = stats["action_mean"]; astd = stats["action_std"]
            amax = stats["action_max"]; amin = stats["action_min"]
            zmax = (amax - am) / (astd + 1e-6)
            zmin = (amin - am) / (astd + 1e-6)
            scale = _np.maximum(_np.abs(zmax), _np.abs(zmin)) * float(action_scale_margin)
            scale = _np.clip(scale, 0.5, None)  # floor to avoid division blow-up
        else:
            print("[Diff] WARNING: no stats_path; using all-ones action_scale (model will need clip_denoised+ fix)")
            import numpy as _np
            scale = _np.ones(action_dim, dtype=_np.float32)
        self.register_buffer("action_scale", torch.from_numpy(scale.astype("float32")))
        print(f"[Diff] action_scale per-dim: {scale.round(2).tolist()}  (margin {action_scale_margin}x)")

    # _vlm_forward() and _encode_images() are inherited from VLMActionModelBase.

    def _build_cond(self, z_vlm, qpos, task_emb, head_image):
        with torch.no_grad():
            img_pooled = self._encode_images(head_image)
        cond_in = torch.cat([
            z_vlm.to(qpos.dtype),
            qpos,
            task_emb.to(qpos.dtype),
            img_pooled.to(qpos.dtype),
        ], dim=-1)
        cond = self.cond_proj(cond_in)
        return cond  # (B, hidden_dim)

    def forward(self,
                pixel_values,
                input_ids,
                attention_mask,
                image_grid_thw,
                head_image,
                qpos,
                action_chunk,
                action_is_pad,
                task_id):
        z = self._vlm_forward(pixel_values, input_ids, attention_mask, image_grid_thw).detach()
        task_emb = self.task_embed(task_id).to(qpos.dtype)
        cond = self._build_cond(z, qpos, task_emb, head_image)

        B = action_chunk.shape[0]
        # rescale to [-1, 1] for clip-safe DDPM
        target_rescaled = action_chunk / self.action_scale  # broadcast (B, T, A) / (A,)
        target = target_rescaled.reshape(B, -1).to(cond.dtype)
        # per-sample weighting: down-weight padded chunks (still trained, just less)
        valid_frac = (~action_is_pad).float().mean(dim=-1).clamp(min=0.1)  # (B,)
        # DiffLoss's `mask` is element-wise; use a (B,) mask broadcast.
        diff_loss = self.diff_head(target, cond, mask=valid_frac)

        if self.training:
            # Skip per-step DDIM sampling (would 20x slow training). Real L1 comes
            # from periodic val eval (which sees self.training=False below).
            a_hat = torch.zeros_like(action_chunk)
            l1_log = diff_loss.detach()
        else:
            with torch.no_grad():
                # clip_denoised=True is safe NOW because target is pre-scaled to [-1,1].
                sample = self.diff_head.sample(cond.detach(), temperature=1.0, clip_denoised=True)
            a_hat_scaled = sample.reshape(B, self.chunk_size, self.action_dim)
            # un-rescale back to z-norm range expected by caller
            a_hat = a_hat_scaled * self.action_scale
            l1_log = (a_hat.float() - action_chunk.float()).abs().mean().detach()
        loss_dict = {
            "loss": diff_loss,
            "l1": l1_log,
            "kl": torch.zeros((), device=diff_loss.device),
            "loss_main": diff_loss.detach(),
        }
        return a_hat, loss_dict

    @torch.no_grad()
    def predict_action(self,
                       pixel_values, input_ids, attention_mask, image_grid_thw,
                       head_image, qpos, task_id, **vlm_inputs):
        # vlm_inputs: extra backbone batch keys (internvl8b: prompts, num_patches_list).
        z = self._vlm_forward(pixel_values, input_ids, attention_mask, image_grid_thw,
                              **vlm_inputs)
        task_emb = self.task_embed(task_id).to(qpos.dtype)
        cond = self._build_cond(z, qpos, task_emb, head_image)
        B = qpos.shape[0]
        sample = self.diff_head.sample(cond, temperature=1.0, clip_denoised=True)
        a_hat_scaled = sample.reshape(B, self.chunk_size, self.action_dim)
        # un-rescale: model trains on [-1,1] then we map back to z-norm range
        return a_hat_scaled * self.action_scale

    # CVAE-shaped helpers used by train_sft metrics: degrade gracefully.
    def get_last_posterior(self):
        return None, None

    @torch.no_grad()
    def compute_prior_for_tasks(self, task_ids):
        d = self.diff_head.in_channels
        # no real prior — return zeros for parity
        return torch.zeros(len(task_ids), d), torch.zeros(len(task_ids), d)
