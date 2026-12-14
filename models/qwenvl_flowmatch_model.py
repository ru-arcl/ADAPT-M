"""VLM (frozen) + Flow Matching action head — π0-style alternative to CVAE / DDPM.

Structurally identical to QwenVLDiffusionSFTModel: same frozen backbone, same
DINOv2 image features, same conditioning vector, same per-dim action scaling.
The only difference is the head: FlowMatchingLoss (linear interpolation paths,
velocity-field MSE) instead of DiffLoss (DDPM ε-prediction).

Sampling is Euler ODE (default num_sampling_steps=10). The FM head does not
need clip_denoised; for apple-to-apple parity with the diffusion model we still
operate on a scale-rescaled target.
"""

import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from models.heads.flowmatchloss import FlowMatchingLoss

from models.vlm_action_model_base import VLMActionModelBase, resolve_vlm_path


class QwenVLFlowMatchSFTModel(VLMActionModelBase):
    """Frozen VLM + frozen DINOv2 + trainable Flow Matching action head."""

    def __init__(self,
                 qwen_path: str,
                 camera_names,
                 chunk_size: int = 8,
                 action_dim: int = 7,
                 state_dim: int = 7,
                 hidden_dim: int = 512,
                 num_tasks: int = 10,
                 task_emb_dim: int = 384,
                 image_encoder: str = "dinov2",
                 dino_path: str = "/path/to/Code/ckpt_dir/dinov2-small",
                 infer_steps: int = 10,
                 fm_depth: int = 6,
                 fm_width: int = 512,
                 stats_path: str = None,
                 action_scale_margin: float = 1.05,
                 attn_implementation: str = "flash_attention_2",
                 vlm_backbone: str = "qwen3vl",      # backbone registry key ("qwen3vl" | "internvl8b")
                 vlm_path: Optional[str] = None):    # overrides qwen_path (nicer name for non-Qwen backbones)
        super().__init__()

        # Frozen VLM backbone; also sets legacy aliases self.qwen / self.qwen_hidden_size.
        self._setup_vlm(
            model_path=resolve_vlm_path(qwen_path, vlm_path),
            vlm_backbone=vlm_backbone,
            attn_implementation=attn_implementation,
        )

        self.image_encoder = image_encoder
        if image_encoder == "dinov2":
            self._setup_frozen_dino(camera_names, dino_path, hidden_dim, tag="FM")
        else:
            raise NotImplementedError(f"image_encoder={image_encoder} not supported for FM head yet")

        self.num_cameras = len(camera_names)
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)
        target_channels = self.chunk_size * self.action_dim

        cond_in = self.vlm_hidden_size + state_dim + task_emb_dim + self.dino_num_channels * self.num_cameras
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_in, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.task_embed = nn.Embedding(num_tasks, task_emb_dim)
        nn.init.normal_(self.task_embed.weight, mean=0.0, std=0.02)

        self.infer_steps = int(infer_steps)
        self.fm_head = FlowMatchingLoss(
            target_channels=target_channels,
            z_channels=hidden_dim,
            depth=fm_depth,
            width=fm_width,
            num_sampling_steps=str(self.infer_steps),
        )
        print(f"[FM] FlowMatchingLoss target_channels={target_channels} z_channels={hidden_dim} "
              f"depth={fm_depth} width={fm_width} infer_steps={self.infer_steps}")

        self.use_task_prior = False

        if stats_path is not None:
            import pickle
            import numpy as _np
            stats = pickle.load(open(stats_path, "rb"))
            am = stats["action_mean"][:action_dim]
            astd = stats["action_std"][:action_dim]
            amax = stats["action_max"][:action_dim]
            amin = stats["action_min"][:action_dim]
            zmax = (amax - am) / (astd + 1e-6)
            zmin = (amin - am) / (astd + 1e-6)
            scale = _np.maximum(_np.abs(zmax), _np.abs(zmin)) * float(action_scale_margin)
            scale = _np.clip(scale, 0.5, None)
        else:
            print("[FM] WARNING: no stats_path; using all-ones action_scale")
            import numpy as _np
            scale = _np.ones(action_dim, dtype=_np.float32)
        self.register_buffer("action_scale", torch.from_numpy(scale.astype("float32")))
        print(f"[FM] action_scale per-dim: {scale.round(2).tolist()}  (margin {action_scale_margin}x)")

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
        return self.cond_proj(cond_in)

    def forward(self,
                pixel_values, input_ids, attention_mask, image_grid_thw,
                head_image, qpos, action_chunk, action_is_pad, task_id):
        z = self._vlm_forward(pixel_values, input_ids, attention_mask, image_grid_thw).detach()
        task_emb = self.task_embed(task_id).to(qpos.dtype)
        cond = self._build_cond(z, qpos, task_emb, head_image)

        B = action_chunk.shape[0]
        target_rescaled = action_chunk / self.action_scale
        target = target_rescaled.reshape(B, -1).to(cond.dtype)
        valid_frac = (~action_is_pad).float().mean(dim=-1).clamp(min=0.1)
        fm_loss = self.fm_head(target, cond, mask=valid_frac)

        if self.training:
            a_hat = torch.zeros_like(action_chunk)
            l1_log = fm_loss.detach()
        else:
            with torch.no_grad():
                sample = self.fm_head.sample(cond.detach(), temperature=1.0, cfg=1.0)
            a_hat_scaled = sample.reshape(B, self.chunk_size, self.action_dim)
            a_hat = a_hat_scaled * self.action_scale
            l1_log = (a_hat.float() - action_chunk.float()).abs().mean().detach()

        loss_dict = {
            "loss": fm_loss,
            "l1": l1_log,
            "kl": torch.zeros((), device=fm_loss.device),
            "loss_main": fm_loss.detach(),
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
        sample = self.fm_head.sample(cond, temperature=1.0, cfg=1.0)
        a_hat_scaled = sample.reshape(B, self.chunk_size, self.action_dim)
        return a_hat_scaled * self.action_scale

    def get_last_posterior(self):
        return None, None

    @torch.no_grad()
    def compute_prior_for_tasks(self, task_ids):
        d = self.fm_head.in_channels
        return torch.zeros(len(task_ids), d), torch.zeros(len(task_ids), d)
