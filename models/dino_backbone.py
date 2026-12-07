"""DINOv2 backbone shim mimicking the ACT pipeline's Joiner(backbone, pos_embed).

ResNet path in this repo returns plain Tensors (not NestedTensor) — Joiner.forward
returns (List[Tensor (B,C,H,W)], List[pos Tensor]). We match that signature exactly.
"""

import argparse
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Dinov2Model

from models.detr.position_encoding import build_position_encoding


class DinoV2Backbone(nn.Module):
    """Frozen DINOv2 → (B, C, H/p, W/p) spatial feature map matching ResNet output shape."""

    def __init__(self, model_path: str, frozen: bool = True):
        super().__init__()
        self.dino = Dinov2Model.from_pretrained(model_path)
        self.num_channels = self.dino.config.hidden_size      # 384 for dinov2-small
        self.patch_size = self.dino.config.patch_size          # 14
        self.frozen = frozen
        if frozen:
            for p in self.dino.parameters():
                p.requires_grad = False
            self.dino.eval()

    def forward(self, image: torch.Tensor):
        B, _, H, W = image.shape
        ph = (self.patch_size - H % self.patch_size) % self.patch_size
        pw = (self.patch_size - W % self.patch_size) % self.patch_size
        if ph or pw:
            image = F.pad(image, (0, pw, 0, ph))
        target_dtype = next(self.dino.parameters()).dtype
        ctx = torch.no_grad() if self.frozen else torch.enable_grad()
        with ctx:
            out = self.dino(pixel_values=image.to(target_dtype))
        patches = out.last_hidden_state[:, 1:, :]              # drop CLS
        D = patches.size(-1)
        Hp = (H + ph) // self.patch_size
        Wp = (W + pw) // self.patch_size
        feat = patches.reshape(B, Hp, Wp, D).permute(0, 3, 1, 2).contiguous()
        return feat.to(image.dtype)


class DinoV2Joiner(nn.Module):
    """Returns ([feat_tensor], [pos_tensor]) — matches Joiner contract."""

    def __init__(self, dino_path: str, hidden_dim: int, position_embedding_type: str = "sine"):
        super().__init__()
        self.backbone = DinoV2Backbone(dino_path, frozen=True)
        self.num_channels = self.backbone.num_channels
        pos_args = argparse.Namespace(
            position_embedding=position_embedding_type, hidden_dim=hidden_dim
        )
        self.position_embedding = build_position_encoding(pos_args)

    def forward(self, image: torch.Tensor, task_emb: Optional[torch.Tensor] = None):
        feat = self.backbone(image)                            # (B, D, Hp, Wp)
        pos = self.position_embedding(feat).to(feat.dtype)     # (B, hidden_dim, Hp, Wp)
        return [feat], [pos]


def build_dino_joiners(num_cameras: int, dino_path: str, hidden_dim: int):
    return nn.ModuleList([DinoV2Joiner(dino_path, hidden_dim) for _ in range(num_cameras)])
