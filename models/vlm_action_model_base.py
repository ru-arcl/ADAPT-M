"""Shared plumbing for the VLM + action-head SFT wrappers.

The three original action-head wrappers (CVAE / diffusion / flow-matching) used
to carry three near-identical copies of the same code: load the VLM, freeze it,
remember its hidden size, build the DINOv2 image encoder, and pull the last-token
hidden state out of the VLM forward.  That duplication lives here now, and the
normalizing-flow wrapper (``models/qwenvl_nf_model.py``) was built on it directly.

Backbone selection goes through ``models.backbones.build_backbone`` (a registry
with LAZY imports: importing the registry never imports a backend, only the
selected backend module is imported inside the factory).  This matters because
the supported backbones cannot share a process — Qwen3-VL needs
transformers>=4.57 while the legacy InternVL-8B code needs transformers 4.44.

Backward compatibility:
  * Default ``vlm_backbone="qwen3vl"`` reproduces today's behaviour exactly.
  * ``self.qwen`` and ``self.qwen_hidden_size`` remain valid attributes on every
    wrapper (external code such as ``sft/train_sft.py`` calls
    ``raw.qwen.eval()``), aliasing the new ``self.vlm`` / ``self.vlm_hidden_size``.
  * No trainable parameter is renamed or reshaped: the VLM is frozen and
    checkpoints only ever store ``requires_grad`` parameters.
"""

from typing import Optional

import torch
import torch.nn as nn

from models.dino_backbone import build_dino_joiners


def _unwrap_hf_module(backbone: nn.Module) -> Optional[nn.Module]:
    """Return the HF model held by a backbone wrapper, or None.

    Used only to keep the historical ``self.qwen`` alias pointing at the actual
    transformers model. Each adapter names its inner model after the backend
    (``Qwen3VLBackbone.qwen``, ``InternVL8BBackbone.internvl``); if a future
    adapter uses another name we fall back to its single child module.
    """
    for attr in ("qwen", "internvl", "model", "vlm"):
        cand = getattr(backbone, attr, None)
        if isinstance(cand, nn.Module):
            return cand
    children = list(backbone.children()) if isinstance(backbone, nn.Module) else []
    return children[0] if len(children) == 1 else None


class VLMActionModelBase(nn.Module):
    """Mixin holding the VLM backbone + DINOv2 bits shared by all action heads."""

    # ------------------------------------------------------------------
    # VLM backbone
    # ------------------------------------------------------------------
    def _setup_vlm(self,
                   model_path: str,
                   vlm_backbone: str = "qwen3vl",
                   attn_implementation: str = "flash_attention_2"):
        """Build + freeze the VLM backbone and record its declared hidden size.

        Sets:
          self.vlm                 backbone object (``.hidden_size``, ``.encode(batch)``)
          self.qwen                LEGACY ALIAS -> the underlying HF module
          self.vlm_hidden_size     declared conditioning width (2048 qwen3vl / 4096 internvl)
          self.qwen_hidden_size    LEGACY ALIAS of the above
        """
        # Lazy import: the registry itself imports NO backend, and importing it
        # here (rather than at module import time) keeps this module importable
        # in either transformers environment.
        try:
            from models.backbones import build_backbone as build_vlm_backbone
        except ImportError as e:  # pragma: no cover - broken install
            raise ImportError(
                "models.backbones is required to build a VLM backbone "
                f"(requested '{vlm_backbone}'): {e}"
            ) from e

        backbone = build_vlm_backbone(
            vlm_backbone, model_path, attn_implementation=attn_implementation
        )
        self.vlm_backbone_name = str(vlm_backbone)

        # Register the underlying HF module under its historical name so that
        # `state_dict()` / `named_parameters()` keep yielding the legacy "qwen.*"
        # prefixes and `raw.qwen.eval()` keeps working.
        inner = _unwrap_hf_module(backbone)
        if not isinstance(inner, nn.Module) and isinstance(backbone, nn.Module):
            inner = backbone
        if isinstance(inner, nn.Module):
            self.qwen = inner

        # The backbone WRAPPER is stored as a plain attribute: `object.__setattr__`
        # bypasses nn.Module's submodule registration on purpose.  Registering it
        # would make `state_dict()` emit a second, duplicated copy of every VLM
        # tensor under "vlm.*", i.e. it would CHANGE the checkpoint key set, and it
        # would also change `.train()` propagation.  Nothing is lost: every tensor
        # the wrapper owns is reachable through `self.qwen` (asserted below), so
        # `.to()` / `.cuda()` / `.eval()` still reach the weights.
        object.__setattr__(self, "vlm", backbone)

        # Defensive: if a future backend puts tensors OUTSIDE its inner HF module
        # they would never be registered (and never moved to the GPU).  Register
        # the wrapper as well in that case, accepting the extra state-dict keys,
        # rather than silently dropping parameters.
        if isinstance(backbone, nn.Module):
            reachable = set()
            if isinstance(inner, nn.Module):
                reachable = {id(t) for t in inner.parameters()} | {id(t) for t in inner.buffers()}
            orphans = [n for n, t in backbone.named_parameters() if id(t) not in reachable]
            orphans += [n for n, t in backbone.named_buffers() if id(t) not in reachable]
            if orphans:
                print(f"[VLMActionModelBase] backbone '{vlm_backbone}' owns tensors outside its "
                      f"inner module ({orphans[:4]}{'...' if len(orphans) > 4 else ''}); registering "
                      f"the wrapper as submodule 'vlm' so they are tracked. "
                      f"This ADDS 'vlm.*' state-dict keys.")
                object.__delattr__(self, "vlm")
                self.vlm = backbone

        # The backbone is expected to arrive frozen; assert it here so a future
        # backend cannot silently leak trainable VLM parameters into the optimizer.
        for p in self.vlm_parameters():
            p.requires_grad = False
        if isinstance(self.qwen, nn.Module):
            self.qwen.eval()

        self.vlm_hidden_size = int(backbone.hidden_size)
        self.qwen_hidden_size = self.vlm_hidden_size  # legacy alias
        return backbone

    def vlm_parameters(self):
        """Iterate the backbone's parameters (empty if it holds none)."""
        vlm = getattr(self, "vlm", None)
        if isinstance(vlm, nn.Module):
            return vlm.parameters()
        if isinstance(getattr(self, "qwen", None), nn.Module):
            return self.qwen.parameters()
        return iter(())

    @torch.no_grad()
    def _vlm_forward(self, pixel_values=None, input_ids=None, attention_mask=None,
                     image_grid_thw=None, **extra):
        """Conditioning vector for the action head: (B, vlm_hidden_size).

        The Qwen-shaped positional signature is preserved because existing
        callers (``rl/ppo``, ``rl/sac``) call it positionally.  Anything a
        different backbone needs can be passed as extra keyword arguments; the
        whole lot is forwarded to ``backbone.encode(batch)`` as one dict.
        """
        batch = {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "image_grid_thw": image_grid_thw,
        }
        batch.update(extra)
        return self.vlm.encode(batch)

    # ------------------------------------------------------------------
    # DINOv2 image encoder
    # ------------------------------------------------------------------
    @staticmethod
    def _build_dino_joiners(camera_names, dino_path: str, hidden_dim: int):
        """Per-camera frozen DINOv2 joiners (not registered by this call)."""
        return build_dino_joiners(
            num_cameras=len(camera_names), dino_path=dino_path, hidden_dim=hidden_dim
        )

    def _setup_frozen_dino(self, camera_names, dino_path: str, hidden_dim: int,
                           tag: str = "VLM"):
        """Register frozen per-camera DINOv2 joiners as ``self.dino_joiners``.

        Used by the diffusion / flow-matching / normalizing-flow wrappers, which
        consume pooled DINOv2 features inside their conditioning vector.  (The
        CVAE wrapper instead swaps the joiners into the ACT head's own backbone
        slot.)
        """
        self.dino_joiners = self._build_dino_joiners(camera_names, dino_path, hidden_dim)
        for p in self.dino_joiners.parameters():
            p.requires_grad = False
        self.dino_num_channels = self.dino_joiners[0].num_channels
        print(f"[{tag}] DINOv2 image encoder, in_ch={self.dino_num_channels}")
        return self.dino_joiners

    def _encode_images(self, head_image: torch.Tensor) -> torch.Tensor:
        """head_image: (B, num_cam, 3, H, W) -> pooled (B, num_cam * D_img)."""
        B, C = head_image.shape[0], head_image.shape[1]
        feats = []
        for i in range(C):
            joiner = self.dino_joiners[i]
            img_i = head_image[:, i].to(dtype=next(joiner.parameters()).dtype)
            # DinoV2Joiner.forward returns ([feat_tensor], [pos_tensor])
            feat_list, _ = joiner(img_i)
            f = feat_list[0]                  # (B, D_img, Hp, Wp)
            pooled = f.mean(dim=(2, 3))       # (B, D_img)
            feats.append(pooled)
        return torch.cat(feats, dim=-1)       # (B, num_cam * D_img)


def resolve_vlm_path(qwen_path: Optional[str], vlm_path: Optional[str]) -> str:
    """Pick the checkpoint path: explicit ``vlm_path`` wins, else legacy ``qwen_path``."""
    path = vlm_path if vlm_path else qwen_path
    if not path:
        raise ValueError("no VLM checkpoint path given (pass qwen_path or vlm_path)")
    return path
