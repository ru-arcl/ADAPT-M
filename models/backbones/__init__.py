"""Pluggable VLM backbones for ADAPT-M.

Public API (all lazy — importing this package imports NO backend, so it is safe
in both the transformers-4.57 env used by Qwen3-VL and the transformers-4.44 env
used by the legacy InternVL2-8B code)::

    from models.backbones import build_backbone, list_backbones, VLMBackbone

    backbone = build_backbone("qwen3vl", qwen_path)   # or "internvl8b"
    cond = backbone.encode(batch)   # (B, backbone.hidden_size), detached

``VLMBackbone`` (the abstract contract) only pulls in torch/nn, never a backend.
"""

from models.backbones.base import VLMBackbone
from models.backbones.registry import (DEFAULT_BACKBONE, build_backbone,
                                       list_backbones)

__all__ = ["VLMBackbone", "build_backbone", "list_backbones", "DEFAULT_BACKBONE"]
