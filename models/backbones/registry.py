"""Lazy registry of pluggable VLM backbones.

HARD CONSTRAINT: importing this module must import **neither** backend.
Qwen3-VL needs transformers 4.57 (envs ``RoboTwin`` / ``libero-clean``) while
the legacy InternVL-8B code needs transformers 4.44 (env ``RoboTwin_t44``) and
crashes on 4.57. Therefore the registry stores *import paths as strings* and
only ``importlib``-imports the selected backend, inside :func:`build_backbone`.

Usage::

    from models.backbones import build_backbone
    backbone = build_backbone("qwen3vl", qwen_path, attn_implementation="sdpa")
    cond = backbone.encode(batch)          # (B, backbone.hidden_size), detached
"""

import importlib
import inspect
from typing import Any, Dict, List

# name -> "module.path:ClassName".  Values are STRINGS on purpose (lazy import).
VLM_BACKBONES: Dict[str, str] = {
    "qwen3vl": "models.backbones.qwen3vl:Qwen3VLBackbone",
    "internvl8b": "models.backbones.internvl:InternVL8BBackbone",
}

# Default backbone — keeps existing behaviour bit-identical when unspecified.
DEFAULT_BACKBONE = "qwen3vl"


def list_backbones() -> List[str]:
    """Names accepted by :func:`build_backbone` (no backend is imported)."""
    return sorted(VLM_BACKBONES.keys())


def resolve_backbone_class(name: str):
    """Import and return the backbone CLASS for ``name`` (imports that backend)."""
    if name not in VLM_BACKBONES:
        raise ValueError(
            f"Unknown VLM backbone '{name}'. Available: {list_backbones()}. "
            "Register new ones in models/backbones/registry.py::VLM_BACKBONES."
        )
    module_path, cls_name = VLM_BACKBONES[name].split(":")
    module = importlib.import_module(module_path)
    return getattr(module, cls_name)


def build_backbone(name: str = DEFAULT_BACKBONE,
                   path: str = None,
                   attn_implementation: str = "flash_attention_2",
                   **kwargs: Any):
    """Instantiate a :class:`~models.backbones.base.VLMBackbone`.

    Args:
        name: registry key, see :func:`list_backbones`.
        path: checkpoint dir / HF id for that backbone.
        attn_implementation: forwarded only to backends whose ``__init__``
            declares it (Qwen3-VL). Backends that do not (InternVL, whose legacy
            code has no such kwarg) silently drop it when it is left at the
            default, and warn if an explicit non-default value would be lost.
        **kwargs: forwarded verbatim to the backbone constructor.

    Returns:
        A constructed, frozen backbone.
    """
    if path is None:
        raise ValueError(f"build_backbone('{name}', path=...) requires a checkpoint path.")

    cls = resolve_backbone_class(name)

    sig = inspect.signature(cls.__init__)
    accepts_attn = ("attn_implementation" in sig.parameters
                    or any(p.kind is inspect.Parameter.VAR_KEYWORD
                           for p in sig.parameters.values()))
    if accepts_attn:
        kwargs.setdefault("attn_implementation", attn_implementation)
    elif attn_implementation != "flash_attention_2":
        print(f"[build_backbone] backbone '{name}' does not accept "
              f"attn_implementation='{attn_implementation}' — ignored.")

    return cls(path, **kwargs)
