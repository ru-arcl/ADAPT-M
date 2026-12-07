"""Abstract contract for pluggable (frozen) VLM backbones.

An ADAPT-M policy is `frozen VLM backbone` + `trainable action head`. The only
thing the action head consumes from the VLM is a single pooled conditioning
vector per sample:

    cond = backbone.encode(batch)        # (B, backbone.hidden_size), detached

Everything else (images fed to the DINOv2/ResNet joiners, qpos, task
embeddings, action chunks) is handled by the head and is backbone-agnostic.

Why `hidden_size` is a *declared* property
------------------------------------------
`models/detr/modeling_action_head.py` owns two input projections,
`proj_hidden_state_2048` (Qwen3-VL-2B, 2048-d) and `proj_hidden_state_4096`
(InternVL-8B / InternLM2-7B, 4096-d). Historically the head picked one by
inspecting `hidden_state.shape[-1]` at runtime. With a backbone registry the
width is known *before* the first forward pass, so the wrapper can select the
projection from `backbone.hidden_size` instead. The parameter names and shapes
are unchanged, so existing checkpoints keep loading byte-identically.

The `batch` contract
--------------------
`encode()` takes a single dict. Each backend documents (and validates) the keys
it needs; a backend must ignore extra keys so that one collate function can
serve several backends.

* ``qwen3vl`` (:class:`models.backbones.qwen3vl.Qwen3VLBackbone`) — produced by
  a ``transformers`` ``AutoProcessor`` for Qwen3-VL:
    - ``pixel_values``    : FloatTensor, processor-native layout
    - ``input_ids``       : LongTensor  (B, T)
    - ``attention_mask``  : LongTensor  (B, T), right padding
    - ``image_grid_thw``  : LongTensor  (num_images, 3)
  Pooling: last layer hidden state at the last non-pad token.

* ``internvl8b`` (:class:`models.backbones.internvl.InternVL8BBackbone`) —
  produced by the InternVL 448x448 tile transform:
    - ``pixel_values``     : FloatTensor (sum_of_tiles, 3, 448, 448)
    - ``prompts``          : list[str], length B (alias key: ``questions``)
    - ``num_patches_list`` : list of per-sample lists of per-image tile counts,
                             e.g. ``[[1, 1, 1]] * B`` for 3 images at 1 tile each
  Pooling: last generated step, last layer, last token.

Implementations must return an already-`detach()`-ed tensor: the VLM is frozen
and no gradient may flow back into it from the action head.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


class VLMBackbone(nn.Module, ABC):
    """Base class every pluggable VLM backbone must implement."""

    # ---- identity -------------------------------------------------------
    @property
    @abstractmethod
    def name(self) -> str:
        """Registry key of this backbone, e.g. ``"qwen3vl"``."""
        raise NotImplementedError

    @property
    @abstractmethod
    def hidden_size(self) -> int:
        """Width of the pooled conditioning vector returned by :meth:`encode`.

        Declared by the backbone (read from its config at construction time),
        never inferred from a runtime tensor shape.
        """
        raise NotImplementedError

    # ---- lifecycle ------------------------------------------------------
    def freeze(self) -> None:
        """Freeze the whole backbone: ``requires_grad_(False)`` + ``eval()``."""
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def train(self, mode: bool = True):
        """Keep a frozen backbone in eval mode even when the policy trains.

        Subclasses that are frozen (all of them today) override the module's
        train-mode propagation so that dropout / batch-norm inside the VLM stay
        deterministic, matching the behaviour of the original model wrappers
        which call ``self.qwen.eval()`` once and never flip it back.
        """
        super().train(mode)
        if getattr(self, "_frozen", False):
            for m in self.children():
                m.eval()
        return self

    # ---- processing -----------------------------------------------------
    def build_processor(self) -> Optional[Any]:
        """Build the tokenizer/processor this backbone's ``batch`` comes from.

        Returns ``None`` when the backbone does not own one (the caller then
        builds its own preprocessing, as the InternVL pipeline does for the
        448x448 tile transform). The result is cached on :attr:`processor`.
        """
        return None

    @property
    def processor(self) -> Optional[Any]:
        """Cached result of :meth:`build_processor` (may be ``None``)."""
        cached = getattr(self, "_processor", None)
        if cached is None:
            cached = self.build_processor()
            # `object.__setattr__` avoids nn.Module's attribute machinery for a
            # non-tensor, non-module value.
            object.__setattr__(self, "_processor", cached)
        return cached

    # ---- the one thing the action head needs ----------------------------
    @abstractmethod
    def encode(self, batch: Dict[str, Any]) -> torch.Tensor:
        """Pool one conditioning vector per sample.

        Args:
            batch: dict holding this backend's required keys (see the module
                docstring). Extra keys must be ignored.

        Returns:
            ``(B, hidden_size)`` tensor, **already detached**, in the
            backbone's compute dtype (bf16). The caller is responsible for the
            final ``.to(dtype)`` cast into the action head.
        """
        raise NotImplementedError

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:  # pragma: no cover
        """Alias for :meth:`encode` so the backbone is usable as a plain module."""
        return self.encode(batch)

    # ---- helpers --------------------------------------------------------
    @staticmethod
    def _require(batch: Dict[str, Any], keys, who: str) -> None:
        missing = [k for k in keys if batch.get(k, None) is None]
        if missing:
            raise KeyError(
                f"{who}.encode(batch) is missing required key(s): {missing}. "
                f"Got keys: {sorted(batch.keys())}"
            )

    def extra_repr(self) -> str:
        return f"name={self.name}, hidden_size={self.hidden_size}, frozen={getattr(self, '_frozen', False)}"
