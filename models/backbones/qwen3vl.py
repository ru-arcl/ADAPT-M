"""Qwen3-VL backbone adapter (default ADAPT-M VLM).

Requires ``transformers>=4.57`` (conda envs ``RoboTwin`` / ``libero-clean``),
which is where ``Qwen3VLForConditionalGeneration`` lives. This module is
imported lazily by :mod:`models.backbones.registry` so that a process using the
InternVL backend (transformers 4.44) never touches it.

This adapter is a faithful extraction of what ``models/qwenvl_act_model.py``
(and its diffusion / flow-matching / normalizing-flow twins) already do:

* ``from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation=...)``
* every parameter ``requires_grad = False`` + ``.eval()``
* ``hidden_size = config.text_config.hidden_size`` (2048 for Qwen3-VL-2B)
* forward under ``torch.no_grad()`` with ``output_hidden_states=True``,
  ``return_dict=True``, ``use_cache=False``
* pool ``hidden_states[-1]`` at ``attention_mask.sum(1) - 1`` (last non-pad
  token), then ``.detach()``

Nothing here changes numerics: same kwargs, same pooling, same detach point.
"""

from typing import Any, Dict, Optional

import torch

from models.backbones.base import VLMBackbone

_DEFAULT_ATTN_IMPLEMENTATION = "flash_attention_2"


class Qwen3VLBackbone(VLMBackbone):
    """Frozen ``Qwen3VLForConditionalGeneration`` producing a (B, 2048) cond vector.

    Args:
        path: local path / HF id of the Qwen3-VL checkpoint.
        attn_implementation: ``"flash_attention_2"`` (default, matches today's
            behaviour) or ``"sdpa"`` for eval envs without flash-attn.
        torch_dtype: compute dtype, bf16 by default.
        freeze: keep ``True``; exposed only so a future unfrozen ablation does
            not need to fork this class.

    Expected ``batch`` keys (Qwen3-VL ``AutoProcessor`` output):
        ``pixel_values``, ``input_ids``, ``attention_mask``, ``image_grid_thw``.
    """

    REQUIRED_KEYS = ("input_ids", "attention_mask")

    def __init__(self,
                 path: str,
                 attn_implementation: str = _DEFAULT_ATTN_IMPLEMENTATION,
                 torch_dtype: torch.dtype = torch.bfloat16,
                 freeze: bool = True,
                 **from_pretrained_kwargs: Any):
        super().__init__()
        # Imported here (not at module import time) purely for symmetry with the
        # lazy registry; on this env the import is cheap and always available.
        from transformers import Qwen3VLForConditionalGeneration

        self.path = path
        self.attn_implementation = attn_implementation

        # NOTE: identical call to models/qwenvl_act_model.py:100-104.
        # The inner HF module is stored as `.model` (the attribute name the
        # wrappers look for so they can keep registering it under the legacy
        # `self.qwen` name and preserve `qwen.*` state-dict prefixes).
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            path,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
            **from_pretrained_kwargs,
        )

        self._frozen = bool(freeze)
        if self._frozen:
            self.freeze()

        # Declared width — 2048 for Qwen3-VL-2B-Instruct.
        self._hidden_size = int(self.model.config.text_config.hidden_size)

    # ---- identity -------------------------------------------------------
    @property
    def name(self) -> str:
        return "qwen3vl"

    @property
    def qwen(self):
        """Legacy alias for :attr:`model` (the wrappers historically used it)."""
        return self.model

    @property
    def config(self):
        return self.model.config

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    # ---- processing -----------------------------------------------------
    def build_processor(self) -> Optional[Any]:
        """Return the ``AutoProcessor`` used by ``sft/train_sft.py:351``."""
        from transformers import AutoProcessor
        return AutoProcessor.from_pretrained(self.path)

    # ---- encode ---------------------------------------------------------
    @torch.no_grad()
    def encode(self, batch: Dict[str, Any]) -> torch.Tensor:
        """Pool the last-layer hidden state at the last non-pad token.

        Returns a detached ``(B, hidden_size)`` bf16 tensor.
        """
        self._require(batch, self.REQUIRED_KEYS, type(self).__name__)
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        out = self.model(
            pixel_values=batch.get("pixel_values", None),
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_grid_thw=batch.get("image_grid_thw", None),
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
        )
        last_h = out.hidden_states[-1]              # (B, T, D)
        lengths = attention_mask.sum(dim=1) - 1     # last non-pad position
        idx = lengths.view(-1, 1, 1).expand(-1, 1, last_h.size(-1))
        cond = last_h.gather(1, idx).squeeze(1)     # (B, D)
        return cond.detach()
