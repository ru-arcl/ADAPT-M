"""Smoke test for the VLM backbone registry — no weights, no GPU, seconds.

    python -m models.backbones._smoke

Checks:
  1. LAZY IMPORT — importing ``models.backbones`` imports neither backend nor
     ``transformers`` (the two backends need incompatible transformers versions,
     so the registry must stay import-free).
  2. Error paths (unknown name / missing path) do not import a backend either.
  3. Qwen3VLBackbone loads with the historical ``from_pretrained`` kwargs
     (bf16 + attn_implementation), comes back frozen, stays in eval mode when
     the parent policy is put in train mode, and exposes ``.model`` / ``.qwen``.
  4. ``encode()`` is bit-identical to the pre-registry pooling in
     ``models/qwenvl_act_model.py::_vlm_forward`` (last-layer hidden state at the
     last non-pad token, detached).

Step 3/4 run against a stub VLM module, so no checkpoint is downloaded/read.
"""

import sys
import types

import torch
import torch.nn as nn


def check_lazy_import() -> None:
    import models.backbones as B

    for mod in ("models.backbones.qwen3vl", "models.backbones.internvl"):
        assert mod not in sys.modules, f"{mod} was eagerly imported by the registry"
    assert "transformers" not in sys.modules, "registry eagerly imported transformers"
    print(f"[1] lazy import OK; backbones = {B.list_backbones()}")

    try:
        B.build_backbone("no_such_vlm", path="/nowhere")
        raise AssertionError("expected ValueError for an unknown backbone")
    except ValueError as e:
        assert "Available" in str(e)
    try:
        B.build_backbone("qwen3vl")
        raise AssertionError("expected ValueError for a missing path")
    except ValueError:
        pass
    assert "transformers" not in sys.modules, "error path imported a backend"
    print("[2] error paths OK (still no backend imported)")


class _StubOut:
    def __init__(self, h):
        self.hidden_states = (h * 0.0, h)


class _StubQwen(nn.Module):
    """Minimal stand-in for Qwen3VLForConditionalGeneration (no weights)."""

    last_kwargs: dict = {}

    def __init__(self, hidden: int = 2048):
        super().__init__()
        self.dummy = nn.Linear(4, 4)
        self.config = types.SimpleNamespace(
            text_config=types.SimpleNamespace(hidden_size=hidden))
        self.seen = {}

    def forward(self, **kw):
        self.seen = kw
        ids = kw["input_ids"]
        g = torch.Generator().manual_seed(0)
        h = torch.randn(ids.shape[0], ids.shape[1],
                        self.config.text_config.hidden_size, generator=g)
        return _StubOut(h)

    @classmethod
    def from_pretrained(cls, path, **kw):
        cls.last_kwargs = kw
        return cls()


@torch.no_grad()
def _legacy_vlm_forward(qwen, pixel_values, input_ids, attention_mask, image_grid_thw):
    """Verbatim pre-registry pooling from models/qwenvl_act_model.py."""
    out = qwen(
        pixel_values=pixel_values,
        input_ids=input_ids,
        attention_mask=attention_mask,
        image_grid_thw=image_grid_thw,
        output_hidden_states=True,
        return_dict=True,
        use_cache=False,
    )
    last_h = out.hidden_states[-1]
    lengths = attention_mask.sum(dim=1) - 1
    idx = lengths.view(-1, 1, 1).expand(-1, 1, last_h.size(-1))
    return last_h.gather(1, idx).squeeze(1)


def check_qwen_adapter() -> None:
    import transformers

    from models.backbones import build_backbone

    # Patch AFTER every import: importing model modules restores the real symbol.
    transformers.Qwen3VLForConditionalGeneration = _StubQwen

    bb = build_backbone("qwen3vl", "stub://no-weights")
    assert bb.name == "qwen3vl" and bb.hidden_size == 2048
    assert _StubQwen.last_kwargs["torch_dtype"] is torch.bfloat16
    assert _StubQwen.last_kwargs["attn_implementation"] == "flash_attention_2"
    assert all(not p.requires_grad for p in bb.parameters()), "backbone not frozen"
    bb.train()                       # parent policy goes to train mode
    assert not bb.model.training, "frozen backbone left train mode enabled"
    assert bb.qwen is bb.model, "legacy .qwen alias broken"
    print(f"[3] qwen3vl adapter OK: kwargs={_StubQwen.last_kwargs}, frozen, eval-pinned")

    B, T = 3, 7
    input_ids = torch.randint(0, 100, (B, T))
    attention_mask = torch.ones(B, T, dtype=torch.long)
    attention_mask[0, -2:] = 0       # right padding
    attention_mask[1, -1:] = 0
    batch = dict(pixel_values=None, input_ids=input_ids,
                 attention_mask=attention_mask, image_grid_thw=None)

    new = bb.encode(batch)
    old = _legacy_vlm_forward(bb.model, None, input_ids, attention_mask, None)
    assert new.shape == (B, bb.hidden_size) == old.shape
    assert torch.equal(new, old), "pooling differs from the pre-registry code!"
    assert not new.requires_grad, "encode() must return a detached tensor"
    print(f"[4] encode() == legacy _vlm_forward, shape {tuple(new.shape)}, detached")


def main() -> None:
    check_lazy_import()
    check_qwen_adapter()
    print("ALL BACKBONE SMOKE CHECKS PASSED")


if __name__ == "__main__":
    main()
