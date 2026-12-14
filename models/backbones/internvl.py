"""InternVL2-8B backbone adapter (InternVLChat + InternLM2-7B, 4096-d).

**transformers 4.44 only.** The legacy InternVL modeling code breaks on
transformers 4.57 (which Qwen3-VL requires), so the two backbones cannot share
a process. Use conda env ``RoboTwin_t44`` for anything that selects this
backbone. :mod:`models.backbones.registry` imports this module lazily so that
merely listing the available backbones never pulls in InternVL.

Where the modeling code lives
------------------------------
The released checkpoint dir contains no ``modeling_internvl_chat.py`` /
``configuration_internvl_chat.py``, so ``trust_remote_code=True`` alone cannot
load it. The classes come from the InternVL repo, which must be on
``PYTHONPATH``::

    export PYTHONPATH=/path/to/InternVL/internvl_chat:$PYTHONPATH

Expected checkpoint config (an InternVL2-8B fine-tuned checkpoint)::

    architectures=[InternVLChatModel], model_type=internvl_chat,
    llm_config.hidden_size=4096, vision_config.hidden_size=1024,
    template=internlm2-chat, force_image_size=448, ps_version=v2,
    downsample_ratio=0.5

Conditioning extraction
-----------------------
Matches the reference trainer
(``internvl/train/internvla_finetune_action_head_with_distribution_plan_2_robotwin_D405.py``
and ``internvl/model/internvl_with_action_head/vla_model_head_with_distribution_plan_2.py``)::

    responses, outputs = model.batch_chat(tokenizer, pixel_values, prompts,
                                          generation_config, num_patches_list)
    h = outputs.hidden_states[-1][-1][:, -1, :]     # (B, 4096)
    cond = h.detach()

``outputs.hidden_states`` is the ``generate(..., return_dict_in_generate=True,
output_hidden_states=True)`` structure: a tuple over generation steps, each a
tuple over layers of ``(B, T, D)``. So ``[-1]`` = last generated step, ``[-1]``
= last layer, ``[:, -1, :]`` = last token.
"""

from typing import Any, Dict, List, Optional

import torch

from models.backbones.base import VLMBackbone

INTERNVL_REPO_PATH = (
    "/path/to/InternVL/internvl_chat"
)

# Same generation config as the reference trainer (short greedy-ish decode; we
# only care about the hidden states, not the emitted text).
DEFAULT_GENERATION_CONFIG: Dict[str, Any] = dict(
    num_beams=1,
    max_new_tokens=4,
    min_new_tokens=0,
    do_sample=True,
    temperature=0.5,
)


def _import_internvl():
    """Import ``InternVLChatModel`` / ``InternVLChatConfig`` with a clear error."""
    try:
        from internvl.model.internvl_chat import (InternVLChatConfig,
                                                  InternVLChatModel)
    except ImportError as e:  # pragma: no cover - env-dependent
        raise ImportError(
            "Could not import 'internvl.model.internvl_chat'. The InternVL2-8B "
            "modeling code is NOT vendored in this repo and is NOT inside the "
            "checkpoint dir; put the InternVL repo on PYTHONPATH:\n"
            f"    export PYTHONPATH={INTERNVL_REPO_PATH}:$PYTHONPATH\n"
            "It also needs transformers==4.44 (conda env 'RoboTwin_t44'); the "
            "4.57 used by Qwen3-VL will not work.\n"
            f"Original error: {e}"
        ) from e
    return InternVLChatModel, InternVLChatConfig


class InternVL8BBackbone(VLMBackbone):
    """Frozen InternVL2-8B producing a (B, 4096) conditioning vector.

    Args:
        path: checkpoint dir (``architectures=[InternVLChatModel]``).
        torch_dtype: compute dtype, bf16 by default.
        generation_config: decode kwargs for ``batch_chat``; defaults to
            :data:`DEFAULT_GENERATION_CONFIG`.
        freeze: keep ``True`` (the action head detaches anyway).
        attn_implementation: accepted and **ignored** — the legacy InternVL code
            has no such kwarg. Passing a non-default value warns.

    Expected ``batch`` keys:
        ``pixel_values``     (sum_of_tiles, 3, 448, 448) float tensor
        ``prompts``          list[str] of length B (alias: ``questions``)
        ``num_patches_list`` list of length B, each a list of per-image tile
                             counts, e.g. ``[[1, 1, 1]] * B`` for 3 images at
                             1 tile each (the reference pipeline disables
                             dynamic tiling and hardcodes ``[1, 1, 1]``).
    """

    REQUIRED_KEYS = ("pixel_values", "num_patches_list")

    def __init__(self,
                 path: str,
                 torch_dtype: torch.dtype = torch.bfloat16,
                 generation_config: Optional[Dict[str, Any]] = None,
                 freeze: bool = True,
                 attn_implementation: Optional[str] = None,
                 **from_pretrained_kwargs: Any):
        super().__init__()
        InternVLChatModel, InternVLChatConfig = _import_internvl()
        from transformers import AutoTokenizer

        if attn_implementation not in (None, "eager"):
            print(f"[InternVL8BBackbone] attn_implementation='{attn_implementation}' "
                  f"is not supported by the legacy InternVL code — ignored.")

        self.path = path
        self.generation_config = dict(generation_config or DEFAULT_GENERATION_CONFIG)

        self.tokenizer = AutoTokenizer.from_pretrained(
            path, trust_remote_code=True, use_fast=False,
        )
        config = InternVLChatConfig.from_pretrained(path)
        # Stored as `.model` — the attribute name the wrappers look for when
        # registering the inner HF module under their legacy name.
        self.model = InternVLChatModel.from_pretrained(
            path,
            torch_dtype=torch_dtype,
            config=config,
            trust_remote_code=True,
            **from_pretrained_kwargs,
        )

        self._frozen = bool(freeze)
        if self._frozen:
            self.freeze()

        # Declared width — 4096 for the InternLM2-7B LLM inside InternVL2-8B.
        llm_cfg = config.llm_config
        hidden = llm_cfg["hidden_size"] if isinstance(llm_cfg, dict) else llm_cfg.hidden_size
        self._hidden_size = int(hidden)

    # ---- identity -------------------------------------------------------
    @property
    def name(self) -> str:
        return "internvl8b"

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def internvl(self):
        """Readable alias for :attr:`model` (the InternVLChatModel instance)."""
        return self.model

    # ---- processing -----------------------------------------------------
    def build_processor(self) -> Optional[Any]:
        """InternVL has no ``AutoProcessor``; the tokenizer is the processor.

        Image preprocessing (448x448 tile transform, ImageNet normalization) is
        owned by the data pipeline, not by this backbone — see
        ``build_transform_for_batch_chat`` in the reference trainer.
        """
        return self.tokenizer

    # ---- encode ---------------------------------------------------------
    @torch.no_grad()
    def encode(self, batch: Dict[str, Any]) -> torch.Tensor:
        """Run the ``batch_chat`` decode and pool the last token of the last layer.

        Returns a detached ``(B, hidden_size)`` bf16 tensor.
        """
        self._require(batch, self.REQUIRED_KEYS, type(self).__name__)
        prompts: Optional[List[str]] = batch.get("prompts", batch.get("questions", None))
        if prompts is None:
            raise KeyError(
                "InternVL8BBackbone.encode(batch) needs 'prompts' (or 'questions'): "
                f"a list[str] of length B. Got keys: {sorted(batch.keys())}"
            )

        pixel_values = batch["pixel_values"]
        ref = next(self.model.parameters())
        if isinstance(pixel_values, torch.Tensor):
            pixel_values = pixel_values.to(device=ref.device, dtype=ref.dtype)

        outputs = self._generate_with_hidden_states(
            pixel_values, list(prompts), batch["num_patches_list"])
        # hidden_states: tuple(gen_steps)[tuple(layers)] -> (B, T, D)
        cond = outputs.hidden_states[-1][-1][:, -1, :]   # (B, D)
        return cond.detach()

    def _generate_with_hidden_states(self, pixel_values, prompts, num_patches_list):
        """The query construction + ``generate`` call of the reference ``batch_chat``.

        Written out here, instead of calling ``self.model.batch_chat``, because the
        upstream InternVL ``batch_chat`` expands one ``<image>`` placeholder per sample
        (``num_patches_list`` = one int per sample), while this pipeline feeds several
        images per sample and needs one placeholder per image. Each entry of
        ``num_patches_list`` may be an int (one image) or a list of per-image tile counts;
        the k-th ``<image>`` of a prompt is replaced by the k-th image's tokens.
        """
        from internvl.conversation import get_conv_template

        IMG_START, IMG_END, IMG_CONTEXT = "<img>", "</img>", "<IMG_CONTEXT>"
        model, tokenizer = self.model, self.tokenizer
        model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT)
        if len(num_patches_list) != len(prompts):
            raise ValueError(f"num_patches_list has {len(num_patches_list)} entries for "
                             f"{len(prompts)} prompts")

        queries = []
        for question, counts in zip(prompts, num_patches_list):
            counts = [int(counts)] if isinstance(counts, int) else [int(c) for c in counts]
            if pixel_values is not None and "<image>" not in question:
                question = "<image>\n" + question
            n_placeholders = question.count("<image>")
            if n_placeholders != len(counts):
                raise ValueError(f"prompt has {n_placeholders} <image> placeholder(s) but "
                                 f"{len(counts)} image(s) in num_patches_list")
            template = get_conv_template(model.template)
            template.system_message = model.system_message
            template.append_message(template.roles[0], question)
            template.append_message(template.roles[1], None)
            query = template.get_prompt()
            for count in counts:
                image_tokens = IMG_START + IMG_CONTEXT * (model.num_image_token * count) + IMG_END
                query = query.replace("<image>", image_tokens, 1)
            queries.append(query)

        tokenizer.padding_side = "left"
        model_inputs = tokenizer(queries, return_tensors="pt", padding=True, truncation=True)
        device = next(model.parameters()).device
        generation_config = dict(self.generation_config)
        generation_config["eos_token_id"] = tokenizer.convert_tokens_to_ids(template.sep.strip())
        return model.generate(
            pixel_values=pixel_values,
            input_ids=model_inputs["input_ids"].to(device),
            attention_mask=model_inputs["attention_mask"].to(device),
            output_hidden_states=True,
            return_dict_in_generate=True,
            **generation_config,
        )
