# Choosing a VLM backbone

The action head (CVAE / diffusion / flow matching / normalizing flow) never sees the VLM. It
only consumes one vector per sample: **the last-layer hidden state at the last non-padding
token**, detached. That single seam is what makes the VLM backbone swappable.

* **`qwen3vl` — Qwen3-VL-2B-Instruct, frozen. This is the default and the one the
  LIBERO Table-3 reproduction uses.** Small (~2 B), one conda env, no extra PYTHONPATH.
  If you only want to reproduce Table 3, stop reading after §2.
* **`internvl8b` — InternVL-8B, frozen. An alternative backbone, offered for
  larger-backbone experiments. It is *not* required for the Table-3 reproduction**, and no
  number in the paper's Table 3 depends on it.

The registry lives in [`configs/backbones.sh`](configs/backbones.sh); run
`bash configs/backbones.sh` to print it.

---

## 1. The `VLMBackbone` contract

A backbone is anything that can answer these four questions. Everything downstream —
the projection choice, the head, the training loop — is written against this contract only.

| # | contract item | `qwen3vl` | `internvl8b` |
|---|---|---|---|
| 1 | **load frozen** — build the model in bf16, `.eval()`, `requires_grad_(False)` | `Qwen3VLForConditionalGeneration.from_pretrained(...)` (ships inside `transformers`) | `InternVLChatModel.from_pretrained(...)` (ships in the **InternVL repo**, not in `transformers`) |
| 2 | **declared hidden size** — the width of the conditioning vector, known *before* any forward pass | `config.text_config.hidden_size` = **2048** | `config.llm_config.hidden_size` = **4096** |
| 3 | **preprocess** — images + instruction → model inputs | `AutoProcessor` chat template, native resolution | `AutoTokenizer` + pre-tiled 448×448 patches, `<image>` prompt, `num_patches_list` |
| 4 | **conditioning forward** — `(images, prompts) -> (B, hidden)`, `float`, **detached** | `out = qwen(..., output_hidden_states=True)`; `out.hidden_states[-1]`, take the last non-pad token → `(B, 2048)`, `.detach()` | `responses, outputs = model.batch_chat(tokenizer, pixel_values, prompts, gen_cfg, num_patches_list=...)`; `outputs.hidden_states[-1][-1][:, -1, :]` → `(B, 4096)`, `.detach()` |

The `.detach()` is part of the contract: the VLM is frozen in every configuration in this
repo, and no gradient ever flows back into it.

Reference for item 4 on the InternVL side is the working legacy trainer
`…/VLA_RL_litao_0327_RL_LOOP/InternVL/internvl_chat/internvl/train/internvla_finetune_action_head_with_distribution_plan_2_robotwin_D405.py`,
which uses exactly that `batch_chat` → `hidden_states[-1][-1][:, -1, :]` extraction.

---

## 2. Selecting a backbone

```bash
source configs/backbones.sh

backbone_keys                       # qwen3vl internvl8b
backbone_flags      qwen3vl         # -> "--vlm_backbone qwen3vl"
backbone_ckpt       internvl8b      # -> default frozen-checkpoint dir
backbone_env        internvl8b      # -> RoboTwin_t44   (conda env it REQUIRES)
backbone_pythonpath internvl8b      # -> <InternVL>/internvl_chat  ("" for qwen3vl)
backbone_hidden     internvl8b      # -> 4096
backbone_export_pythonpath internvl8b   # prepends that entry to $PYTHONPATH
backbone_check_env  internvl8b          # warns if the active conda env is wrong
```

Default behaviour is unchanged: **`qwen3vl` is the default backbone**, and
`--attn_implementation` still defaults to `flash_attention_2`, so a training command that
omits both flags behaves exactly as it did before the registry existed.

`sft/train_sft.py` declares `--vlm_backbone` (default `qwen3vl`) and `--vlm_path`.
**Only `qwen3vl` can be *trained* today**: the trainer's collate builds Qwen `AutoProcessor`
batches (`pixel_values` / `input_ids` / `attention_mask` / `image_grid_thw`), while InternVL
needs pre-tiled 448x448 patches plus `prompts` and `num_patches_list`. Passing
`--vlm_backbone internvl8b` raises a `NotImplementedError` naming the missing piece instead
of failing deep inside the first forward pass. The Python-side backbone itself is complete
and verifiable -- see section 6.

`train/sft_one_head.sh` forwards `VLM_BACKBONE=<key>` through this registry (unset = the
trainer default = historical behaviour).

`backbone_flags` probes `sft/train_sft.py` for a `--vlm_backbone` declaration:

* flag present → it prints `--vlm_backbone <key>`;
* flag absent (older checkout) → it prints **nothing** for `qwen3vl` (the historical
  hard-coded path *is* Qwen3-VL, so behaviour is identical) and **fails loudly** for any
  other backbone, rather than silently training the wrong one.

Registry keys accept aliases (`qwen`, `qwen3`, `internvl`, `internvl-8b`, …).

---

## 3. The environment conflict — the two backbones cannot share a process

This is the constraint that shapes the whole design:

| backbone | required `transformers` | conda env |
|---|---|---|
| `qwen3vl` | **4.57.6** (`Qwen3VLForConditionalGeneration` does not exist before that) | `RoboTwin` (has `flash_attn`), or `libero-clean` with `--attn_implementation sdpa` |
| `internvl8b` | **4.44.0** (the legacy InternVL modelling code breaks on 4.57) | `RoboTwin_t44` |

There is no version of `transformers` that satisfies both. Consequences:

1. **One backbone per process, per env.** Never import both. Do not write a benchmark
   script that loops over backbones in one Python process — it cannot work.
2. **The backbone registry must use LAZY IMPORTS.** Importing the registry module must
   *not* import either backend; only the selected backend is imported, inside the factory
   function. A top-level `import` of the Qwen backend would make the registry unimportable
   under `transformers` 4.44, and vice versa. If you add a backbone, keep its heavy imports
   inside the factory.
3. Pick the env *before* launching. `backbone_check_env <key>` warns on a mismatch so the
   failure arrives in one second instead of after model download/shard loading.

---

## 4. Why InternVL-8B needs the InternVL repo on `PYTHONPATH`

The checkpoint

```
/path/to/Code/Dataset/ckpt_dir/internvl_sft_model/033126_robotwin_internvl_8B_full_9_ALL_tasks_D405_v0306/checkpoint-42140
```

declares `architectures = ["InternVLChatModel"]`, `model_type = internvl_chat`, and its
`config.json` `auto_map` points at `modeling_internvl_chat.py` /
`configuration_internvl_chat.py`. **Those files are not in the checkpoint directory** — it
ships only `tokenization_internlm2.py` and `zero_to_fp32.py`. Therefore
`AutoModel.from_pretrained(ckpt, trust_remote_code=True)` **cannot** load it: there is no
remote code to trust.

The modelling code lives in the InternVL repo instead:

```
/path/to/Code/VLA_RL_litao_0327_RL_LOOP/InternVL/internvl_chat/internvl/model/internvl_chat/
    modeling_internvl_chat.py
    configuration_internvl_chat.py
    modeling_intern_vit.py
    configuration_intern_vit.py
```

so the load path is an explicit import with that directory on `PYTHONPATH`:

```bash
export PYTHONPATH=/path/to/Code/VLA_RL_litao_0327_RL_LOOP/InternVL/internvl_chat:$PYTHONPATH
python -c "from internvl.model.internvl_chat import InternVLChatModel"
```

`backbone_export_pythonpath internvl8b` does exactly this prepend for you.

Other checkpoint facts worth knowing: `vision_config.hidden_size = 1024`,
`template = internlm2-chat`, `force_image_size = 448`, `ps_version = v2`,
`downsample_ratio = 0.5` — i.e. images must be tiled to 448×448 patches and the prompt must
carry `<image>` placeholders with a matching `num_patches_list`.

---

## 5. Hidden size → action-head projection

`models/detr/modeling_action_head.py` already supports **both** widths, and has since before
this registry existed:

| backbone | conditioning width | projection module used |
|---|---|---|
| Qwen3-VL-2B | 2048 | `proj_hidden_state_2048` — `Linear(2048→1024) → … → hidden_dim` |
| InternVL-8B | 4096 | `proj_hidden_state_4096` — `Linear(4096→2048) → Linear(2048→1024) → … → hidden_dim` |

Selection used to be inferred from the tensor shape (`if hidden_state.shape[-1] == 2048 …
elif … == 4096`). Driving it from the backbone's **declared** hidden size instead is
clearer and fails earlier, but it is a change of *selection logic only*:

> **Checkpoint compatibility is non-negotiable.** `proj_hidden_state_2048` and
> `proj_hidden_state_4096` keep their module names and their exact weight shapes, so every
> existing `.pt` (whose `trainable_state` is keyed on those names) still loads. Do not
> rename, remove or re-shape them. A new backbone whose width is neither 2048 nor 4096 needs
> a **new** projection attribute — never a resize of an existing one.

---

## 6. Verifying the InternVL-8B backbone

`release/_verify/verify_internvl8b_backbone.py` is a standalone smoke test: it loads the
frozen checkpoint, checks the declared hidden size is 4096, runs one `batch_chat` forward,
asserts the conditioning vector is `(B, 4096)` and finite, and pushes it through a
`proj_hidden_state_4096`-shaped projection.

```bash
# transformers 4.44 env + InternVL repo on PYTHONPATH, one GPU
conda activate RoboTwin_t44
export PYTHONPATH=/path/to/Code/VLA_RL_litao_0327_RL_LOOP/InternVL/internvl_chat:$PYTHONPATH
python /path/to/ADAPT-M-main/release/_verify/verify_internvl8b_backbone.py \
    --ckpt /path/to/Code/Dataset/ckpt_dir/internvl_sft_model/033126_robotwin_internvl_8B_full_9_ALL_tasks_D405_v0306/checkpoint-42140 \
    --batch 2
```

Or, driving every path from the registry:

```bash
source configs/backbones.sh
conda activate "$(backbone_env internvl8b)"
backbone_export_pythonpath internvl8b
python ../_verify/verify_internvl8b_backbone.py --ckpt "$(backbone_ckpt internvl8b)" --batch 2
```

Exit status `0` = `[VERDICT] PASS`, `1` = failure with the reason printed. This is a GPU
job: run it under `srun` (or on a node with a free GPU), never on a login node.

There is no equivalent script for `qwen3vl` — the ordinary smoke test
(`smoke/smoke_test.sh`) already exercises that path end to end.

---

## 7. Notes for whoever extends this

* The three hard-coded Qwen loads that used to live in `models/qwenvl_act_model.py`,
  `models/qwenvl_diffusion_model.py` and `models/qwenvl_flowmatch_model.py` are gone: those
  wrappers now inherit `models/vlm_action_model_base.py::VLMActionModelBase` and build
  their backbone through `_setup_vlm(...)`, and `models/qwenvl_nf_model.py` (the
  normalizing-flow row) was written against the same base from the start. Adding a backbone
  to the registry therefore reaches all four heads at once. Keep it that way -- do not
  re-inline a backbone load.
* `VLMActionModelBase._setup_vlm` registers the inner HF module under the historical
  attribute name `self.qwen` and keeps the backbone *wrapper* as a plain (unregistered)
  attribute `self.vlm`. That is deliberate: registering the wrapper as a submodule would add
  a duplicated `vlm.*` copy of every VLM tensor to `state_dict()`, i.e. change the checkpoint
  key set. If you add a backbone that owns tensors outside its inner HF module, `_setup_vlm`
  detects it, warns, and registers the wrapper (accepting the extra keys) rather than
  silently leaving parameters off the device.
* Keep the default path bit-identical: default backbone `qwen3vl`, default
  `attn_implementation=flash_attention_2`.
* Adding a backbone to the shell registry is one line per field in
  `configs/backbones.sh` plus one entry in `BACKBONE_ORDER`; adding it on the Python side
  means one factory function with its imports **inside** the function.
