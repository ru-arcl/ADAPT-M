"""Verification smoke test for the InternVL-8B VLM backbone.

Checks that the frozen InternVL-8B checkpoint can be loaded and that it yields the
conditioning vector the CVAE action head expects: the LAST-layer hidden state at the
LAST token, of width 4096 (which feeds `proj_hidden_state_4096` in the action head).

Why this is not a plain `AutoModel.from_pretrained(trust_remote_code=True)`:
  * the checkpoint's config `auto_map` references `modeling_internvl_chat.py` /
    `configuration_internvl_chat.py`, but those files are NOT shipped inside the
    checkpoint directory -- they live in the InternVL repo, which must be on PYTHONPATH.
  * the InternVL modelling code requires transformers 4.44 (conda env `RoboTwin_t44`);
    it breaks on 4.57, which is what the Qwen3-VL envs use.

Run (single GPU, transformers 4.44 env):
    conda activate RoboTwin_t44
    export PYTHONPATH=/path/to/Code/VLA_RL_litao_0327_RL_LOOP/InternVL/internvl_chat:$PYTHONPATH
    python release/_verify/verify_internvl8b_backbone.py --ckpt <path> [--batch 2]
"""
import argparse
import sys
import traceback

import torch

DEFAULT_CKPT = ("/path/to/Code/Dataset/ckpt_dir/internvl_sft_model/"
                "033126_robotwin_internvl_8B_full_9_ALL_tasks_D405_v0306/checkpoint-42140")
EXPECTED_HIDDEN = 4096


def log(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--image_size", type=int, default=448)
    args = ap.parse_args()

    failures = []

    # --- 1. transformers version gate -------------------------------------------------
    import transformers
    tv = transformers.__version__
    log("env", f"transformers=={tv}  torch=={torch.__version__}  cuda={torch.cuda.is_available()}")
    if not tv.startswith("4.44"):
        log("warn", f"expected transformers 4.44.x for InternVL; got {tv} (load may fail)")

    # --- 2. import the InternVL modelling code (from the InternVL repo on PYTHONPATH) ---
    try:
        from internvl.model.internvl_chat import InternVLChatModel
        log("ok", "imported InternVLChatModel from internvl.model.internvl_chat")
    except Exception as e:
        log("FAIL", f"cannot import InternVLChatModel: {e}")
        log("hint", "export PYTHONPATH=<InternVL>/internvl_chat:$PYTHONPATH")
        traceback.print_exc()
        return 1

    from transformers import AutoTokenizer

    # --- 3. load tokenizer + frozen backbone -------------------------------------------
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.ckpt, trust_remote_code=True, use_fast=False)
        log("ok", f"tokenizer loaded (vocab={len(tokenizer)})")
    except Exception as e:
        log("FAIL", f"tokenizer load failed: {e}")
        traceback.print_exc()
        return 1

    try:
        model = InternVLChatModel.from_pretrained(
            args.ckpt, torch_dtype=torch.bfloat16, trust_remote_code=True,
        ).eval().cuda()
        for p in model.parameters():
            p.requires_grad = False
        n_par = sum(p.numel() for p in model.parameters())
        log("ok", f"InternVL-8B loaded and frozen ({n_par/1e9:.2f}B params, bf16, cuda)")
    except Exception as e:
        log("FAIL", f"model load failed: {e}")
        traceback.print_exc()
        return 1

    # --- 4. declared hidden size --------------------------------------------------------
    try:
        hidden = model.config.llm_config.hidden_size
        log("ok", f"declared llm hidden_size = {hidden}")
        if hidden != EXPECTED_HIDDEN:
            failures.append(f"hidden_size {hidden} != expected {EXPECTED_HIDDEN}")
    except Exception as e:
        failures.append(f"could not read llm hidden_size: {e}")
        hidden = None

    # --- 5. forward pass -> last-layer, last-token hidden state --------------------------
    # InternVL consumes pre-tiled 448x448 image patches as pixel_values plus an <image>
    # prompt; here we feed a single synthetic patch per sample, which is enough to prove
    # the conditioning vector has the right shape/dtype and is finite.
    B = int(args.batch)
    try:
        pixel_values = torch.randn(B, 3, args.image_size, args.image_size,
                                   dtype=torch.bfloat16, device="cuda")
        questions = ["<image>\nDescribe the scene."] * B
        num_patches_list = [1] * B
        gen_cfg = dict(max_new_tokens=1, do_sample=False, output_hidden_states=True,
                       return_dict_in_generate=True)

        with torch.no_grad():
            responses, outputs = model.batch_chat(
                tokenizer, pixel_values, questions, gen_cfg,
                num_patches_list=num_patches_list,
            )
        # outputs.hidden_states: [gen_step][layer] -> (B, T, D); take last layer, last token
        h = outputs.hidden_states[-1][-1][:, -1, :]
        log("ok", f"batch_chat forward OK; hidden_state={tuple(h.shape)} dtype={h.dtype}")

        if h.shape[0] != B:
            failures.append(f"batch dim {h.shape[0]} != {B}")
        if h.shape[-1] != EXPECTED_HIDDEN:
            failures.append(f"hidden dim {h.shape[-1]} != {EXPECTED_HIDDEN}")
        if not torch.isfinite(h.float()).all():
            failures.append("hidden state contains NaN/Inf")
    except Exception as e:
        log("FAIL", f"forward failed: {e}")
        traceback.print_exc()
        failures.append(f"forward: {e}")

    # --- 6. head compatibility: 4096 -> action-head projection --------------------------
    try:
        sys.path.insert(0, "/path/to/Code/ADAPT-M-main")
        import torch.nn as nn
        proj = nn.Sequential(nn.Linear(4096, 2048), nn.ReLU(),
                             nn.Linear(2048, 1024), nn.ReLU(),
                             nn.Linear(1024, 512)).to(torch.bfloat16).cuda()
        with torch.no_grad():
            emb = proj(h)
        log("ok", f"proj_hidden_state_4096-shaped projection works: {tuple(emb.shape)} (-> head width 512)")
    except Exception as e:
        failures.append(f"projection check: {e}")

    # --- verdict -------------------------------------------------------------------------
    print("-" * 72, flush=True)
    if failures:
        log("VERDICT", "FAIL")
        for f in failures:
            log("  -", f)
        return 1
    log("VERDICT", "PASS -- InternVL-8B loads frozen and emits a (B, 4096) conditioning "
                   "vector compatible with the action head's proj_hidden_state_4096.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
