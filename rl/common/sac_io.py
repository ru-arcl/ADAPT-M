"""Shared helpers for the QwenVL+ACT SAC pipeline (actor + learner)."""

import json
import os
import pickle
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from PIL import Image

# torch>=2.6 defaults torch.load(weights_only=True), which rejects the SFT ckpt / snapshot
# blobs (they carry non-tensor metadata). Default it back to False here, in the shared IO
# module that every RFT actor/learner imports before any model/ckpt load.
_ORIG_TORCH_LOAD = torch.load
def _torch_load_compat(*a, **k):
    k.setdefault("weights_only", False)
    return _ORIG_TORCH_LOAD(*a, **k)
torch.load = _torch_load_compat


# ---------- task_id mapping (matches dataset_multitask.TASK_SPEC) ----------
TASK_NAME_TO_ID = {
    "beat_block_hammer": 0,
    "place_phone_stand": 1,
    "move_can_pot":      2,
    "stack_bowls_two":   3,
    "handover_mic":      4,
}


def atomic_pickle_dump(obj, path: str):
    tmp = f"{path}.tmp.{int(time.time() * 1e6)}"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def atomic_json_dump(obj, path: str):
    tmp = f"{path}.tmp.{int(time.time() * 1e6)}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def safe_read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# ---------- visual quantization (uint8 storage, dequant on read) ----------

def quantize_uint8(t: torch.Tensor) -> torch.Tensor:
    """float [0,1] / bf16 → uint8 [0,255]. Same as actor_per_chunk does."""
    if t.dtype == torch.uint8:
        return t.detach().to(device="cpu").clone()
    out = (t.detach().to(device="cpu", dtype=torch.float32)
             .clamp_(0.0, 1.0).mul_(255.0).round_().to(torch.uint8))
    return out.contiguous().clone()


def dequantize_uint8(t: torch.Tensor) -> torch.Tensor:
    """uint8 [0,255] → float32 [0,1]."""
    if not torch.is_tensor(t):
        return t
    if t.dtype == torch.uint8:
        return t.detach().to(dtype=torch.float32).div_(255.0)
    return t


def visual_uint8_to_pil_list(visual: torch.Tensor) -> List[Image.Image]:
    """(K, 3, H, W) uint8 → list of PIL RGB images of length K."""
    if visual.dtype != torch.uint8:
        visual = (visual.detach().to(dtype=torch.float32, device="cpu")
                  .clamp_(0.0, 1.0).mul_(255.0).to(torch.uint8))
    arr = visual.permute(0, 2, 3, 1).contiguous().numpy()  # (K, H, W, 3)
    return [Image.fromarray(arr[i], mode="RGB") for i in range(arr.shape[0])]


# ---------- norm stats ----------

class NormStats:
    def __init__(self, stats_path: str):
        with open(stats_path, "rb") as f:
            s = pickle.load(f)
        self.action_mean = np.asarray(s["action_mean"], dtype=np.float32)
        self.action_std = np.asarray(s["action_std"], dtype=np.float32)
        self.qjoint_mean = np.asarray(s["qjoint_mean"], dtype=np.float32)
        self.qjoint_std = np.asarray(s["qjoint_std"], dtype=np.float32)

    def normalize_qpos(self, qpos_raw: np.ndarray) -> np.ndarray:
        return (qpos_raw - self.qjoint_mean) / (self.qjoint_std + 1e-6)

    def normalize_qpos_t(self, qpos_raw_t: torch.Tensor) -> torch.Tensor:
        m = torch.as_tensor(self.qjoint_mean, dtype=qpos_raw_t.dtype, device=qpos_raw_t.device)
        s = torch.as_tensor(self.qjoint_std, dtype=qpos_raw_t.dtype, device=qpos_raw_t.device)
        return (qpos_raw_t - m) / (s + 1e-6)

    def denormalize_action(self, a_norm: np.ndarray) -> np.ndarray:
        return a_norm * (self.action_std + 1e-6) + self.action_mean


# ---------- per-chunk shard format ----------

CHUNK_FORMAT_VERSION = "qwenvl_sac_chunk_v1"


def make_chunk_payload(
    rewards, terminals, masks, valids,
    visual_obs_uint8, next_visual_obs_uint8,
    pose_obs, next_pose_obs,
    action_chunk, task_id, instruction, mc_returns,
):
    """Build a per-chunk dict suitable for pickle dump."""
    return {
        "rewards": rewards.detach().to(device="cpu", dtype=torch.float32),
        "terminals": terminals.detach().to(device="cpu", dtype=torch.float32),
        "masks": masks.detach().to(device="cpu", dtype=torch.float32),
        "valid": valids.detach().to(device="cpu", dtype=torch.float32),
        "visual_observation": visual_obs_uint8,           # uint8 (num_cam, 3, H, W)
        "next_visual_observation": next_visual_obs_uint8,
        "pose_observation": pose_obs.detach().to(device="cpu", dtype=torch.float32),
        "next_pose_observation": next_pose_obs.detach().to(device="cpu", dtype=torch.float32),
        "action_chunk": action_chunk.detach().to(device="cpu", dtype=torch.float32),  # (sac_H, A)
        "task_id": int(task_id),
        "instruction": str(instruction),
        "mc_returns": float(mc_returns),
        "format": CHUNK_FORMAT_VERSION,
    }


# ---------- snapshot pub/sub (between learner & actors) ----------

def publish_snapshot(agent_module, path: str, step: int):
    """Atomic write of trainable state + small meta json."""
    tmp = f"{path}.tmp.{int(time.time() * 1e6)}"
    sd = agent_module.snapshot_state_dict()
    torch.save({"step": int(step), "snapshot_state": sd, "saved_at": time.time()}, tmp)
    os.replace(tmp, path)
    meta_path = Path(path).with_suffix(Path(path).suffix + ".meta.json")
    atomic_json_dump(
        {"step": int(step), "saved_at": time.time(), "snapshot_path": path},
        str(meta_path),
    )


def load_snapshot_into(agent_module, path: str, strict: bool = False):
    blob = torch.load(path, map_location="cpu")
    sd = blob.get("snapshot_state", blob)
    agent_module.load_snapshot_state_dict(sd, strict=strict)
    return int(blob.get("step", -1))
