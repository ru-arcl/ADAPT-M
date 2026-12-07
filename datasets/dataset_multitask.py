"""5-task RoboTwin multi-task SFT dataset for Qwen3-VL + CVAE head.

Supports 1view (vlm_v0404, single image) and 3view (vlm_v0306, 3 images).
Per sample yields:
  - PIL images list (for Qwen processor at collate time)
  - text prompt (task description + query)
  - head_image: torch.float32 (num_cam, 3, H, W) in [0,1], for ResNet head
  - qpos: (state_dim,) float32, raw joint_state (we let head's input_proj learn)
  - action_chunk: (chunk_size, action_dim) float32, z-normalized
  - action_is_pad: (chunk_size,) bool, all False (we pad-fill if shorter)
  - task_id: int
"""

import os
import pickle
from typing import List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T


TASK_SPEC = [
    # (task_id, task_dir_name, short_name)
    # Original 5-task layout (kept for backward compat with prior runs).
    (0, "task_0_beat_block_hammer", "beat_block_hammer"),
    (1, "task_7_place_phone_stand", "place_phone_stand"),
    (2, "task_4_move_can_pot",      "move_can_pot"),
    (3, "task_9_stack_bowls_two",   "stack_bowls_two"),
    (4, "task_3_handover_mic",      "handover_mic"),
]

# Full registry of D405 task dirs (any can be selected via task_dirs= filter).
ALL_D405_TASK_DIRS = [
    "task_0_beat_block_hammer",
    "task_1_blocks_ranking_rgb",
    "task_2_handover_block",
    "task_3_handover_mic",
    "task_4_move_can_pot",
    "task_5_pick_dual_bottles",
    "task_6_place_empty_cup",
    "task_7_place_phone_stand",
    "task_9_stack_bowls_two",
]

# Clean natural-language task instructions (extracted from each task's pkl query).
# Used when clean_prompt=True so Qwen sees a short, task-defining sentence instead of
# the original long scoring template. Mirrors how dataset_libero_spatial uses
# _name_to_prompt(task_name).
D405_TASK_INSTRUCTIONS = {
    "task_0_beat_block_hammer":  "Grab the hammer and hit the block.",
    "task_1_blocks_ranking_rgb": "Position red block first, green block second, and blue block third in a row from left to right.",
    "task_2_handover_block":     "Take the red block and move it to the pad.",
    "task_3_handover_mic":       "Use one arm to pick up the metal head microphone and give it to the other.",
    "task_4_move_can_pot":       "Grab the cylindrical sauce can and move it beside the kitchen pot for boiling and cooking.",
    "task_5_pick_dual_bottles":  "Pick the red-capped bottle in one arm and the bottle with rounded neck in the other.",
    "task_6_place_empty_cup":    "Use an arm to drop the blue rounded-bottom cup on the round coaster with light streaks.",
    "task_7_place_phone_stand":  "Move the flat phone onto the small plastic phone stand.",
    "task_9_stack_bowls_two":    "Pick the blue bowl, then stack the small bowl with brown edge on it.",
}

PKL_NAME_1VIEW = "vlm_v0404_robotwin_tasks_10len_1s1p_1view_shuffle_change_gripper_intupvalue_action_900_step50_view0_imagenum1_smoothlen10_positionprompt_no0act_ex_act.pkl"
PKL_NAME_3VIEW = "vlm_v0306_robotwin_tasks_10len_1s1p_3view_shuffle_change_gripper_intupvalue_action_900_step50_view0-1-2_imagenum3_smoothlen10_positionprompt_no0act_ex_act.pkl"


class RoboTwin5TaskDataset(Dataset):
    def __init__(self,
                 data_root: str,
                 stats_path: str,
                 view_mode: str = "1view",     # "1view" or "3view"
                 chunk_size: int = 10,
                 action_dim: int = 14,
                 state_dim: int = 14,
                 head_image_size: int = 224,
                 task_dirs: List[str] = None,
                 clean_prompt: bool = False):
        """task_dirs: optional explicit list of task directory names to load. When
        provided, TASK_SPEC is filtered to those entries and task_id is remapped to
        contiguous 0..N-1 (so num_tasks at the model side should equal len(task_dirs)).
        clean_prompt: if True, replace ts["query"] (the long scoring template) with the
        short natural-language instruction from D405_TASK_INSTRUCTIONS — mirrors how
        dataset_libero_spatial uses _name_to_prompt."""
        self.clean_prompt = bool(clean_prompt)
        assert view_mode in ("1view", "3view")
        self.data_root = data_root
        self.view_mode = view_mode
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.num_cam = {"1view": 1, "3view": 3}[view_mode]
        self.pkl_name = {"1view": PKL_NAME_1VIEW,
                         "3view": PKL_NAME_3VIEW}[view_mode]

        if task_dirs is not None and len(task_dirs) > 0:
            spec = [(i, td, td) for i, td in enumerate(task_dirs)]
        else:
            spec = list(TASK_SPEC)
        self.task_spec = spec

        with open(stats_path, "rb") as f:
            stats = pickle.load(f)
        self.action_mean = stats["action_mean"].astype(np.float32)
        self.action_std = stats["action_std"].astype(np.float32)
        self.qjoint_mean = stats["qjoint_mean"].astype(np.float32)
        self.qjoint_std = stats["qjoint_std"].astype(np.float32)

        self.head_image_tf = T.Compose([
            T.Resize((head_image_size, head_image_size)),
            T.ToTensor(),
        ])

        self.samples = []  # list of (task_id, ep_id, step_id)
        self.episodes_by_task = []  # task_id -> list of episodes (list of step dicts)
        for tid, tdir, _ in spec:
            path = os.path.join(data_root, tdir, self.pkl_name)
            with open(path, "rb") as f:
                eps = pickle.load(f)
            self.episodes_by_task.append(eps)
            for ep_id, ep in enumerate(eps):
                for step_id in range(len(ep)):
                    self.samples.append((tid, ep_id, step_id))
        if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0 or not torch.distributed.is_initialized():
            spec_str = ",".join(td for _, td, _ in spec)
            print(f"[Dataset] view_mode={view_mode}  total_samples={len(self.samples)}  num_cam={self.num_cam}  tasks={spec_str}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        tid, ep_id, step_id = self.samples[idx]
        ts = self.episodes_by_task[tid][ep_id][step_id]

        img_paths = list(ts["images"])
        if len(img_paths) != self.num_cam:
            raise RuntimeError(f"expected {self.num_cam} images, got {len(img_paths)} for sample idx={idx}")

        pil_images = [Image.open(p).convert("RGB") for p in img_paths]
        head_imgs = torch.stack([self.head_image_tf(im) for im in pil_images], dim=0)   # (num_cam, 3, H, W)

        qpos_raw = np.asarray(ts["joint_state_raw"], dtype=np.float32)                # (14,) already in radians
        qpos = (qpos_raw - self.qjoint_mean) / (self.qjoint_std + 1e-6)

        ac = np.asarray(ts["action_chunk"], dtype=np.float32).reshape(-1, self.action_dim)  # (10,14) or less
        T_ac = ac.shape[0]
        if T_ac < self.chunk_size:
            pad = np.zeros((self.chunk_size - T_ac, self.action_dim), dtype=np.float32)
            ac_full = np.concatenate([ac, pad], axis=0)
            is_pad = np.array([False]*T_ac + [True]*(self.chunk_size - T_ac), dtype=bool)
        else:
            ac_full = ac[:self.chunk_size]
            is_pad = np.zeros(self.chunk_size, dtype=bool)
        ac_norm = (ac_full - self.action_mean) / (self.action_std + 1e-6)

        if self.clean_prompt:
            tdir = self.task_spec[tid][1]
            prompt = D405_TASK_INSTRUCTIONS.get(tdir, tdir.replace("_", " "))
        else:
            prompt = str(ts["query"]).strip()

        return {
            "pil_images": pil_images,                          # list of PIL.Image
            "prompt": prompt,                                  # str
            "head_image": head_imgs,                           # tensor (num_cam, 3, H, W) in [0,1]
            "qpos": torch.from_numpy(qpos),                    # tensor (14,)
            "action_chunk": torch.from_numpy(ac_norm),         # tensor (chunk_size, action_dim)
            "action_is_pad": torch.from_numpy(is_pad),         # tensor (chunk_size,) bool
            "task_id": torch.tensor(tid, dtype=torch.long),    # ()
        }


def build_collate_fn(processor):
    """Collate that runs Qwen's processor on the per-sample (prompt, pil_images) lists.

    Returns dict with:
      pixel_values, input_ids, attention_mask, image_grid_thw  (for Qwen)
      head_image, qpos, action_chunk, action_is_pad, task_id   (for action head)
    """
    def _collate(batch):
        prompts = [b["prompt"] for b in batch]
        pil_lists = [b["pil_images"] for b in batch]
        head_image = torch.stack([b["head_image"] for b in batch], dim=0)
        qpos = torch.stack([b["qpos"] for b in batch], dim=0)
        action_chunk = torch.stack([b["action_chunk"] for b in batch], dim=0)
        action_is_pad = torch.stack([b["action_is_pad"] for b in batch], dim=0)
        task_id = torch.stack([b["task_id"] for b in batch], dim=0)

        messages = []
        for prompt, imgs in zip(prompts, pil_lists):
            content = [{"type": "image", "image": im} for im in imgs] + [{"type": "text", "text": prompt}]
            messages.append([{"role": "user", "content": content}])

        texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]
        flat_images = [im for imgs in pil_lists for im in imgs]
        proc = processor(text=texts, images=flat_images, padding=True, return_tensors="pt")

        return {
            "pixel_values": proc["pixel_values"],
            "input_ids": proc["input_ids"],
            "attention_mask": proc["attention_mask"],
            "image_grid_thw": proc.get("image_grid_thw", None),
            "head_image": head_image,
            "qpos": qpos,
            "action_chunk": action_chunk,
            "action_is_pad": action_is_pad,
            "task_id": task_id,
        }

    return _collate
