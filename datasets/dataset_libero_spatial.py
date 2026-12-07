"""LIBERO-Spatial 10-task multi-task SFT dataset for Qwen3-VL + head.

Sample contract matches dataset_multitask.RoboTwin5TaskDataset:
  pil_images       list[PIL.Image]  (2 cameras: agentview, eye_in_hand)
  prompt           str              (task description)
  head_image       (num_cam, 3, H, W) float32 in [0,1]
  qpos             (state_dim=7,)   float32, z-normalized joint_states
  action_chunk     (chunk_size, 7)  float32, z-normalized actions
  action_is_pad    (chunk_size,)    bool
  task_id          long             in [0, 10)

Source: cleaned OpenVLA regenerate HDF5 at
  <data_root>/<task_name>_demo.hdf5
with groups:
  data/demo_i/actions               (T, 7)
  data/demo_i/obs/joint_states      (T, 7)
  data/demo_i/obs/agentview_rgb     (T, 256, 256, 3) uint8
  data/demo_i/obs/eye_in_hand_rgb   (T, 256, 256, 3) uint8

Images are rotated 180° at load time (OpenVLA convention — environments return
upside-down frames on our platform).
"""

import os
import pickle
from typing import List, Tuple

import h5py
import numpy as np
import torch
import torchvision.transforms as T_v
from PIL import Image
from torch.utils.data import Dataset


# Canonical LIBERO-Spatial task order — MUST match libero.libero.benchmark
# (libero_spatial)().get_task(i).name for i in range(10).
# Verified 2026-05-27 against `from libero.libero import benchmark; ts = benchmark.get_benchmark_dict()['libero_spatial']()`.
# Do NOT sort alphabetically — LIBERO's eval also uses this exact order.
LIBERO_SPATIAL_TASKS = [
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",   # 0
    "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",                # 1
    "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",                  # 2
    "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",                  # 3
    "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",  # 4
    "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",                     # 5
    "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",             # 6
    "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",                       # 7
    "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",                  # 8
    "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",              # 9
]


def compute_libero_spatial_stats(data_root: str, cache_path: str,
                                  task_names=None) -> dict:
    """Scan task HDF5s; return action/joint mean/std/max/min.

    task_names: optional list of task names to scan (default: all 10). Useful
    for smoke tests when only a subset is cleaned.
    """
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    if task_names is None:
        task_names = LIBERO_SPATIAL_TASKS

    acts_all, qpos_all = [], []
    n_eps = 0
    for tname in task_names:
        path = os.path.join(data_root, f"{tname}_demo.hdf5")
        with h5py.File(path, "r") as f:
            grp = f["data"]
            n_eps += len(grp.keys())
            for k in grp.keys():
                acts_all.append(np.asarray(grp[k]["actions"], dtype=np.float32))
                qpos_all.append(np.asarray(grp[k]["obs"]["joint_states"], dtype=np.float32))
    acts = np.concatenate(acts_all, axis=0)
    qpos = np.concatenate(qpos_all, axis=0)
    stats = {
        "action_mean": acts.mean(0).astype(np.float32),
        "action_std":  acts.std(0).astype(np.float32),
        "action_max":  acts.max(0).astype(np.float32),
        "action_min":  acts.min(0).astype(np.float32),
        "qjoint_mean": qpos.mean(0).astype(np.float32),
        "qjoint_std":  qpos.std(0).astype(np.float32),
        "num_action_samples": int(acts.shape[0]),
        "num_episodes": int(n_eps),
    }
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(stats, f)
    return stats


def _name_to_prompt(task_name: str) -> str:
    return task_name.replace("_", " ")


class LiberoSpatialMultiTaskDataset(Dataset):
    """10-task LIBERO-Spatial. Matches RoboTwin5TaskDataset __getitem__ contract."""

    def __init__(self,
                 data_root: str,
                 stats_path: str,
                 chunk_size: int = 8,
                 action_dim: int = 7,
                 state_dim: int = 7,
                 head_image_size: int = 224,
                 rotate_180: bool = True,
                 task_subset: Tuple[int, ...] = tuple(range(10))):
        self.data_root = data_root
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.num_cam = 2  # agentview + eye_in_hand
        self.rotate_180 = rotate_180

        if not os.path.exists(stats_path):
            compute_libero_spatial_stats(data_root, stats_path)
        with open(stats_path, "rb") as f:
            stats = pickle.load(f)
        self.action_mean = stats["action_mean"][:action_dim]
        self.action_std  = stats["action_std"][:action_dim]
        self.qjoint_mean = stats["qjoint_mean"][:state_dim]
        self.qjoint_std  = stats["qjoint_std"][:state_dim]

        self.head_image_tf = T_v.Compose([
            T_v.Resize((head_image_size, head_image_size)),
            T_v.ToTensor(),
        ])

        self.samples: List[Tuple[int, int, int]] = []   # (task_id, demo_idx, step_idx)
        self.task_demos: List[List[Tuple[str, int]]] = []  # task_id -> [(file_path, T), ...]
        for tid in task_subset:
            tname = LIBERO_SPATIAL_TASKS[tid]
            path = os.path.join(data_root, f"{tname}_demo.hdf5")
            demos_meta = []
            with h5py.File(path, "r") as f:
                demos = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
                for di, k in enumerate(demos):
                    T_demo = int(f["data"][k]["actions"].shape[0])
                    demos_meta.append((k, T_demo))
                    for sid in range(T_demo):
                        self.samples.append((tid, di, sid))
            self.task_demos.append(demos_meta)

        self._h5_handles = {}  # (worker-local) path -> h5py.File

        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            print(f"[LiberoSpatialDataset] {len(self.samples)} samples "
                  f"across {len(task_subset)} tasks; chunk_size={chunk_size}")

    def __len__(self):
        return len(self.samples)

    def _get_h5(self, path: str) -> h5py.File:
        f = self._h5_handles.get(path)
        if f is None:
            f = h5py.File(path, "r", swmr=True)
            self._h5_handles[path] = f
        return f

    def __getitem__(self, idx):
        tid, di, sid = self.samples[idx]
        tname = LIBERO_SPATIAL_TASKS[tid]
        path = os.path.join(self.data_root, f"{tname}_demo.hdf5")
        f = self._get_h5(path)
        demo_key, T_demo = self.task_demos[tid][di]
        demo = f["data"][demo_key]

        # Image at sid (agentview, eye_in_hand); rotate 180° per OpenVLA convention
        agent_rgb = np.asarray(demo["obs"]["agentview_rgb"][sid], dtype=np.uint8)
        wrist_rgb = np.asarray(demo["obs"]["eye_in_hand_rgb"][sid], dtype=np.uint8)
        if self.rotate_180:
            agent_rgb = agent_rgb[::-1, ::-1].copy()
            wrist_rgb = wrist_rgb[::-1, ::-1].copy()
        pil_images = [Image.fromarray(agent_rgb), Image.fromarray(wrist_rgb)]
        head_imgs = torch.stack([self.head_image_tf(im) for im in pil_images], dim=0)

        # qpos (joint_states[7]) z-normalized
        qpos_raw = np.asarray(demo["obs"]["joint_states"][sid], dtype=np.float32)
        qpos = (qpos_raw[:self.state_dim] - self.qjoint_mean) / (self.qjoint_std + 1e-6)

        # action chunk [sid : sid+chunk_size], pad tail
        end = min(sid + self.chunk_size, T_demo)
        ac = np.asarray(demo["actions"][sid:end], dtype=np.float32)
        T_ac = ac.shape[0]
        if T_ac < self.chunk_size:
            pad = np.zeros((self.chunk_size - T_ac, self.action_dim), dtype=np.float32)
            ac_full = np.concatenate([ac, pad], axis=0)
            is_pad = np.array([False] * T_ac + [True] * (self.chunk_size - T_ac), dtype=bool)
        else:
            ac_full = ac
            is_pad = np.zeros(self.chunk_size, dtype=bool)
        ac_norm = (ac_full[:, :self.action_dim] - self.action_mean) / (self.action_std + 1e-6)

        prompt = _name_to_prompt(tname)

        return {
            "pil_images": pil_images,
            "prompt": prompt,
            "head_image": head_imgs,
            "qpos": torch.from_numpy(qpos),
            "action_chunk": torch.from_numpy(ac_norm),
            "action_is_pad": torch.from_numpy(is_pad),
            "task_id": torch.tensor(tid, dtype=torch.long),
        }

    def __del__(self):
        for f in self._h5_handles.values():
            try:
                f.close()
            except Exception:
                pass
