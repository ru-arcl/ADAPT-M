import tensorflow as tf
from PIL import Image
from IPython import display
import os
import json
import tqdm
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
from loguru import logger
import numpy as np
import pickle
from typing import Dict
import os.path as osp
import gzip
import io
from io import BytesIO
import base64
import ast
import h5py
import cv2
from pathlib import Path
import re
import numpy as np
from filterpy.kalman import KalmanFilter
import matplotlib.pyplot as plt
import lz4.frame
import pathlib
import tempfile
from typing import Any, Dict, List, Tuple, Optional
from typing import Union


def update_demos_max_steps(
    json_path: Union[str, Path],
    key: str,
    max_steps: int,
    field: str = "demos_max_steps",
) -> None:
    """
    Update json[key][field] = max_steps, keep everything else unchanged.

    Requirements:
      - json is a dict
      - json[key] exists and is a dict (e.g., {"hdf5_path":..., "demos_max_steps":...})
    """
    json_path = Path(json_path)

    # load
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if key not in data:
        raise KeyError(f"Key '{key}' not found in {json_path}")
    if not isinstance(data[key], dict):
        raise TypeError(f"data['{key}'] must be a dict, but got {type(data[key])}")

    # update
    data[key][field] = int(max_steps)

    # atomic write
    json_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(json_path.parent), prefix=".tmp_", suffix=json_path.suffix)
    os.close(fd)
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, json_path)
    finally:
        try:
            os.remove(tmp_path)
        except FileNotFoundError:
            pass


# .../X-n-m-k.jpg
PATTERN = re.compile(r".*/(\d+)-(\d+)-(\d+)-(\d+)\.jpg$")


def extract_first_id(path: str) -> Optional[int]:
    """
    从路径中解析第一个数字 X: .../X-n-m-k.jpg -> X
    """
    m = PATTERN.match(path)
    if not m:
        return None
    return int(m.group(1))


def extract_n_m(path: str) -> Optional[Tuple[int, int]]:
    """
    从路径中解析 (n, m): .../X-n-m-k.jpg -> (n, m)
    """
    m = PATTERN.match(path)
    if not m:
        return None
    n = int(m.group(2))
    mm = int(m.group(3))
    return n, mm


def sample_should_drop(sample: dict, min_x: int, max_x: int) -> bool:
    """
    删除规则：
    - 如果至少有一张图片的第一个数字 X 在 [min_x, max_x] 内 -> 保留 (返回 False)
    - 否则 -> 丢弃 (返回 True)
    """
    images = sample.get("image") or sample.get("images") or []
    for p in images:
        x = extract_first_id(p)
        if x is None:
            continue
        if min_x <= x <= max_x:
            return False  # 不删
    return True  # 没有任何一张图满足条件 -> 丢弃


def _load_jsonl(text: str) -> List[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(json.loads(line))
    return out


def _load_concat_json_objects(text: str) -> List[dict]:
    out = []
    dec = json.JSONDecoder()
    i, N = 0, len(text)
    while i < N:
        while i < N and text[i].isspace():
            i += 1
        if i >= N:
            break
        obj, end = dec.raw_decode(text, idx=i)
        out.append(obj)
        i = end
    return out


def load_any(path: pathlib.Path) -> Tuple[List[dict], str]:
    """
    返回: (samples, style)
    style in {"array", "jsonl", "concat"}
    """
    text = path.read_text(encoding="utf-8").strip()

    # 1) 尝试整体 JSON（数组）
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return obj, "array"
        # 如果是单个对象，就当成“黏连对象”的一种，继续处理
    except Exception:
        pass

    # 2) 尝试 JSONL
    try:
        return _load_jsonl(text), "jsonl"
    except Exception:
        pass

    # 3) 尝试黏连对象
    try:
        items = _load_concat_json_objects(text)
        if items:
            return items, "concat"
    except Exception:
        pass

    raise ValueError(f"Unrecognized JSON/JSONL format: {path}")


def save_like(style: str, samples: List[dict], out_path: pathlib.Path) -> None:
    """
    - 若原始是 array：写成 pretty JSON array
    - 若原始是 jsonl/concat：统一写成 JSONL（更稳）
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if style == "array":
        out_path.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        with out_path.open("w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False))
                f.write("\n")


def atomic_write(path: pathlib.Path, writer_fn) -> None:
    """
    原子写入：避免写到一半崩溃导致文件损坏
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=path.suffix)
    try:
        pathlib.Path(tmp_path).unlink(missing_ok=True)  # 我们用 writer_fn 写入
        writer_fn(pathlib.Path(tmp_path))
        pathlib.Path(tmp_path).replace(path)
    finally:
        try:
            pathlib.Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass


def filter_and_reindex_by_x_range(
    input_path: str,
    output_path: str,
    min_x: int,
    max_x: int,
    start_id: int = 0,
    id_field: str = "id",
    preview_dropped: int = 10,
) -> Dict[str, Any]:
    """
    从 input(json/jsonl/concat-json) 读取样本：
    - 过滤：样本中至少有一张 image 的 X 在 [min_x, max_x] 内才保留
    - 保留样本按原顺序重排 id（从 start_id 开始）
    - 写回到 output_path（保持 array 风格；否则写为 jsonl）

    返回统计信息 dict：
    {
      "total": int,
      "kept": int,
      "dropped": int,
      "new_id_range": (start_id, end_id) or None,
      "style_in": "array"/"jsonl"/"concat",
      "dropped_preview": [(old_id, [(n,m), ...]), ...]
    }
    """
    in_path = pathlib.Path(input_path)
    out_path = pathlib.Path(output_path)

    samples, style = load_any(in_path)

    kept: List[dict] = []
    dropped: List[dict] = []
    for s in samples:
        if sample_should_drop(s, min_x, max_x):
            dropped.append(s)
        else:
            kept.append(s)

    # 重新编号 id（保持原始顺序）
    cur = int(start_id)
    for s in kept:
        s[id_field] = cur
        cur += 1

    # 写文件（原子写入）
    def _writer(tmp: pathlib.Path):
        save_like(style, kept, tmp)

    atomic_write(out_path, _writer)

    # 预览 dropped
    dropped_preview = []
    for s in dropped[: max(0, int(preview_dropped))]:
        imgs = s.get("image") or s.get("images") or []
        nms = []
        for p in imgs:
            nm = extract_n_m(p)
            if nm:
                nms.append(nm)
        dropped_preview.append((s.get(id_field), nms))

    stats: Dict[str, Any] = {
        "total": len(samples),
        "kept": len(kept),
        "dropped": len(dropped),
        "new_id_range": (start_id, cur - 1) if kept else None,
        "style_in": style,
        "dropped_preview": dropped_preview,
        "output_path": str(out_path),
    }
    return stats


def GetTextEmbeddings():
    # 读取 embeddings_data.json 文件
    with open('/path/to/Code/0703_Libero_ACT_w_vla/vla_sft/data_process/TEXT_EMBEDDINGS.json', 'r') as json_file:
        TEXT_EMBEDDINGS = json.load(json_file)

    return TEXT_EMBEDDINGS

TEXT_EMBEDDINGS = GetTextEmbeddings()

def get_action_chunk_trainsition_from_local_0701_libero_type(dir_path: str,image_name=['agentview_image', 'eye_in_hand_rgb'],lz4_flag=False,filter=False) -> Dict[str, np.ndarray]:
    
    all_actions, all_task_names, all_dones, all_task_embs = [], [], [], []
    all_rewards, all_robot_states, all_states = [], [], []
    all_observations = []
    # 获取所有 .hdf5 文件（不递归子目录）
    dir_path = Path(dir_path)
    hdf5_files = list(dir_path.glob("*.hdf5"))
    for i, file in enumerate(hdf5_files):
        full_path = os.path.join(dir_path, file)
        with h5py.File(full_path, 'r') as f:
            demo_keys = list(f['data'].keys())  # 所有 demo 名称，如 demo_0, demo_1, ...
            print(f"Total demos: {len(demo_keys)}")
            task_name = extract_task_name(file)
            print(f"extract_task_name {task_name}")
            for i, demo_id in enumerate(demo_keys):
                # construct obs
                joint_states = f[f'data/{demo_id}/obs/joint_states'][:]
                ee_states = f[f'data/{demo_id}/obs/ee_states'][:]
                agentview_rgbs = (f[f'data/{demo_id}/obs/agentview_rgb'][:])[:, ::-1, :, :]
                eye_in_hand_rgbs = (f[f'data/{demo_id}/obs/eye_in_hand_rgb'][:])[:, ::-1, :, :]
                gripper_states = f[f'data/{demo_id}/obs/gripper_states'][:]  # shape: [T, 2]
                full_ee_states = np.concatenate([ee_states, gripper_states], axis=1)
                obs = {
                    "joint_states": joint_states,
                    "ee_states": ee_states,
                    "gripper_states": gripper_states,
                    "agentview_rgb": agentview_rgbs,
                    "eye_in_hand_rgb": eye_in_hand_rgbs,
                    "states": full_ee_states, 
                }    
                # construct the data out of obs 
                actions = f[f'data/{demo_id}/actions'][:]
                dones = f[f'data/{demo_id}/dones'][:]
                rewards = f[f'data/{demo_id}/rewards'][:]
                states = f[f'data/{demo_id}/states'][:]
                robot_states = f[f'data/{demo_id}/robot_states'][:]
                
                all_observations.append(obs)
                all_actions.append(actions)
                all_dones.append(dones)
                all_rewards.append(rewards)
                all_states.append(states)
                all_robot_states.append(robot_states)
                # 👇 现在按每一帧 append 一次 task_name
                T = actions.shape[0]  # 每条 demo 的 step 数
                all_task_embs.append(np.tile(np.array(TEXT_EMBEDDINGS[task_name]), (T, 1)))
                all_task_names.append([task_name] * T)
                
    return all_observations, all_actions, all_dones, all_rewards, all_states, all_robot_states, all_task_embs, all_task_names


def get_task_start_id(dir_path: str,target_task_name:str,lz4_flag=False,filter=False) -> Dict[str, np.ndarray]:
    
    # 获取所有 .hdf5 文件（不递归子目录）
    dir_path = Path(dir_path)
    start_id = 0
    hdf5_files = list(dir_path.glob("*.hdf5"))
    for i, file in enumerate(hdf5_files):
        full_path = os.path.join(dir_path, file)
        with h5py.File(full_path, 'r') as f:
            demo_keys = list(f['data'].keys())  # 所有 demo 名称，如 demo_0, demo_1, ...
            print(f"Total demos: {len(demo_keys)}")
            task_name = extract_task_name(file)
            if target_task_name == task_name:
                return start_id, start_id + len(demo_keys) - 1
            else: 
                start_id = start_id + len(demo_keys)
            

def extract_task_name(filename):
    stem = Path(filename).stem  # 去掉 .hdf5 后缀
    # 用正则去掉前缀（直到第一个动词前）和 _demo
    task_part = re.sub(r'^[A-Z_0-9]+_', '', stem)  # 去掉前缀
    task_part = re.sub(r'_demo$', '', task_part)   # 去掉结尾 "_demo"
    sentence = task_part.replace("_", " ")
    sentence = sentence.strip() + "."
    return sentence

if __name__ == "__main__":
    # 使用方法： 修改参数 path output_path 和 save_path
    
    # Replace your own data path
    path='/path/to/liulitao_data/Libero/cleaned_data_H200/libero_goal'
    # dataset_name='libero'
    resort=None
    image_clip448=False
    reverse_trajectory=False
    zm_trojectory=False
    aloha_zty_trojectory=False
    f6_split_trojectory=False
    lz4_flag=False
    filter_flag=False

    f6_trojectory=False
    libero = True
    zm_trojectory=False
    image_num=3
    lz4_flag=False

    # save_path=os.path.join(output_path,'libero_object_all_v2_query_response_value_action_reward_images.json') # change save_path
    # if image_clip448: # image_clip448 = False 
        # save_path=os.path.join(output_path,'libero_object_all_v2_query_response_value_action_reward_images.json')   # change save_path
    image_keys="pixel_values"

    # os.makedirs(os.path.join(output_path,'images'),exist_ok=True) # 创建文件夹

    if libero:
        (
            all_observations,
            all_actions,
            all_dones,
            all_rewards,
            all_states,
            all_robot_states,
            all_task_embs,
            all_task_names,
        ) = get_task_start_id(
            path,
            image_name=['agentview_image', 'eye_in_hand_rgb'],
            lz4_flag=lz4_flag,
            filter=filter_flag
        )


            