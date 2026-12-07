# ---------------------------------------------------------------------------
# RoboTwin HDF5 -> images/ + v0501 JSON (extends v0306)
#
# vs v0306:
#   - Saves **every** timestep obs jpeg including the **last** frame of each
#     episode (step_id = 0 .. step_num-1). Filename pattern unchanged:
#     {traj}-{step_id}-{step_num}-{view}.jpg
#   - For the last step there is no "next" executed action to predict:
#       action=None, action_is_pad=True, action_mask=all zeros (same length as
#       action dim) for downstream loss masking; state/images are still valid.
#   - step_reward: 1 on true terminal frame (step_id == step_num - 1), else 0
#     (fixes v0306 off-by-one where reward was never set due to loop range).
# ---------------------------------------------------------------------------
try:
    import tensorflow as tf
except ImportError:
    tf = None
from PIL import Image
try:
    from IPython import display
except ImportError:
    display = None
import os
import json
import tqdm
import argparse
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
try:
    from loguru import logger
except ImportError:
    import logging

    logging.basicConfig(level=logging.INFO)
    _base_logger = logging.getLogger(__name__)

    class _CompatLogger:
        def success(self, msg):
            _base_logger.info(msg)

        def info(self, msg):
            _base_logger.info(msg)

        def warning(self, msg):
            _base_logger.warning(msg)

        def error(self, msg):
            _base_logger.error(msg)

    logger = _CompatLogger()
import numpy as np
import pickle
from typing import Dict, List, Tuple
import os.path as osp
import io
from io import BytesIO
import h5py

try:
    import cv2
except ImportError:
    cv2 = None


def jpeg_bytes_to_rgb_np(jpeg_bytes: bytes) -> np.ndarray:
    img = Image.open(BytesIO(jpeg_bytes)).convert("RGB")
    return np.array(img, dtype=np.uint8)


def load_trajectories_from_local_zq(dir_path: str, image_num=1) -> Dict[str, np.ndarray]:
    ava_traj_files = []
    for f_name in os.listdir(dir_path):
        if f_name.endswith(".pkl"):
            ava_traj_files.append(osp.join(dir_path, f_name))
    logger.success(f"retrieved {len(ava_traj_files)} trajectories")
    logger.info("parsing ...")
    color_images, actions, states = [], [], []
    for t in tqdm.tqdm(ava_traj_files, desc="Parsing trajectories"):
        _color_images = []
        _pos_states = []
        with open(t, "rb") as f:
            data = pickle.load(f)
        for d in data:
            image = np.frombuffer(d["color_image"], dtype=np.uint8).reshape(480, 640 * image_num, 3)
            pos = np.frombuffer(d["pos_state"], dtype=int)
            _pos_states.append(pos)
            _color_images.append(image)
        _pos_states = np.stack(_pos_states, axis=0)
        _actions: np.ndarray = (_pos_states[1:] - _pos_states[:-1])
        _states: np.ndarray = _pos_states[:-1]
        _color_images = np.stack(_color_images[:-1], axis=0)
        assert _actions.shape[0] == _color_images.shape[0], (
            _actions.shape,
            _color_images.shape,
        )
        color_images.append(_color_images[:, :, :, ::-1])
        actions.append(_actions)
        states.append(_states)
    return color_images, actions, states


def load_trajectories_from_local_zq_multi(dir_path: str, image_num=4) -> Dict[str, np.ndarray]:
    ava_traj_files = []
    for f_name in os.listdir(dir_path):
        if f_name.endswith(".pkl"):
            ava_traj_files.append(osp.join(dir_path, f_name))
    logger.success(f"retrieved {len(ava_traj_files)} trajectories")
    logger.info("parsing ...")
    color_images, actions, states = [], [], []
    for t in tqdm.tqdm(ava_traj_files, desc="Parsing trajectories"):
        _color_images = []
        _pos_states = []
        try:
            with open(t, "rb") as f:
                data = pickle.load(f)
        except Exception:
            logger.info(f"error file: {t}")
            continue
        for d_arm, d_camera in zip(data['arm'], data['camera']):
            image_right_front = np.frombuffer(d_camera['camera_right_front']['rgb'], dtype=np.uint8).reshape(480, 640, 3)
            image_right = np.frombuffer(d_camera['camera_right']['rgb'], dtype=np.uint8).reshape(480, 640, 3)
            image_front = np.frombuffer(d_camera['camera_front']['rgb'], dtype=np.uint8).reshape(480, 640, 3)
            if image_num == 3:
                image = np.stack([image_front, image_right_front, image_right], axis=0)
            else:
                image_gripper = np.frombuffer(d_camera['gripper_camera'], dtype=np.uint8).reshape(480, 640, 3)
                image = np.stack([image_front, image_right_front, image_right, image_gripper], axis=0)
            pos = d_arm['endpose_state']
            _pos_states.append(pos)
            _color_images.append(image)
        _pos_states = np.stack(_pos_states, axis=0)
        _actions: np.ndarray = (_pos_states[1:] - _pos_states[:-1])
        _states: np.ndarray = _pos_states[:-1]
        _color_images = np.stack(_color_images[:-1], axis=0)
        assert _actions.shape[0] == _color_images.shape[0], (
            _actions.shape,
            _color_images.shape,
        )
        color_images.append(_color_images[:, :, :, :, ::-1])
        actions.append(_actions)
        states.append(_states)
    return color_images, actions, states


def load_trajectories_from_local_zm_type(dir_path: str, image_name=['camera_front_rgb', 'camera_right_front_rgb']) -> Dict[str, np.ndarray]:
    ava_traj_files = []
    for f_name in os.listdir(dir_path):
        if f_name.endswith(".pkl"):
            ava_traj_files.append(osp.join(dir_path, f_name))
    logger.success(f"retrieved {len(ava_traj_files)} trajectories")
    logger.info("parsing ...")
    color_images, actions, states = [], [], []
    for t in tqdm.tqdm(ava_traj_files, desc="Parsing trajectories"):
        _color_images = []
        _pos_states = []
        try:
            with open(t, "rb") as f:
                data = pickle.load(f)
        except Exception:
            logger.info(f"error file: {t}")
            continue
        for d_arm, d_camera in zip(data['arm'], data['camera']):
            image_list = []
            for one_name in image_name:
                one_image = np.frombuffer(d_camera[one_name], dtype=np.uint8).reshape(480, 640, 3)
                image_list.append(one_image)
            image = np.stack(image_list, axis=0)
            pos = d_arm['endpose_state']
            _pos_states.append(pos)
            _color_images.append(image)
        _pos_states = np.stack(_pos_states, axis=0)
        _actions: np.ndarray = (_pos_states[1:] - _pos_states[:-1])
        _states: np.ndarray = _pos_states[:-1]
        _color_images = np.stack(_color_images[:-1], axis=0)
        assert _actions.shape[0] == _color_images.shape[0], (
            _actions.shape,
            _color_images.shape,
        )
        color_images.append(_color_images)
        actions.append(_actions)
        states.append(_states)
    return color_images, actions, states


def anti_extend_end_effector(endpose, extension_length=140000):
    angle_factor = 57324.840764
    position = np.array(endpose[:3])
    angles = np.array(endpose[3:6]) / angle_factor
    roll, pitch, yaw = angles
    Rz = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
    )
    Ry = np.array(
        [
            [np.cos(pitch), 0, np.sin(pitch)],
            [0, 1, 0],
            [-np.sin(pitch), 0, np.cos(pitch)],
        ]
    )
    Rx = np.array(
        [[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]]
    )
    R = Rz @ Ry @ Rx
    direction = R[:, 2]
    ori_position = position - direction * extension_length
    new_endpose = endpose.copy()
    new_endpose[:3] = ori_position
    return np.array(new_endpose).astype(int)


try:
    from filterpy.kalman import KalmanFilter
except ImportError:
    KalmanFilter = None


def adaptive_kalman_filter(
    data,
    filter_dims=[0, 1, 2, 3, 4, 5],
    dt=0.1,
    Q_scale=0.01,
    R_scale=0.4,
    velocity_factor=0.5,
):
    assert len(filter_dims) <= 7, "最多选择7个维度"
    assert all(0 <= d < 7 for d in filter_dims), "维度索引需在0-6之间"

    k = len(filter_dims)
    dim_x = 2 * k
    kf = KalmanFilter(dim_x=dim_x, dim_z=k)
    kf.F = np.eye(dim_x)
    for i in range(k):
        kf.F[i, k + i] = dt
    kf.H = np.zeros((k, dim_x))
    for i in range(k):
        kf.H[i, i] = 1.0
    Q = np.eye(dim_x)
    for i in range(k):
        Q[i, i] = 1.0
        Q[k + i, k + i] = 0.5
    kf.Q = Q * Q_scale
    kf.R = np.eye(k) * R_scale
    initial_pos = data[0, filter_dims]
    initial_vel = np.zeros(k) * velocity_factor
    kf.x = np.concatenate([initial_pos, initial_vel])
    kf.P = np.eye(dim_x)
    kf.P[:k, :k] *= 10.0
    filtered_data = np.copy(data)
    for t in range(data.shape[0]):
        kf.predict()
        z = data[t, filter_dims]
        kf.update(z)
        filtered_data[t, filter_dims] = kf.x[:k]
    return filtered_data


try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def filter_plot(raw_data, filtered, path='/path/to/nfs/zhangqi/zhangqi_nfs/VLAV-project/scr/small_tool/temp.png'):
    if plt is None:
        raise ImportError("matplotlib is required for filter_plot")
    plt.figure(figsize=(12, 6))
    for i in range(3):
        plt.subplot(2, 3, i + 1)
        plt.plot(raw_data[:, i], 'r--', label='原始数据')
        plt.plot(filtered[:, i], 'b-', label='滤波后')
        plt.title(f'维度 {i+1} (位置)')

    for i in range(3, 6):
        plt.subplot(2, 3, i + 1)
        plt.plot(raw_data[:, i], 'r--', label='原始数据')
        plt.plot(filtered[:, i], 'b-', label='滤波后')
        plt.title(f'维度 {i+1} (姿态)')

    plt.tight_layout()
    plt.savefig(path)


def load_trajectories_from_local_0208_robotwin_type(
    dir_path: str,
    image_name=None,
    lz4_flag: bool = False,
    filter: bool = False,
) -> Tuple[List, List]:
    if image_name is None:
        image_name = ['agentview_image', 'eye_in_hand_rgb']
    data_dir = os.path.join(dir_path, "data")
    p = Path(data_dir)

    if p.is_file():
        h5_files = [p]
    else:
        h5_files = sorted(list(p.glob("*.hdf5")) + list(p.glob("*.h5")))

    all_visual_observation, all_actions = [], []

    print(f"Total hdf5 files: {len(h5_files)}")

    for h5_path in tqdm.tqdm(h5_files, desc="Loading hdf5 files"):
        with h5py.File(str(h5_path), "r") as f:
            left_joint_action = f[f"joint_action"]["left_arm"][:]
            left_gripper = f[f"joint_action"]["left_gripper"][:]
            right_joint_action = f[f"joint_action"]["right_arm"][:]
            right_gripper = f[f"joint_action"]["right_gripper"][:]
            T = left_joint_action.shape[0]

            if left_gripper.ndim == 1:
                left_gripper = left_gripper.reshape(T, 1)
            if right_gripper.ndim == 1:
                right_gripper = right_gripper.reshape(T, 1)

            actions = np.concatenate(
                [left_joint_action, left_gripper, right_joint_action, right_gripper],
                axis=1,
            )
            head_camera = f["observation"]["head_camera"]["rgb"][:]
            left_camera = f["observation"]["left_camera"]["rgb"][:]
            right_camera = f["observation"]["right_camera"]["rgb"][:]
            all_visual_observation.append((head_camera, left_camera, right_camera))
            all_actions.append(actions)

    return all_visual_observation, all_actions


def as_gif(images, path='temp.gif'):
    images[0].save(path, save_all=True, append_images=images[1:], duration=1000, loop=0)
    gif_bytes = open(path, 'rb').read()
    return gif_bytes


def convert_tf_tensors(obj):
    if isinstance(obj, dict):
        return {key: convert_tf_tensors(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_tf_tensors(item) for item in obj]
    elif tf is not None and isinstance(obj, tf.Tensor):
        return obj.numpy().tolist()
    else:
        return obj


def parse_args():
    p = argparse.ArgumentParser(description="RoboTwin v0501: all frames + masked last action")
    p.add_argument("--process_task", type=str, default="task_0", help="task key in robotwin_task_infos.json")
    p.add_argument(
        "--task-info-path",
        type=str,
        default="/path/to/Code/VLA_RL_litao_0327_RL_LOOP/vla_sft/data_process/robotwin_data_process/robotwin_task_infos.json",
    )
    p.add_argument("--output-dir-override", type=str, default="", help="Override data_process_output_path_sft")
    p.add_argument("--input-dir-override", type=str, default="", help="Override hdf5_folder_path (parent of data/)")
    return p.parse_args()


if __name__ == "__main__":
    X_max = 527295
    Y_max = 625228
    Z_max = 749330
    Rx_max = 360000
    Ry_max = 180000
    Rz_max = 360000
    Gripper_max = 70350
    np.array([X_max, Y_max, Z_max, Rx_max, Ry_max, Rz_max, Gripper_max])
    resort = None
    image_clip448 = True
    reverse_trajectory = False
    filter_flag = False

    args = parse_args()
    json_path = Path(args.task_info_path)

    with json_path.open("r", encoding="utf-8") as f:
        task_infos = json.load(f)

    process_task = args.process_task
    raw_data_path = args.input_dir_override or task_infos[process_task]['hdf5_folder_path']
    output_path = args.output_dir_override or task_infos[process_task]['data_process_output_path_sft']
    string_instruction = task_infos[process_task]['task_name']
    robotwin = True
    lz4_flag = False

    save_path = os.path.join(output_path, f'first_process_{process_task}.json')
    if image_clip448:
        save_path = os.path.join(output_path, 'v0501_query_response_value_action_reward_images448.json')

    os.makedirs(os.path.join(output_path, 'images'), exist_ok=True)

    if robotwin:
        color_images, actions = load_trajectories_from_local_0208_robotwin_type(
            raw_data_path, image_name=['head_camera'], lz4_flag=lz4_flag, filter=filter_flag
        )

    new_dataset = []
    for trajectory_id in tqdm.tqdm(range(len(actions))):
        color_images_t = color_images[trajectory_id]
        actions_t = actions[trajectory_id]
        head_buf, left_buf, right_buf = color_images_t
        if reverse_trajectory:
            color_images_t = color_images_t[::-1]
            actions_t = actions_t[::-1]
        step_num = len(actions_t)
        action_dim = int(actions_t.shape[1])

        for step_id in range(step_num):
            head_img = head_buf[step_id]
            left_img = left_buf[step_id]
            right_img = right_buf[step_id]
            step_state = actions_t[step_id]

            is_last = step_id == step_num - 1
            if is_last:
                step_action_list = None
                action_is_pad = True
                action_mask = [0] * action_dim
            else:
                step_action = actions_t[step_id + 1]
                step_action_list = step_action.tolist()
                action_is_pad = False
                action_mask = [1] * action_dim

            value = int(step_id / step_num * 10) if step_num else 0
            up_value = 999 - int(step_num - step_id)
            down_value = int(step_num - step_id)

            head_np = jpeg_bytes_to_rgb_np(head_img)[..., ::-1]
            left_np = jpeg_bytes_to_rgb_np(left_img)[..., ::-1]
            right_np = jpeg_bytes_to_rgb_np(right_img)[..., ::-1]
            images_np = [head_np, left_np, right_np]
            images_pil = [Image.fromarray(x) for x in images_np]
            images = images_pil

            step_reward = 1 if is_last else 0

            if resort:
                new_images = []
                for i in resort:
                    new_images.append(images[i])
                images = new_images

            for k in range(len(images)):
                view_id = k
                image_path = os.path.join(output_path, 'images', f'{trajectory_id}-{step_id}-{step_num}-{view_id}.jpg')
                first_image_path = ''
                new_one = {
                    "query": string_instruction,
                    "response": value,
                    "value": up_value,
                    "down_value": down_value,
                    "action": step_action_list,
                    "state": step_state.tolist(),
                    "reward": step_reward,
                    "action_is_pad": action_is_pad,
                    "action_mask": action_mask,
                    "images": [first_image_path, image_path],
                    "format_version": "v0501_all_frames_null_terminal_action",
                }
                new_dataset.append(new_one)
                if os.path.exists(image_path):
                    pass
                else:
                    img = images[view_id]
                    img.save(image_path)

        if (trajectory_id + 1) % 5000 == 0:
            with open(save_path, 'w', encoding='utf-8') as file:
                json.dump(new_dataset, file, indent=4)

    with open(save_path, 'w', encoding='utf-8') as file:
        json.dump(new_dataset, file, indent=4)

    logger.success(f"v0501 done: {save_path}, episodes={len(actions)}")
