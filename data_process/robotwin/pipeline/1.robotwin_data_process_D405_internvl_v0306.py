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
from typing import Dict
import os.path as osp
import gzip
import io
from io import BytesIO
import base64
import ast
import h5py
try:
    import cv2
except ImportError:
    cv2 = None
from typing import Dict, List, Tuple

def jpeg_bytes_to_rgb_np(jpeg_bytes: bytes) -> np.ndarray:
    img = Image.open(BytesIO(jpeg_bytes)).convert("RGB")
    return np.array(img, dtype=np.uint8)   # (H, W, 3), RGB

def load_trajectories_from_local_zq(dir_path: str,image_num=1) -> Dict[str, np.ndarray]:
    ava_traj_files = []
    for f_name in os.listdir(dir_path):
        if f_name.endswith(".pkl"):
            ava_traj_files.append(osp.join(dir_path, f_name))
    logger.success(f"retrieved {len(ava_traj_files)} trajectories")
    logger.info("parsing ...")
    color_images, actions,states = [], [], []
    for t in tqdm.tqdm(ava_traj_files, desc="Parsing trajectories"):
        _color_images = []
        _pos_states = []
        with open(t, "rb") as f:
            data = pickle.load(f)
        for d in data:
            image = np.frombuffer(d["color_image"], dtype=np.uint8).reshape(480, 640*image_num, 3)
            pos = np.frombuffer(d["pos_state"], dtype=int)
            _pos_states.append(pos)
            _color_images.append(image)
        _pos_states = np.stack(_pos_states, axis=0)
        # then compute delta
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
    # then concate them all
    return color_images,actions,states

def load_trajectories_from_local_zq_multi(dir_path: str,image_num=4) -> Dict[str, np.ndarray]:
    ava_traj_files = []
    for f_name in os.listdir(dir_path):
        if f_name.endswith(".pkl"):
            ava_traj_files.append(osp.join(dir_path, f_name))
    logger.success(f"retrieved {len(ava_traj_files)} trajectories")
    logger.info("parsing ...")
    color_images, actions,states = [], [], []
    for t in tqdm.tqdm(ava_traj_files, desc="Parsing trajectories"):
        _color_images = []
        _pos_states = []
        try:
            with open(t, "rb") as f:
                data = pickle.load(f)
        except:
            logger.info(f"error file: {t}")
            continue
        for d_arm,d_camera in zip(data['arm'],data['camera']):

            image_right_front = np.frombuffer(d_camera['camera_right_front']['rgb'], dtype=np.uint8).reshape(480, 640, 3)
            image_right = np.frombuffer(d_camera['camera_right']['rgb'], dtype=np.uint8).reshape(480, 640, 3)
            image_front = np.frombuffer(d_camera['camera_front']['rgb'], dtype=np.uint8).reshape(480, 640, 3)
            if image_num==3:
                image=np.stack([image_front,image_right_front,image_right], axis=0)
            else:
                image_gripper = np.frombuffer(d_camera['gripper_camera'], dtype=np.uint8).reshape(480, 640, 3)
                image=np.stack([image_front,image_right_front,image_right,image_gripper], axis=0)
            pos = d_arm['endpose_state']
            _pos_states.append(pos)
            _color_images.append(image)
        _pos_states = np.stack(_pos_states, axis=0)
        # then compute delta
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
    # then concate them all
    return color_images,actions,states

def load_trajectories_from_local_zm_type(dir_path: str,image_name=['camera_front_rgb','camera_right_front_rgb']) -> Dict[str, np.ndarray]:
    ava_traj_files = []
    for f_name in os.listdir(dir_path):
        if f_name.endswith(".pkl"):
            ava_traj_files.append(osp.join(dir_path, f_name))
    logger.success(f"retrieved {len(ava_traj_files)} trajectories")
    logger.info("parsing ...")
    color_images, actions,states = [], [], []
    for t in tqdm.tqdm(ava_traj_files, desc="Parsing trajectories"):
        _color_images = []
        _pos_states = []
        try:
            with open(t, "rb") as f:
                data = pickle.load(f)
        except:
            logger.info(f"error file: {t}")
            continue
        for d_arm,d_camera in zip(data['arm'],data['camera']):
            image_list=[]
            for one_name in image_name:
                one_image=np.frombuffer(d_camera[one_name], dtype=np.uint8).reshape(480, 640, 3)
                image_list.append(one_image)
            image=np.stack(image_list, axis=0)
            pos = d_arm['endpose_state']
            _pos_states.append(pos)
            _color_images.append(image)
        _pos_states = np.stack(_pos_states, axis=0)
        # then compute delta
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
    # then concate them all
    return color_images,actions,states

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

import numpy as np
try:
    from filterpy.kalman import KalmanFilter
except ImportError:
    KalmanFilter = None

def adaptive_kalman_filter(data, 
                          filter_dims=[0,1,2,3,4,5],  # 默认滤波前6维
                          dt=0.1,
                          Q_scale=0.01,
                          R_scale=0.4,
                          velocity_factor=0.5):
    """
    通用多维自适应卡尔曼滤波器
    参数：
        data : 输入数据 (1000x7 numpy数组)
        filter_dims : 需要滤波的维度索引列表 (默认[0,1,2,3,4,5])
        dt   : 时间步长（默认0.1秒）
        Q_scale : 过程噪声缩放系数（默认0.01）
        R_scale : 观测噪声基准值（默认0.1）
        velocity_factor : 速度项初始系数（默认0.5）
    返回：
        filtered_data : 滤波后的1000x7数组
    """
    # 参数校验
    # assert data.shape == (1000,7), "输入数据必须为1000x7数组"
    assert len(filter_dims) <=7, "最多选择7个维度"
    assert all(0<=d<7 for d in filter_dims), "维度索引需在0-6之间"
    
    k = len(filter_dims)  # 滤波维度数量
    dim_x = 2*k  # 每个维度包含位置+速度
    
    # 初始化滤波器
    kf = KalmanFilter(dim_x=dim_x, dim_z=k)
    
    # 状态转移矩阵（独立维度动态模型）
    kf.F = np.eye(dim_x)
    for i in range(k):
        kf.F[i, k+i] = dt  # 位置 += 速度*dt
    
    # 观测矩阵（仅观测位置项）
    kf.H = np.zeros((k, dim_x))
    for i in range(k):
        kf.H[i, i] = 1.0
    
    # 过程噪声协方差（动态调整不同维度）
    Q = np.eye(dim_x)
    for i in range(k):
        Q[i,i] = 1.0        # 位置噪声基准
        Q[k+i, k+i] = 0.5   # 速度噪声基准
    kf.Q = Q * Q_scale
    
    # 观测噪声协方差（支持不同维度差异化）
    R = np.eye(k) * R_scale
    kf.R = R
    
    # 初始状态设置
    initial_pos = data[0, filter_dims]
    initial_vel = np.zeros(k) * velocity_factor
    kf.x = np.concatenate([initial_pos, initial_vel])
    
    # 初始协方差（位置不确定性较高）
    kf.P = np.eye(dim_x)
    kf.P[:k,:k] *= 10.0  # 初始位置不确定性
    
    # 执行滤波
    filtered_data = np.copy(data)
    for t in range(data.shape[0]):
        kf.predict()
        z = data[t, filter_dims]
        kf.update(z)
        
        # 更新滤波结果（仅修改指定维度）
        filtered_data[t, filter_dims] = kf.x[:k]
    
    return filtered_data

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
def filter_plot(raw_data,filtered,path='/path/to/nfs/zhangqi/zhangqi_nfs/VLAV-project/scr/small_tool/temp.png'):
    if plt is None:
        raise ImportError("matplotlib is required for filter_plot")
    plt.figure(figsize=(12,6))
    for i in range(3):
        plt.subplot(2,3,i+1)
        plt.plot(raw_data[:,i], 'r--', label='原始数据')
        plt.plot(filtered[:,i], 'b-', label='滤波后')
        plt.title(f'维度 {i+1} (位置)')
        
    for i in range(3,6):
        plt.subplot(2,3,i+1)
        plt.plot(raw_data[:,i], 'r--', label='原始数据')
        plt.plot(filtered[:,i], 'b-', label='滤波后')
        plt.title(f'维度 {i+1} (姿态)')
        
    plt.tight_layout()
    plt.savefig(path)

def load_trajectories_from_local_0208_robotwin_type(
    dir_path: str,
    image_name=['agentview_image', 'eye_in_hand_rgb'],  # 这里暂不使用，保留接口一致
    lz4_flag: bool = False,  # 暂不使用
    filter: bool = False,    # 暂不使用
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """
    dir_path: 目录，下面包含多个 .hdf5/.h5 文件
    返回:
      all_color_images: list of (T, 2, H, W, 3)
      all_actions:      list of (T, A)
      all_states:       list of (T, S)
      all_joints:       list of (T, J)
    """
    data_dir = os.path.join(dir_path, "data")
    p = Path(data_dir)

    # 兼容：如果传进来就是单个文件路径，也能跑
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
                left_gripper = left_gripper.reshape(T, 1)   # or left_gripper[:, None]
            if right_gripper.ndim == 1:
                right_gripper = right_gripper.reshape(T, 1)

            actions = np.concatenate(
                [left_joint_action, left_gripper, right_joint_action, right_gripper],
                axis=1
            )  # [T, 14]
            head_camera = f["observation"]["head_camera"]["rgb"][:]
            left_camera = f["observation"]["left_camera"]["rgb"][:]
            right_camera = f["observation"]["right_camera"]["rgb"][:]
            all_visual_observation.append((head_camera, left_camera, right_camera))
            all_actions.append(actions)

    return all_visual_observation, all_actions

def as_gif(images, path='temp.gif'):
  # Render the images as the gif:
  images[0].save(path, save_all=True, append_images=images[1:], duration=1000, loop=0)
  gif_bytes = open(path,'rb').read()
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
    p = argparse.ArgumentParser()
    p.add_argument(
        "--process_task",
        type=str,
        default="task_0",
        help="task key in robotwin_task_infos.json, e.g. task_0 / task_1 ..."
    )
    p.add_argument(
        "--task-info-path",
        type=str,
        default="/path/to/code/VLA_RL_litao/vla_sft/data_process/robotwin_data_process/robotwin_task_infos.json",
        help="Path to robotwin_task_infos.json",
    )
    p.add_argument(
        "--output-dir-override",
        type=str,
        default="",
        help="Optional override for data_process_output_path_sft.",
    )
    p.add_argument(
        "--input-dir-override",
        type=str,
        default="",
        help="Optional override for hdf5_folder_path.",
    )
    return p.parse_args()


if __name__ == "__main__":
    
    # 运行命令：
    # python '/path/to/Code/VLA_RL_litao/vla_sft/data_process/robotwin_data_process/1.robotwin_data_process_4_internvl_020526.py' --process_task task_1
    from pathlib import Path
    import argparse
    X_max = 527295
    Y_max = 625228
    Z_max = 749330
    Rx_max = 360000
    Ry_max = 180000
    Rz_max = 360000 # /1000 = xxx degree 
    Gripper_max = 70350
    Pos_norm = np.array([X_max, Y_max, Z_max, Rx_max, Ry_max, Rz_max, Gripper_max])
    resort=None
    image_clip448=True
    reverse_trajectory=False
    zm_trojectory=False
    aloha_zty_trojectory=False
    f6_split_trojectory=False
    filter_flag=False

    args = parse_args()
    json_path = Path(args.task_info_path)

    with json_path.open("r", encoding="utf-8") as f:
        task_infos = json.load(f)

    # 从命令行获取
    process_task = args.process_task
    raw_data_path=args.input_dir_override or task_infos[process_task]['hdf5_folder_path']
    output_path=args.output_dir_override or task_infos[process_task]['data_process_output_path_sft']
    string_instruction=task_infos[process_task]['task_name']
    f6_trojectory=False
    robotwin = True
    zm_trojectory=False
    image_num=1
    lz4_flag=False

    save_path=os.path.join(output_path, f'first_process_{process_task}.json')
    if image_clip448: # image_clip448 = False 
        save_path=os.path.join(output_path,'v2_query_response_value_action_reward_images448.json')   
    image_keys="pixel_values"

    os.makedirs(os.path.join(output_path,'images'),exist_ok=True) # 创建文件夹

    if robotwin:
        color_images,actions=load_trajectories_from_local_0208_robotwin_type(raw_data_path, image_name=['head_camera'],lz4_flag=lz4_flag,filter=filter_flag)

    new_dataset=[]
    for trajectory_id in tqdm.tqdm(range(len(actions))): # 遍历每个traj
        color_images_t=color_images[trajectory_id]
        actions_t=actions[trajectory_id]
        head_buf, left_buf, right_buf = color_images_t
        if reverse_trajectory: # False
            color_images_t=color_images_t[::-1]
            actions_t=actions_t[::-1]
        step_num=len(actions_t) # 每个traj的步长
        for step_id in range(len(actions_t)-1): # 遍历步长步 - 1，因为最后一步没有下一步action了
            # step_image=color_images_t[step_id]
            head_img  = head_buf[step_id]
            left_img  = left_buf[step_id]
            right_img = right_buf[step_id]
            step_state=actions_t[step_id]   
            step_action=actions_t[step_id+1]
            value=int(step_id/step_num*10)#0~9
            up_value=999-int(step_num-step_id)
            down_value=int(step_num-step_id)
            
            
            # 图片处理
            head_np   = jpeg_bytes_to_rgb_np(head_img)[..., ::-1]
            left_np   = jpeg_bytes_to_rgb_np(left_img)[..., ::-1]
            right_np  = jpeg_bytes_to_rgb_np(right_img)[..., ::-1]
            # 按顺序存进一个 list（head, left, right）
            images_np = [head_np, left_np, right_np]          # 每个元素是 (H,W,3) 的 np.ndarray
            images_pil = [Image.fromarray(x) for x in images_np]  # 如果你后面需要 PIL
            images = images_pil  # 关键：后面用 images[...] 的地方需要这个
            # reward：traj 最后一帧为 1，其余为 0
            step_reward = 1 if (step_id == step_num - 1) else 0
            if resort:
                new_images=[]
                for i in resort:
                    new_images.append(images[i])
                images=new_images
            for k in range(len(images)):
                view_id=k
                image_path=os.path.join(output_path,'images',f'{trajectory_id}-{step_id}-{step_num}-{view_id}.jpg')
                first_image_path=''
                new_one={"query":string_instruction,
                "response":value,
                "value":up_value,
                "down_value":down_value,
                "action":step_action.tolist(),
                "state":step_state.tolist(),
                "reward":step_reward,
                "images": [first_image_path,image_path]
                }
                new_dataset.append(new_one)
                if os.path.exists(image_path):
                    print(f'Skip:{image_path}')
                    pass
                else:
                    # resize 成448*448
                    # 1) 取出当前要保存的 PIL Image
                    img = images[view_id] 
                    # 2) resize 到 448x448
                    # img = img.resize((448, 448), resample=Image.BICUBIC)  # 或 Image.LANCZOS
                    img.save(image_path)
                    # print(image_path)
            
        print(f'Instruction:{string_instruction}')
        if (trajectory_id+1)%5000==0:
            with open(save_path, 'w', encoding='utf-8') as file:
                json.dump(new_dataset, file, indent=4)
    with open(save_path, 'w', encoding='utf-8') as file:
        json.dump(new_dataset, file, indent=4)
            
