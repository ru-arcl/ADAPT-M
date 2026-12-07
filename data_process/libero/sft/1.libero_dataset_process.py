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
from filterpy.kalman import KalmanFilter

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

import matplotlib.pyplot as plt
def filter_plot(raw_data,filtered,path='/path/to/nfs/zhangqi/zhangqi_nfs/VLAV-project/scr/small_tool/temp.png'):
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

import lz4.frame

def load_trajectories_from_local_0319_6f_type(dir_path: str,image_name=['camera_right_front_rgb','camera_front_rgb','camera_gripper_rgb'],lz4_flag=False,filter=False) -> Dict[str, np.ndarray]:
    ava_traj_files = []
    for root, dirs, files in os.walk(dir_path):
        for f_name in files:
            if f_name.endswith(".pkl"):
                ava_traj_files.append(osp.join(root, f_name))
    # for f_name in os.listdir(dir_path):
    #     if f_name.endswith(".pkl"):
    #         ava_traj_files.append(osp.join(dir_path, f_name))
    logger.success(f"retrieved {len(ava_traj_files)} trajectories")
    logger.info("parsing ...")
    color_images, actions,states,joints = [], [], [],[]
    for t in tqdm.tqdm(ava_traj_files, desc="Parsing trajectories"):
        _color_images = []
        _pos_states = []
        _joint_states=[]
        try:
            with open(t, "rb") as f:
                data = pickle.load(f)
        except:
            logger.info(f"error file: {t}")
            continue
        for d_arm,d_joint,d_camera in zip(data['endpose_state'],data['joint_value_state'],data['camera']):
            image_list=[]
            for one_name in image_name:
                if lz4_flag:
                    # print("Image", d_camera)
                    decompressed = lz4.frame.decompress(d_camera[one_name])
                    one_image=Image.frombytes("RGB", (640, 480), decompressed)
                else:
                    one_image=np.frombuffer(d_camera[one_name], dtype=np.uint8).reshape(480, 640, 3)
                image_list.append(one_image)
            image=np.stack(image_list, axis=0)
            pos = d_arm
            pos=anti_extend_end_effector(pos)
            _pos_states.append(pos)
            _color_images.append(image)
            _joint_states.append(d_joint)
        _pos_states = np.stack(_pos_states, axis=0)
        _joint_states = np.stack(_joint_states, axis=0)
        if filter:
            _pos_states=adaptive_kalman_filter(_pos_states,filter_dims=[0,1,2,3,4])
            _joint_states=adaptive_kalman_filter(_joint_states)
        # then compute delta
        _actions: np.ndarray = (_pos_states[1:] - _pos_states[:-1]) 
        _states: np.ndarray = _pos_states[:-1]
        _joints: np.ndarray = _joint_states[:-1]
        _color_images = np.stack(_color_images[:-1], axis=0)
        assert _actions.shape[0] == _color_images.shape[0], (
            _actions.shape,
            _color_images.shape,
        )
        color_images.append(_color_images)
        actions.append(_actions)
        states.append(_states)
        joints.append(_joints)
    # then concate them all
    return color_images,actions,states,joints

def load_trajectories_from_local_0410_6f_type(dir_path: str,image_name=['right_front'],lz4_flag=False,filter=False) -> Dict[str, np.ndarray]:
    ava_traj_files = []
    # for root, dirs, files in os.walk(dir_path):
    #     for f_name in files:
    #         if f_name.endswith(".pkl"):
    #             ava_traj_files.append(osp.join(root, f_name))
    for f_name in os.listdir(dir_path):
        if f_name.endswith(".pkl.gz"):
            ava_traj_files.append(osp.join(dir_path, f_name))
    logger.success(f"retrieved {len(ava_traj_files)} trajectories")
    logger.info("parsing ...")
    color_images, actions,states,joints = [], [], [],[]
    for t in tqdm.tqdm(ava_traj_files, desc="Parsing trajectories"):
        _color_images = []
        _pos_states = []
        _joint_states=[]
        try:
            with gzip.open(t, "rb") as f: # type: BinaryIO
                data = pickle.load(f)
        except:
            logger.info(f"error file: {t}")
            continue
        # for step in range(len(data)):
        #     if data[step]["state"][6] != data[step]["joint"][6]:
        #         print(f"time step {step}")
        
        for step in range(len(data)):
            image_list=[]
            for one_name in image_name:
                if lz4_flag:
                    # print("Image", d_camera)
                    one_image = Image.open(BytesIO(base64.b64decode(data[step]['rgb'][one_name])))
                    one_image = one_image.resize((640, 480))
                    one_image = np.array(one_image)
                    # cv2.imwrite("output.jpg", one_image)

                else:
                    one_image = Image.open(BytesIO(base64.b64decode(data[step]['rgb'][one_name])))
                    one_image = one_image.resize((640, 480))
                    one_image = np.array(one_image)
                    # one_image=np.frombuffer(data[step]['rgb'][one_name], dtype=np.uint8).reshape(480, 640, 3)
                image_list.append(one_image)
            image=np.stack(image_list, axis=0)
            pos = data[step]['state']
            pos=anti_extend_end_effector(pos)
            _pos_states.append(pos)
            _color_images.append(image)
            _joint_states.append(np.array(data[step]['joint']))
        _pos_states = np.stack(_pos_states, axis=0)
        _joint_states = np.stack(_joint_states, axis=0)
        if filter:
            _pos_states=adaptive_kalman_filter(_pos_states,filter_dims=[0,1,2,3,4])
            _joint_states=adaptive_kalman_filter(_joint_states)
        # then compute delta
        _actions: np.ndarray = (_pos_states[1:] - _pos_states[:-1]) #求解delta_pose，帧数相比原始数据会少一帧 
        _states: np.ndarray = _pos_states[:-1] # 删除最后一帧
        _joints: np.ndarray = _joint_states[:-1]
        _color_images = np.stack(_color_images[:-1], axis=0)
        assert _actions.shape[0] == _color_images.shape[0], (
            _actions.shape,
            _color_images.shape,
        )
        color_images.append(_color_images)
        actions.append(_actions)
        states.append(_states)
        joints.append(_joints)
    # then concate them all
    return color_images,actions,states,joints

def load_trajectories_from_local_0701_libero_type(dir_path: str,image_name=['agentview_image', 'eye_in_hand_rgb'],lz4_flag=False,filter=False) -> Dict[str, np.ndarray]:
    
    all_color_images, all_actions, all_states, all_joints = [], [], [],[]    
    
    with h5py.File(dir_path, 'r') as f:
        demo_keys = list(f['data'].keys())  # 所有 demo 名称，如 demo_0, demo_1, ...
        print(f"Total demos: {len(demo_keys)}")
        
        for i, demo_id in enumerate(demo_keys):
            actions = f[f'data/{demo_id}/actions'][:]
            joints = f[f'data/{demo_id}/obs/joint_states'][:]
            ee_states = f[f'data/{demo_id}/obs/ee_states'][:]
            agentview_rgbs = (f[f'data/{demo_id}/obs/agentview_rgb'][:])[:, ::-1, :, :]
            eye_in_hand_rgbs = (f[f'data/{demo_id}/obs/eye_in_hand_rgb'][:])[:, ::-1, :, :]
            gripper_states = f[f'data/{demo_id}/obs/gripper_states'][:]  # shape: [T, 2]
            states = np.concatenate([ee_states, gripper_states], axis=1)
            images = np.stack([agentview_rgbs, eye_in_hand_rgbs], axis=0)
            images = np.transpose(images, (1, 0, 2, 3, 4))  # 轴顺序：n, 2, 128, 128, 3
            all_color_images.append(images)    
            all_actions.append(actions)
            all_states.append(states)
            all_joints.append(joints)

    
    return all_color_images, all_actions, all_states, all_joints

def load_trajectories_from_local_0319_6f_4split_type(dir_path: str,image_name=['camera_right_front_rgb','camera_front_rgb','camera_gripper_rgb'],split=False) -> Dict[str, np.ndarray]:
    ava_traj_files = []
    for f_name in os.listdir(dir_path):
        if f_name.endswith(".pkl"):
            ava_traj_files.append(osp.join(dir_path, f_name))
    logger.success(f"retrieved {len(ava_traj_files)} trajectories")
    logger.info("parsing ...")
    color_images, actions,states,joints = [], [], [],[]
    for t in tqdm.tqdm(ava_traj_files, desc="Parsing trajectories"):
        _color_images = []
        _pos_states = []
        _joint_states=[]
        chrunk_all=[]
        chrunk_data=[]
        delta=200
        start_flag=0
        chrunk_num=0
        try:
            with open(t, "rb") as f:
                data = pickle.load(f)
        except:
            logger.info(f"error file: {t}")
            continue
        # Simon
        for d_arm,d_joint,d_camera in zip(data['endpose_state'],data['joint_value_state'],data['camera']):
            image_list=[]
            for one_name in image_name:
                one_image=np.frombuffer(d_camera[one_name], dtype=np.uint8).reshape(480, 640, 3)
                image_list.append(one_image)
            image=np.stack(image_list, axis=0)
            pos = d_arm
            chrunk_data.append({'endpose_state':pos,
                    'camera':d_camera,
                    'joint_value_state':d_joint})
            start_flag+=1
            if start_flag>delta and pos[6]>50000 and pos[2]>400000 and pos[1]<50000:
                start_flag=0
                chrunk_data=[]
                chrunk_num+=1
                chrunk_all.append(chrunk_data)

            _pos_states.append(pos)
            _color_images.append(image)
            _joint_states.append(d_joint)
        chrunk_all.append(chrunk_data)
        _pos_states = np.stack(_pos_states, axis=0)
        _joint_states = np.stack(_joint_states, axis=0)
        # then compute delta
        _actions: np.ndarray = (_pos_states[1:] - _pos_states[:-1]) 
        _states: np.ndarray = _pos_states[:-1]
        _joints: np.ndarray = _joint_states[:-1]
        _color_images = np.stack(_color_images[:-1], axis=0)
        assert _actions.shape[0] == _color_images.shape[0], (
            _actions.shape,
            _color_images.shape,
        )
        color_images.append(_color_images)
        actions.append(_actions)
        states.append(_states)
        joints.append(_joints)
    # then concate them all
    return color_images,actions,states,joints


def load_trajectories_from_local_aloha_zty(dir_path: str,arm_select:str,image_name=['left','mid','right']) -> Dict[str, np.ndarray]:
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
        for one_data in data:
            if arm_select=='all':
                d_arm=[one_data['left_pose'].reshape(-1),
                       one_data['right_pose'].reshape(-1)]
            else:
                if arm_select=='left':
                    d_arm=one_data['left_pose']
                else:
                    d_arm=one_data['right_pose']
                d_arm=d_arm.reshape(-1)
            d_camera=one_data['image']
            image_list=[]
            for one_name in image_name:
                one_image=np.frombuffer(d_camera[one_name], dtype=np.uint8).reshape(240, 320, 3)
                image_list.append(one_image)
            image=np.stack(image_list, axis=0)
            pos = d_arm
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
    elif isinstance(obj, tf.Tensor):
        return obj.numpy().tolist()
    else:
        return obj




if __name__ == "__main__":
    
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
    lz4_flag=False
    filter_flag=False


    # dataset_name='libero'

    # Replace your own data path
    path='/path/to/Code/train_data/Replay_06262045_2_LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket_demo.hdf5'
    # Processed data path
    output_path='/path/to/Code/train_data/InternVL_Swift_Data/0701_libero_10_LIVING_ROOM_SCENE2'
    string_instruction='put both the alphabet soup and the tomato sauce in the basket.'
    f6_trojectory=False
    libero = True
    zm_trojectory=False
    image_num=3
    lz4_flag=False


    save_path=os.path.join(output_path,'vlm_10hz_libero_10_LIVING_ROOM_SCENE2.json')
    if image_clip448: # image_clip448 = False 
        save_path=os.path.join(output_path,'v2_query_response_value_action_reward_images448.json')   
    image_keys="pixel_values"

    os.makedirs(os.path.join(output_path,'images'),exist_ok=True) # 创建文件夹



    if zm_trojectory:
        color_images,actions,states=load_trajectories_from_local_zm_type(path,image_name=['camera_front_rgb','camera_right_front_rgb'])
    elif aloha_zty_trojectory:
        color_images,actions,states=load_trajectories_from_local_aloha_zty(path,arm_select=arm_select,image_name=image_name)
    elif libero:
        color_images,actions,states,joints=load_trajectories_from_local_0701_libero_type(path,image_name=['agentview_image', 'eye_in_hand_rgb'],lz4_flag=lz4_flag,filter=filter_flag)
    elif f6_split_trojectory:
        color_images,actions,states,joints=load_trajectories_from_local_0319_6f_4split_type(path)
    else:
        if image_num>=3:
            color_images,actions,states=load_trajectories_from_local_zq_multi(path,image_num=image_num)
        else:
            color_images,actions,states=load_trajectories_from_local_zq(path,image_num=image_num)

    new_dataset=[]
    for trajectory_id in tqdm.tqdm(range(len(actions))):
        color_images_t=color_images[trajectory_id]
        actions_t=actions[trajectory_id]
        states_t=states[trajectory_id]
        joints_t=joints[trajectory_id]

        if reverse_trajectory:
            color_images_t=color_images_t[::-1]
            actions_t=actions_t[::-1]
            states_t=states_t[::-1]
        step_num=len(actions_t)
        for step_id in range(len(actions_t)):
            step_image=color_images_t[step_id]
            step_action=actions_t[step_id]
            step_state=states_t[step_id]
            step_joint=joints_t[step_id]
            value=int(step_id/step_num*10)#0~9
            up_value=999-int(step_num-step_id)
            down_value=int(step_num-step_id)
            if type(step_image) is list:
                pass
            else:
                if image_num>=3:
                    pass
                else:
                    step_image = np.split(step_image, image_num, axis=1)
                # step_image=[step_image]
            if lz4_flag:
                images=[Image.fromarray(images_one) for images_one in step_image]
                # images=[images_one for images_one in step_image]
            else:
                images=[Image.fromarray(images_one) for images_one in step_image]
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
                "joint":step_joint.tolist(),
                "reward":None,
                "images": [first_image_path,image_path]
                }
                new_dataset.append(new_one)
                if os.path.exists(image_path):
                    print(f'Skip:{image_path}')
                    pass
                else:
                    images[view_id].save(image_path)
                    # print(image_path)
            
            # print(f'Instruction:{string_instruction}')
            # print(f'image_num:{len(images)}')
            # print(f'action:{list_action}')
            # print(f'reward:{list_reward}')
        print(f'Instruction:{string_instruction}')
        # print(f'image_num:{len(images_0)}')
        # print(f'action:{actions}')
        # display.Image(as_gif(images_0))
        if (trajectory_id+1)%5000==0:
            with open(save_path, 'w', encoding='utf-8') as file:
                json.dump(new_dataset, file, indent=4)
    with open(save_path, 'w', encoding='utf-8') as file:
        json.dump(new_dataset, file, indent=4)
            