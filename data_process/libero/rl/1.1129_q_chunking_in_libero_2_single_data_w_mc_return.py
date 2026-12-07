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
    hdf5_files = [dir_path]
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
    task_num = 6
    task_suite_name = "10"
    path='/path/to/liulitao_data/Libero/cleaned_data_H200/libero_goal/open_the_middle_drawer_of_the_cabinet_demo.hdf5'
    chunksize = 10
    # Processed data path
    output_path=f'/path/to/liulitao_data/q_chunking_in_libero_goal_single_task/libero_{task_suite_name}_task_{task_num}'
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
        ) = get_action_chunk_trainsition_from_local_0701_libero_type(
            path,
            image_name=['agentview_image', 'eye_in_hand_rgb'],
            lz4_flag=lz4_flag,
            filter=filter_flag
        )

    new_dataset=[]
    # 循环单个traj
    # 最后一步的next observation是怎么取的？
    for trajectory_id in tqdm.tqdm(range(len(all_actions))):
        obs_t=all_observations[trajectory_id]
        actions_t=all_actions[trajectory_id]
        dones_t = all_dones[trajectory_id]
        rewards_raw_t = all_rewards[trajectory_id]
        states_t=all_states[trajectory_id]
        robot_states_t = all_robot_states[trajectory_id]
        task_embs_t = all_task_embs[trajectory_id]
        task_names_t = all_task_names[trajectory_id]


        # === Reward shaping: 0 -> -0.001, 1 保持不变 ===
        # 假设 rewards_raw_t 里只有 0 和 1
        rewards_t = rewards_raw_t.astype(np.float32).copy()

        # 原来为 0 的步长全部改成 -0.001
        zero_mask = (rewards_raw_t == 0)
        rewards_t[zero_mask] = -0.001
        
        # === 先在整条轨迹上计算 Monte Carlo return-to-go: mc_returns_t[t] ===
        gamma = 0.99  # 你可以改成和 config.discount 一样
        T = len(rewards_t)
        mc_returns_t = np.zeros_like(rewards_t, dtype=np.float32)
        G = 0.0
        # 这里 dones_t[t] == 1 表示在 t 终止；终止步仍然拿到自己的 reward
        for t in reversed(range(T)):
            G = rewards_t[t] + gamma * G * (1.0 - dones_t[t])
            mc_returns_t[t] = G        
        
        # import pdb; pdb.set_trace()
        # observation = []
        if reverse_trajectory:
            color_images_t=color_images_t[::-1]
            actions_t=actions_t[::-1]
            states_t=states_t[::-1]
            
        step_num=len(actions_t)
        for step_id in range(len(actions_t)-chunksize+1):
            # 为每个数据初始化空的数据容器
            actions = np.zeros((chunksize, actions_t[1].shape[-1]), dtype=float)
            next_actions = np.zeros((chunksize, actions_t[1].shape[-1]), dtype=float)
            rewards = np.zeros((chunksize), dtype=float)
            terminals = np.zeros((chunksize), dtype=float)
            masks = np.ones((chunksize), dtype=float)
            valid = np.ones((chunksize), dtype=float)
            observations = dict()
            next_observations = dict()
            
            # fill in each of the chunk_length dimensions
            for i in range(chunksize): # sequence_length = 5, 循环五次，获取数据 
                cur_idxs = step_id + i
                if i == 0:
                    rewards[0] = rewards_t[cur_idxs]
                    # masks[0] = 1
                    terminals[0] = dones_t[cur_idxs]                
                else:
                    rewards[i] = rewards_t[cur_idxs]
                    terminals[i] = np.maximum(terminals[i-1], dones_t[cur_idxs]) # 指示当前时间步是否为 episode 的终止点（终止状态 / done）
                    masks[i] = (1.0 - terminals[i])  # mask_t = 1 - done_t，表示这个 step 是否可以继续 bootstrap（没终止就是 1，终止就是 0）。在terminal的时刻，valid=1，mask=0
                    valid[i] = (1.0 - terminals[i - 1]) # valid在离线数据中全是1，online的时候，terminal=1的后一步开始为0      
                
                next_actions[i, :] = actions_t[np.minimum(cur_idxs + 1, len(actions_t) - 1)]           
                actions[i, :] = actions_t[cur_idxs]
                observations[i] = {k: v[cur_idxs] for k, v in obs_t.items()}
                next_observations[i]={k: v[min(cur_idxs + 1, len(actions_t)-1)] for k, v in obs_t.items()}
            
            # 当前 chunk 起点对应的 MC return：mc_returns_t[step_id]
            mc_return_at_t = float(mc_returns_t[step_id])
            # import pdb; pdb.set_trace()
            new_one = dict(
                observations=observations[0],
                next_observations=next_observations[9],
                full_observations=observations,
                full_next_observations=next_observations,
                actions=actions,
                next_actions=next_actions,
                rewards=rewards,
                terminals=terminals,
                masks=masks,
                valid=valid,
                task_embs=task_embs_t[step_id],
                task_name = task_names_t[step_id],
                mc_return=mc_return_at_t,        # <<< 新增字段
            )            
                
            # save_path=os.path.join(output_path,f'rl_transition_in_libero',f'{trajectory_id}-{step_id}-{step_num}.pkl')
            # 保存为 .pkl
            save_path = os.path.join(output_path, f'rl_transition_in_libero', f'{trajectory_id+86}-{step_id}-{step_num}.pkl')
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'wb') as f:
                pickle.dump(new_one, f)

        print(f'Instruction:{task_names_t[0]}')

            