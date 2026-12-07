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




def load_trajectories_from_local_0701_libero_type(dir_path: str,image_name=['agentview_image', 'eye_in_hand_rgb'],lz4_flag=False,filter=False) -> Dict[str, np.ndarray]:
    
    all_color_images, all_actions, all_states, all_joints, task_names, all_goal_image_agentview, all_goal_image_eye_in_hand = [], [], [],[], [], [], []   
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
                actions = f[f'data/{demo_id}/actions'][:]
                joints = f[f'data/{demo_id}/obs/joint_states'][:]
                ee_states = f[f'data/{demo_id}/obs/ee_states'][:]
                agentview_rgbs = (f[f'data/{demo_id}/obs/agentview_rgb'][:])[:, ::-1, :, :]
                eye_in_hand_rgbs = (f[f'data/{demo_id}/obs/eye_in_hand_rgb'][:])[:, ::-1, :, :]
                goal_image_agentview_rgb = (f[f'data/{demo_id}/obs/goal_image_agentview'][:])[::-1, :, :]  
                goal_image_eye_in_hand_rgb = (f[f'data/{demo_id}/obs/goal_image_eye_in_hand'][:])[::-1, :, :]  
                # import pdb; pdb.set_trace()
                gripper_states = f[f'data/{demo_id}/obs/gripper_states'][:]  # shape: [T, 2]
                states = np.concatenate([ee_states, gripper_states], axis=1)
                images = np.stack([agentview_rgbs, eye_in_hand_rgbs], axis=0)
                images = np.transpose(images, (1, 0, 2, 3, 4))  # 轴顺序：n, 2, 128, 128, 3
                all_color_images.append(images) 
                all_goal_image_agentview.append(goal_image_agentview_rgb)   
                all_goal_image_eye_in_hand.append(goal_image_eye_in_hand_rgb)   
                
                all_actions.append(actions)
                all_states.append(states)
                all_joints.append(joints)
                # 👇 现在按每一帧 append 一次 task_name
                T = actions.shape[0]  # 每条 demo 的 step 数
                task_names.append([task_name] * T)

    return all_color_images, all_actions, all_states, all_joints, task_names, all_goal_image_agentview, all_goal_image_eye_in_hand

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
    path='/path/to/liulitao_data/Libero/cleaned_data_H200/libero_spatial'
    # Processed data path
    output_path='/path/to/liulitao_data/Libero_FoAM/chunksize_full_for_foam_after_clean_h200_with_different_length/libero_object'
    # string_instruction='put both the alphabet soup and the tomato sauce in the basket.'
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

    save_path=os.path.join(output_path,'libero__all_v2_query_response_value_action_reward_images.json') # change save_path
    if image_clip448: # image_clip448 = False 
        save_path=os.path.join(output_path,'libero_object_all_v2_query_response_value_action_reward_images.json')   # change save_path
    image_keys="pixel_values"

    os.makedirs(os.path.join(output_path,'images'),exist_ok=True) # 创建文件夹

    if libero:
        color_images,actions,states,joints, task_names, all_goal_image_agentview, all_goal_image_eye_in_hand = load_trajectories_from_local_0701_libero_type(path,image_name=['agentview_image', 'eye_in_hand_rgb'],lz4_flag=lz4_flag,filter=filter_flag)

    new_dataset=[]
    for trajectory_id in tqdm.tqdm(range(len(actions))):
        color_images_t=color_images[trajectory_id]
        actions_t=actions[trajectory_id]
        states_t=states[trajectory_id]
        joints_t=joints[trajectory_id]
        task_t = task_names[trajectory_id]
        string_instruction = task_t[0]
        
        goal_image_agentview = all_goal_image_agentview[trajectory_id]
        goal_image_eye_in_hand=all_goal_image_eye_in_hand[trajectory_id]

        if reverse_trajectory:
            color_images_t=color_images_t[::-1]
            actions_t=actions_t[::-1]
            states_t=states_t[::-1]
        step_num=len(actions_t)
        # 这里保存goal image，一个trajtory保存两张，agentview和hand in eye
        goal_image_agentview_path = os.path.join(output_path,'images',f'{trajectory_id}-{step_num}-goal_image_agentview.jpg')
        goal_image_eye_in_hand_path = os.path.join(output_path,'images',f'{trajectory_id}-{step_num}-goal_image_eye_in_hand.jpg')
        Image.fromarray(goal_image_agentview).save(goal_image_agentview_path)
        Image.fromarray(goal_image_eye_in_hand).save(goal_image_eye_in_hand_path)
        # goal_image_agentview.save(goal_image_agentview_path)
        # goal_image_eye_in_hand.save(goal_image_eye_in_hand_path)
        
        for step_id in range(len(actions_t)):
            step_image=color_images_t[step_id]
            step_action=actions_t[step_id]
            step_task = task_t[step_id]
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
                new_one={"query":step_task,
                "response":value,
                "value":up_value,
                "down_value":down_value,
                "action":step_action.tolist(),
                "state":step_state.tolist(),
                "joint":step_joint.tolist(),
                "reward":None,
                "images": [first_image_path,image_path],
                "goal_images": [goal_image_agentview_path, goal_image_eye_in_hand_path]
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
        
            