import tensorflow_datasets as tfds
import os
import json
from PIL import Image
import math
import numpy as np

root_dir = '/path/to/user/zhangshengzhe/tmp'
dest_dir = '/path/to/user/zhangqi/data/libero'
def rlds2json(data_name, token_dict, image_save=False, unnorm=False, _7d=True):
    result_dir = os.path.join(dest_dir, data_name)
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
    image_dir = os.path.join(result_dir, "images")
    if not os.path.exists(image_dir):
        os.makedirs(image_dir)
    # 前置数据读取
    raw_dataset = tfds.load(f'{data_name}_no_noops', data_dir=root_dir, split="train")
    with open(os.path.join(dest_dir, f"{data_name}.json"), "r") as f: scale_config = json.load(f)['norm_stats'][data_name]['action'] # action scale
    # 数据生成
    result, tid = {'root_path':dest_dir, 'data':[]}, 0
    for tid, episode in enumerate(raw_dataset):
        traj_len = len(episode["steps"])
        for sid, step in enumerate(episode["steps"].as_numpy_iterator()):
            # 获得全部数据
            image = step["observation"]["image"]
            wrist_image = step["observation"]["wrist_image"]
            raw_action = step["action"]
            raw_state = step["observation"]["state"]
            raw_joint = step["observation"]["joint_state"]
            task = step["language_instruction"].decode('utf-8')
            # unnormalize action
            if unnorm:
                action = unnormalize_action(raw_action, scale_config)
            else:
                action = raw_action
            # 图片处理
            image_path = f'{data_name}/images/{token_dict[data_name]}{tid}-{sid}-{traj_len}-0.jpg'
            wrist_path = f'{data_name}/images/{token_dict[data_name]}{tid}-{sid}-{traj_len}-1.jpg'
            images = [image_path, wrist_path]
            if image_save:
                img = Image.fromarray(image, mode='RGB')
                img.save(os.path.join(dest_dir, image_path))
                wrist_img = Image.fromarray(wrist_image, mode='RGB')
                wrist_img.save(os.path.join(dest_dir, wrist_path))
            # 数据写入
            result['data'].append({
                'query': task,
                'position_7d': raw_state.tolist() if not _7d else to7d(raw_state.tolist()),
                'action': action.tolist(),
                'joint_position': raw_joint.tolist(),
                'images': images
            })
    print(f'共有{len(result["data"])}条数据，{tid+1}条轨迹！')
    with open(os.path.join(result_dir, 'data-7d.json'), 'w', encoding="utf-8") as f:
        json.dump(result, f, indent=4)

def unnormalize_action(raw_action, scale_config):
    raw_action = np.array(raw_action)
    # copy from openvla
    mask = scale_config.get("mask", np.ones_like(scale_config["q01"], dtype=bool))
    action_high, action_low = np.array(scale_config["q99"]), np.array(scale_config["q01"])
    actions = np.where(
            mask,
            0.5 * (raw_action + 1) * (action_high - action_low) + action_low,
            raw_action,
        )
    return actions

def merge(dataset_name):
    result = None
    for data_name in dataset_name:
        result_dir = os.path.join(dest_dir, data_name)
        with open(os.path.join(result_dir, 'data-7d.json'), 'r', encoding="utf-8") as f:
            data = json.load(f)
        if result is None:
            result = data
        else:
            result['data'].extend(data['data'])
    with open(os.path.join(dest_dir, 'merge-7d.json'), 'w', encoding="utf-8") as f:
        json.dump(result, f, indent=4)

def to7d(state):
    state[-2] = state[-2] - state[-1]
    return state[:7]

if __name__ == '__main__':
    dataset_name = [
        'libero_spatial',
        'libero_goal',
        'libero_object',
        'libero_10',
    ]
    token = {
        'libero_spatial':'s',
        'libero_goal':'g',
        'libero_object':'o',
        'libero_10':'t',
    }
    for dataset in dataset_name:
        rlds2json(dataset, token)
    merge(dataset_name)
