import os
import json
import tqdm
import random
import numpy as np
from PIL import Image
import sys
import math
from collections import OrderedDict
import argparse
from pathlib import Path

sys.path.append(".")
from vlm_data_version import versions


def analyze(output_path, source_path):
    # source_path=os.path.join(output_path,'maniskill_1223.json')
    with open(source_path, "r") as f:
        data_value = json.load(f)
    trajectory_dict = {}
    for one in tqdm.tqdm(data_value):
        if type(one["images"]) is list:
            image_path = one["images"][-1]
        else:
            image_path = one["images"]
        trajectory_id, step_id, step_num, view_id = (
            os.path.basename(image_path).strip(".jpg").split("-")
        )
        trajectory_dict[trajectory_id] = int(step_num)
    # keys=list[trajectory_dict.keys()]
    values = list(trajectory_dict.values())
    t_len = len(values)
    mean_step = np.mean(values)
    std_step = np.std(values)
    print(f"t_len={t_len}")
    print(f"mean_step={mean_step}")
    print(f"std_step={std_step}")
    return t_len, mean_step, std_step


def is_image_black(image_array):
    # Check if all pixel values are 0 (black image)
    return np.all(image_array == 0)


def is_image_almost_black(image_array, threshold=0.80, tolerance=10):
    """
    Check if the RGB image is almost entirely black.

    Parameters:
    image_array (ndarray): The input RGB image array of shape (height, width, 3).
    threshold (float): The fraction of pixels that must be close to black for the image to be considered almost black.
    tolerance (int): The maximum value a pixel can have in each channel to be considered black (0-255 scale).

    Returns:
    bool: True if the image is almost black, False otherwise.
    """
    # Check if all channels are below the tolerance for each pixel
    nearly_black_pixels = np.sum(np.all(image_array <= tolerance, axis=-1))
    total_pixels = image_array.shape[0] * image_array.shape[1]

    # Calculate the fraction of nearly black pixels
    fraction_black = nearly_black_pixels / total_pixels

    # Check if the fraction exceeds the threshold
    return fraction_black >= threshold


def is_image_path_almost_black(image_path):
    try:
        img = Image.open(image_path).convert("RGB")
    except:
        return False
    image_array = np.array(img)
    # Check if all pixel values are 0 (black image)
    return is_image_almost_black(image_array)


def is_image_path_black(image_path):
    try:
        img = Image.open(image_path).convert("RGB")
    except:
        return False
    image_array = np.array(img)
    # Check if all pixel values are 0 (black image)
    return np.all(image_array == 0)


def compare_images(image1_path, image2_path):
    # Load the images
    try:
        img1 = Image.open(image1_path).convert("RGB")
        img2 = Image.open(image2_path).convert("RGB")
    except:
        return -1

    # Resize images to the same size (if they are not already)
    if img1.size != img2.size:
        img2 = img2.resize(img1.size)

    # Convert images to numpy arrays
    img1_array = np.array(img1)
    img2_array = np.array(img2)

    if is_image_almost_black(img1_array) or is_image_almost_black(img2_array):
        return -1

    # Calculate the difference
    difference = np.abs(img1_array - img2_array)

    # Calculate the number of pixels that are different
    num_different_pixels = np.sum(difference > 0)

    # Calculate the total number of pixels
    total_pixels = img1_array.size

    # Calculate the percentage of different pixels
    percentage_difference = (num_different_pixels / total_pixels) * 100

    return percentage_difference


import copy
import pickle



def normalize_angle(angle):
    if abs(angle) > 180:
        return (angle + 180) % 360 - 180
    else:
        return angle

def songling_process(action):
    for i in range(len(action)):
        if i in [0, 1, 2]:
            action[i] = action[i] // 1000
        elif i in [3, 4, 5]:
            action[i] = action[i] // 1000
            action[i] = normalize_angle(action[i])
        elif i == 6:
            pass
        else:
            pass
        
    return action

def joint_process(joint):
    for i in range(len(joint)):
        if i in [0, 1, 2, 3, 4, 5]:
            joint[i] = joint[i] // 1000
        elif i == 6:
            pass
        else:
            pass
        
    return joint

def process_pose(pose):
    return [
        x * 500 if m < 3 else math.degrees(x) if 3 <= m < 6 else x * 2500.0
        for m, x in enumerate(pose)
    ]

def v2_to_vlm_v9_intupvalue_action_20hz(
    action_chunk_files_folder,
    source_path,
    output_path,
    t_len,
    mean_step,
    std_step,
    trajectory_test_num,
    scale_flag=False,
    stand_step_num=50,
    max_score=900,
    predict_value=True,
    view_select=[0],
    multi_view=False,
    ver=9,
    smooth_len=20,
    position_prompt_flag=False,
    shuffle_flag=True,
    del_all_zero_action=False,
    state_output=False,
    cut_out=None,
    joint_output=False,
    enhance_input=False,
    simple=False,
    skip=1,
):

    # source_path = os.path.join(
    #     output_path, "v2_query_response_value_action_reward_images448.json"
    # )
    # if scale_flag:
    #     save_path=os.path.join(output_path,f'vlm_v9_intupvalue_action_{max_score}_step{stand_step_num}.json')
    # else:
    save_path = os.path.join(output_path, f"vlm_v{ver}_intupvalue_action")
    if predict_value:
        save_path = save_path + f"_{max_score}"
        if scale_flag:
            save_path = save_path + f"_step{stand_step_num}"
    if view_select:
        save_path = save_path + "_view" + "-".join([str(x) for x in view_select])
    if multi_view:
        save_path = save_path + f"_imagenum{len(view_select)}"
    if smooth_len:
        save_path = save_path + f"_smoothlen{str(smooth_len)}"
    if position_prompt_flag:
        save_path = save_path + f"_positionprompt"
    if del_all_zero_action:
        save_path = save_path + f"_no0act"
    if state_output:
        save_path = save_path + f"_STATE"
    if cut_out:
        save_path = save_path + f"_cutout-{cut_out}"
    if joint_output:
        save_path = save_path + f"_joint"
    if enhance_input:
        save_path = save_path + f"_enhance"
    if simple:
        save_path = save_path + f"_simple"
    if skip > 1:
        save_path = save_path + f"_skip{skip}"
    if shuffle_flag:
        pass
    else:
        save_path = save_path + f"_noshuffle"
    save_path = save_path + ".jsonl"
    # save_path=os.path.join(output_path,'vlm_v3_query_norm_reg_value_image10000.json')

    random.seed(42)
    random_numbers = random.sample(range(0, t_len), trajectory_test_num)

    # prompt='Please rate the completion of the robot arm that commands "{}". The higher the score, the closer the completion.'

    # position_prompt="The current position state of the robotic arm's end gripper is as follows: {{x: {}cm, y: {}cm, z: {}cm, roll: {}, pitch: {}, yaw: {}, open: {}}}."
    position_prompt = "The current position state of the robotic arm's end gripper is as follows: {{x: {}mm, y: {}mm, z: {}mm, roll: {} degrees, pitch: {} degrees, yaw: {} degrees, gripper state: {}}}."
    # v9 构建prompt
    if predict_value:# True
        print(f"predict_value: {predict_value}")
        prompt = "Based on whether the robot arm's gripper successfully grasps the object and the distance between the robot arm's endpoint and the target position in the image, provide a comprehensive rating, where a higher score indicates better task completion (max score {}). Please rate the completion of the robot arm with gripper follows instruction: {}"
        action_prompt = "What action should the robot take to get better completion of instruction: {}?"
        answer_templet = "completion value:{}\naction: {{x: {}mm, y: {}mm, z: {}mm, roll: {} degrees, pitch: {} degrees, yaw: {} degrees, gripper state: {}}}"
        if simple:
            answer_templet = "completion {}\naction {{{} {} {} {} {} {} {}}}"
    else:
        prompt = "Based on whether the robot arm's gripper successfully grasps the object and the distance between the robot arm's endpoint and the target position in the image."
        action_prompt = "What action should the robot take to get better completion of instruction: {}?"
        no_value_answer = "action: {{x: {}mm, y: {}mm, z: {}mm, roll: {} degrees, pitch: {} degrees, yaw: {} degrees, open: {}}}"
        if simple:
            answer_templet = "action {{{} {} {} {} {} {} {}}}"

    if joint_output: # fasle
        position_prompt = "The current position state of the robotic arm's end gripper is as follows: {{x: {}mm, y: {}mm, z: {}mm, roll: {} degrees, pitch: {} degrees, yaw: {} degrees, open: {}}}, joint state: {}."
        answer_templet = "completion value:{}\naction: {{x: {}mm, y: {}mm, z: {}mm, roll: {} degrees, pitch: {} degrees, yaw: {} degrees, open: {}}} action of joint: {}"
        # answer_templet = "completion value:{}\naction: {{x: {}mm, y: {}mm, z: {}mm, roll: {} degrees, pitch: {} degrees, yaw: {} degrees, open: {}}}"
        prompt = "Based on whether the robot arm's gripper successfully grasps the object and the distance between the robot arm's endpoint and the target position in the image, provide a comprehensive rating, where a higher score indicates better task completion (max score {}). Please rate the completion of the robot arm with gripper follows instruction: {}"
        action_prompt = "What action and joint should the robot take to get better completion of instruction: {}?"
        if simple: # fasle
            position_prompt = "The current position state of the robotic arm's end gripper is as follows: {{x: {}mm, y: {}mm, z: {}mm, roll: {} degrees, pitch: {} degrees, yaw: {} degrees, open: {}}}, joint state: {}."
            answer_templet = "completion {}\naction {{{} {} {} {} {} {} {}}} joint {}"
            prompt = "Based on whether the robot arm's gripper successfully grasps the object and the distance between the robot arm's endpoint and the target position in the image, provide a comprehensive rating, where a higher score indicates better task completion (max score {}). Please rate the completion of the robot arm with gripper follows instruction: {}"
    if simple: # fasle
        action_prompt += " Please do not output units."

    # prompt="Based on whether the robot arm's gripper successfully grasps the object and the distance between the robot arm's endpoint and the target position in the image, provide a comprehensive rating, where a higher score indicates better task completion (max score {}). \nPlease rate the task completion of the robot follows task: {}\nWhat action should the robot take to get better completion of task: {}?"

    with open(source_path, "r") as f:
        data_value = json.load(f)

    if scale_flag:
        step_scale = stand_step_num / mean_step
    else:
        step_scale = 1

    from collections import defaultdict

    trajectory_data = defaultdict(lambda: defaultdict(list))

    for one in tqdm.tqdm(data_value):
        image_path = one["images"][1]
        trajectory_id, step_id, step_num, view_id = (
            os.path.basename(image_path).strip(".jpg").split("-")
        )
        step_id = int(step_id)

        # Append 'one' to the appropriate trajectory and view
        if multi_view:
            if int(view_id) == view_select[0]:
                trajectory_data[trajectory_id][view_id].append((step_id, one))
        else:
            if int(view_id) in view_select:
                trajectory_data[trajectory_id][view_id].append((step_id, one))

    # Sort each list by step_id
    sorted_trajectory_data = {}
    for trajectory_id, views in trajectory_data.items():
        sorted_trajectory_data[trajectory_id] = {}
        for view_id, data_list in views.items():
            sorted_trajectory_data[trajectory_id][view_id] = [
                x[1] for x in sorted(data_list, key=lambda x: x[0])
            ]

    # If you need trajectory_data as a list of lists
    # smooth_len=smooth_len#1209刚改对，之前都不生效一直是5 # 处理夹爪
    trajectory_data_list = []
    for views in sorted_trajectory_data.values():
        for data_list in views.values():
            # 进行动作的smooth 
            for i in range(len(data_list)):
                pose_start = copy.deepcopy(data_list[i]["state"]) # i = 0, ts
                joint_start = copy.deepcopy(data_list[i]["joint"])  # 不除1000，用原数据
                action_chunk_1 = []
                # action_chunk_2 = []
                # target_action=[]
                # for k in range(1, smooth_len): # hardcode - (chunksize = smooth_len - 1)
                for k in range(0, smooth_len): # hardcode - (chunksize = smooth_len)
                    if i + k < len(data_list): # 没懂为啥要这样做平滑
                        joint_end = copy.deepcopy(data_list[i + k]["joint"])
                        pose_end = copy.deepcopy(data_list[i + k]["state"])
                        action_chunk_1.append(data_list[i + k]["action"])   
                
                # delta_pose = [(pose_end[m] - pose_start[m]) for m in range(len(pose_start))]                             
                delta_pose = [(pose_end[m] - pose_start[m]) for m in range(len(pose_start))]
                delta_joint = [(joint_end[m] - joint_start[m]) for m in range(len(joint_start))]

                data_list[i]["raw_joint_start"] = joint_start
                data_list[i]["joint_start"] = [x * 1000 for x in joint_start]
                data_list[i]["raw_pose_start"] = pose_start # 都小于1000
                data_list[i]["pose_start"] = process_pose(pose_start) # 都小于1000    
                                
                data_list[i]["joint_end_1"] = [x * 1000 for x in joint_end]
                data_list[i]["raw_delta_joint_1"] = delta_joint
                data_list[i]["delta_joint_1"] = [x * 1000 for x in delta_joint]
                
                if False:
                    any_over_1000 = any(x > 1000 for x in data_list[i]["pose_start"])
                    if any_over_1000:
                        print("pose_start 中存在大于 1000 的值")      
                              
                data_list[i]["pose_end_1"] = process_pose(pose_end)
                data_list[i]["raw_delta_pose_1"] = delta_pose # 都小于1000
                data_list[i]["delta_pose_1"] = process_pose(delta_pose) 

                # 输出判断结果
                if True: # 都通过检测 
                    # 判断 delta_pose 中是否有元素大于1
                    has_large_pose = any(abs(x) >= 1000 for x in data_list[i]["delta_pose_1"])
                    # 判断 delta_joint 中是否有元素大于1
                    if has_large_pose: # pose 都是小于1的，扩大1000倍
                        print("delta_pose_1 中存在大于1000的元素")

                if False: # delta_joint一直有大于1的数
                    has_large_joint = any(abs(x) >= 1 for x in delta_joint)
                    if has_large_joint:
                        print("delta_joint 中存在大于1000的元素")
                        print(delta_joint)   
                        
                # 输出判断结果
                if False: # 当ck为50时未通过
                    # 判断 delta_pose 中是否有元素大于1
                    has_large_pose = any(abs(x) >= 1 for x in delta_pose)
                    # 判断 delta_joint 中是否有元素大于1
                    if has_large_pose: # pose 都是小于1的，扩大1000倍
                        print("delta_pose_2 中存在大于1000的元素")
                        print(delta_pose)

                if False: 
                    has_large_joint = any(abs(x) >= 1 for x in delta_joint)
                    if has_large_joint:
                        print("delta_joint 中存在大于1000的元素")
                        print(delta_joint)    
                        
                data_list[i]["action_chunk"] = [action_chunk_1]

            trajectory_data_list.append(data_list)

    # 从这里开始改，如何处理数据和形成数据集，上面都是记录源数据集
    evaluation_dataset = []
    ex_dataset = []
    new_dataset = []
    ex_dataset_act = []
    ex_account = 0
    # for one in tqdm.tqdm(data_value[:10000]):
    goal_image_dir = Path('/path/to/liulitao_data/Libero_FoAM/chunksize_full_for_foam_after_clean_h200')
    if 'libero_spatial' in ver: 
        goal_image_dir = os.path.join(goal_image_dir, 'libero_spatial/images')
        c=193
    elif 'libero_goal' in ver: 
        goal_image_dir = os.path.join(goal_image_dir, 'libero_goal/images')
        c=347
    elif 'libero_object' in ver: 
        goal_image_dir = os.path.join(goal_image_dir, 'libero_object/images')
        c = 254
    elif 'libero_10' in ver: 
        goal_image_dir = os.path.join(goal_image_dir, 'libero_10/images')
        c = 505
            
    for one_trajectory_view in tqdm.tqdm(trajectory_data_list):
        trajectory_ex_list = []  # 临时保存这一组 one_trajectory_view 里的 ex_new_one
        for one in one_trajectory_view:
            image_path = one["images"][1]
            # import pdb; pdb.set_trace()
            P = Path(image_path)
            stem = P.stem                  # '262-136-193-0'
            parts = stem.split('-')        # ['262','136','193','0']
            a = int(parts[0]) 
            # parent_dir = path.parent         
            goal_image_agentview_path = os.path.join(goal_image_dir, f'{a}-{c}-goal_image_agentview.jpg')
            goal_image_eye_in_hand_path = os.path.join(goal_image_dir, f'{a}-{c}-goal_image_eye_in_hand.jpg')
            goal_images_path=[goal_image_agentview_path, goal_image_eye_in_hand_path]            
            # import pdb; pdb.set_trace()
            
            delta_joint = copy.deepcopy(one["delta_joint_1"])  
            delta_pose = copy.deepcopy(one["delta_pose_1"])  
            pose_state = copy.deepcopy(one["pose_start"])
            joint_state = copy.deepcopy(one["joint_start"])
            
            if is_image_path_almost_black(image_path): # False 
                continue
            if len(one["query"]) == 0: # False 
                continue
            if type(one["query"]) is list: # False
                new_querys = []
                for query_i in range(len(one["query"])):
                    if len(one["query"][query_i]) == 0:
                        pass
                    else:
                        new_querys.append(one["query"][query_i])
                one["query"] = new_querys

            else:
                one["query"] = [one["query"]] # 进了这个 # 把原本是字符串的 query 转换为一个只包含它自己的单元素列表
            
            for one_query in one["query"]: 
                trajectory_id, step_id, step_num, view_id = (
                    os.path.basename(image_path).strip(".jpg").split("-")
                )
                if multi_view:
                    root_path = os.path.dirname(image_path)
                    image_paths = []
                    for one_view in view_select:
                        one_image = os.path.join(
                            root_path,
                            "{}-{}-{}-{}.jpg".format(
                                trajectory_id, step_id, step_num, one_view
                            ),
                        )
                        image_paths.append(one_image) # 保存第二张图片
                else:
                    image_paths = [image_path]

                step_id = int(step_id)
                step_num = int(step_num)
                response = int(max_score - ((step_num - step_id - 1) * step_scale))
                if skip > 1: # False 
                    if step_id % skip != 0:
                        continue
                if predict_value:
                    one_prompt = prompt.format(max_score, one_query)
                    if position_prompt_flag:
                        if joint_output: # False
                            full_prompt = (
                                one_prompt
                                + "\n"
                                + position_prompt.format(
                                    pose_state[0],
                                    pose_state[1],
                                    pose_state[2],
                                    pose_state[3],
                                    pose_state[4],
                                    pose_state[5],
                                    pose_state[6],
                                    # str(one["joint_start"]),
                                    str(joint_state) # 改
                                )
                                + " "
                                + action_prompt.format(one_query)
                            )
                        else:
                            full_prompt = (
                                one_prompt
                                + "\n"
                                + position_prompt.format(
                                    round(pose_state[0]),
                                    round(pose_state[1]),
                                    round(pose_state[2]),
                                    round(pose_state[3]),
                                    round(pose_state[4]),
                                    round(pose_state[5]),
                                    [round(x) for x in pose_state[6:]],
                                )
                                + " "
                                + action_prompt.format(one_query)
                            )

                    else:
                        full_prompt = (
                            one_prompt + "\n" + action_prompt.format(one_query)
                        )

                    if joint_output:  
                        full_response = answer_templet.format(
                            response,
                            smooth_action[0],
                            smooth_action[1],
                            smooth_action[2],
                            smooth_action[3],
                            smooth_action[4],
                            smooth_action[5],
                            gripper_target_state,
                            # smooth_action[7],
                            # str(one["delta_joint"]) # 改
                            str(joint_action)
                            # str(one["joint_end"]), 
                        )
                    else:
                        if state_output: # False
                            full_response = answer_templet.format(
                                response,
                                state[0] + smooth_action[0],
                                state[1] + smooth_action[1],
                                state[2] + smooth_action[2],
                                state[3] + smooth_action[3],
                                state[4] + smooth_action[4],
                                state[5] + smooth_action[5],
                                gripper_target_state,
                                # smooth_action[7],
                            )
                        else:
                            full_response = answer_templet.format(
                                response,
                                round(delta_pose[0]),
                                round(delta_pose[1]),
                                round(delta_pose[2]),
                                round(delta_pose[3]),
                                round(delta_pose[4]),
                                round(delta_pose[5]),
                                [round(x) for x in delta_pose[6:]],
                                # smooth_action[7],
                            )
                else: # False
                    one_prompt = prompt
                    if position_prompt_flag:
                        full_prompt = (
                            one_prompt
                            + "\n"
                            + position_prompt.format(
                                state[0],
                                state[1],
                                state[2],
                                state[3],
                                state[4],
                                state[5],
                                state[6],
                            )
                            + " "
                            + action_prompt.format(one_query)
                        )
                    else:
                        full_prompt = (
                            one_prompt + "\n" + action_prompt.format(one_query)
                        )
                    if state_output:
                        full_response = no_value_answer.format(
                            state[0] + smooth_action[0],
                            state[1] + smooth_action[1],
                            state[2] + smooth_action[2],
                            state[3] + smooth_action[3],
                            state[4] + smooth_action[4],
                            state[5] + smooth_action[5],
                            smooth_action[7],
                        )
                    else:
                        full_response = no_value_answer.format(smooth_action[0],
                            smooth_action[1],
                            smooth_action[2],
                            smooth_action[3],
                            smooth_action[4],
                            smooth_action[5],
                            smooth_action[7],
                        )

                # new_one = {
                #     "query": full_prompt,
                #     "response": str(full_response),
                #     #  "images": one['images']
                #     "images": image_paths,
                # }
                
                new_one = {
                    "id": ex_account,  # 可以根据需要改成自增ID
                    "image": image_paths,  # 取第一个图片路径
                    "conversations": [
                        {
                            "from": "human",
                            "value": f"<image>\n<image>\n{full_prompt.strip()}"
                        },
                        {
                            "from": "gpt",
                            "value": str(full_response).strip()
                        }
                    ]
                }                
                ex_account += 1
                ex_new_one = {
                    # 公用数据
                    "query": full_prompt,
                    "response": str(full_response),
                    "action_chunk": one["action_chunk"],
                    "raw_joint_start": one["raw_joint_start"],
                    "joint_start": one["joint_start"],
                    "pose_start": one["pose_start"],
                    "raw_pose_start": one["raw_pose_start"],
                    "vlm_pose_query": [round(x) for x in pose_state],
                    "vlm_delta_pose_ans": [round(x) for x in delta_pose],
                    "images": image_paths,
                    "goal_images": goal_images_path,
                    # "task_emb": task_emb,
                    # chunk_1:
                    "joint_end_1": one["joint_end_1"],
                    "raw_delta_joint_1": one["raw_delta_joint_1"],
                    "delta_joint_1": one["delta_joint_1"],
                    "pose_end_1": one["pose_end_1"],
                    "raw_delta_pose_1": one["raw_delta_pose_1"],
                    "delta_pose_1": one["delta_pose_1"],
                    # chunk_2:
                    # "joint_end_2": one["joint_end_2"],
                    # "raw_delta_joint_2": one["raw_delta_joint_2"],
                    # "delta_joint_2": one["delta_joint_2"],
                    # "pose_end_2": one["pose_end_2"],
                    # "raw_delta_pose_2": one["raw_delta_pose_2"],
                    # "delta_pose_2": one["delta_pose_2"],
                }
                # 遍历每张图像，保存一个对应的 pkl 文件（可选：只用第一张）
                for img_path in image_paths:
                    # 替换 images → action_chunk_files
                    pkl_path = img_path.replace("images", f"action_chunk_files_{smooth_len}")
                    # 替换扩展名为 .pkl
                    pkl_path = os.path.splitext(pkl_path)[0] + ".pkl"
                    # 确保目录存在
                    os.makedirs(os.path.dirname(pkl_path), exist_ok=True)
                    # 如果文件已存在，则跳过
                    if os.path.exists(pkl_path):
                        print(f"存在相同文件，跳过保存: {pkl_path}")
                        exit()                    
                    # 保存为 pkl
                    with open(pkl_path, "wb") as f:
                        pickle.dump(ex_new_one, f)


                # print(ex_new_one["joint"])
                # if int(trajectory_id)<trajectory_test_num:
                if int(trajectory_id) in random_numbers:
                    evaluation_dataset.append(new_one)
                    trajectory_ex_list.append(ex_new_one) 
                else:
                    new_dataset.append(new_one)
                    ex_dataset.append(ex_new_one)
                    trajectory_ex_list.append(ex_new_one)  # 加入临时 list
                    
        if len(trajectory_ex_list) > 0:
            ex_dataset_act.append(trajectory_ex_list)
    if shuffle_flag:
        random.shuffle(new_dataset)
    # with open(save_path, "w", encoding="utf-8") as file:
    #     json.dump(new_dataset, file, indent=4)
    with open(save_path, "w", encoding="utf-8") as file:
        for new_id, item in enumerate(new_dataset):
            item["id"] = new_id  # 覆盖原有 id 或新增
            json_line = json.dumps(item)
            file.write(json_line + "\n")
    # with open(save_path, "w", encoding="utf-8") as file:
    #     for item in new_dataset:
    #         json_line = json.dumps(item)
    #         file.write(json_line + "\n")    
    # with open(save_path.strip(".json") + "_ex.pkl", "wb") as file:
    #     pickle.dump(ex_dataset, file)
    # print(f"dataset:{len(new_dataset)}")
    with open(save_path.strip(".jsonl") + "_ex_act.pkl", "wb") as file:
        pickle.dump(ex_dataset_act, file)
    print(f"dataset:{len(ex_dataset_act)}")
    if trajectory_test_num == 0:
        pass
    else:
        with open(
            save_path.strip(".jsonl") + "_evaluation.json", "w", encoding="utf-8"
        ) as file:
            json.dump(evaluation_dataset, file, indent=4)
        print(f"evaluation_dataset:{len(evaluation_dataset)}")
    return_name = os.path.basename(save_path.strip(".json"))
    return new_dataset, return_name


# v2_to_vlm_v3_upvalue()
# v2_to_vlm_v3_downvalue()
# v2_to_vlm_v3_norm_reg_value()
# v2_to_vlm_v3_gama_value()
# v2_to_vlm_v4_gama_value()#回归数据处理
# v2_to_vlm_v4_int_up_value()#分类数据处理
# v2_to_vlm_v4_gama_value_td_n(td_n=2)#td_pair_train回归数据处理
# v2_to_vlm_v5_upvalue_int_td_n(td_n=2)#td_pair_train分类数据处理
# v2_to_vlm_v6_value_between_step(td_n=2)#three_image_train分类数据处理


def id_select(candy_set, ids):
    new_set = []
    for i in ids:
        new_set.append(candy_set[i])
    return new_set

def process_key(key):
    output_path = dataset_dict[key]["output_path"]
    t_len = dataset_dict[key]["t_len"]
    mean_step = dataset_dict[key]["mean_step"]
    std_step = dataset_dict[key]["std_step"]
    trajectory_test_num = dataset_dict[key]["trajectory_test_num"]

    # Uncomment the desired function call
    # v2_to_vlm_v6_value_between_step(2, output_path, t_len, mean_step, std_step, trajectory_test_num, scale_flag=False)
    # v2_to_vlm_v6_gama_value(output_path, t_len, mean_step, std_step, trajectory_test_num, scale_flag=True, stand_step_num=100, gama=0.99)
    # v2_to_vlm_v6_int_up_value(output_path, t_len, mean_step, std_step, trajectory_test_num, scale_flag=True, stand_step_num=100, max_score=900)
    # v2_to_vlm_v7_value_between_step(2, output_path, t_len, mean_step, std_step, trajectory_test_num, scale_flag=False)
    # v2_to_vlm_v8_value_between_step(2, output_path, t_len, mean_step, std_step, trajectory_test_num, scale_flag=False, stand_step_num=100, max_score=900, intvalue_front=False)
    save_name = "vlm_v8_query_responese_between_step_image_scale100_td10.json"
    v2_to_vlm_v8_value_between_step(
        10,
        output_path,
        t_len,
        mean_step,
        std_step,
        trajectory_test_num,
        scale_flag=True,
        stand_step_num=100,
        max_score=900,
        intvalue_front=False,
        save_name=save_name,
    )

if __name__ == "__main__":
    
    # 命令行
    # python /path/to/Code/0703_Libero_ACT_w_vla/vla_sft/data_process/2.0708_process_libero_training_data_multiple_files.py --version 0708_libero_spatial_40len_1s1p_1view_shuffle --output_path /path/to/liulitao_data/Libero_InternVL/chunksize_40_after_clean/libero_spatial --file_name libero_spatial_all_v2_query_response_value_action_reward_images.json
    
    # Parse command-line arguments
    parser = argparse.ArgumentParser()
    # ex. 0708_libero_spatial_40len_1s1p_1view_shuffle
    parser.add_argument("--version", type=str, default='1009_libero_spatial_40len_1s1p_2view_shuffle', 
                        help="LIBERO task suite. Example: libero_spatial") # , required=True
    # ex. /path/to/liulitao_data/Libero_InternVL/chunksize_40/libero_spatial
    parser.add_argument("--output_path", type=str, default='/path/to/liulitao_data/Libero_FoAM/chunksize_full_for_foam_after_clean_h200_with_different_length/libero_spatial',
                        help="Path to directory containing raw HDF5 dataset. Example: ./LIBERO/libero/datasets/libero_spatial")  # , required=True
    # ex. libero_spatial_all_v2_query_response_value_action_reward_images
    parser.add_argument("--file_name", type=str, default='/path/to/liulitao_data/Libero_FoAM/chunksize_full_for_foam_after_clean_h200_with_different_length/libero_spatial/libero_spatial_all_v2_query_response_value_action_reward_images.json', 
                        help="Path to regenerated dataset directory. Example: ./LIBERO/libero/datasets/libero_spatial_no_noops") # , required=True

    
    args = parser.parse_args()
    version = args.version
    output_path = args.output_path
    file_name = args.file_name

    # Start
    dataset_dict = {}
    version_list = [f"{version}"] # change
    # output_path = "/path/to/liulitao_data/Libero_InternVL/chunksize_40/libero_spatial" # change
    action_chunk_files_folder = os.path.join(output_path, f'action_chunk_files_{versions[version_list[0]]["smooth_len"]}')
    os.makedirs(action_chunk_files_folder, exist_ok=True)
    print(f"############# 正在分析数据 ############")
    # file_name = 'libero_spatial_all_v2_query_response_value_action_reward_images.json'# change
    source_path = os.path.join(output_path, file_name)
    t_len, mean_step, std_step = analyze(output_path, source_path)
    print(f"############# 数据分析完成 ############")
    trajectory_test_num = 0  # change 0 代表不保存test_data
    dataset_dict["put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket"] = {
        "output_path": output_path,
        "t_len": t_len,
        "mean_step": mean_step,
        "std_step": std_step,
        "trajectory_test_num": trajectory_test_num,
    }
    songling_keys = ["put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket"]

    # TODO1: 所有本地数据集，step len统一计算,直接不scale就好了
    # TODO2：局部value，双图，llama3.2
    for version in version_list:
        for one_key in songling_keys[0:1]:
            versions[version]["stand_step_num"] = 50 # stand 这个参数的作用是什么
            key = one_key
            # key='stack_cube_BRY_0323'
            # version='20len-4s_vj3'
            # print("dataset_dict", dataset_dict['pick_0327_simon']['output_path'])
            output_path = dataset_dict[key]["output_path"]
            t_len = dataset_dict[key]["t_len"]
            mean_step = dataset_dict[key]["mean_step"]
            std_step = dataset_dict[key]["std_step"]
            trajectory_test_num = dataset_dict[key]["trajectory_test_num"]
            # print(output_path)

            each_data, return_name = v2_to_vlm_v9_intupvalue_action_20hz(
                action_chunk_files_folder,
                source_path,
                output_path,
                t_len,
                mean_step,
                std_step,
                trajectory_test_num,
                ver=version,
                **versions[version],
            )
    print("---------------End process-------------")
    exit()




