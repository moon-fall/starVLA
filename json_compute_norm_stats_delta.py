import os
import json
import math
import numpy as np
from  starVLA.dataloader.json_vla_dataset import JSONVLADataset

def norm(x,norm_stat):
    mean = np.array(norm_stat['norm_stats']['observation_state_joint']['mean'])
    std = np.array(norm_stat['norm_stats']['observation_state_joint']['std'])
    return (x - mean) / (std + 1e-6)

def unnorm(x,norm_stat):
    mean = np.array(norm_stat['norm_stats']['observation_state_joint']['mean'])
    std = np.array(norm_stat['norm_stats']['observation_state_joint']['std'])
    return x * (std + 1e-6) + mean

if __name__ == "__main__":
    HDF5_DIR = "/mnt/workspace/lf/test_copy/IC_T_copy/"
    output_json_file = "norm_stats_T_361_delta_1.json"

    state_list = []

    action_list = []

    for item in os.listdir(HDF5_DIR):
        item_path = os.path.join(HDF5_DIR, item)
        episode_json_file = item_path + '/episode.json'

        with open(episode_json_file, 'r', encoding='utf-8') as file:
            data = json.load(file)
            for i in range(len(data['observation.state_joint'])):
                action = np.array(data['observation.state_joint'][i : i + 20])
                state = np.array(data['observation.state_joint'][i])
                # action  = action-state 

                diff_action = action - state
                mask_indices = [6, 13]
                diff_action[:, mask_indices] = action[:, mask_indices]
                action = diff_action

                if len(action) < 20:
                    pad_size = 20 - len(action)
                    # 获取最后一帧的数据，形状保持为 (1, 14)
                    last_frame = action[-1:] 
                    # 将最后一帧重复 pad_size 次
                    padding = np.repeat(last_frame, pad_size, axis=0)
                    # 拼接到原有序列后面
                    action = np.concatenate([action, padding], axis=0)

                state_list.append(state)
                action_list.append(action)


    action_list = np.vstack(action_list)

    print("len(state_list):",len(state_list))
    print("len(action_list):",len(action_list))

    num_columns = 14
    state_num_rows = len(state_list)

    state_means = []
    state_stds = []

    for col in range(num_columns):
        # 提取当前列的所有元素
        column_data = [row[col] for row in state_list]

        # 计算均值
        mean = sum(column_data) / state_num_rows
        state_means.append(mean)

        # 计算标准差（总体标准差，除以 n）
        variance = sum((x - mean) ** 2 for x in column_data) / state_num_rows
        std = math.sqrt(variance)
        state_stds.append(std)

    print("state_means:",state_means)
    print("state_stds:",state_stds)

    action_num_rows = len(action_list)

    action_means = []
    action_stds = []

    for col in range(num_columns):
        # 提取当前列的所有元素
        column_data = [row[col] for row in action_list]

        # 计算均值
        mean = sum(column_data) / action_num_rows
        action_means.append(mean)

        # 计算标准差（总体标准差，除以 n）
        variance = sum((x - mean) ** 2 for x in column_data) / action_num_rows
        std = math.sqrt(variance)
        action_stds.append(std)

    print("action_means:",action_means)
    print("action_stds:",action_stds)

    stat_dict = {}
    stat_dict['norm_stats'] = {}
    stat_dict['norm_stats']['observation_state_joint']={}
    stat_dict['norm_stats']['observation_state_joint']['mean']=state_means
    stat_dict['norm_stats']['observation_state_joint']['std']=state_stds

    stat_dict['norm_stats']['action_joint']={}
    stat_dict['norm_stats']['action_joint']['mean']=action_means
    stat_dict['norm_stats']['action_joint']['std']=action_stds

    with open(output_json_file, "w", encoding="utf-8") as json_file:
        json.dump(stat_dict, json_file, ensure_ascii=False, indent=4)