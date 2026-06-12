import os
import json
import math
import numpy as np

def norm(x,norm_stat):
    mean = np.array(norm_stat['norm_stats']['observation_state_joint']['mean'])
    std = np.array(norm_stat['norm_stats']['observation_state_joint']['std'])
    return (x - mean) / (std + 1e-6)

def unnorm(x,norm_stat):
    mean = np.array(norm_stat['norm_stats']['observation_state_joint']['mean'])
    std = np.array(norm_stat['norm_stats']['observation_state_joint']['std'])
    return x * (std + 1e-6) + mean


def unnorm_action(x,norm_stat):
    mean = np.array(norm_stat['norm_stats']['action_joint']['mean'])
    std = np.array(norm_stat['norm_stats']['action_joint']['std'])
    return x * (std + 1e-6) + mean

if __name__ == "__main__":
    HDF5_DIR = "/mnt/workspace/lf/test_copy/IC_T/"

    observation_state_joint_list = []

    for item in os.listdir(HDF5_DIR):
        item_path = os.path.join(HDF5_DIR, item)
        episode_json_file = item_path + '/episode.json'

        with open(episode_json_file, 'r', encoding='utf-8') as file:
            data = json.load(file)
            observation_state_joint_list= observation_state_joint_list+data['observation.state_joint']

    num_columns = 14
    num_rows = len(observation_state_joint_list)

    means = []
    stds = []

    for col in range(num_columns):
        # 提取当前列的所有元素
        column_data = [row[col] for row in observation_state_joint_list]

        # 计算均值
        mean = sum(column_data) / num_rows
        means.append(mean)

        # 计算标准差（总体标准差，除以 n）
        variance = sum((x - mean) ** 2 for x in column_data) / num_rows
        std = math.sqrt(variance)
        stds.append(std)

    print(means)
    print(stds)

    stat_dict = {}
    stat_dict['norm_stats'] = {}
    stat_dict['norm_stats']['observation_state_joint']={}
    stat_dict['norm_stats']['observation_state_joint']['mean']=means
    stat_dict['norm_stats']['observation_state_joint']['std']=stds

    with open("norm_stats_T_361.json", "w", encoding="utf-8") as json_file:
        json.dump(stat_dict, json_file, ensure_ascii=False, indent=4)