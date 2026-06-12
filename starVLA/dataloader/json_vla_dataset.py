import os
import fnmatch
import json
import time
import yaml
import cv2
import numpy as np
import torch
import random

from qwen_vl_utils.vision_process import process_vision_info
from torch.utils.data import DataLoader
from transformers import  AutoProcessor
from torch.utils.data import ConcatDataset
import albumentations as A
from PIL import Image

np.set_printoptions(
    suppress=True,  # 禁用科学计数法，强制以小数形式显示
    linewidth=np.inf,  # 每行允许的最大字符数（设为无限，避免自动换行）
    precision=3,
)

# 进行数据增强的函数，输入输出都是 PIL Image
def train_transforms_pil(pil_image):
    # 1. 定义增强策略 (保持不变)
    transform = A.Compose([
        A.RandomResizedCrop(
            size=(476,644), # 这里填入你期望的输出分辨率，例如 (height, width)
            scale=(0.95, 1.0), 
            ratio=(1.0, 1.0), 
            p=0.5
        ),
        A.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.2, hue=0.1, p=0.5),
        A.Rotate(limit=5, p=0.5),
    ])

    # 2. 【关键步骤】将 PIL Image 转换为 NumPy 数组
    # PIL 默认就是 RGB，不需要像 OpenCV 那样做 BGR2RGB
    image_np = np.array(pil_image)

    # 3. 执行增强
    augmented = transform(image=image_np)["image"]

    # 4. 【可选】将 NumPy 数组转回 PIL Image
    augmented_pil = Image.fromarray(augmented)
    return augmented_pil

# 这个 Dataset 类负责加载 JSON 数据并进行预处理
class JSONVLADataset(torch.utils.data.Dataset):
    # delta_action: 是否使用相对动作（即动作 - 当前状态），chunk_size: action的时间长度，norm_stats: 归一化统计数据的路径，aug: 是否进行数据增强，reward_version: 使用哪个版本的reward，rl: 是否是强化学习场景
    def __init__(self,data_path,delta_action,chunk_size,norm_stats,aug=False,reward_version = None,rl = True):
        HDF5_DIR = data_path
        self.delta_action = delta_action

        self.file_paths = []
        self.aug = aug
        self.reward_version = reward_version
        self.rl = rl

        for item in os.listdir(HDF5_DIR):
            item_path = os.path.join(HDF5_DIR, item)
            if os.path.isdir(item_path):
                self.file_paths.append(item_path)

        # Load the config
        self.CHUNK_SIZE = chunk_size
        self.STATE_DIM = 14

        # Get each episode's len
        self.episode_lens = []
        for file_path in self.file_paths:
            length = self.get_episode_len(file_path)
            self.episode_lens.append(length)

        print("episode_lens:",self.episode_lens)

        with open(norm_stats, 'r', encoding='utf-8') as file:
            self.norm_stat = json.load(file)
        print("self.norm_stat:",self.norm_stat)

    def __len__(self):
        return sum(self.episode_lens)

    def __getitem__(self, idx):
        total = 0
        for folder_idx, count in enumerate(self.episode_lens):
            if total + count > idx:
                # 找到所在文件夹，计算内部序号
                inner_index = idx - total
                #print("folder_idx,self.file_paths[folder_idx],inner_index:",folder_idx,self.file_paths[folder_idx],inner_index)
                return self.parse_json_file(self.file_paths[folder_idx], inner_index)
            total += count
        # 若输入序号超出范围（理论上不会进入，因为输入小于总和）
        return (-1, -1)
    

    # 根据file_path 和 step_id 获取对应的动作、状态、图像输入和指令文本
    # 先计算相对action，再进行归一化，最后进行数据增强（如果aug=True）
    def parse_json_file(self, file_path,step_id):
        img_filename = f"frame_{step_id:06d}.jpg"
        top_image_path = file_path + '/' + 'top' + '/' + img_filename
        left_image_path = file_path + '/' + 'left' + '/' + img_filename
        right_image_path = file_path + '/' + 'right' + '/' + img_filename

        episode_json_file = file_path + '/episode.json'
        # print("data:",file_path,step_id)

        with (open(episode_json_file, 'r', encoding='utf-8') as file):
            data = json.load(file)

            instruct = data['instruct']

            reward = None
            # 如果是强化学习场景，根据reward_version获取对应的reward
            # 优先级：reward_version > rewards > 无reward
            # sft数据使用"rewards"字段,强化学习数据使用reward_version字段为a价值模型推理计算得到的reward
            if self.rl:
                if self.reward_version in data:
                    rewards = data[self.reward_version]
                    reward = rewards[step_id]
                    print(episode_json_file,self.reward_version,reward)
                elif 'rewards' in data:
                    rewards = data['rewards']
                    reward = rewards[step_id]
                    print(episode_json_file,'rewards',reward)
                else:
                    print(episode_json_file,'no reward')

            qpos = data['observation.state_joint']

            num_steps = len(qpos)
            data['observation.state_joint'].append(data['observation.state_joint'][num_steps-1].copy())
            target_qpos = data['observation.state_joint'][step_id+1:step_id + self.CHUNK_SIZE+1]

            qpos = np.array(qpos)
            target_qpos = np.array(target_qpos)

            state = qpos[step_id:step_id + 1]
            actions = target_qpos

            if actions.shape[0] < self.CHUNK_SIZE:
                # Pad the actions using the last action
                actions = np.concatenate([
                    actions,
                    np.tile(actions[-1:], (self.CHUNK_SIZE - actions.shape[0], 1))
                ], axis=0)
            
            # 计算相对action
            if self.delta_action:
                cols = list(range(0, 6)) + list(range(7, 13))  # [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]
                actions[:, cols] = actions[:, cols] - state[:, cols]

            for i in range(len(state)):
                for j in range(14):
                    state[i][j] = (state[i][j] - self.norm_stat['norm_stats']['observation_state_joint']['mean'][j]) / (self.norm_stat['norm_stats']['observation_state_joint']['std'][j] + 1e-6)

            for i in range(len(actions)):
                for j in range(14):
                    actions[i][j] = (actions[i][j] - self.norm_stat['norm_stats']['action_joint']['mean'][j]) / (self.norm_stat['norm_stats']['action_joint']['std'][j] + 1e-6)

            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": top_image_path,
                        },
                        {
                            "type": "image",
                            "image": left_image_path,
                        },
                        {
                            "type": "image",
                            "image": right_image_path,
                        },
                        {"type": "text", "text": ""},
                    ],
                }
            ]

            #千问原始转换image与video输入流程
            image_inputs, video_inputs = process_vision_info(messages)

            if self.aug:
                for i in range(len(image_inputs)):
                    image_inputs[i] = train_transforms_pil(image_inputs[i])
            return actions, state,image_inputs,instruct,reward
        return None

    # 根据file_path 获取对应的episode长度（即observation.state_joint的长度）
    def get_episode_len(self, file_path):
        episode_json_file = file_path + '/episode.json'
        with open(episode_json_file, 'r', encoding='utf-8') as file:
            data = json.load(file)
        return len(data['observation.state_joint'])


def my_collate_fn(batch):
    actions = [item[0] for item in batch]  
    state = [item[1] for item in batch]
    images = [item[2] for item in batch]
    lang = [item[3] for item in batch]
    reward = [item[4] for item in batch]

    return {
        'action': actions,
        'state': state,
        'image': images,
        'lang' : lang,
        'reward' : reward,
    }


# 根据配置文件创建 DataLoader 实例，支持多个数据目录的合并加载
def get_data_loader(cfg):
    print("cfg:",cfg)
    train_datasets = []
    for data_dir in cfg.datasets.vla_data.data_root_dir:
        train_dataset = JSONVLADataset(data_path=data_dir,delta_action = (cfg.datasets.vla_data.action_type=='delta_qpos'),
        chunk_size = cfg.framework.action_model.action_horizon,norm_stats = cfg.datasets.vla_data.norm_stats,
        aug = cfg.datasets.vla_data.aug,reward_version = cfg.datasets.vla_data.reward_version,rl = cfg.datasets.vla_data.rl)
        train_datasets.append(train_dataset)
    combined_dataset = ConcatDataset(train_datasets)
    print("cfg.datasets.vla_data.data_root_dir:",cfg.datasets.vla_data.data_root_dir)
    print("len(combined_dataset):",len(combined_dataset))
    loader = torch.utils.data.DataLoader(
        combined_dataset,
        batch_size=cfg.datasets.vla_data.per_device_batch_size,
        shuffle=True,
        num_workers=1,
        collate_fn=my_collate_fn
    )
    return loader

if __name__ == "__main__":

    time1 = time.time()
    train_dataset = JSONVLADataset(data_path = "/mnt/workspace/lf/test_copy/IC_T_copy/",delta_action = True,chunk_size = 20,norm_stats = "/mnt/workspace/lf/starVLA/norm_stats_T_361_delta_1.json")
    ts = time.time() - time1
    print("ts:",ts)

    print("len(train_dataset):",len(train_dataset))

    # 2. 创建 DataLoader 实例
    loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=8,
        collate_fn=my_collate_fn
    )
    time1 = time.time()
    vla_iter = iter(loader)
