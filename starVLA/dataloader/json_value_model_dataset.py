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

import random

np.set_printoptions(
    suppress=True,  # 禁用科学计数法，强制以小数形式显示
    linewidth=np.inf,  # 每行允许的最大字符数（设为无限，避免自动换行）
    precision=3,
)

# 进行数据增强的函数，输入输出都是 PIL Image
def train_transforms_pil(pil_image,angle):
    # 1. 定义增强策略 (保持不变)
    transform = A.Compose([
        #50%的概率进行翻转
        # A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
        # A.ImageCompression(quality_lower=0, quality_upper=0, p=0.1),
        A.Rotate(limit=(angle, angle), p=1),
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
class JSONValueModelDataset(torch.utils.data.Dataset):
    # delta_action: 是否使用相对动作（即动作 - 当前状态），chunk_size: action的时间长度，norm_stats: 归一化统计数据的路径，aug: 是否进行数据增强
    def __init__(self,data_path,delta_action,chunk_size,norm_stats,aug=False):
        HDF5_DIR = data_path
        self.delta_action = delta_action
        self.aug = aug

        self.file_paths = []

        for item in os.listdir(HDF5_DIR):
            item_path = os.path.join(HDF5_DIR, item)
            if os.path.isdir(item_path):
                self.file_paths.append(item_path)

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

    def __len__(self):
        return sum(self.episode_lens)

    def __getitem__(self, idx):
        total = 0
        for folder_idx, episode_len in enumerate(self.episode_lens):
            if total + episode_len > idx:
                # 找到所在文件夹，计算内部序号
                inner_index = idx - total
                return self.parse_json_file(self.file_paths[folder_idx], inner_index, episode_len)
            total += episode_len
        # 若输入序号超出范围（理论上不会进入，因为输入小于总和）
        return (-1, -1)

    # 根据file_path 和 step_id 获取对应的动作、状态、图像输入和指令文本
    # 先计算相对action，再进行归一化
    # 价值模型训练会取前后两帧的数据用来计算td损失
    def parse_json_file(self, file_path,step_id,episode_len):
        if step_id >= episode_len - 1:
            next_step_id = step_id
        else:
            next_step_id = step_id + 1

        cur_reward  = (next_step_id - step_id)/episode_len
        cur_value = step_id / episode_len

        img_filename = f"frame_{step_id:06d}.jpg"
        top_image_path = file_path + '/' + 'top' + '/' + img_filename
        left_image_path = file_path + '/' + 'left' + '/' + img_filename
        right_image_path = file_path + '/' + 'right' + '/' + img_filename


        next_img_filename = f"frame_{next_step_id:06d}.jpg"
        next_top_image_path = file_path + '/' + 'top' + '/' + next_img_filename
        next_left_image_path = file_path + '/' + 'left' + '/' + next_img_filename
        next_right_image_path = file_path + '/' + 'right' + '/' + next_img_filename

        episode_json_file = file_path + '/episode.json'

        with (open(episode_json_file, 'r', encoding='utf-8') as file):
            data = json.load(file)
            
            is_success = data['is_success'] if 'is_success' in data else 1
            instruct = data['instruct']
            done = data['next.done'][step_id]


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

            next_messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": next_top_image_path,
                        },
                        {
                            "type": "image",
                            "image": next_left_image_path,
                        },
                        {
                            "type": "image",
                            "image": next_right_image_path,
                        },
                        {"type": "text", "text": ""},
                    ],
                }
            ]

            #千问原始转换image与video输入流程
            image_inputs, video_inputs = process_vision_info(messages)
            next_image_inputs, next_video_inputs = process_vision_info(next_messages)

            if self.aug:
                random_angle = np.random.uniform(-15, 15)
                for i in range(len(image_inputs)):
                    image_inputs[i] = train_transforms_pil(image_inputs[i], random_angle)
                for i in range(len(next_image_inputs)):
                    next_image_inputs[i] = train_transforms_pil(next_image_inputs[i], random_angle)

            return image_inputs,next_image_inputs,instruct,cur_value,cur_reward,is_success,done
        return None

    def get_episode_len(self, file_path):
        episode_json_file = file_path + '/episode.json'
        with open(episode_json_file, 'r', encoding='utf-8') as file:
            data = json.load(file)
        return len(data['observation.state_joint'])

def my_collate_fn(batch):
    images = [item[0] for item in batch]
    next_images = [item[1] for item in batch]
    lang = [item[2] for item in batch]
    cur_value = [item[3] for item in batch]
    cur_reward = [item[4] for item in batch]
    is_success = [item[5] for item in batch]
    done = [item[6] for item in batch]

    return {
        'image': images,
        'next_image': next_images,
        'lang' : lang,
        'cur_value' : cur_value,
        'cur_reward' : cur_reward,
        'is_success' : is_success,
        'done' : done,
    }


def get_data_loader(cfg):
    train_datasets = []
    print("cfg.datasets.vla_data.data_root_dir:",cfg.datasets.vla_data.data_root_dir)
    for data_dir in cfg.datasets.vla_data.data_root_dir:
        print("data_dir:",data_dir)
        train_dataset = JSONValueModelDataset(data_path=data_dir,delta_action = (cfg.datasets.vla_data.action_type=='delta_qpos'),
                                       chunk_size = cfg.framework.action_model.action_horizon,
                                       norm_stats = cfg.datasets.vla_data.norm_stats,aug = cfg.datasets.vla_data.aug)
        train_datasets.append(train_dataset)
    combined_dataset = ConcatDataset(train_datasets)
    print("len(combined_dataset):",len(combined_dataset))
    loader = torch.utils.data.DataLoader(
        combined_dataset,
        batch_size=cfg.datasets.vla_data.per_device_batch_size, 
        shuffle=True,  # 打乱数据
        num_workers=1,
        collate_fn=my_collate_fn
    )
    return loader

if __name__ == "__main__":

    time1 = time.time()
    train_dataset = JSONValueModelDataset(data_path = "/mnt/workspace/lf/test_copy/IC_T_copy/",delta_action = True,chunk_size = 20,norm_stats = "/mnt/workspace/lf/starVLA/norm_stats_T_361_delta_1.json")
    ts = time.time() - time1
    print("ts:",ts)

    print("len(train_dataset):",len(train_dataset))

    # 2. 创建 DataLoader 实例
    loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=4,  # 每次加载4个样本
        shuffle=True,  # 打乱数据
        num_workers=8,  # 使用8个进程并行加载数据
        collate_fn=my_collate_fn
    )
    time1 = time.time()
    vla_iter = iter(loader)

