from starVLA.dataloader.json_vla_dataset import JSONVLADataset

from starVLA.model.qwenVLA.qwenVLA import QwenVLA

from json_compute_norm_stats import norm
from json_compute_norm_stats import unnorm

import json
import numpy as np

import torch

with open("./norm_stats.json", 'r', encoding='utf-8') as file:
    norm_stat = json.load(file)

qwenVLA_config = {}
qwenVLA_config['action_horizon'] = 20
qwenVLA_config['action_dim'] = 14
qwenVLA_config['vlm_path'] = "/mnt/workspace/lf/Qwen2.5-VL-3B-Instruct"
qwenVLA_config['vlm'] = "qwen2.5"
vla = QwenVLA(qwenVLA_config)

checkpoint_dir = "/mnt/workspace/lf/starVLA/results/QwenVLA_delta_lr_2.5e-5_continue/checkpoints/steps_100000_pytorch_model.pt"
checkpoint_dir = "/mnt/workspace/lf/starVLA/results/QwenVLA_delta_lr_2.5e-5_all_continue/checkpoints/steps_95000_pytorch_model.pt"
# checkpoint_dir = "/mnt/workspace/lf/starVLA/results/QwenVLA_delta_lr_2.5e-5/checkpoints/steps_25000_pytorch_model.pt"
model_state_dict = torch.load(checkpoint_dir, map_location="cpu")
vla.load_state_dict(model_state_dict, strict=True)
n# 打印模型参数量
total_params = sum(p.numel() for p in vla.parameters())
trainable_params = sum(p.numel() for p in vla.parameters() if p.requires_grad)
print(f"模型总参数量: {total_params/1e9:.2f}B ({total_params:,})")
print(f"可训练参数量: {trainable_params/1e9:.2f}B ({trainable_params:,})")
print(f"可训练参数占比: {trainable_params/total_params*100:.2f}%")


train_dataset = JSONVLADataset("/mnt/workspace/lf/test_copy/20251107_IC_1/",True,20)

actions, state,image_inputs,instructions = train_dataset[200]

examples =  {
    'action': [actions],
    'state': [state],
    'image': [image_inputs],
    'lang' : [instructions],
}

vla = vla.to("cuda").eval()

pred_actions = vla.predict_action(device='cuda', examples = examples)

np.set_printoptions(
    suppress=True,  # 禁用科学计数法，强制以小数形式显示
    linewidth=np.inf,  # 每行允许的最大字符数（设为无限，避免自动换行）
    precision=6,
)

# print("actions:")
# print(actions)

pred_actions = pred_actions['normalized_actions'][0]

# print("pred_actions:")
# print(pred_actions)

#相对值转eh绝对值
cols = list(range(0, 6)) + list(range(7, 13))  # [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]
pred_actions[:, cols] = pred_actions[:, cols] + state[:, cols]
actions[:, cols] = actions[:, cols] + state[:, cols]

for i in range(len(pred_actions)):
    pred_actions[i] = unnorm(pred_actions[i], norm_stat)

for i in range(len(actions)):
    actions[i] = unnorm(actions[i], norm_stat)

# print("unnormed actions:")
# print(actions)
# print("unnormed pred_actions:")
# print(pred_actions)

diff = pred_actions - actions

print("diff:")
print(diff)

total_abs_sum = np.abs(diff).sum()

print("total_abs_sum:",total_abs_sum)