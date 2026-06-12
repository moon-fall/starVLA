from starVLA.dataloader.json_vla_dataset import JSONVLADataset

from starVLA.model.qwenVLA.qwenVLA import QwenVLA

from json_compute_norm_stats import norm
from json_compute_norm_stats import unnorm_action

import json
import numpy as np

import torch

with open('./norm_stats_T_361_delta_1.json', 'r', encoding='utf-8') as file:
    norm_stat = json.load(file)

qwenVLA_config = {}
qwenVLA_config['action_horizon'] = 20
qwenVLA_config['action_dim'] = 14
qwenVLA_config['vlm_path'] = '/mnt/workspace/lf/Qwen2.5-VL-3B-Instruct'
qwenVLA_config['vlm'] = 'qwen2.5'
vla = QwenVLA(qwenVLA_config)

total_params = sum(p.numel() for p in vla.parameters())
trainable_params = sum(p.numel() for p in vla.parameters() if p.requires_grad)
print(f'模型总参数量: {total_params/1e9:.2f}B ({total_params:,})')
print(f'可训练参数量: {trainable_params/1e9:.2f}B ({trainable_params:,})')
print(f'可训练参数占比: {trainable_params/total_params*100:.2f}%')

checkpoint_dir = '/mnt/workspace/lf/starVLA/results/QwenVLA_delta_lr_2.5e-5/checkpoints/steps_10000_pytorch_model.pt'
model_state_dict = torch.load(checkpoint_dir, map_location='cpu')
vla.load_state_dict(model_state_dict, strict=True)

train_dataset = JSONVLADataset('/mnt/workspace/lf/test_copy/20251107_IC_1/', delta_action=True, chunk_size=20, norm_stats='/mnt/workspace/lf/starVLA/norm_stats_T_361_delta_1.json')

actions, state, image_inputs, instructions, _ = train_dataset[100]

examples = {
    'action': [actions],
    'state': [state],
    'image': [image_inputs],
    'lang': [instructions],
}

vla = vla.to('cuda').eval()

pred_actions = vla.predict_action(device='cuda', examples=examples)

np.set_printoptions(suppress=True, linewidth=np.inf, precision=6)

pred_actions = pred_actions['normalized_actions'][0]



for i in range(len(pred_actions)):
    pred_actions[i] = unnorm_action(pred_actions[i], norm_stat)

for i in range(len(actions)):
    actions[i] = unnorm_action(actions[i], norm_stat)

diff = pred_actions - actions

print('diff:')
print(diff)

total_abs_sum = np.abs(diff).sum()

print('total_abs_sum:', total_abs_sum)
