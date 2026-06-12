from starVLA.dataloader.json_vla_dataset import JSONVLADataset
from starVLA.model.framework.base_framework import baseframework

from json_compute_norm_stats import norm
from json_compute_norm_stats import unnorm
from json_compute_norm_stats import unnorm_action

import json
import numpy as np

with open("/mnt/workspace/lf/starVLA/norm_stats_T_361_delta_1.json", 'r', encoding='utf-8') as file:
    norm_stat = json.load(file)

vla = baseframework.from_pretrained(  # TODO should auto detect framework from model path
    # '/mnt/workspace/lf/starVLA/results/QwenPI/checkpoints/steps_9000_pytorch_model.pt',
    # '/mnt/workspace/lf/starVLA/results/QwenOFT/checkpoints/steps_9000_pytorch_model.pt',
    #'/mnt/workspace/lf/starVLA/results_2/QwenPI/checkpoints/steps_18000_pytorch_model.pt',
    # '/mnt/workspace/lf/starVLA/results_2/QwenGR00T/checkpoints/steps_12000_pytorch_model.pt',
    # "/mnt/workspace/lf/starVLA/results/QwenPI/checkpoints/steps_50000_pytorch_model.pt",
    # '/mnt/workspace/lf/starVLA/results/QwenOFT/checkpoints/steps_7000_pytorch_model.pt',
    # '/mnt/workspace/lf/starVLA/results/QwenOFT_1/checkpoints/steps_4000_pytorch_model.pt',
    # '/mnt/workspace/lf/starVLA/results/QwenOFT_state_action/checkpoints/steps_20000_pytorch_model.pt',
    # '/mnt/workspace/lf/starVLA/results/QwenPI_delta/checkpoints/steps_70000_pytorch_model.pt',
    # '/mnt/workspace/lf/starVLA/results/QwenPI_delta_100000_step_continue/checkpoints/steps_100000_pytorch_model.pt',
    # '/mnt/workspace/lf/starVLA/results/QwenOFT_delata/checkpoints/steps_30000_pytorch_model.pt',
    # '/mnt/workspace/lf/starVLA/results/Qwen3GR00T/checkpoints/steps_50000_pytorch_model.pt',
    '/mnt/workspace/lf/starVLA/results/Qwen3GR00T_delta_action/checkpoints/steps_10000_pytorch_model.pt',
)

train_dataset = JSONVLADataset(data_path = "/mnt/workspace/lf/test_copy/20251107_IC_1/",
                               delta_action = True,chunk_size = 20,norm_stats = '/mnt/workspace/lf/starVLA/norm_stats_T_361_delta_1.json')

actions, state, image_inputs, instructions, _ = train_dataset[100]


print("actions:",actions)
print("state:",state)
print("image_inputs:",image_inputs)

vla = vla.to("cuda").eval()

print("vla:",vla)

pred_actions = vla.predict_action(batch_images=[image_inputs], instructions=["打开与黑色t型小件形状对应的蓝色盖子,将手机屏幕放到黑模具上,然后关闭蓝色盖子,将黑色t型小件形状放入对应的凹槽中"], state=[state])

np.set_printoptions(
    suppress=True,  # 禁用科学计数法，强制以小数形式显示
    linewidth=np.inf,  # 每行允许的最大字符数（设为无限，避免自动换行）
    precision=6,
)

# print("actions:")
# print(actions)

pred_actions = pred_actions['normalized_actions'][0]

print("pred_actions:")
print(pred_actions)

#相对值转绝对值
# cols = list(range(0, 6)) + list(range(7, 13))  # [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]
# pred_actions[:, cols] = pred_actions[:, cols] + state[:, cols]
# actions[:, cols] = actions[:, cols] + state[:, cols]

for i in range(len(pred_actions)):
    pred_actions[i] = unnorm_action(pred_actions[i], norm_stat)

for i in range(len(actions)):
    actions[i] = unnorm_action(actions[i], norm_stat)

print("unnormed actions:")
print(actions)
print("unnormed pred_actions:")
print(pred_actions)

diff = pred_actions - actions


print("diff:")
print(diff)

total_abs_sum = np.abs(diff).sum()

print("total_abs_sum:",total_abs_sum)