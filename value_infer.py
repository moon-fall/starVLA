from starVLA.dataloader.json_value_model_dataset import JSONVLADataset
from starVLA.model.framework.base_framework import baseframework

from json_compute_norm_stats import norm
from json_compute_norm_stats import unnorm

import json
import numpy as np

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
    '/mnt/workspace/lf/starVLA/results/QwenValueModel/checkpoints/steps_10000_pytorch_model.pt',
)

train_dataset = JSONVLADataset("/mnt/workspace/lf/test_copy/IC_T_RL/",False,20,"/mnt/workspace/lf/starVLA/norm_stats_T_361_delta_1.json")

vla = vla.to("cuda").eval()

for data in train_dataset:
    image_inputs,next_image_inputs,instruct,cur_value,cur_reward = data

    pred_value = vla.predict_value(batch_images=[image_inputs], instructions=["打开与黑色t型小件形状对应的蓝色盖子,将手机屏幕放到黑模具上,然后关闭蓝色盖子,将黑色t型小件形状放入对应的凹槽中"])

    print(pred_value['value'][0][0],cur_value)

    np.set_printoptions(
        suppress=True,  # 禁用科学计数法，强制以小数形式显示
        linewidth=np.inf,  # 每行允许的最大字符数（设为无限，避免自动换行）
        precision=6,
    )

    # pred_actions = pred_actions['normalized_actions'][0]

    # print("pred_actions:")
    # print(pred_actions)


    # diff = pred_actions - actions


    # print("diff:")
    # print(diff)

    # total_abs_sum = np.abs(diff).sum()

    # print("total_abs_sum:",total_abs_sum)