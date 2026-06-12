from typing import List
from tqdm import tqdm
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import time

from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.modules.vlm import get_vlm_model
from starVLA.training.trainer_utils.trainer_tools import resize_images
from starVLA.model.tools import FRAMEWORK_REGISTRY

@FRAMEWORK_REGISTRY.register("QwenValueModel")
class Qwen_Value_Model(baseframework):
    # 1. 继承 baseframework，构建 QwenVL + Value Head 的模型结构。
    def __init__(
        self,
        config: Optional[dict] = None,
        **kwargs,
    ) -> None:
        
        super().__init__()
        self.config = config
        self.qwen_vl_interface = get_vlm_model(config=self.config)
        self.attention_dim = self.qwen_vl_interface.model.config.hidden_size

        self.value_head = nn.Sequential(
            nn.LayerNorm(self.attention_dim),
            nn.Linear(self.attention_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )

    def forward(
        self,
        examples: List[dict] = None,
        **kwargs,
    ) -> Tuple:
        batch_images = examples["image"]
        batch_next_images = examples["next_image"]
        instructions = examples["lang"]
        cur_reward = examples['cur_reward']
        cur_value = examples['cur_value']
        is_success = examples['is_success']
        done = examples['done']

        # Step 1: QWenVL input format
        cur_qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        next_qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_next_images, instructions=instructions)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cur_qwenvl_outputs = self.qwen_vl_interface(
                **cur_qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            cur_last_hidden = cur_qwenvl_outputs.hidden_states[-1]   # [B, L, H]

            if self.config.framework.use_TD:
                with torch.no_grad():
                    next_qwenvl_outputs = self.qwen_vl_interface(
                        **next_qwen_inputs,
                        output_attentions=False,
                        output_hidden_states=True,
                        return_dict=True,
                    )
                    next_last_hidden = next_qwenvl_outputs.hidden_states[-1]   # [B, L, H]

        with torch.autocast("cuda", dtype=torch.float32):
           # 取最后一个 Token 的特征 (通常是生成的最后一个位置)
            last_hidden_state = cur_last_hidden[:, -1, :]
            
            cur_value_tensor = torch.tensor(
                np.array(cur_value), device=last_hidden_state.device, dtype=last_hidden_state.dtype
            )

            v_t = self.value_head(last_hidden_state).squeeze(-1)
            loss_prog = ((v_t - cur_value_tensor) ** 2).mean()

            total_value_loss = loss_prog
            
            if self.config.framework.use_TD:
                with torch.no_grad():
                    next_last_hidden_state = next_last_hidden[:, -1, :]
                    # 映射为标量
                    v_next = self.value_head(next_last_hidden_state).squeeze(-1)

                    #轨迹的最后一步，奖励又is_successe确定 成功是1 失败是-1 否则为0
                    fail_td_cur_reward = [
                        (1 if s else -1) if d else 0 
                        for s, d in zip(is_success, done)
                    ]
                    
                    cur_reward_tensor = torch.tensor(
                        np.array(fail_td_cur_reward), device=last_hidden_state.device, dtype=last_hidden_state.dtype
                    )
                    done = torch.tensor(
                        np.array(done), device=last_hidden_state.device, dtype=last_hidden_state.dtype
                    )
                    #根据DQN等强化学习论文折扣因子设置，未来奖励的权重通常会乘以一个小于1的折扣因子 gamma，以确保算法的收敛性和稳定性。常见的 gamma 值在 0.9 到 0.99 之间，具体取值可以根据任务的性质进行调整。在这里，我们使用 gamma = 0.99 来计算 TD 目标值 y_t。
                    gamma = 0.99

                    y_t = cur_reward_tensor + (1 - done) * gamma * v_next

                loss_td = ((v_t - y_t) ** 2).mean()
                total_value_loss = total_value_loss + loss_td

        return {"total_value_loss": total_value_loss}

    # 价值模型的推理函数，输入是批量的图像和指令，以及可选的奖励和状态信息，输出是预测的价值。这个函数会进行必要的预处理，并调用模型进行前向传播，最终返回一个包含预测价值的字典。
    @torch.inference_mode()
    def predict_value(
        self,
        batch_images: List[List[Image.Image]],  # Batch of PIL Image list as [view1, view2]
        instructions: List[str],
        **kwargs: str,
    ) -> np.ndarray:
        train_obs_image_size = getattr(self.config.datasets.vla_data, "image_size", None)
        if train_obs_image_size:
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)
    
        # QWenVL input format
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            # last_hidden_state: [B, seq_len, H]
            last_hidden = qwenvl_outputs.hidden_states[-1]

        with torch.autocast("cuda", dtype=torch.float32):
            last_hidden_state = last_hidden[:, -1, :]
            pred_value = self.value_head(last_hidden_state)

        value = pred_value.detach().cpu().numpy()
        return {"value": value}