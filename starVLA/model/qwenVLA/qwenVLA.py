import math
from typing import List

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F  # noqa: N812

import numpy as np

from starVLA.model.qwenVLA.qwenWithExpertModel import QwenWithExpertModel
from starVLA.model.qwenVLA.qwenWithExpertModel_qwen3 import QwenWithExpertModel_qwen3
from transformers import  AutoProcessor
from starVLA.model.qwenVLA.qwen_vl_utils.vision_process import process_vision_info

action_expert_width = 1024


# torch.set_default_device("cuda")

torch.set_printoptions(
    sci_mode=False,
    precision=3,          # 保留4位小数（可选）
    threshold=float('inf'),  # 不省略任何元素
    linewidth=100000,
)

def get_safe_dtype(target_dtype, device_type):
    """Get a safe dtype for the given device type."""
    if device_type == "cpu":
        # CPU doesn't support bfloat16, use float32 instead
        if target_dtype == torch.bfloat16:
            return torch.float32
        if target_dtype == torch.float64:
            return torch.float64
    return target_dtype


def create_sinusoidal_pos_embedding(
    time: torch.tensor, dimension: int, min_period: float, max_period: float, device="cpu"
) -> Tensor:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")

    if time.ndim != 1:
        raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")

    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction

    # Compute the outer product
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def sample_beta(alpha, beta, bsize, device):
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    dist = torch.distributions.Beta(alpha_t, beta_t)
    return dist.sample((bsize,))


def make_att_2d_masks(pad_masks, att_masks):
    """Copied from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` int[B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: int32[B, N] mask that's 1 where previous tokens cannot depend on
        it and 0 where it shares the same attention mask as the previous token.
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)

    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks

class QwenVLA(nn.Module):
    def __init__(self, qwenVLA_config):
        super().__init__()
        self.qwenVLA_config = qwenVLA_config
        if qwenVLA_config["vlm"] == "qwen2.5":
            self.qwenWithExpertModel = QwenWithExpertModel(qwenVLA_config)
        else:
            self.qwenWithExpertModel = QwenWithExpertModel_qwen3(qwenVLA_config)

        # self.action_time_mlp_in = nn.Linear(2 * action_expert_width, action_expert_width).to(dtype=torch.bfloat16, device="cuda")
        # self.action_time_mlp_out = nn.Linear(action_expert_width, action_expert_width).to(dtype=torch.bfloat16, device="cuda")

        print("#################################################")

        self.action_in_proj = nn.Linear(qwenVLA_config['action_dim'], action_expert_width).to(dtype=torch.float32)
        self.action_out_proj = nn.Linear(action_expert_width, qwenVLA_config['action_dim']).to(dtype=torch.float32)
        print("init self.action_in_proj:",self.action_in_proj.weight.dtype)

        self.state_proj = nn.Linear(qwenVLA_config['action_dim'], action_expert_width).to(dtype=torch.float32)
        self.action_time_mlp_in = nn.Linear(2 * action_expert_width, action_expert_width).to(dtype=torch.float32)
        self.action_time_mlp_out = nn.Linear(action_expert_width, action_expert_width).to(dtype=torch.float32)


        self.gradient_checkpointing_enabled = False

        torch.set_float32_matmul_precision("high")

        self.processor = AutoProcessor.from_pretrained(qwenVLA_config["vlm_path"])

    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing for memory optimization."""
        self.gradient_checkpointing_enabled = True
        self.qwenWithExpertModel.qwen_vlm.model.language_model.gradient_checkpointing = True
        self.qwenWithExpertModel.qwen_vlm.model.visual.gradient_checkpointing = True
        self.qwenWithExpertModel.qwen_action_expert.gradient_checkpointing = True

        print("Enabled gradient checkpointing for PI0Pytorch model")

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing_enabled = False
        self.qwenWithExpertModel.qwen_vlm.model.language_model.gradient_checkpointing = False
        self.qwenWithExpertModel.qwen_vlm.model.visual.gradient_checkpointing = False
        self.qwenWithExpertModel.qwen_action_expert.gradient_checkpointing = False

        print("Disabled gradient checkpointing for PI0Pytorch model")

    def is_gradient_checkpointing_enabled(self):
        """Check if gradient checkpointing is enabled."""
        return self.gradient_checkpointing_enabled

    def _apply_checkpoint(self, func, *args, **kwargs):
        """Helper method to apply gradient checkpointing if enabled."""
        if self.gradient_checkpointing_enabled and self.training:
            # print("torch.utils.checkpoint.checkpoint",func)
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

    def _prepare_attention_masks_4d(self, att_2d_masks):
        """Helper method to prepare 4D attention masks for transformer."""
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, -2.3819763e38)

    def sample_noise(self, shape, device):
        return torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            # dtype=torch.bfloat16,
            device=device,
        )

    def sample_time(self, bsize, device):
        time_beta = sample_beta(1.5, 1.0, bsize, device)
        time = time_beta * 0.999 + 0.001
        return time.to(dtype=torch.bfloat16, device=device)

    #将输入图像和文本转化为embedding
    def embed_prefix(self,input_ids,pixel_values,image_grid_thw):
        inputs_embeds = self.qwenWithExpertModel.qwen_vlm.get_input_embeddings()(input_ids)

        image_embeds_list = []
        for i in range(len(pixel_values)):
            image_embeds = self.qwenWithExpertModel.qwen_vlm.get_image_features(pixel_values[i], image_grid_thw[i])
            if isinstance(image_embeds, tuple) and len(image_embeds) == 2 and isinstance(image_embeds[0], tuple):
                image_embeds = image_embeds[0]
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_embeds_list.append(image_embeds)
        image_embeds = torch.stack(image_embeds_list)

        image_mask, _ = self.qwenWithExpertModel.qwen_vlm.model.get_placeholder_mask(
            input_ids = input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
        )
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        att_masks = torch.full(input_ids.shape, fill_value=True, dtype=torch.bool, device=input_ids.device)
        pad_masks = torch.full(input_ids.shape, fill_value=True, dtype=torch.bool, device=input_ids.device)

        return inputs_embeds,pad_masks,att_masks

    def embed_suffix(self, state, noisy_actions, timestep):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        if self.state_proj.weight.dtype == torch.float32:
            state = state.to(torch.float32)

        # Embed state
        def state_proj_func(state): 
            return self.state_proj(state)

        state_emb = self._apply_checkpoint(state_proj_func, state)

        embs.append(state_emb[:, None, :])
        bsize = state_emb.shape[0]
        device = state_emb.device

        state_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)

        # Set attention masks so that image and language inputs do not attend to state or actions
        att_masks += [1]

        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
        )
        time_emb = time_emb.type(dtype=timestep.dtype)

        # Fuse timestep + action information using an MLP
        def action_proj_func(noisy_actions):
            return self.action_in_proj(noisy_actions)

        action_emb = self._apply_checkpoint(action_proj_func, noisy_actions)

        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)

        # Apply MLP layers
        def mlp_func(action_time_emb):
            x = self.action_time_mlp_in(action_time_emb)
            x = F.silu(x)  # swish == silu
            return self.action_time_mlp_out(x)

        action_time_emb = self._apply_checkpoint(mlp_func, action_time_emb)
        adarms_cond = None


        # Add to input tokens
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=timestep.device)
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] + ([0] * (self.qwenVLA_config['action_horizon'] - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks, adarms_cond
    
    def process_qwen_input(self, examples: List[dict] = None):
        batch_images = examples["image"]
        instructions = examples["lang"]
        actions = examples["action"]
        state = examples["state"]

        batch_size = len(instructions)

        messages = []
        for imgs, instruction in zip(batch_images, instructions):
            content = [{"type": "image", "image": img} for img in imgs]
            # prompt = instruction
            prompt = "黑色t型件放到蓝色模具上"

            content.append({"type": "text", "text": prompt})
            msg = [{"role": "user", "content": content}]
            messages.append(msg)

        # Prepare text prompts using processor
        # default process is json --> message --> texts --> input_ids
        texts = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]

        # image_inputs = list of PIL
        image_inputs, video_inputs = process_vision_info(messages)
        # print("image_inputes:",image_inputs)
        batch_input = self.processor(text=texts, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")

        pixel_length = batch_input["pixel_values"].shape[0]//batch_size
        pixel_dim = batch_input["pixel_values"].shape[1]
        batch_input["pixel_values"] = batch_input["pixel_values"].view(batch_size, pixel_length, pixel_dim)

        image_grid_length = batch_input["image_grid_thw"].shape[0]//batch_size
        image_grid_dim = batch_input["image_grid_thw"].shape[1]
        batch_input["image_grid_thw"] = batch_input["image_grid_thw"].view(batch_size, image_grid_length, image_grid_dim)

        return batch_input


    def forward(self, examples: List[dict] = None, noise=None, time=None) -> Tensor:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)"""
        # images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=True)

        batch_images = examples["image"]
        instructions = examples["lang"]
        actions = examples["action"]
        state = examples["state"]

        actions = torch.tensor(
            np.array(actions), device=self.action_in_proj.weight.device, dtype=self.action_in_proj.weight.dtype
        )

        state = torch.tensor(
            np.array(state), device=self.state_proj.weight.device, dtype=self.state_proj.weight.dtype
        )
        state = state.squeeze(1)

        vlm_inputs = self.process_qwen_input(examples)

        vlm_inputs["input_ids"] = vlm_inputs["input_ids"].to(next(self.qwenWithExpertModel.parameters()).device)
        vlm_inputs["pixel_values"] = vlm_inputs["pixel_values"].to(next(self.qwenWithExpertModel.parameters()).device)
        vlm_inputs["image_grid_thw"] = vlm_inputs["image_grid_thw"].to(next(self.qwenWithExpertModel.parameters()).device)

        # print("vlm_inputs['input_ids']:",vlm_inputs["input_ids"].shape)
        # print("vlm_inputs['pixel_values']:",vlm_inputs["pixel_values"].shape)
        # print("vlm_inputs['image_grid_thw']:",vlm_inputs["image_grid_thw"].shape)
        # print("actions:",actions.shape)
        # print("state:",state.shape)

        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(vlm_inputs['input_ids'],vlm_inputs['pixel_values'],vlm_inputs['image_grid_thw'])
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, time)

        # print("prefix_embs:", prefix_embs.abs().max().item())
        # print("suffix_embs:", suffix_embs.abs().max().item())

        if torch.isnan(prefix_embs).any():
            print("prefix_embs contains NaN")

        if torch.isnan(suffix_embs).any():
            print("suffix_embs contains NaN")

        # print("self.qwenWithExpertModel.qwen_vlm.language_model.layers[0].self_attn.q_proj.weight.dtype:",self.qwenWithExpertModel.qwen_vlm.language_model.layers[0].self_attn.q_proj.weight.dtype)

        if (
            self.qwenWithExpertModel.qwen_vlm.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        # print("prefix_pad_masks:",prefix_pad_masks)
        # print("prefix_att_masks:",prefix_att_masks)
        # print("suffix_pad_masks:",suffix_pad_masks)
        # print("suffix_att_masks:",suffix_att_masks)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        # print("position_ids.shape:",position_ids.shape)

        def print_mask(matrix):
            int_tensor = matrix.cpu().to(dtype=torch.int).tolist()
            # 逐行打印，每行用 "0101..." 格式输出
            for row in int_tensor:
                print(''.join(map(str, row)))

        # print_mask(att_2d_masks[0])

        # Prepare attention masks
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        # Apply gradient checkpointing if enabled
        def forward_func(prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond):
            (_, suffix_out), _ = self.qwenWithExpertModel.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
            )
            return suffix_out

        suffix_out = self._apply_checkpoint(
            forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
        )

        suffix_out = suffix_out[:, -self.qwenVLA_config['action_horizon'] :]
        # suffix_out = suffix_out.to(dtype=torch.float32)
        suffix_out = suffix_out.to(dtype=torch.bfloat16)

        # Apply gradient checkpointing to final action projection if enabled
        def action_out_proj_func(suffix_out):
            return self.action_out_proj(suffix_out)

        v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)

        loss = F.mse_loss(u_t, v_t, reduction="none")

        # print("loss.mean():", loss.mean())

        return {"action_loss": loss.mean()}

    @torch.inference_mode()
    def predict_action(self, device, examples, noise=None, num_steps=10) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        vlm_inputs = self.process_qwen_input(examples)

        vlm_inputs["input_ids"] = vlm_inputs["input_ids"].to(next(self.qwenWithExpertModel.parameters()).device)
        vlm_inputs["pixel_values"] = vlm_inputs["pixel_values"].to(next(self.qwenWithExpertModel.parameters()).device)
        vlm_inputs["image_grid_thw"] = vlm_inputs["image_grid_thw"].to(next(self.qwenWithExpertModel.parameters()).device)

        state = examples['state']
        state = torch.tensor(
            np.array(state), device=self.state_proj.weight.device, dtype=self.state_proj.weight.dtype
        )
        state = state.squeeze(1)

        bsize = state.shape[0]
        if noise is None:
            actions_shape = (bsize, self.qwenVLA_config['action_horizon'], self.qwenVLA_config['action_dim'])
            noise = self.sample_noise(actions_shape, device)

        prefix_att_masks = [1] * vlm_inputs['input_ids'].shape[1]

        prefix_embs,prefix_pad_masks,prefix_att_masks = self.embed_prefix(vlm_inputs['input_ids'],vlm_inputs['pixel_values'],vlm_inputs['image_grid_thw'])
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)

        prefix_position_ids = torch.cumsum(vlm_inputs['attention_mask'], dim=1) - 1
        prefix_position_ids = prefix_position_ids.to(device=device)

        # Compute image and language key value cache
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.qwenWithExpertModel.qwen_vlm.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        print("prefix_embs.dtype:", prefix_embs.dtype)

        _, past_key_values = self.qwenWithExpertModel.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        dt = -1.0 / num_steps
        # dt = torch.tensor(dt, dtype=torch.float32, device=device)
        dt = torch.tensor(dt, dtype=torch.bfloat16, device=device)

        x_t = noise
        # time = torch.tensor(1.0, dtype=torch.float32, device=device)
        time = torch.tensor(1.0, dtype=torch.bfloat16, device=device)
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)
            v_t = self.denoise_step(
                state,
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
            )

            # Euler step - use new tensor assignment instead of in-place operation
            x_t = x_t + dt * v_t
            time += dt

        x_t = x_t.to(dtype=torch.float32).detach().cpu().numpy()
        return {"normalized_actions": x_t}

    def denoise_step(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, timestep)

        suffix_embs=suffix_embs.to(dtype=torch.bfloat16)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        # Prepare attention masks
        # full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.qwenWithExpertModel.qwen_vlm.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        outputs_embeds, _ = self.qwenWithExpertModel.forward(
            attention_mask=None,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
        )

        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.qwenVLA_config['action_horizon'] :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        # suffix_out = suffix_out.to(dtype=torch.bfloat16)
        return self.action_out_proj(suffix_out)

if __name__ == "__main__":
    # torch.set_default_dtype(torch.bfloat16)

    vlm_path = "/mnt/workspace/lf/Qwen3-VL-4B-Instruct"

    qwenVLA_config = {}
    qwenVLA_config['action_horizon'] = 20
    qwenVLA_config['action_dim'] = 32
    qwenVLA_config['vlm_path'] = vlm_path
    qwenVLA = QwenVLA(qwenVLA_config)

    qwenVLA = qwenVLA.to('cuda')

    # episode_index = 343
    # frame_index = 223
    episode_index = 216
    frame_index = 198
    # episode_index = 214
    # frame_index = 348
    episode_index = 217
    frame_index = 152

    # episode_index_str = f"{episode_index:06d}"
    episode_index_str = str(episode_index)
    frame_index_str = f"{frame_index:06d}"

    top_image = "/mnt/workspace/lf/test_copy/IC_T_copy/" + episode_index_str + "/top/frame_" + frame_index_str + ".jpg"
    left_image = "/mnt/workspace/lf/test_copy/IC_T_copy/" + episode_index_str + "/left/frame_" + frame_index_str + ".jpg"
    right_image = "/mnt/workspace/lf/test_copy/IC_T_copy/" + episode_index_str + "/right/frame_" + frame_index_str + ".jpg"

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": top_image,
                },
                {
                    "type": "image",
                    "image": left_image,
                },
                {
                    "type": "image",
                    "image": right_image,
                },
                # {"type": "text", "text": "现在有一个长程任务需要完成以下步骤，1）打开中间固定模具的蓝色盖子 2）将看上去为银白色的手机屏幕放到固定模具中 3）关上蓝色盖子 "
                #                          "4）吸起黑色小t型件 5）撕掉黑色小t型件上的蓝色薄膜 6）将黑色小t型件放入到蓝色盖子的凹槽中按压黑色小t型件上部使其和手机屏背面贴附上 "
                #                          "7）打开蓝色盖子 8）取出贴附好黑色小t型件的手机屏幕 请根据当前图像判断当前需要进行哪一个步骤"},
                {"type": "text", "text": "黑色t型件放到蓝色模具上"},
            ],
        }
    ]

    processor = AutoProcessor.from_pretrained(vlm_path)

    import time

    start_time = time.perf_counter()

    

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to('cuda')

    postion = torch.cumsum(inputs['attention_mask'], dim=1) - 1

    position_ids = postion.unsqueeze(1).repeat(4, 1, 1)
    cache_postion = postion.squeeze()

    # print("cache_postion:",cache_postion.shape,cache_postion)
    # print("position_ids:",position_ids.shape,position_ids)

    state = torch.randn(1, 32)

    # print("inputs['input_ids']:",inputs['input_ids'].shape)

    # prefix_embs = qwenVLA.embed_prefix(input_ids=inputs['input_ids'],pixel_values=inputs['pixel_values'],image_grid_thw=inputs['image_grid_thw'])

    # print(prefix_embs)

    actions = torch.randn(1,20, 32)
    print("image_inputs:",image_inputs)


    batch_images = [top_image, left_image, right_image]
    instructions = ["黑色t型件放到蓝色模具上"]

    examples = {}
    examples["image"] = [image_inputs]
    examples["lang"] = instructions
    examples["action"] = [actions]
    examples["state"] = [state]

    res = qwenVLA.predict_action(device = 'cuda',examples = examples)
    # res = qwenVLA(vlm_inputs=inputs, state=state,actions=actions)

    print("res=:",res)

    end_time = time.perf_counter()

    elapsed_time = end_time - start_time

    print(f"目标方法耗时：{elapsed_time:.4f} 秒")

    observation = {}