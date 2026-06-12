from transformers import get_scheduler
import torch.optim as optim
import torch

# 虚拟参数（仅用于构造优化器）
dummy_param = [optim.SGD([torch.tensor(0.0)], lr=1e-4).param_groups[0]["params"][0]]

# 创建优化器（只含一个 dummy 参数）
optimizer = optim.AdamW(dummy_param, lr=2.5e-5)

# 创建调度器
scheduler_specific_kwargs = {'min_lr': 1e-06}

lr_scheduler = get_scheduler(
    name="cosine_with_min_lr",
    optimizer=optimizer,
    num_warmup_steps=5000,
    num_training_steps=100000,
    scheduler_specific_kwargs=scheduler_specific_kwargs,  # minimum learning rate
)

# 打印每一步的学习率
print("Step | Learning Rate")
print("-" * 22)
for step in range(100000):
    lr_scheduler.step()
    if step % 1000 == 0:
        lr = optimizer.param_groups[0]["lr"]
        print(f"{step:4d} | {lr:.8f}")
        