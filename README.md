# 支持强化学习的starVLA

## 项目结构以及主要修改代码

```
starVLA/
├── batch_value_infer_argv.py  # 价值函数推理代码
├── statistics_hop_equal_uniform_folds.py  # 价值函数推理结果计算优势
├── demo              # 推理脚本
├── results           # 训练结果存储目录
└── starVLA           # 主要代码
     ├── config            # 配置
     ├── dataloader        # 数据读取
     |      ├──json_value_model_dataset.py  #价值模型训练json格式数据读取
     |      └──json_vla_dataset.py          #vla模型训练json格式数据读取
     ├── model             # 模型
     |     ├──framework           #模型框架
     |     |       └── QwenValueModel.py    #价值模型
     |     └──modules                #模型组建      
     |         └──  vlm              #vlm
     |               └── QWen3.py    #支持rl的vlm数据处理输入
     └── training          # 训练
            ├──train_starvla_value_model.py     #价值模型训练,复用train_starvla.py代码,仅修改数据读取类,训练返回loss名以及eval代码
            ├──train_starvla_qwenVLA_resume.py   #qwenVLA训练代码,使用概率不大
            ├──train_starvla_resume_optimizer.py #保存优化器并恢复训练代码,使用概率不大
            └──train_starvla.py                 #vla模型训练
```

## 环境安装

```bash
conda create -n starVLA python=3.10 -y
conda activate starVLA

# Install requirements
pip install -r requirements.txt

# Install FlashAttention2
pip install flash-attn --no-build-isolation

# Install starVLA
pip install -e .
```

## 数据准备

将图像按以下目录结构组织：

```
data/
├── 1/         
│   ├── left
│   │    ├── frame_000000.jpg
│   │    ├── frame_000001.jpg
│   │    ├── frame_000002.jpg
│   │    └── ...
│   ├── right
│   │    ├── frame_000000.jpg
│   │    ├── frame_000001.jpg
│   │    ├── frame_000002.jpg
│   │    └── ...
│   ├── top
│   │    ├── frame_000000.jpg
│   │    ├── frame_000001.jpg
│   │    ├── frame_000002.jpg
│   │    └── ...
│   └── episode.json
│
└──  ...
参考目录:
```

# vla
## 训练模型
```bash
sh train_gr00t_qwen3.sh
```

## 推理预测
```bash
python /home/user/LF/starVLA/demo/infer_delta_action.py
```

# 强化学习
## 训练value模型
```bash
sh /mnt/lf/starVLA/train_qwen3_value_model_fail_TD_30.sh
```

## 价值推理预测
```bash
python /mnt/lf/starVLA/batch_value_infer_argv.py aug_385 12000 /mnt/workspace/lf/test_copy/IC_T_RL_bak/
```

## 计算优势值
```bash
python /mnt/lf/starVLA/statistics_hop_equal_uniform_folds.py QwenValueModel_429_all_fail_TD_30_16000
```

## 强化学习vla训练
```bash
sh /mnt/lf/starVLA/train_gr00t_qwen3_rl_equal_all_state_duplicate_from_scratch_505.sh
```

## 强化学习vla推理
```bash
python /home/user/LF/starVLA/demo/infer_delta_action_rl.py
```