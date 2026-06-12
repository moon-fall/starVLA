import os
import json
from collections import Counter
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP

import math

class ScoreBinner:
    def __init__(self, n_buckets=10):
        self.n_buckets = n_buckets
        self.boundaries = [] # 用来存每个桶的切分点 [min, ..., max+]
        self.counts = {} # 用来存每个桶的切分点 [min, ..., max+]

    def fit(self, scores):
        """
        第一步：根据训练数据计算分桶边界 (修改为等宽分箱)
        :param scores: 一个包含所有分数的列表
        """
        if not scores:
            raise ValueError("scores 不能为空")
            
        min_score = min(scores)
        max_score = max(scores)
        
        # 处理所有分数都相同的极端情况
        if min_score == max_score:
            # 如果所有值都一样，我们定义一个极小的区间，或者让所有值都落入第一个桶
            # 这里为了稳健性，设置一个微小的宽度，确保逻辑不报错
            width = 1e-9 
            self.boundaries = [min_score + i * width for i in range(self.n_buckets + 1)]
            # 最后一个边界稍微大一点，确保最大值能落入
            self.boundaries[-1] = max_score + 1e-9
            return

        # 计算每个桶的宽度 (步长)
        width = (max_score - min_score) / self.n_buckets
        
        self.boundaries = []
        for i in range(self.n_buckets + 1):
            boundary = min_score + i * width
            self.boundaries.append(boundary)
            
        # 确保最大值能落入最后一个桶 (浮点数精度问题处理)
        # 等宽分箱中，最后一个边界理论上等于 max_score，但为了配合 < 判断，通常略微放大
        self.boundaries[-1] = max_score + 1e-9 

    def get_bucket_index(self, score):
        """
        第二步：输入 score，输出 bucket index (0-9)
        逻辑保持不变，依然是找第一个大于 score 的边界
        """
        if not self.boundaries:
            raise ValueError("请先调用 fit() 方法计算边界！")
            
        # 线性查找
        for i in range(1, len(self.boundaries)):
            if score < self.boundaries[i]:
                self.counts[i - 1] = self.counts.get(i - 1, 0) + 1
                return i - 1
        
        self.counts[i - 1] = self.counts.get(i - 1, 0) + 1

        # 如果比所有边界都大（理论上不会发生，因为最后一个边界是 max + epsilon）
        self.counts[self.n_buckets - 1] = self.counts.get(self.n_buckets - 1, 0) + 1
        return self.n_buckets - 1


import sys

# value_model = "QwenValueModel_429_all_fail_TD_30_16000"
value_model = sys.argv[1]


file_2_hop_list = {}

score_list = []

min_delta_20_hop_val = 0.0
max_delta_20_hop_val = 0.0

delta_20_hop_counter = Counter()

def count_hops(base_dir):
    # 统计指定目录下所有 episode.json 文件中 delta_20_hop_val 的分布情况
    
    base_path = Path(base_dir)

    file_pattern = "*/episode.json"
    files = list(base_path.glob(file_pattern))
    
    print(f"{base_dir}找到 {len(files)} 个 episode.json 文件，开始统计...")

    global min_delta_20_hop_val
    global max_delta_20_hop_val

    for episode_num in range(1,len(files)+100):
        file_path = base_dir + "/" + str(episode_num) + "/episode.json"
        if not os.path.exists(file_path):
            continue
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            length = len(data['observation.state_joint'])
            last_index = length - 1

            file_2_hop_list[file_path] = []
            for index in range(length):
                next_index = index+20 if index+20<last_index else last_index
                # 四舍五入以避免浮点数精度带来的重复键 (例如保留4位)
                next_val = Decimal(data[value_model+'_value'][next_index]).quantize(Decimal('0.0001'), rounding=ROUND_HALF_UP)
                cur_val = Decimal(data[value_model+'_value'][index]).quantize(Decimal('0.0001'), rounding=ROUND_HALF_UP)
                delta_20_hop_val = next_val - cur_val
                #对价值进行离群值去除,对于当前数据上下限取0.08,-0.05能使价值分布较为平衡
                if delta_20_hop_val>0.08 or delta_20_hop_val<-0.05:
                    print(episode_num,index,delta_20_hop_val,cur_val,next_val)
                else:
                    score_list.append(float(delta_20_hop_val))

                min_delta_20_hop_val = min(min_delta_20_hop_val, delta_20_hop_val)
                max_delta_20_hop_val = max(max_delta_20_hop_val, delta_20_hop_val)
                str_delta_20_hop_val = str(delta_20_hop_val)
                file_2_hop_list[file_path].append(str_delta_20_hop_val)
                delta_20_hop_counter[str_delta_20_hop_val] += 1

            file_2_hop_list[file_path].append(str(0.0))
    print(f"{base_dir}最小的 delta_20_hop_val: {min_delta_20_hop_val}")
    print(f"{base_dir}最大的 delta_20_hop_val: {max_delta_20_hop_val}")
    return delta_20_hop_counter

# --- 执行统计 ---
base_directorys = [
    "/mnt/workspace/lf/test_copy/IC_T_RL_bak",
    "/mnt/workspace/lf/test_copy/IC_T_RL_20250326_2",
    "/mnt/workspace/lf/test_copy/20250413_IC_RL_deduplicate_0.5",
    "/mnt/workspace/lf/test_copy/20250419_IC_RL_deduplicate_0.5/"
]

for base_directory in base_directorys:
    results = count_hops(base_directory)

print("file_2_hop_list.keys():",file_2_hop_list.keys())

scoreBinner = ScoreBinner()
#构建分桶边界
scoreBinner.fit(score_list)

import copy
ori_file_2_hop_list = copy.deepcopy(file_2_hop_list)

for key in file_2_hop_list.keys():
    for i in range(len(file_2_hop_list[key])):
        file_2_hop_list[key][i] =  scoreBinner.get_bucket_index(float(file_2_hop_list[key][i]))

print("file_2_hop_list:",file_2_hop_list.keys())

def update_episode_json(base_dir, data_dict):
    """
    遍历字典，将 rewards 写入对应文件夹下的 episode.json
    """
    success_count = 0
    fail_count = 0
    missing_count = 0

    for file_path, rewards_list in data_dict.items():
        # 构建文件夹路径和文件路径
        # folder_path = os.path.join(base_dir, str(ep_id))
        # file_path = os.path.join(folder_path, "episode.json")

        # 1. 检查文件夹和文件是否存在
        if not os.path.exists(file_path):
            print(f"[警告] 文件不存在: {file_path}")
            missing_count += 1
            continue

        try:
            # 2. 读取现有的 JSON 内容
            with open(file_path, 'r', encoding='utf-8') as f:
                content = json.load(f)

            # 3. 更新数据
            # 如果原本就有 rewards 字段，这里会覆盖它。如果需要保留旧数据，可在此添加判断逻辑。
            content[value_model+'_rewards'] = rewards_list

            content[value_model+'_ori_rewards'] = ori_file_2_hop_list[file_path]

            # 4. 写回文件 (使用 indent=2 保持格式美观)
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(content, f, indent=2, ensure_ascii=False)

            print(f"[成功] 已更新 Episode {file_path}: 写入 {len(rewards_list)} 帧奖励数据。")
            success_count += 1

        except json.JSONDecodeError as e:
            print(f"[错误] JSON 格式解析失败 ({file_path}): {e}")
            fail_count += 1
        except Exception as e:
            print(f"[错误] 处理文件时发生未知错误 ({file_path}): {e}")
            fail_count += 1

    print("\n" + "="*30)
    print(f"处理完成:")
    print(f"  - 成功更新: {success_count}")
    print(f"  - 失败: {fail_count}")
    print(f"  - 文件缺失: {missing_count}")
    print("="*30)

# BASE_DIR = "/mnt/workspace/lf/test_copy/IC_T_RL"

for base_directory in base_directorys:
    update_episode_json(base_directory, file_2_hop_list)

# 打印结果（按 hop 值从小到大排序）
print(f"{'Hop值':<15} | {'出现次数':<10}")
print("-" * 30)
# for val in sorted(results.keys()):
#     print(f"{val:<15} | {results[val]:<10}")

print("-" * 30)
print(f"总计不同 Hop 种类: {len(results)}")

print("scoreBinner.counts:",scoreBinner.counts)