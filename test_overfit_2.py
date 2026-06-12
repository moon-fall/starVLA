import os
import json

# 你只需要改这里！改成你的【根文件夹路径】
ROOT_FOLDER = '/mnt/workspace/lf/test_copy/validate/'  # Windows 写法
# ROOT_FOLDER = "/home/your/folder"   # Mac/Linux 写法

# 遍历根文件夹下的所有子文件夹

# value_model_version = "aug_ColorJitter_fix_rotate_385"

# value_model_version = "aug_ColorJitter_fix_rotate_385"
# value_model_version = "429_all_fail_TD_30_aug_mask"
value_model_version = "429_duplicate"

# value_model_version = "385"

# value_model_version = "aug_385"

# value_model_version = "429_all_fail_TD_30"

# value_model_version =  "aug_ColorJitter_385"

checkpoints = ["1"]
# checkpoints = ["2000","4000","6000","8000","10000","12000","14000","16000","18000","20000"]



for checkpoint in checkpoints:
    count = 0
    correct = 0
    for sub_folder in os.listdir(ROOT_FOLDER):
        # if sub_folder == '21':
        #     continue
        sub_folder_path = os.path.join(ROOT_FOLDER, sub_folder)

        # 只处理文件夹，跳过文件
        if not os.path.isdir(sub_folder_path):
            continue

        # 拼接两个 json 文件路径
        episode_path = os.path.join(sub_folder_path, "episode.json")
        result_path = os.path.join(sub_folder_path, "result.json")

        # 读取 episode.json
        try:
            with open(episode_path, "r", encoding="utf-8") as f:
                episode_data = json.load(f)
        except Exception as e:
            print(f"❌ 读取失败 {episode_path}：{e}")
            episode_data = None

        # 读取 result.json
        with open(result_path, "r", encoding="utf-8") as f:
            result_data = json.load(f)
        # print(f"✅ 已读取：{result_path}")

        values = episode_data['QwenValueModel_'+value_model_version+'_'+checkpoint+'_value']
        for i in range(1,len(values)):
            value_diff = values[i] - values[i-1]
            result = result_data[i]['value_delta']
            if value_diff*result >= 0:
                correct += 1
            count += 1


        # ==============================================
        # 在这里写你要对两个json做的处理
        # 比如：
        # print(episode_data)
        # print(result_data)
        # ==============================================

    print("\n🎉 所有子文件夹遍历完成！")
    print(f"{value_model_version} {checkpoint} 正确率: {correct/count}") 