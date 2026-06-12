import os
from qwen_vl_utils.vision_process import process_vision_info

from starVLA.model.framework.base_framework import baseframework

import sys

# value_model_version = "aug_385_no_flip"
value_model_version = sys.argv[1]
# checkpoint = "12000"
checkpoint = sys.argv[2]

# root_path ='/mnt/workspace/lf/test_copy/20250413_IC_RL_deduplicate_0.5/'
root_path = sys.argv[3]

vla = baseframework.from_pretrained(  # TODO should auto detect framework from model path
    # '/mnt/workspace/lf/starVLA/results/QwenValueModel/checkpoints/steps_16000_pytorch_model.pt',
    "./results/QwenValueModel_"+value_model_version+"/checkpoints/"+"steps_"+checkpoint+"_pytorch_model.pt",
)

vla = vla.to("cuda").eval()


for num in range(1,400):
    # 图片文件夹路径
    formatted_num = str(num)
    right_image_folder = root_path+formatted_num+'/right'
    top_image_folder = root_path+formatted_num+'/top'
    left_image_folder = root_path + formatted_num+'/left'

    json_path = root_path+str(num)+'/episode.json'

    if not os.path.exists(json_path):
        print(f"文件不存在: {json_path}")
        continue

    import json

    # 打开并读取 json 文件
    with open(json_path, "r", encoding="utf-8") as f:
        print("json_path:",json_path)
        state_dict = json.load(f)  # 转成 Python 字典/列表

    value_list = []

    for i in range(len(state_dict['observation.state_joint'])):
        img_name = f"frame_{i:06d}.jpg"
        right_image_path = os.path.join(right_image_folder, img_name)
        top_image_path = os.path.join(top_image_folder, img_name)
        left_image_path = os.path.join(left_image_folder, img_name)

        messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": top_image_path,
                        },
                        {
                            "type": "image",
                            "image": left_image_path,
                        },
                        {
                            "type": "image",
                            "image": right_image_path,
                        },
                        {"type": "text", "text": "黑色t型件放到蓝色模具上"},
                    ],
                }
            ]
        
        image_inputs, video_inputs = process_vision_info(messages)

        pred_value = vla.predict_value(batch_images=[image_inputs], instructions=["打开与黑色t型小件形状对应的蓝色盖子,将手机屏幕放到黑模具上,然后关闭蓝色盖子,将黑色t型小件形状放入对应的凹槽中"])

        value_list.append(float(pred_value['value'][0][0]))

    state_dict['QwenValueModel_'+value_model_version+'_'+checkpoint+'_value'] = value_list

    with open(json_path, 'w') as f:
        json.dump(state_dict, f, indent=4,ensure_ascii=False)
        print(f"Processed: {json_path}")