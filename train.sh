base_vlm=/mnt/workspace/lf/Qwen2.5-VL-3B-Instruct
Framework_name=QwenPI
run_root_dir=./results
run_id=${Framework_name}

accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 4 \
  starVLA/training/train_starvla.py \
  --config_yaml /mnt/workspace/lf/starVLA/starVLA/config/training/starvla_cotrain_libero_2.yaml \
  --framework.framework_py ${Framework_name} \
  --framework.qwenvl.base_vlm ${base_vlm} \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  --wandb_project your_project \
  --wandb_entity your_name
