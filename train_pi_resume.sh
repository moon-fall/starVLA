export NCCL_IB_HCA=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1,mlx5_4:1,mlx5_7:1,mlx5_8:1,mlx5_9:1
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=eth0
export NCCL_DEBUG=INFO
export NCCL_NVLS_ENABLE=0
export NCCL_P2P_DISABLE=1
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1200

base_vlm=/mnt/workspace/lf/Qwen2.5-VL-3B-Instruct
Framework_name=QwenPI
run_root_dir=./results
run_id=QwenPI_delta_resume

accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 1 \
  starVLA/training/train_starvla_resume_optimizer.py \
  --config_yaml /mnt/workspace/lf/starVLA/starVLA/config/training/starvla_cotrain_libero_pi_resume.yaml \
  --trainer.freeze_modules "qwen_vl_interface.model.model.visual,dino_encoder" \
  --framework.framework_py ${Framework_name} \
  --framework.qwenvl.base_vlm ${base_vlm} \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  --wandb_project your_project \
  --wandb_entity your_name
