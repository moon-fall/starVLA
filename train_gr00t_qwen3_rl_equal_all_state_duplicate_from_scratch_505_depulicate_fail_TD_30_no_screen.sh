export NCCL_IB_HCA=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1,mlx5_4:1,mlx5_7:1,mlx5_8:1,mlx5_9:1
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=eth0
export NCCL_DEBUG=INFO
export NCCL_NVLS_ENABLE=0
export NCCL_P2P_DISABLE=1
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1200



base_vlm=/mnt/workspace/lf/Qwen3-VL-4B-Instruct
Framework_name=QwenGR00T
run_root_dir=./results
run_id=Qwen3GR00T_delta_action_rl_equal_all_state_duplicate_from_scratch_505_depulicate_fail_TD_30_no_screen

accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 4 \
  --main_process_port 29501 \
  starVLA/training/train_starvla.py \
  --config_yaml /mnt/workspace/lf/starVLA/starVLA/config/training/starvla_cotrain_libero_gr00t_qwen3_rl.yaml \
  --framework.framework_py ${Framework_name} \
  --framework.qwenvl.base_vlm ${base_vlm} \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  --wandb_project your_project \
  --wandb_entity your_name
