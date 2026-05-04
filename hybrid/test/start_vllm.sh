#!/bin/bash
module load Anaconda3/2024.02-1
eval "$(conda shell.bash hook)"
conda activate vllm_new
# Set initial parameters

CUDA_VISIBLE_DEVICES=0 nohup vllm serve Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --gpu_memory_utilization 0.8 \
  --max_model_len 8192 \
  --host 0.0.0.0 \
  --port 30000 \
  > /data/projects/punim1996/Data/ICLR2025_ambiguous/camo/test/logs/vllm_server.log 2>&1 &

# CUDA_VISIBLE_DEVICES=0 nohup swift deploy \
#   --model Qwen/Qwen2.5-VL-7B-Instruct \
#   --infer_backend vllm \
#   --host 0.0.0.0 \
#   --port 30000 \
#   --seed 42 \
#   --gpu_memory_utilization 0.7 \
#   --max_model_len 32000 \
#   --use_hf true \
#   > /data/projects/punim1996/Data/ICLR2025_vlm/logs/vllm_server_2.log 2>&1 &