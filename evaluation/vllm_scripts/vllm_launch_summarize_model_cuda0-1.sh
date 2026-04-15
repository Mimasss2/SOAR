#!/bin/bash

# Switch to the script's directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
cd "$SCRIPT_DIR"
echo "Switched to directory: $SCRIPT_DIR"

# Create log directory
mkdir -p ../../logs/vllm_logs

# Model path - all instances use the same model
MODEL_PATH="Qwen/Qwen3-30B-A3B-Instruct-2507"
MODEL_NAME="Qwen3-30B-A3B-Instruct-2507"

# Launch Instance 1 - using GPU 0
echo "Starting Instance 1 on GPU 0"
CUDA_VISIBLE_DEVICES=0 nohup vllm serve $MODEL_PATH \
    --served-model-name $MODEL_NAME \
    --max-model-len 65536 \
    --gpu-memory-utilization 0.9 \
    --port 8004 > ../../logs/vllm_logs/model1_${MODEL_NAME}_$(date +%Y%m%d_%H%M%S).log 2>&1 &
INSTANCE1_PID=$!
echo "Instance 1 deployed on port 8004 using GPU 0"

# Launch Instance 2 - using GPU 1
echo "Starting Instance 2 on GPU 1"
CUDA_VISIBLE_DEVICES=1 nohup vllm serve $MODEL_PATH \
    --served-model-name $MODEL_NAME \
    --max-model-len 65536 \
    --gpu-memory-utilization 0.9 \
    --port 8005 > ../../logs/vllm_logs/model2_${MODEL_NAME}_$(date +%Y%m%d_%H%M%S).log 2>&1 &
INSTANCE2_PID=$!
echo "Instance 2 deployed on port 8005 using GPU 1"

# Display all running model services
echo "---------------------------------------"
echo "All deployed model instances:"
ps aux | grep "vllm serve" | grep -v grep
echo "---------------------------------------"

# Gracefully terminate both instances on SIGTERM
trap "kill $INSTANCE1_PID $INSTANCE2_PID" SIGTERM
wait $INSTANCE1_PID $INSTANCE2_PID
