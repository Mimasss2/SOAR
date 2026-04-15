#!/bin/bash

use_qwen3=true

# Move to the script's directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
cd "$SCRIPT_DIR"
echo "cd $SCRIPT_DIR"

# Create log directory
mkdir -p logs

# Model path - same model used for all instances
MODEL_PATH="<path/to/your/checkpoints>"
MODEL_NAME="<model name>"

# Launch instance 3 - using GPU 2
echo "Starting Instance 3 on GPU 2"
CUDA_VISIBLE_DEVICES=2 nohup vllm serve $MODEL_PATH \
    --served-model-name $MODEL_NAME \
    --max-model-len 32768 \
    --tensor_parallel_size 1 \
    --gpu-memory-utilization 0.95 \
    --port 8002 > ../../logs/vllm_logs/model3_${MODEL_NAME}_$(date +%Y%m%d_%H%M%S).log 2>&1 &
INSTANCE3_PID=$!
echo "Instance 3 deployed on port 8002 using GPU 2"

# Launch instance 4 - using GPU 3
echo "Starting Instance 4 on GPU 3"
CUDA_VISIBLE_DEVICES=3 nohup vllm serve $MODEL_PATH \
    --served-model-name $MODEL_NAME \
    --max-model-len 32768 \
    --tensor_parallel_size 1 \
    --gpu-memory-utilization 0.95 \
    --port 8003 > ../../logs/vllm_logs/model4_${MODEL_NAME}_$(date +%Y%m%d_%H%M%S).log 2>&1 &
INSTANCE4_PID=$!
echo "Instance 4 deployed on port 8003 using GPU 3"

# Display all running model services
echo "---------------------------------------"
echo "All deployed model instances:"
ps aux | grep "vllm serve" | grep -v grep
echo "---------------------------------------"

# Handle cleanup on termination
trap "kill $INSTANCE3_PID $INSTANCE4_PID" SIGTERM
wait $INSTANCE3_PID $INSTANCE4_PID
