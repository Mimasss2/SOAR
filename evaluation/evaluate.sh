#!/bin/bash

# Change to the directory where the script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
cd "$SCRIPT_DIR"
echo "Switched to directory: $SCRIPT_DIR"

# Set Python environment
export PYTHONPATH=$(pwd):$PYTHONPATH

# Evaluation configuration parameters
USE_LLM=true                               # Whether to use LLM for equivalence evaluation
API_BASE_URL="http://localhost:8004/v1 http://localhost:8005/v1"   # Base URL of the LLM API
MODEL_NAME="Qwen3-30B-A3B-Instruct-2507"         # Name of the LLM evaluation model
CONCURRENT_LIMIT=50                        # Limit of concurrent evaluations
TIMEOUT=3600                              # Total evaluation timeout (seconds)

# Build command line arguments
CMD="python evaluate.py"
CMD+=" --output_path $OUTPUT_PATH"
CMD+=" --task $TASK"
CMD+=" --concurrent_limit $CONCURRENT_LIMIT"
CMD+=" --timeout $TIMEOUT"

# If LLM evaluation is enabled, add related parameters
if [ "$USE_LLM" = true ]; then
    CMD+=" --use_llm"
    
    # Add API_BASE_URL parameter if not empty
    if [ ! -z "$API_BASE_URL" ]; then
        CMD+=" --api_base_url $API_BASE_URL"
    fi
    
    # Add MODEL_NAME parameter if not empty
    if [ ! -z "$MODEL_NAME" ]; then
        CMD+=" --model_name $MODEL_NAME"
    fi
fi

# filename=basename "$OUTPUT_PATH" .json
filename=$(basename "$OUTPUT_PATH" .json)
model_dir=$(basename "$(dirname "$OUTPUT_PATH")")
mkdir -p logs/$model_dir

# Execute command
echo "Executing evaluation command: $CMD"
eval $CMD | tee logs/${model_dir}/evaluate_${filename}_$(date +%Y%m%d_%H%M%S).log 2>&1