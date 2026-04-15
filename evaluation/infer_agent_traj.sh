#!/bin/bash

# Switch to the script's directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
cd "$SCRIPT_DIR"
echo "Switched to directory: $SCRIPT_DIR"

# Set Python environment
export PYTHONPATH=$(pwd):$PYTHONPATH

# datasets
data_names=(
    "aime24"
    "aime25"
    "math500"
    "gsm8k"
    "math"
    "webwalker"
    "hotpotqa"
    "2wiki"
    "bamboogle"
    "musique"
    "gaia"
    "frames"
    "sealqa"
)
DATASET_NAME=$(echo "${data_names[@]}" | tr '\n' ' ')

# Reasoning model endpoints
infer_endpoints=(
    "http://<ip-address-for-model-serving>:8004/v1"
    "http://<ip-address-for-model-serving>:8005/v1"
)  
ENDPOINTS=$(echo "${infer_endpoints[@]}" | tr '\n' ' ')

SAMPLE_TIMEOUT=1500  # Timeout for one sample

EXP_NAME="evaluation_model_x"
MODEL_PATH="<path-to-your-model>"
OUTPUT_PATH="outputs/${EXP_NAME}"
DATA_PATH="data"                       
TURNS="1"  # Inference turns

with_tools=true
if [ "$with_tools" = true ]; then
    PROMPT_TYPE="code_search"          # Prompt type (code_search, search, math, base)
    MAX_PYTHON_TIMES=5                 # Max Python tool invocation times
    MAX_SEARCH_TIMES=10                # Max search tool invocation times
else
    PROMPT_TYPE="base"                 # Prompt type (code_search, search, math, base)
    MAX_PYTHON_TIMES=0                 # Max Python tool invocation times
    MAX_SEARCH_TIMES=0                 # Max search tool invocation times
fi

# Inference Mode
INFER_MODE=completion_sds   # `completion_sds` (with web browser), 'default' (without web browser)


# VLLM config
echo "Inference endpoints: $ENDPOINTS"
API_KEYS="<api-key1> <api-key2>"                     # API keys list, corresponds to endpoints; empty means default "EMPTY"
DEFAULT_MODEL="<model-name-from-vllm_launch_reasoningxxx>"  # Default model name


# Generation parameters
TEMPERATURE=0.6                      # Temperature parameter
MAX_TOKENS=4096                     # Max tokens to generate
TOP_P=0.95                          # Top-p truncation
TOP_K=20                           # Top-k truncation
MIN_P=0.0                          # Minimum probability threshold
REPETITION_PENALTY=1.1             # Repetition penalty factor
INCLUDE_STOP_STR=true              # Whether to include stop string in output
TEMPERATURE=0.6

# Inference configuration
MAX_CONCURRENT=10                  # Max concurrent requests
COUNTS=500                        # Number of samples to process

# Tool configurations
CONDA_PATH="<path-to-your-conda-env>"   # Conda installation path
CONDA_ENV="soar-eval"                                # Conda environment name
PYTHON_MAX_CONCURRENT=32                        # Max concurrent Python executor
SEARCH_API_KEY="<your-api-key>"  # Serper Search API key
SEARCH_MAX_RESULTS=10                            # Max number of search results
SEARCH_RESULT_LENGTH=1000                        # Max length per search result
SEARCH_REQUESTS_PER_SECOND=300.0                   # Max search requests per second
SEARCH_MAX_RETRIES=3                              # Max search retries
SEARCH_RETRY_DELAY=10.0                            # search retry delay (seconds)

# Simple deep search config
SUMM_MODEL_URLS="http://<summarization-model-server-ip>:8004/v1 http://<summarization-model-server-ip>:8005/v1"
SUMM_MODEL_NAME="Qwen3-30B-A3B-Instruct-2507"
SUMM_MODEL_PATH="Qwen/Qwen3-30B-A3B-Instruct-2507"
SEARCH_CACHE_FILE="search_cache.db"
URL_CACHE_FILE="search_url_cache.db"

# Build command line arguments
CMD="python -u infer.py"
CMD+=" --endpoints $ENDPOINTS"
CMD+=" --model_path $MODEL_PATH"
CMD+=" --default_model $DEFAULT_MODEL"
CMD+=" --infer_mode $INFER_MODE"

# If API_KEYS is not empty, add the parameter
if [ ! -z "$API_KEYS" ]; then
    CMD+=" --api_keys $API_KEYS"
fi

# Add generation parameters
CMD+=" --temperature $TEMPERATURE"
CMD+=" --max_tokens $MAX_TOKENS"
CMD+=" --top_p $TOP_P"
CMD+=" --top_k $TOP_K"
CMD+=" --min_p $MIN_P"
CMD+=" --repetition_penalty $REPETITION_PENALTY"
CMD+=" --include_stop_str_in_output $INCLUDE_STOP_STR"

# Add inference config parameters
CMD+=" --max_concurrent_requests $MAX_CONCURRENT"
CMD+=" --dataset_name $DATASET_NAME"
CMD+=" --output_path $OUTPUT_PATH"
CMD+=" --prompt_type $PROMPT_TYPE"
CMD+=" --counts $COUNTS"
CMD+=" --max_python_times $MAX_PYTHON_TIMES"
CMD+=" --max_search_times $MAX_SEARCH_TIMES"
CMD+=" --sample_timeout $SAMPLE_TIMEOUT"

# If DATA_PATH is not empty, add the parameter
if [ ! -z "$DATA_PATH" ]; then
    CMD+=" --data_path $DATA_PATH"
fi

# Add tool config parameters
CMD+=" --conda_path $CONDA_PATH"
CMD+=" --conda_env $CONDA_ENV"
CMD+=" --python_max_concurrent $PYTHON_MAX_CONCURRENT"
CMD+=" --search_api_key $SEARCH_API_KEY"
CMD+=" --search_max_results $SEARCH_MAX_RESULTS"
CMD+=" --search_result_length $SEARCH_RESULT_LENGTH"
CMD+=" --search_requests_per_second $SEARCH_REQUESTS_PER_SECOND"
CMD+=" --search_max_retries $SEARCH_MAX_RETRIES"
CMD+=" --search_retry_delay $SEARCH_RETRY_DELAY"

# Additional parameters for search tool
CMD+=" --summ_model_urls $SUMM_MODEL_URLS"
CMD+=" --summ_model_name $SUMM_MODEL_NAME"
CMD+=" --summ_model_path $SUMM_MODEL_PATH"
CMD+=" --search_cache_file $SEARCH_CACHE_FILE"
CMD+=" --url_cache_file $URL_CACHE_FILE"

CMD+=" --turns $TURNS"

# Create output directory
OUTPUT_DIR=$(dirname "$OUTPUT_PATH")
mkdir -p "$OUTPUT_DIR"
echo "Created output directory: $OUTPUT_DIR"

echo $CMD

# Execute command
eval $CMD | tee logs/infer_${EXP_NAME}_$(date +%Y%m%d_%H%M%S).log 2>&1
