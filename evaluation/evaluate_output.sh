#!/bin/bash

if [[ $# -ne 1 ]]; then
    echo "Error: Exactly 1 argument is required."
    echo "Usage: $0 <output_dir>"
    exit 1
fi

declare -A task_map=(
    ["aime24"]="math"
    ["aime25"]="math"
    ["math500"]="math"
    ["gsm8k"]="math"
    ["math"]="math"
    ["webwalker"]="qa"
    ["hotpotqa"]="qa"
    ["2wiki"]="qa"
    ["bamboogle"]="qa"
    ["musique"]="qa"
    ["gaia"]="qa"
    ["frames"]="qa"
    ["sealqa"]="qa"
)

OUTPUT_DIR=$1

find "$OUTPUT_DIR" -type f -regex ".*_output_[0-9]+\.json" | while read -r file_path; do
    filename=$(basename "$file_path")
    dataset_name="${filename%%_output_*}"
    task="${task_map[$dataset_name]}"

    if [ -z "$task" ]; then
        echo "Unknown dataset: $dataset_name. Skipping..."
        continue
    fi

    echo "Evaluating $dataset_name (task: $task)..."

    OUTPUT_PATH="$file_path" TASK="$task" bash evaluate.sh

    echo "Finished evaluating $dataset_name"
    echo "-----------------------------------"
done
