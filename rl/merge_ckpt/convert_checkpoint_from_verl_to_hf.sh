

# blank space separated iteration numbers
for i in 156; do

    checkpoint_dir="<path-to-trained-model>"
    target_dir="<path-to-save>"

    echo "Processing step $i..."
    echo "Checkpoint dir: $checkpoint_dir"
    echo "Target dir: $target_dir"

    python3 convert_checkpoint_from_verl_to_hf.py merge \
        --backend "fsdp" \
        --local_dir "$checkpoint_dir" \
        --target_dir "$target_dir"

done


