#!/bin/bash
TOKENIZER=$1
PART=$2
BLOCK_SIZE=4096

PROJECT_BASE_PATH="${PROJECT_BASE_PATH:-$HOME/projects/knowledge_decoupling}"
DATA_NAME="SmolLM2-135M-20B"
DATA_PATH=$PROJECT_BASE_PATH/data/$DATA_NAME/
OUTPUT_PATH=$PROJECT_BASE_PATH/input/tokenized/$TOKENIZER/train/parts/$DATA_NAME-sml_mask_rnd_id-bs$BLOCK_SIZE

start_time=$(date +"%s")
echo "start time: $(date -d @$start_time +"%D %T")"

echo
echo "====== tokenizing part$PART (from $START to $END) ======"
uv run python $PROJECT_BASE_PATH/src/data_processing/tokenize_and_slice_data.py \
    --tokenizer $TOKENIZER \
    --mask-mode RND_ID \
    --rnd-id-range 10000 \
    -dp $DATA_PATH \
    -lf local \
    -dc core \
    --limit 5 \
    -s \
    -bs $BLOCK_SIZE \
    -t \
    -o $OUTPUT_PATH/part_$PART

end_time=$(date +"%s")
echo "end time: $(date -d @$end_time +"%D %T")"
diff_sec=$(( end_time - start_time ))
hours=$(( diff_sec / 3600 ))
minutes=$(( (diff_sec % 3600) / 60 ))
seconds=$(( diff_sec % 60 ))
echo "Total time cost: ${hours}:${minutes}:${seconds}"
