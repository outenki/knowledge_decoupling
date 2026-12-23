#!/bin/bash
TOKENIZER=$1
PART=$2

BLOCK_SIZE=2048
COLUMN=text
PROJECT_BASE_PATH="${PROJECT_BASE_PATH:-$HOME/projects/knowledge_decoupling}"
DATA_NAME="SmolLM2-135M-100B"
DATA_PATH=$PROJECT_BASE_PATH/data/$DATA_NAME/core_ne_aoa/low_ratio_0.1/part_$PART
OUTPUT_PATH=$PROJECT_BASE_PATH/input/tokenized/$TOKENIZER/train/low_ratio_0.1/$DATA_NAME-$COLUMN-bs$BLOCK_SIZE/parts

start_time=$(date +"%s")
echo "start time: $(date -d @$start_time +"%D %T")"

echo
echo "====== tokenizing low_replace_ratio rnd_id part_$PART ======"
uv run python $PROJECT_BASE_PATH/src/data_processing/tokenize_and_slice_data.py \
    --tokenizer $TOKENIZER \
    -dp $DATA_PATH \
    -lf local \
    -dc $COLUMN \
    -sp train \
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
