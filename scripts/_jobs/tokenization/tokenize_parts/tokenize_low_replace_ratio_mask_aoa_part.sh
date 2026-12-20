#!/bin/bash
TOKENIZER=$1
PART=$2
BLOCK_SIZE=2048

PROJECT_BASE_PATH="${PROJECT_BASE_PATH:-$HOME/projects/knowledge_decoupling}"
DATA_NAME="SmolLM2-135M-100B"
DATA_PATH=$PROJECT_BASE_PATH/data/$DATA_NAME/core_ne_aoa/low_ratio_0.1/part_$PART
OUTPUT_PATH=$PROJECT_BASE_PATH/input/tokenized/$TOKENIZER/train/low_ratio_0.1/$DATA_NAME-sml_mask_aoa-bs$BLOCK_SIZE/parts

start_time=$(date +"%s")
echo "start time: $(date -d @$start_time +"%D %T")"

echo
echo "====== tokenizing low_replace_ratio mask_aoa part_$PART ======"
uv run python $PROJECT_BASE_PATH/src/data_processing/tokenize_and_slice_data.py \
    --tokenizer $TOKENIZER \
    --mask-mode AOA \
    --aoa $PROJECT_BASE_PATH/data/AOA/aoa.csv \
    -dp $DATA_PATH \
    -lf local \
    -dc text \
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
