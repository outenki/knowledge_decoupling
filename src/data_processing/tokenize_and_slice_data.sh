#!/bin/bash
TOKENIZER=$1
BLOCK_SIZE=4096

PROJECT_BASE_PATH="${PROJECT_BASE_PATH:-$HOME/projects/knowledge_decoupling}"
DATA_NAME=clasheval
# DATA_PATH=/home/pj24001974/ku50001571/projects/knowledge_decoupling/input/evaluate_data/dataset/$DATA_NAME/test
DATA_PATH=/home/pj24001974/ku50001571/projects/knowledge_decoupling/data/SmolLM2-135M-20B/core_rnd_id/parts/part_10
AOA_PATH=$PROJECT_BASE_PATH/data/AOA/aoa.csv

start_time=$(date +"%s")
echo "start time: $(date -d @$start_time +"%D %T")"

# OUTPUT_PATH=$PROJECT_BASE_PATH/input/tokenized/$TOKENIZER/ext/$DATA_NAME-bs$BLOCK_SIZE
OUTPUT_PATH=$PROJECT_BASE_PATH/input/tokenized/$TOKENIZER/test/
echo
uv run python $PROJECT_BASE_PATH/src/data_processing/tokenize_and_slice_data.py \
    --tokenizer $TOKENIZER \
    --mask-mode RND_ID \
    --rnd-id-range 10000 \
    -dp $DATA_PATH \
    -lf local \
    -dc core \
    -l 5 \
    -s \
    -bs $BLOCK_SIZE \
    -t \
    -o $OUTPUT_PATH

# OUTPUT_PATH=$PROJECT_BASE_PATH/input/tokenized/$TOKENIZER/ext/${DATA_NAME}_mask-bs$BLOCK_SIZE
# echo
# uv run python $PROJECT_BASE_PATH/src/data_processing/tokenize_and_slice_data.py \
#     --tokenizer $TOKENIZER \
#     -dp $DATA_PATH \
#     -aoa $AOA_PATH \
#     -lf local \
#     -dc text \
#     -s \
#     -bs $BLOCK_SIZE \
#     -t \
#     -o $OUTPUT_PATH

end_time=$(date +"%s")
echo "end time: $(date -d @$end_time +"%D %T")"
diff_sec=$(( end_time - start_time ))
hours=$(( diff_sec / 3600 ))
minutes=$(( (diff_sec % 3600) / 60 ))
seconds=$(( diff_sec % 60 ))
echo "Total time cost: ${hours}:${minutes}:${seconds}"
