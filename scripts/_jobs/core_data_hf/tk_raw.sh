#!/bin/bash
DATA_NAME=$1
SPLIT=$2
COLUMN=$3
TOKENIZER=$4

PROJECT_BASE_PATH="${PROJECT_BASE_PATH:-$HOME/projects/knowledge_decoupling}"
DATA_PATH="$PROJECT_BASE_PATH/data/$DATA_NAME/$SPLIT"
start_time=$(date +"%s")
echo "start time: $(date -d @$start_time +"%D %T")"

# echo
# echo "====== Generating core data ======"
# CORE_PATH=$DATA_PATH/rnd_id-ne_aoa
# uv run python "$PROJECT_BASE_PATH"/src/data_processing/core_data/generate_core_data.py \
#     -d "$DATA_NAME" \
#     -c "$COLUMN" \
#     -lf hf \
#     -aoa "$PROJECT_BASE_PATH"/data/AOA/aoa.csv \
#     -at 10 \
#     --multi-process \
#     -o "$CORE_PATH" \
#     -sp "$SPLIT" \
#     --core-delimiter "<>" \
#     --ent-generator "ID" \
#     --unk-generator "ID"

BLOCK_SIZE=2048
# echo
# echo ">>> Tokenizing rp_rnd_id with $TOKENIZER"
# OUTPUT_PATH=$DATA_PATH/tokenized/rp_rnd_id
# uv run python "$PROJECT_BASE_PATH"/src/data_processing/tokenize_and_slice_data.py \
#     --tokenizer "$TOKENIZER" \
#     -dp "$CORE_PATH" \
#     -dc "core" \
#     -lf local \
#     -sp "$SPLIT" \
#     -s \
#     --block-size "$BLOCK_SIZE" \
#     -t \
#     -o "$OUTPUT_PATH"

# echo
# echo ">>> Tokenizing mask_rnd_id with $TOKENIZER"
# OUTPUT_PATH=$DATA_PATH/tokenized/mask-rnd_id
# uv run python "$PROJECT_BASE_PATH"/src/data_processing/tokenize_and_slice_data.py \
#     --tokenizer "$TOKENIZER" \
#     -dp "$CORE_PATH" \
#     -dc "core" \
#     --mask-mode RND_ID \
#     --rnd-id-range 10000 \
#     -lf local \
#     -sp "$SPLIT" \
#     -s \
#     --block-size "$BLOCK_SIZE" \
#     -t \
#     -o "$OUTPUT_PATH"

# echo
# echo ">>> Tokenizing mask_aoa with $TOKENIZER"
# OUTPUT_PATH=$DATA_PATH/tokenized/mask-aoa
# uv run python "$PROJECT_BASE_PATH"/src/data_processing/tokenize_and_slice_data.py \
#     --tokenizer "$TOKENIZER" \
#     -dp "$CORE_PATH" \
#     -dc "text" \
#     --mask-mode AOA \
#     --aoa "$PROJECT_BASE_PATH"/data/AOA/aoa.csv \
#     -lf local \
#     -sp "$SPLIT" \
#     -s \
#     --block-size "$BLOCK_SIZE" \
#     -t \
#     -o "$OUTPUT_PATH"

echo
echo ">>> Tokenizing raw with $TOKENIZER"
OUTPUT_PATH=$DATA_PATH/tokenized/text
uv run python "$PROJECT_BASE_PATH"/src/data_processing/tokenize_and_slice_data.py \
    --tokenizer "$TOKENIZER" \
    -dp "$DATA_NAME" \
    -dc $COLUMN \
    -lf hf \
    -sp "$SPLIT" \
    -s \
    --block-size "$BLOCK_SIZE" \
    -t \
    -o "$OUTPUT_PATH"

end_time=$(date +"%s")
echo "end time: $(date -d @$end_time +"%D %T")"
diff_sec=$(( end_time - start_time ))
hours=$(( diff_sec / 3600 ))
minutes=$(( (diff_sec % 3600) / 60 ))
seconds=$(( diff_sec % 60 ))
echo "Total time cost: ${hours}:${minutes}:${seconds}"
