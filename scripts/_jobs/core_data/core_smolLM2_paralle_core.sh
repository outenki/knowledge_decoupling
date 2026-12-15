#!/bin/bash
PART=$1

PROJECT_BASE_PATH="${PROJECT_BASE_PATH:-$HOME/projects/knowledge_decoupling}"
DATA_PATH=$PROJECT_BASE_PATH/data/SmolLM2-135M-100B/core_rnd_id
SIZE=2000000
START=$(($PART * $SIZE))
END=$(($(($PART + 1)) * $SIZE -1))

start_time=$(date +"%s")
echo "start time: $(date -d @$start_time +"%D %T")"

echo
echo "====== Generating core data part$PART (from $START to $END) ======"
PART_PATH=$DATA_PATH/parts/part_$PART
    # -ki $PROJECT_BASE_PATH/data/SmolLM2-135M-20B/kept_indices.json \
    # -d SmolLM2-20B \
uv run python $PROJECT_BASE_PATH/src/data_processing/core_data/generate_core_data.py \
    -d smollm2-135m-100B \
    -lf hf \
    --start-from $START \
    --limit $SIZE \
    -aoa $PROJECT_BASE_PATH/data/AOA/aoa.csv \
    -at 10 \
    --multi-process \
    -o $PART_PATH \
    -sp train \
    --core-delimiter "<>" \
    --ent-generator "ID" \
    --unk-generator "ID"

BLOCK_SIZE=2048
#  allenai/OLMo-2-0425-1B Qwen/Qwen2.5-0.5B
# for TOKENIZER in\
#     meta-llama/Llama-3.2-1B
# do
#     echo ">>> Tokenizing core with $TOKENIZER"
#     OUTPUT_PATH=$DATA_PATH/tokenized/core/$TOKENIZER/part_$PART
#     uv run python $PROJECT_BASE_PATH/src/data_processing/tokenize_and_slice_data.py \
#         --tokenizer $TOKENIZER \
#         -dp $PART_PATH \
#         -dc "core" \
#         -lf local \
#         -sp train \
#         -s \
#         -bs $BLOCK_SIZE \
#         -t \
#         -o $OUTPUT_PATH

#     echo ">>> Tokenizing mask_core with $TOKENIZER"
#     OUTPUT_PATH=$DATA_PATH/tokenized/mask_core/$TOKENIZER/part_$PART
#     uv run python $PROJECT_BASE_PATH/src/data_processing/tokenize_and_slice_data.py \
#         --tokenizer $TOKENIZER \
#         -dp $PART_PATH \
#         -dc "core" \
#         --mask-mode RND_ID \
#         --rnd-id-range 10000 \
#         -lf local \
#         -sp train \
#         -s \
#         -bs $BLOCK_SIZE \
#         -t \
#         -o $OUTPUT_PATH
# done

end_time=$(date +"%s")
echo "end time: $(date -d @$end_time +"%D %T")"
diff_sec=$(( end_time - start_time ))
hours=$(( diff_sec / 3600 ))
minutes=$(( (diff_sec % 3600) / 60 ))
seconds=$(( diff_sec % 60 ))
echo "Total time cost: ${hours}:${minutes}:${seconds}"
