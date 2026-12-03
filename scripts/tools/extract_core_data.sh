#!/bin/bash
PROJECT_BASE_PATH="${PROJECT_BASE_PATH:-$HOME/projects/knowledge_decoupling}"
DATA_PATH=$PROJECT_BASE_PATH/data/SmolLM2-135M-20B/core_rnd_id/parts/part_0
OUTPUT_PATH=$PROJECT_BASE_PATH/data/SmolLM2-135M-20B/test
uv run python $PROJECT_BASE_PATH/scripts/tools/extract_core_data.py \
    --input-data $DATA_PATH \
    --data-limit 100000 \
    --low-replace 0.2 \
    --ds-replace $OUTPUT_PATH/replace \
    --ds-sent $OUTPUT_PATH/sent