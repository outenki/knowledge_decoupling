#!/bin/bash
PROJECT_BASE_PATH="${PROJECT_BASE_PATH:-$HOME/projects/knowledge_decoupling}"
DATA_PATH=$PROJECT_BASE_PATH/data/SmolLM2-135M-100B/core_ne_aoa/parts/part_0
THRESHOD=0.1
OUTPUT_PATH=$PROJECT_BASE_PATH/data/SmolLM2-135M-100B/extract_threshold_$THRESHOD/parts/part_0
uv run python $PROJECT_BASE_PATH/scripts/tools/extract_core_data.py \
    --input-data $DATA_PATH \
    --data-limit 100000 \
    --low-replace $THRESHOD \
    --ds-replace $OUTPUT_PATH/replace \
    --ds-sent $OUTPUT_PATH/sent