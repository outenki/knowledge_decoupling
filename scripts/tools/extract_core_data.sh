#!/bin/bash
PROJECT_BASE_PATH="${PROJECT_BASE_PATH:-$HOME/projects/knowledge_decoupling}"
THRESHOD=0.1
for part in {0..50}; do
    DATA_PATH=$PROJECT_BASE_PATH/data/SmolLM2-135M-100B/core_ne_aoa/parts/part_$part
    echo
    echo
    echo ">>> Extracting core data for part $part with threshold $THRESHOD"
    uv run python $PROJECT_BASE_PATH/scripts/tools/extract_core_data.py \
        --input-data $DATA_PATH \
        --data-limit 0 \
        --low-replace $THRESHOD \
        --ds-replace $DATA_PATH/replace \
        --ds-sent $DATA_PATH/sent
done
