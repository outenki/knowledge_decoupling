#!/bin/bash
#PJM -L "rscgrp=b-batch"
#PJM -L "elapse=100:00:00"
#PJM -L "gpu=4"
#PJM -e logs/continue_llama3.2_1B_sml_mask_42.log
#PJM -o logs/continue_llama3.2_1B_sml_mask_42.log
#PJM -N "ct_42_sm"

module load cuda/12.8
source "$HOME/.zshrc"
cd "$PROJECT_BASE_PATH/src/train"

# export UV_OFFLINE=1
export WANDB_MODE=offline
uv run python train.py \
    --config-name continue_Llama3.2_1B-sml_mask \
    "base.path=$PROJECT_BASE_PATH" \
    "seed=42"