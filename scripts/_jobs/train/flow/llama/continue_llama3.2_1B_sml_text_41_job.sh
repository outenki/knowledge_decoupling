#!/bin/bash
#PBS -q t2-single
#PBS -l select=1
#PBS -l walltime=100:00:00
#PBS -j oe
#PBS -o "logs/continue_llama3.2_1B_sml_text_41.log"
#PBS -N "ct_st_41"

module load cuda/12.8
source "$HOME/.zshrc"
cd "$PROJECT_BASE_PATH/src/train"

# export UV_OFFLINE=1
export WANDB_MODE=offline
uv run python train.py \
    --config-name continue_Llama3.2_1B-sml_text \
    "base.path=$PROJECT_BASE_PATH" \
    "seed=41"
