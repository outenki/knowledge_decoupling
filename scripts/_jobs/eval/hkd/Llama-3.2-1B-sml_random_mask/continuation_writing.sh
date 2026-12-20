#!/bin/bash
#PBS -q c30897g
#PBS -l select=1:ngpus=4
#PBS -l walltime=50:00:00
#PBS -W group_list=c30897
#PBS -j oe
#PBS -o logs/continuation.log
#PBS -N evmsk_cont_writing

source $HOME/.zshrc
cd $PROJECT_BASE_PATH/scripts/eval

MODEL_PATH=$PROJECT_BASE_PATH/output/meta-llama/Llama-3.2-1B
for seed in 41 42 43; do
    sh lm_eval_continuation_writing.sh $MODEL_PATH/seed_${seed}/no_warmup/SmolLM2-135M-20B-sml_random_mask_0.198-bs4096
done