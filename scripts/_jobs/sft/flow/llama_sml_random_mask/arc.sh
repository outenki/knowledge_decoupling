#!/bin/bash
#PBS -q t2-single
#PBS -l select=1
#PBS -l walltime=24:00:00
#PBS -j oe
#PBS -o logs/arc.log
#PBS -N smlc_arc


source $HOME/.zshrc
cd $PROJECT_BASE_PATH/scripts/_jobs/sft

sh sft_arc_easy_challenge.sh meta-llama/Llama-3.2-1B seed_41/no_warmup/SmolLM2-135M-20B-sml_random_mask_0.198-bs4096
sh sft_arc_easy_challenge.sh meta-llama/Llama-3.2-1B seed_42/no_warmup/SmolLM2-135M-20B-sml_random_mask_0.198-bs4096
sh sft_arc_easy_challenge.sh meta-llama/Llama-3.2-1B seed_43/no_warmup/SmolLM2-135M-20B-sml_random_mask_0.198-bs4096