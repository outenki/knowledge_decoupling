#!/bin/bash
#PBS -q t2-single
#PBS -l select=1
#PBS -l walltime=24:00:00
#PBS -j oe
#PBS -o logs/cnn_dailymail_5_9.log
#PBS -N "smlc_cdm_5_9"


source $HOME/.zshrc
cd $PROJECT_BASE_PATH/scripts/_jobs/sft

sh sft_cnn_dailymail.sh meta-llama/Llama-3.2-1B seed_41/no_warmup/SmolLM2-135M-20B-sml_random_mask_0.198-bs4096
sh sft_cnn_dailymail.sh meta-llama/Llama-3.2-1B seed_42/no_warmup/SmolLM2-135M-20B-sml_random_mask_0.198-bs4096
sh sft_cnn_dailymail.sh meta-llama/Llama-3.2-1B seed_43/no_warmup/SmolLM2-135M-20B-sml_random_mask_0.198-bs4096
