#!/bin/bash
#PBS -q t1-single
#PBS -l select=1:ompthreads=10
#PBS -l walltime=20:00:00
#PBS -j oe
#PBS -o logs/llama_38.out
#PBS -N tk_llama_38

source $HOME/.zshrc
cd $PROJECT_BASE_PATH/scripts/_jobs/tokenization/tokenize_parts

sh -e ./tokenize_raw_text.sh meta-llama/Llama-3.2-1B 38 &&
sh -e ./tokenize_rnd_id_text.sh meta-llama/Llama-3.2-1B 38 &&
sh -e ./tokenize_mask_aoa_part.sh meta-llama/Llama-3.2-1B 38 &&
sh -e ./tokenize_mask_rnd_id_part.sh meta-llama/Llama-3.2-1B 38 &&
sh -e ./tokenize_low_replace_ratio_rnd_id_text.sh meta-llama/Llama-3.2-1B 38 &&
sh -e ./tokenize_low_replace_ratio_mask_aoa_part.sh meta-llama/Llama-3.2-1B 38 &&
sh -e ./tokenize_low_replace_ratio_mask_rnd_id_part.sh meta-llama/Llama-3.2-1B 38 &&
sh -e ./tokenize_low_replace_ratio_text.sh meta-llama/Llama-3.2-1B 38
