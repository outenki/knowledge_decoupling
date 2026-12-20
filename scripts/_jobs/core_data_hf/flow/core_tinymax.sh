#!/bin/bash
#PBS -q t1-single
#PBS -l select=1:ompthreads=10
#PBS -l walltime=20:00:00
#PBS -j oe
#PBS -o logs/tinymax.out
#PBS -N tinymax


source "$HOME/.zshrc"
cd "$PROJECT_BASE_PATH/scripts/_jobs/core_data_hf" || exit

sh ./generate_core_dataset.sh "tinymix" "train" "text" "meta-llama/Llama-3.2-1B"
