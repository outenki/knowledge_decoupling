#!/bin/bash
#PBS -q t1-single
#PBS -l select=1:ompthreads=10
#PBS -l walltime=30:00:00
#PBS -j oe
#PBS -o logs/tk_tinymix.out
#PBS -N tk_tinymix


source "$HOME/.zshrc"
cd "$PROJECT_BASE_PATH/scripts/_jobs/core_data_hf" || exit

sh ./tk_raw.sh "tinymix" "train" "text" "meta-llama/Llama-3.2-1B"
