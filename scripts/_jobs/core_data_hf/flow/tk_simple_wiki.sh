#!/bin/bash
#PBS -q t1-single
#PBS -l select=1:ompthreads=10
#PBS -l walltime=10:00:00
#PBS -j oe
#PBS -o logs/tk_simple_wiki.out
#PBS -N "tk_simple_wiki"


source "$HOME/.zshrc"
cd "$PROJECT_BASE_PATH/scripts/_jobs/core_data_hf" || exit

sh ./tk_raw.sh "rahular/simple-wikipedia" "train" "text" "meta-llama/Llama-3.2-1B"
