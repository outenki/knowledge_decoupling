#!/bin/bash
#PBS -q t1-single
#PBS -l select=1:ompthreads=10
#PBS -l walltime=15:00:00
#PBS -j oe
#PBS -o logs/tk_tiny_stories.out
#PBS -N "tk_tiny_stories"


source "$HOME/.zshrc"
cd "$PROJECT_BASE_PATH/scripts/_jobs/core_data_hf" || exit

sh ./tk_raw.sh "roneneldan/TinyStories" "train" "text" "meta-llama/Llama-3.2-1B"
sh ./tk_raw.sh "roneneldan/TinyStories" "validation" "text" "meta-llama/Llama-3.2-1B"
