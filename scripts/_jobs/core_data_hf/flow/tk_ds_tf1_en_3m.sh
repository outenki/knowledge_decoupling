#!/bin/bash
#PBS -q t1-single
#PBS -l select=1:ompthreads=10
#PBS -l walltime=50:00:00
#PBS -j oe
#PBS -o logs/tk_ds_tf1_en_3m.out
#PBS -N tk_ds_tf1_en_3m


source "$HOME/.zshrc"
cd "$PROJECT_BASE_PATH/scripts/_jobs/core_data_hf" || exit

sh ./tk_raw.sh "klusai/ds-tf1-en-3m" "train" "fable" "meta-llama/Llama-3.2-1B"
sh ./tk_raw.sh "klusai/ds-tf1-en-3m" "test" "fable" "meta-llama/Llama-3.2-1B"
sh ./tk_raw.sh "klusai/ds-tf1-en-3m" "validation" "fable" "meta-llama/Llama-3.2-1B"
