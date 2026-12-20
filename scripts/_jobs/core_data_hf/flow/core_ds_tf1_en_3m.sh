#!/bin/bash
#PBS -q t1-single
#PBS -l select=1:ompthreads=10
#PBS -l walltime=10:00:00
#PBS -j oe
#PBS -o logs/ds_tf1_en_3m.out
#PBS -N ds_tf1_en_3m


source "$HOME/.zshrc"
cd "$PROJECT_BASE_PATH/scripts/_jobs/core_data_hf" || exit

sh ./generate_core_dataset.sh "klusai/ds-tf1-en-3m" "train" "fable" "meta-llama/Llama-3.2-1B"
sh ./generate_core_dataset.sh "klusai/ds-tf1-en-3m" "test" "fable" "meta-llama/Llama-3.2-1B"
sh ./generate_core_dataset.sh "klusai/ds-tf1-en-3m" "validation" "fable" "meta-llama/Llama-3.2-1B"
