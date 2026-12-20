#!/bin/bash
#PBS -q t1-single
#PBS -l select=1:ompthreads=10
#PBS -l walltime=150:00:00
#PBS -j oe
#PBS -o logs/llama_20.out
#PBS -N tk_llama_20

source $HOME/.zshrc
cd $PROJECT_BASE_PATH/scripts/_jobs/tokenization/tokenize_parts

sh ./tokenize.sh meta-llama/Llama-3.2-1B 20
