#!/bin/bash
#PBS -q c30897g
#PBS -l select=1:ngpus=4
#PBS -l walltime=160:00:00
#PBS -W group_list=c30897
#PBS -j oe
#PBS -o "logs/train_llama3.2_1B_sml_random_mask_0.198_43.log"
#PBS -N "tr_43_rm"

source $HOME/.zshrc
cd $PROJECT_BASE_PATH/scripts/_jobs/train/common
sh run_llama3_2_1b.sh Llama3.2_1B-sml-random_mask_0.198 43