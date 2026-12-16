#!/bin/bash
#PJM -L "rscgrp=b-batch"
#PJM -L "elapse=100:00:00"
#PJM -L "gpu=4"
#PJM -j
#PJM -o logs/train_Llama3.2_1B_sml_random_mask_0.198_41.log
#PJM -N "tr_41_rm"

source $HOME/.zshrc
cd $PROJECT_BASE_PATH/scripts/_jobs/train/common
sh run_llama3_2_1b.sh Llama3.2_1B-sml-random_mask_0.198 41
