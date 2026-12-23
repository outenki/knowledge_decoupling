#!/bin/bash
#PJM -L "rscgrp=b-batch"
#PJM -L "elapse=30:00:00"
#PJM -L "gpu=4"
#PJM -e logs/cnn_dailymail_5_9.log
#PJM -o logs/cnn_dailymail_5_9.log
#PJM -N "mskc_cdm_5_9"

source $HOME/.zshrc
cd $PROJECT_BASE_PATH/scripts/_jobs/sft

sh sft_cnn_dailymail.sh meta-llama/Llama-3.2-1B seed_42/no_warmup/SmolLM2-135M-20B-sml_random_mask_0.198-bs4096
sh sft_cnn_dailymail.sh meta-llama/Llama-3.2-1B seed_43/no_warmup/SmolLM2-135M-20B-sml_random_mask_0.198-bs4096
