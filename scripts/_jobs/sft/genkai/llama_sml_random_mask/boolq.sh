#!/bin/bash
#PJM -L "rscgrp=b-batch"
#PJM -L "elapse=30:00:00"
#PJM -L "gpu=4"
#PJM -e logs/boolq.log
#PJM -o logs/boolq.log
#PJM -N "mskc_boolq"

source $HOME/.zshrc
cd $PROJECT_BASE_PATH/scripts/_jobs/sft

sh sft_boolq.sh meta-llama/Llama-3.2-1B seed_42/no_warmup/SmolLM2-135M-20B-sml_random_mask_0.198-bs4096
sh sft_boolq.sh meta-llama/Llama-3.2-1B seed_43/no_warmup/SmolLM2-135M-20B-sml_random_mask_0.198-bs4096
