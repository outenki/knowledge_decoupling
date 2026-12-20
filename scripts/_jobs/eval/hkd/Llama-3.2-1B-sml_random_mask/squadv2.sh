#!/bin/bash
#PJM -L "rscgrp=b-batch"
#PJM -L "elapse=50:00:00"
#PJM -L "gpu=4"
#PJM -e logs/squadv2.log
#PJM -o logs/squadv2.log
#PJM -N "ev_lama_squadv2"


source $HOME/.zshrc
cd $PROJECT_BASE_PATH/scripts/eval

MODEL_PATH=$PROJECT_BASE_PATH/output/meta-llama/Llama-3.2-1B
for seed in 41 42 43; do
    sh lm_eval_squadv2.sh $MODEL_PATH/seed_${seed}/no_warmup/SmolLM2-135M-20B-sml_random_mask_0.198-bs4096
done