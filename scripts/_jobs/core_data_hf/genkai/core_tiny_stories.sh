#!/bin/bash
#PJM -L "rscgrp=a-batch"
#PJM -L "elapse=10:00:00"
#PJM -L "vnode-core=10"
#PJM -j
#PJM -o logs/tiny_stories.out
#PJM -N "tiny_stories"


source "$HOME/.zshrc"
cd "$PROJECT_BASE_PATH/scripts/_jobs/core_data_hf" || exit

sh ./generate_core_dataset.sh "roneneldan/TinyStories" "train" "text" "meta-llama/Llama-3.2-1B"
sh ./generate_core_dataset.sh "roneneldan/TinyStories" "validation" "text" "meta-llama/Llama-3.2-1B"
