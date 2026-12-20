#!/bin/bash
#PJM -L "rscgrp=a-batch"
#PJM -L "elapse=10:00:00"
#PJM -L "vnode-core=10"
#PJM -j
#PJM -o logs/ds_tf1_en_3m.out
#PJM -N "ds_tf1_en_3m"


source "$HOME/.zshrc"
cd "$PROJECT_BASE_PATH/scripts/_jobs/core_data_hf" || exit

sh ./generate_core_dataset.sh "klusai/ds-tf1-en-3m" "train" "fable" "meta-llama/Llama-3.2-1B"
sh ./generate_core_dataset.sh "klusai/ds-tf1-en-3m" "test" "fable" "meta-llama/Llama-3.2-1B"
sh ./generate_core_dataset.sh "klusai/ds-tf1-en-3m" "validation" "fable" "meta-llama/Llama-3.2-1B"
