#!/bin/bash
#PJM -L "rscgrp=a-batch"
#PJM -L "elapse=24:00:00"
#PJM -L "vnode-core=10"
#PJM -j
#PJM -o logs/llama_18.out
#PJM -N "tk_llama_18"


source $HOME/.zshrc
cd $PROJECT_BASE_PATH/scripts/_jobs/tokenization/tokenize_parts

sh ./tokenize.sh meta-llama/Llama-3.2-1B 18
