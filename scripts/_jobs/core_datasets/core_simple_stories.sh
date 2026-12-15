#!/bin/bash
#PJM -L "rscgrp=a-batch"
#PJM -L "elapse=30:00:00"
#PJM -L "vnode-core=10"
#PJM -j
#PJM -o logs/simple_stories.out
#PJM -N "simple_stories"


source "$HOME/.zshrc"
cd "$PROJECT_BASE_PATH/scripts/_jobs/core_data" || exit

sh ./generate_core_dataset.sh "SimpleStories/SimpleStories" "meta-llama/Llama-3.2-1B"
