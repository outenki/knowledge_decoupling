#!/bin/bash
#PJM -L "rscgrp=a-batch"
#PJM -L "elapse=30:00:00"
#PJM -L "vnode-core=10"
#PJM -j
#PJM -o logs/core_4.out
#PJM -N "core_4"


source $HOME/.zshrc
cd $PROJECT_BASE_PATH/scripts/_jobs/core_data

sh ./core_smolLM2_paralle_core.sh 4
