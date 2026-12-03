#! /bin/bash

# google/boolq
# train/validation
# passage question

# lighteval/squad_v2
# train/validation
# 
# data_name=trivia_qa_rc
# data_name=google/boolq
data_name=test_new
dataset=/home/pj24001974/ku50001571/projects/knowledge_decoupling/data/SmolLM2-135M-20B/core_rnd_id/parts/part_10
echo ">>> processing $dataset"
uv run generate_core_data.py \
    --dataset  $dataset \
    -lf local \
    --out-path $PROJECT_BASE_PATH/data/core/$data_name/$split \
    --aoa $PROJECT_BASE_PATH/data/AOA/aoa.csv \
    -at 10 \
    --core-delimiter "<>" \
    --ent-generator "ID" \
    --unk-generator "ID" \
    --limit 100
    # --multi-process \

# echo ">>> Generating $data_name datasetdict"
# uv run $PROJECT_BASE_PATH/scripts/tools/create_datadict.py \
#     --input-path $PROJECT_BASE_PATH/data/core/$data_name \
#     --output-path $PROJECT_BASE_PATH/data/core/$data_name/datadict \
#     --splits train validation
