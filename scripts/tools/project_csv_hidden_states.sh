TASK=$1
DATA_CSV=$PROJECT_BASE_PATH/data/analysis/replace_count/aoa_count/$TASK/sml_2026-10-30__mask_2026-10-31/aoa_count_${TASK}_analysis.csv

SML=$PROJECT_BASE_PATH/output/meta-llama/Llama-3.2-1B/seed_41/no_warmup/sml/SmolLM2-135M-20B-sml-bs4096-sft_${TASK}_train
uv run python project_csv_hidden_states.py \
    --model $SML \
    --column "answer" \
    --input $DATA_CSV \
    --output $SML/hidden_states/$TASK.csv

MSK=$PROJECT_BASE_PATH/output/meta-llama/Llama-3.2-1B/seed_41/no_warmup/sml_mask/SmolLM2-135M-20B-sml_mask-bs4096-sft_${TASK}_train
uv run python project_csv_hidden_states.py \
    --model $MSK \
    --column "answer" \
    --input $DATA_CSV \
    --output $MSK/hidden_states/${TASK}.csv