    # --source-column source \
uv run python aoa_word_statistics.py \
    --aoa /Users/ou/projects/knowledge_decoupling/data/AOA/aoa.csv \
    --dataset lemonilia/wikified_english_dictionary \
    --load-from hf \
    --data-column article \
    --split train \
    --num-proc 8 \
    --output aoa_word_statistics.csv