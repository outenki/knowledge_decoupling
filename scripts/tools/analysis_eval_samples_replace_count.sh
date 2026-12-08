#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUTPUT_ROOT="${1:-$PROJECT_ROOT/data/analysis/replace_count}"
if [[ "$OUTPUT_ROOT" != /* ]]; then
    OUTPUT_ROOT="$PROJECT_ROOT/$OUTPUT_ROOT"
fi

python3 "$SCRIPT_DIR/analysis_eval_samples_replace_count.py" \
    --baseline "$PROJECT_ROOT/data/knowledge_qa_result/sml/popqa/samples_popqa_2026-10-30T00-57-46.386174.jsonl" \
    --target "$PROJECT_ROOT/data/knowledge_qa_result/mask/popqa/samples_popqa_2026-10-31T09-39-44.797787.jsonl" \
    --replace-count "$PROJECT_ROOT/data/replace_token_count/aoa_count/popqa/test.jsonl" \
    --output "$OUTPUT_ROOT/aoa_count/popqa/sml_2026-10-30__mask_2026-10-31"

python3 "$SCRIPT_DIR/analysis_eval_samples_replace_count.py" \
    --baseline "$PROJECT_ROOT/data/knowledge_qa_result/sml/qasc/samples_qasc_2026-10-30T03-17-21.913191.jsonl" \
    --target "$PROJECT_ROOT/data/knowledge_qa_result/mask/qasc/samples_qasc_2026-10-31T10-16-39.893984.jsonl" \
    --replace-count "$PROJECT_ROOT/data/replace_token_count/aoa_count/qasc/validation.jsonl" \
    --output "$OUTPUT_ROOT/aoa_count/qasc/sml_2026-10-30__mask_2026-10-31"

python3 "$SCRIPT_DIR/analysis_eval_samples_replace_count.py" \
    --baseline "$PROJECT_ROOT/data/knowledge_qa_result/sml/redirect_qa/samples_redirect_qa_2026-10-30T04-50-18.098149.jsonl" \
    --target "$PROJECT_ROOT/data/knowledge_qa_result/mask/redirect_qa/samples_redirect_qa_2026-10-31T14-31-15.403337.jsonl" \
    --replace-count "$PROJECT_ROOT/data/replace_token_count/aoa_count/redirect/test.jsonl" \
    --output "$OUTPUT_ROOT/aoa_count/redirect_qa/sml_2026-10-30__mask_2026-10-31"
