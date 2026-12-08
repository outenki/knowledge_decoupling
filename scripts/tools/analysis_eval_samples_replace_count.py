#!/usr/bin/env python3
"""Join lm_eval sample results with replacement counts and summarize outcomes."""

import argparse
import csv
import json
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any


COMPONENTS = {
    "question": ("question_replaced_total_num", "question_token_num"),
    "answer": ("answer_replaced_total_num", "answer_token_num"),
    "prompt": ("replaced_total_num", "token_num"),
}
CSV_FIELDS = [
    "sample_id",
    "question",
    "answer",
    "prompt",
    "baseline_correct",
    "target_correct",
    "question_replace_ratio",
    "answer_replace_ratio",
    "answer_replace_ratio_rounded",
    "prompt_replace_ratio",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
    return rows


def sample_id(row: dict[str, Any]) -> str:
    doc = row.get("doc") or {}
    value = doc.get("id", row.get("id", row.get("doc_id")))
    if value is None:
        raise ValueError("Sample is missing doc.id, id, and doc_id")
    return str(value)


def index_by_id(rows: list[dict[str, Any]], source: Path) -> dict[str, dict[str, Any]]:
    indexed = {}
    for row in rows:
        key = sample_id(row)
        if key in indexed:
            raise ValueError(f"Duplicate sample id {key!r} in {source}")
        indexed[key] = row
    return indexed


def is_correct(row: dict[str, Any]) -> int:
    metrics = row.get("metrics") or []
    value = row.get("exact_match")
    if value is None:
        value = row.get("acc")
    if value is None:
        metric_values = row.get("metric_values") or {}
        for metric in ("exact_match", "acc", *metrics):
            value = row.get(metric, metric_values.get(metric))
            if value is not None:
                break
    if value is None:
        raise ValueError(f"Sample {sample_id(row)} is missing exact_match")
    return int(float(value) > 0)


def replacement_ratio(row: dict[str, Any], replaced_key: str, total_key: str) -> float:
    total = float(row.get(total_key, 0) or 0)
    if total <= 0:
        return 0.0
    return float(row.get(replaced_key, 0) or 0) / total


def round_ratio_to_step(ratio: float) -> float:
    step = Decimal("0.2")
    ratio_decimal = Decimal(str(ratio))
    steps = (ratio_decimal / step).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return float(steps * step)


def confusion_table(rows: list[dict[str, Any]], ratio_field: str) -> list[list[float | None]]:
    # Rows are baseline (wrong, correct); columns are target (wrong, correct).
    sums = [[0.0, 0.0], [0.0, 0.0]]
    counts = [[0, 0], [0, 0]]
    for row in rows:
        i, j = row["baseline_correct"], row["target_correct"]
        sums[i][j] += row[ratio_field]
        counts[i][j] += 1
    return [
        [sums[i][j] / counts[i][j] if counts[i][j] else None for j in range(2)]
        for i in range(2)
    ]


def confusion_count_table(rows: list[dict[str, Any]]) -> list[list[int]]:
    # Rows are baseline (wrong, correct); columns are target (wrong, correct).
    matrix = [[0, 0], [0, 0]]
    for row in rows:
        matrix[row["baseline_correct"]][row["target_correct"]] += 1
    return matrix


def markdown_report(rows: list[dict[str, Any]], output_csv: Path, replace_count_match_failures: int) -> str:
    lines = [
        f"# Replacement ratio and model accuracy: {output_csv.name}",
        "",
        f"Samples skipped because no replace-count record matched: {replace_count_match_failures}.",
        "Rows are baseline correctness; columns are target correctness.",
        "Replacement ratio = replaced tokens / all tokens; a zero token count gives 0.",
        "",
        "## Confusion matrix (sample counts)",
        "",
        "| Baseline vs Target | Wrong | Correct |",
        "|---|---:|---:|",
    ]
    count_matrix = confusion_count_table(rows)
    lines.extend([
        f"| Wrong | {count_matrix[0][0]} | {count_matrix[0][1]} |",
        f"| Correct | {count_matrix[1][0]} | {count_matrix[1][1]} |",
        "",
        "## Mean replacement ratio by correctness",
        "",
        "Each cell shows the mean replacement ratio for samples in that baseline/target correctness group, as a percentage.",
    ])
    for component in COMPONENTS:
        ratio_field = f"{component}_replace_ratio"
        matrix = confusion_table(rows, ratio_field)
        format_value = lambda value: "—" if value is None else f"{value:.2%}"
        lines.extend([
            "",
            f"## {component}",
            "",
            "| Baseline vs Target | Wrong | Correct |",
            "|---|---:|---:|",
            f"| Wrong | {format_value(matrix[0][0])} | {format_value(matrix[0][1])} |",
            f"| Correct | {format_value(matrix[1][0])} | {format_value(matrix[1][1])} |",
        ])

    grouped_accuracy: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped_accuracy[row["answer_replace_ratio_rounded"]].append(row)
    lines.extend([
        "",
        "## Accuracy by rounded answer replacement ratio",
        "",
        "The answer replacement ratio is rounded to the nearest 0.2 using half-up rounding. Accuracy is the proportion of correct samples in each group.",
        "",
        "| answer_replace_ratio_rounded | Samples | Baseline accuracy | Target accuracy |",
        "|---:|---:|---:|---:|",
    ])
    for ratio in sorted(grouped_accuracy):
        group = grouped_accuracy[ratio]
        baseline_accuracy = sum(row["baseline_correct"] for row in group) / len(group)
        target_accuracy = sum(row["target_correct"] for row in group) / len(group)
        lines.append(
            f"| {ratio:.1f} | {len(group)} | {baseline_accuracy:.2%} | {target_accuracy:.2%} |"
        )
    return "\n".join(lines) + "\n"


def build_rows(
    baseline_path: Path, target_path: Path, counts_path: Path
) -> tuple[list[dict[str, Any]], int]:
    baseline = index_by_id(read_jsonl(baseline_path), baseline_path)
    target = index_by_id(read_jsonl(target_path), target_path)
    counts = index_by_id(read_jsonl(counts_path), counts_path)
    model_shared_ids = baseline.keys() & target.keys()
    shared_ids = model_shared_ids & counts.keys()
    replace_count_match_failures = len(model_shared_ids - counts.keys())

    rows = []
    for key in sorted(shared_ids):
        base_row, target_row, count_row = baseline[key], target[key], counts[key]
        doc = base_row.get("doc") or target_row.get("doc") or count_row
        result = {
            "sample_id": key,
            "question": doc.get("question", ""),
            "answer": doc.get("answer", ""),
            "prompt": doc.get("prompt", ""),
            "baseline_correct": is_correct(base_row),
            "target_correct": is_correct(target_row),
        }
        for component, (replaced_key, total_key) in COMPONENTS.items():
            result[f"{component}_replace_ratio"] = replacement_ratio(
                count_row, replaced_key, total_key
            )
        result["answer_replace_ratio_rounded"] = round_ratio_to_step(
            result["answer_replace_ratio"]
        )
        rows.append(result)
    return rows, replace_count_match_failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Baseline lm_eval samples JSONL (for example, under data/knowledge_qa_result/sml)")
    parser.add_argument("--target", type=Path, required=True, help="Target lm_eval samples JSONL (for example, under data/knowledge_qa_result/mask)")
    parser.add_argument("--replace-count", type=Path, required=True, help="samples_replace_count JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for the CSV and Markdown report")
    args = parser.parse_args()

    rows, replace_count_match_failures = build_rows(
        args.baseline, args.target, args.replace_count
    )
    args.output.mkdir(parents=True, exist_ok=True)
    dataset_name = args.replace_count.parent.name
    scheme_name = args.replace_count.parent.parent.name
    output_csv = args.output / f"{scheme_name}_{dataset_name}_analysis.csv"
    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    report_path = output_csv.with_suffix(".md")
    report_path.write_text(
        markdown_report(rows, output_csv, replace_count_match_failures), encoding="utf-8"
    )
    print(f"Wrote {len(rows)} joined samples to {output_csv}")
    print(f"Wrote confusion matrices to {report_path}")


if __name__ == "__main__":
    main()
