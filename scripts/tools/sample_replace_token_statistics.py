#!/usr/bin/env python3
"""Randomly sample a dataset and summarize token replacement statistics."""

import argparse
import json
import random
import statistics
from pathlib import Path
from typing import Any

from tqdm import tqdm

STAT_COLUMNS = ("token_num", "replaced_ent_num", "replaced_unk_num")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                rows.append({key: row[key] for key in STAT_COLUMNS if key in row})
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
    return rows


def load_dataset_rows(path: Path, split: str | None) -> list[dict[str, Any]]:
    if path.is_file():
        if path.suffix.lower() != ".jsonl":
            raise ValueError(f"Expected a JSONL file or a datasets directory: {path}")
        return load_jsonl(path)

    if not path.is_dir():
        raise FileNotFoundError(f"Dataset path does not exist: {path}")

    from datasets import DatasetDict, load_from_disk

    print(f"Loading dataset from {path}")
    dataset = load_from_disk(str(path))
    print(f"Dataset loaded dataset with splits: {list(dataset)}")
    if isinstance(dataset, DatasetDict):
        if split:
            if split not in dataset:
                raise ValueError(f"Split {split!r} not found. Available splits: {list(dataset)}")
            dataset = dataset[split]
        elif len(dataset) == 1:
            dataset = next(iter(dataset.values()))
        else:
            raise ValueError(
                f"Dataset has multiple splits {list(dataset)}; select one with --split."
            )
    print(f"Dataset contains {len(dataset)} rows.")
    dataset = dataset.select_columns(
        [column for column in STAT_COLUMNS if column in dataset.column_names]
    )
    return [dataset[i] for i in range(len(dataset))]


def summarize(rows: list[dict[str, Any]], sample_size: int, seed: int) -> dict[str, float]:
    if sample_size <= 0:
        raise ValueError("--num-samples must be a positive integer.")
    if sample_size > len(rows):
        raise ValueError(
            f"Requested {sample_size} samples, but the dataset contains only {len(rows)}."
        )

    selected = random.Random(seed).sample(rows, sample_size)
    token_counts = []
    replaced_counts = []
    replaced_ratios = []
    required_fields = STAT_COLUMNS

    for index, row in enumerate(tqdm(selected, desc="Calculating statistics", unit="samples")):
        missing = [field for field in required_fields if field not in row]
        if missing:
            raise ValueError(f"Sample #{index} is missing fields: {', '.join(missing)}")

        token_num = float(row["token_num"])
        replaced_token_num = float(row["replaced_ent_num"]) + float(row["replaced_unk_num"])
        replaced_ratio = replaced_token_num / token_num if token_num else 0.0
        token_counts.append(token_num)
        replaced_counts.append(replaced_token_num)
        replaced_ratios.append(replaced_ratio)

    return {
        "token_num_mean": statistics.mean(token_counts),
        "token_num_median": statistics.median(token_counts),
        "replaced_token_num_mean": statistics.mean(replaced_counts),
        "replaced_token_num_median": statistics.median(replaced_counts),
        "replaced_ratio_mean": statistics.mean(replaced_ratios),
        "replaced_ratio_median": statistics.median(replaced_ratios),
        "replaced_ratio_std": statistics.pstdev(replaced_ratios),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", "-d", type=Path, required=True, help="JSONL file or datasets saved-to-disk directory")
    parser.add_argument("--num-samples", "-n", type=int, required=True, help="Number of rows to sample without replacement")
    parser.add_argument("--split", type=str, default=None, help="Split to use when dataset is a multi-split DatasetDict")
    parser.add_argument("--random-seed", type=int, default=42, help="Seed used to select samples")
    args = parser.parse_args()

    print(f"Loading dataset rows")
    rows = load_dataset_rows(args.dataset, args.split)
    result = summarize(rows, args.num_samples, args.random_seed)
    print(f"Dataset: {args.dataset}")
    print(f"Sampled: {args.num_samples} / {len(rows)} (seed={args.random_seed})")
    for metric in ("token_num", "replaced_token_num", "replaced_ratio"):
        print(
            f"{metric}: mean={result[f'{metric}_mean']:.6f}, "
            f"median={result[f'{metric}_median']:.6f}"
        )
    print(f"replaced_ratio: std={result['replaced_ratio_std']:.6f}")


if __name__ == "__main__":
    main()
