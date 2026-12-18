"""Count AoA vocabulary word occurrences in a Hugging Face or local dataset."""

import argparse
import csv
import json
import multiprocessing
from collections import Counter
from pathlib import Path

import spacy
from datasets import DatasetDict
from tqdm import tqdm

from src.data_processing.core_data.lib import load_aoa
from src.lib.dataset import load_custom_dataset


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aoa", required=True, help="Path to the AoA CSV file.")
    parser.add_argument("--dataset", required=True, help="HF dataset name or local dataset path.")
    parser.add_argument("--load-from", required=True, choices=["hf", "local"])
    parser.add_argument("--data-column", required=True, help="Dataset column containing text.")
    parser.add_argument("--source-column", default=None, help="Optional dataset column identifying sources.")
    parser.add_argument("--split", default="train", help="Dataset split to process (default: train).")
    parser.add_argument(
        "--num-proc", type=int, default=min(4, multiprocessing.cpu_count()),
        help="Number of CPU processes for spaCy (default: up to 4).",
    )
    parser.add_argument(
        "--output", default="aoa_word_statistics.csv",
        help="Output CSV path (default: aoa_word_statistics.csv).",
    )
    return parser.parse_args()


def source_key(value):
    """Convert a source value to a stable, hashable representation."""
    try:
        hash(value)
        return value
    except TypeError:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)


def main():
    args = parse_args()
    if args.num_proc <= 0:
        raise ValueError("--num-proc must be a positive integer.")
    aoa = load_aoa(args.aoa, aoa_threshold=0)
    vocabulary = {str(word).lower(): age for word, age in aoa.items()}

    dataset = load_custom_dataset(args.dataset, data_type=None, load_from=args.load_from)
    if isinstance(dataset, DatasetDict):
        if args.split not in dataset:
            raise ValueError(f"Split {args.split!r} not found. Available splits: {list(dataset)}")
        dataset = dataset[args.split]

    required_columns = [args.data_column]
    if args.source_column:
        required_columns.append(args.source_column)
    missing_columns = [column for column in required_columns if column not in dataset.column_names]
    if missing_columns:
        raise ValueError(f"Dataset is missing required column(s): {', '.join(missing_columns)}")

    nlp = spacy.load("en_core_web_sm")
    word_counts = Counter()
    sample_counts = Counter()
    source_values = {word: set() for word in vocabulary} if args.source_column else None

    def text_stream():
        for batch in dataset.iter(batch_size=512):
            texts = batch[args.data_column]
            sources = batch[args.source_column] if args.source_column else [None] * len(texts)
            for text, source in zip(texts, sources):
                yield (text if isinstance(text, str) else "", source)

    with tqdm(total=len(dataset), desc="Counting AoA words", unit="samples") as progress:
        for doc, source in nlp.pipe(
            text_stream(),
            as_tuples=True,
            batch_size=512,
            n_process=args.num_proc,
        ):
            present_in_sample = set()
            for token in doc:
                word = token.text.lower()
                if word in vocabulary:
                    word_counts[word] += 1
                    present_in_sample.add(word)
            sample_counts.update(present_in_sample)
            if source is not None:
                key = source_key(source)
                for word in present_in_sample:
                    source_values[word].add(key)
            progress.update(1)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["word", "aoa", "occurrence_count", "sample_count"]
    if args.source_column:
        fieldnames.append("source_count")
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for word, age in vocabulary.items():
            row = {
                "word": word,
                "aoa": age,
                "occurrence_count": word_counts[word],
                "sample_count": sample_counts[word],
            }
            if args.source_column:
                row["source_count"] = len(source_values[word])
            writer.writerow(row)

    print(f"Saved AoA word statistics for {len(vocabulary)} words to {output_path}.")


if __name__ == "__main__":
    main()
