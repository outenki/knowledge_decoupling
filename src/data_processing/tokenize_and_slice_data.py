import argparse
from itertools import chain
from functools import partial
from pathlib import Path
import json
import re
import string
import hashlib
import random

from tqdm import tqdm
from transformers import AutoTokenizer

from src.lib.dataset import load_custom_dataset, slice_dataset, maybe_shuffle_dataset
from src.data_processing.core_data.lib import load_aoa
from src.lib.utils import add_tokens


AOA_THRESHOLD = 10
CONTRACTIONS = {
    # be
    "I'm",
    "you're",
    "he's",
    "she's",
    "it's",
    "we're",
    "they're",
    "'m",
    "'re"
    "'s"

    # have
    "I've",
    "you've",
    "he's",
    "she's",
    "it's",
    "we've",
    "they've",
    "'ve"

    # will
    "I'll",
    "you'll",
    "he'll",
    "she'll",
    "it'll",
    "we'll",
    "they'll",
    "'ll"

    # would
    "I'd",
    "you'd",
    "he'd",
    "she'd",
    "it'd",
    "we'd",
    "they'd",
    "'d"

    # negative
    "isn't",
    "aren't",
    "wasn't",
    "weren't",

    "haven't",
    "hasn't",
    "hadn't",

    "don't",
    "doesn't",
    "didn't",

    "can't",
    "couldn't",
    "won't",
    "wouldn't",
    "shan't",
    "shouldn't",
    "mustn't",
    "mightn't",
    "needn't",
    "daren't",
    "oughtn't",
    "'t"
    "n't"

    # let us
    "let's",

    # common pronoun / question-word contractions
    "that's",
    "that's",
    "what's",
    "who's",
    "where's",
    "when's",
    "why's",
    "how's",

    "there's",
    "here's",

    # other common contractions
    "what're",
    "who're",
    "where're",
    "when're",
    "how're",

    "what've",
    "who've",
    "where've",
    "how've",

    "what'll",
    "who'll",
    "where'll",
    "when'll",
    "how'll",

    "what'd",
    "who'd",
    "where'd",
    "when'd",
    "why'd",
    "how'd",
    "'d"

    # informal/common forms
    "ain't",
}

def read_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=str, required=False, default="gpt2")
    parser.add_argument("--data-path", "-dp", type=str, required=True)
    parser.add_argument("--load-from", "-lf", type=str, choices=["local", "hf"], required=True)
    parser.add_argument("--data-type", "-dt", type=str, default=None)
    parser.add_argument("--data-column", "-dc", type=str, choices=["text", "nonce", "core"], default="text")
    parser.add_argument("--split", "-sp", type=str, required=False, help="train/dev/test")
    parser.add_argument("--tokenize", "-t", action="store_true")
    parser.add_argument(
        "--mask-mode", type=str.upper, choices=["NONE", "AOA", "RND_ID", "RANDOM"],
        default="NONE", help="Masking mode: NONE (tokenize only), AOA, RND_ID, or RANDOM."
    )
    parser.add_argument("--slice", "-s", action="store_true")
    parser.add_argument("--block-size", "-bs", type=int, required=True)
    parser.add_argument( "--kept-indices", "-ki", type=str, default=None, help="Path to json file")
    parser.add_argument( "--aoa", "-aoa", type=str, default=None, help="Path to aoa csv file")
    parser.add_argument(
        "--rnd-id-range", type=int, default=None,
        help="Mask RND_ID placeholders from <0> up to <N-1>; valid range is 1..10000."
    )
    parser.add_argument(
        "--mask-ratio", type=float, default=None,
        help="Fraction of tokens to mask in RANDOM mode, from 0.0 to 1.0."
    )
    parser.add_argument(
        "--random-seed", "--mask-seed", dest="random_seed", type=int, default=42,
        help="Seed for reproducible RANDOM masking."
    )
    parser.add_argument(
        '--start-from', '-sf', dest='start_from', type=int, default=0, required=False,
        help='Start offset before shuffling.'
    )
    parser.add_argument(
        '--limit', '-l', dest='data_limit', type=int, default=0, required=False,
        help='Limit the number of samples to process. 0 means no limit.'
    )
    parser.add_argument(
        "--num-proc", "-np", type=int, default=4,
        help="Number of processes used by dataset.map."
    )
    parser.add_argument(
        "--tokenize-batch-size", "-tbs", type=int, default=2048,
        help="Batch size for tokenization."
    )
    parser.add_argument(
        "--slice-batch-size", "-sbs", type=int, default=2048,
        help="Batch size for grouping tokens into fixed-size blocks."
    )
    parser.add_argument(
        "--shuffle", action="store_true",
        help="Shuffle after slicing."
    )
    parser.add_argument("--output-path", "-o", type=str, required=True)
    return parser.parse_args()


def validate_args(args):
    if not args.tokenize and not args.slice:
        raise ValueError("At least one of --tokenize or --slice must be specified.")
    if args.block_size <= 0:
        raise ValueError("--block-size must be a positive integer.")
    if args.num_proc <= 0:
        raise ValueError("--num-proc must be a positive integer.")
    if args.tokenize_batch_size <= 0:
        raise ValueError("--tokenize-batch-size must be a positive integer.")
    if args.slice_batch_size <= 0:
        raise ValueError("--slice-batch-size must be a positive integer.")
    if args.mask_mode == "AOA" and not args.aoa:
        raise ValueError("--aoa is required when --mask-mode AOA is selected.")
    if args.mask_mode == "AOA" and not Path(args.aoa).is_file():
        raise ValueError(f"AOA file does not exist: {args.aoa}")
    if args.mask_mode == "RND_ID":
        if args.rnd_id_range is None:
            raise ValueError("--rnd-id-range is required when --mask-mode RND_ID is selected.")
        if not 1 <= args.rnd_id_range <= 10000:
            raise ValueError("--rnd-id-range must be between 1 and 10000.")
    if args.mask_mode == "RANDOM":
        if args.mask_ratio is None:
            raise ValueError("--mask-ratio is required when --mask-mode RANDOM is selected.")
        if not 0.0 <= args.mask_ratio <= 1.0:
            raise ValueError("--mask-ratio must be between 0.0 and 1.0.")


def ensure_tokenizer_padding(tokenizer):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"


def tokenize_examples(
    examples, tokenizer, column_name: str, padding: bool, max_length: int,
    mask_mode: str = "NONE", known_words: dict | None = None,
    unknown_words: dict | None = None, mask_ratio: float | None = None,
    random_seed: int = 42,
):
    """
    known_words will be used to filter out tokens that are not in the known_words list.
    If a token is not in the known_words list, its label will be set to -100 and its attention mask will be set to 0.
    """
    ensure_tokenizer_padding(tokenizer)
    known_words = known_words or {}
    unknown_words = unknown_words or {}
    texts = examples[column_name]
    if padding:
        result = tokenizer(
            texts,
            padding="max_length",
            max_length=max_length,
            truncation=True,
            return_offsets_mapping=True,
            return_attention_mask=True,
            add_special_tokens=False,
        )
        result["labels"] = [
            [(l if l != tokenizer.pad_token_id else -100) for l in ids]
            for ids in result["input_ids"]
        ]
    else:
        result = tokenizer(
            texts,
            padding=False,
            truncation=False,
            return_offsets_mapping=True,
            return_attention_mask=True,
            add_special_tokens=False,
        )
        if tokenizer.eos_token_id is not None:
            result["input_ids"] = [
                ids + [tokenizer.eos_token_id]
                for ids in result["input_ids"]
            ]

            result["attention_mask"] = [
                mask + [1]
                for mask in result["attention_mask"]
            ]
        result["labels"] = [ids[:] for ids in result["input_ids"]]

    all_labels = []
    all_attention_masks = []
    token_nums = []
    masked_token_nums = []
    masked_token_ratios = []
    for input_ids, attention_mask, offsets, text in zip(
        result["labels"],
        result["attention_mask"],
        result["offset_mapping"],
        texts
    ):
        new_labels = input_ids.copy()
        new_attention_mask = attention_mask.copy()
        original_attention_mask = attention_mask.copy()

        if mask_mode == "RANDOM":
            candidate_indices = [
                i for i, (start, end) in enumerate(offsets)
                if start != end and i < len(new_labels)
            ]
            rng_seed = int.from_bytes(
                hashlib.sha256(f"{random_seed}\0{text}".encode("utf-8")).digest()[:8],
                "big",
            )
            rng = random.Random(rng_seed)
            mask_count = int(len(candidate_indices) * (mask_ratio or 0.0) + 0.5)
            for token_idx in rng.sample(candidate_indices, min(mask_count, len(candidate_indices))):
                new_labels[token_idx] = -100
                new_attention_mask[token_idx] = 0

        elif mask_mode == "RND_ID":
            for token_idx, (token_start, token_end) in enumerate(offsets):
                if token_start == token_end:
                    continue
                normalized_token = text[token_start:token_end].strip().lower()
                if normalized_token in unknown_words:
                    new_labels[token_idx] = -100
                    new_attention_mask[token_idx] = 0

        elif mask_mode == "AOA":
            word_spans = [
                (
                    match.start(),
                    match.end(),
                    match.group().strip(string.punctuation).lower(),
                )
                for match in re.finditer(r"\S+", text)
            ]

            for token_idx, (token_start, token_end) in enumerate(offsets):
                if token_start == token_end:
                    continue

                token_text = text[token_start:token_end]

                for word_start, word_end, normalized_word in word_spans:
                    if token_start >= word_end or token_end <= word_start:
                        continue

                    if (
                        known_words
                        and normalized_word
                        and normalized_word not in known_words
                        and re.search(r"[a-zA-Z]", token_text)
                    ):
                        new_labels[token_idx] = -100
                        new_attention_mask[token_idx] = 0
                    break

        all_labels.append(new_labels)
        all_attention_masks.append(new_attention_mask)
        if mask_mode != "NONE":
            token_num = sum(original_attention_mask)
            masked_token_num = sum(
                original_mask == 1 and updated_mask == 0
                for original_mask, updated_mask in zip(original_attention_mask, new_attention_mask)
            )
            token_nums.append(token_num)
            masked_token_nums.append(masked_token_num)
            masked_token_ratios.append(masked_token_num / token_num if token_num else 0.0)

    result["labels"] = all_labels
    result["attention_mask"] = all_attention_masks
    if mask_mode != "NONE":
        result["token_num"] = token_nums
        result["masked_token_num"] = masked_token_nums
        result["masked_token_ratio"] = masked_token_ratios
    del result["offset_mapping"]
    return result


def chunk_texts_to_blocks(examples, block_size: int, pad_token_id: int = 0):
    input_ids = list(chain.from_iterable(examples["input_ids"]))
    labels = list(chain.from_iterable(examples["labels"]))
    attention_mask = list(chain.from_iterable(examples["attention_mask"]))
    assert len(input_ids) == len(labels) == len(attention_mask)
    remainder = len(input_ids) % block_size
    padding_length = (block_size - remainder) % block_size
    if padding_length:
        input_ids.extend([pad_token_id] * padding_length)
        labels.extend([-100] * padding_length)
        attention_mask.extend([0] * padding_length)
    total_length = len(input_ids)

    input_blocks = [
        input_ids[i:i + block_size]
        for i in range(0, total_length, block_size)
    ]

    label_blocks = [
        labels[i:i + block_size]
        for i in range(0, total_length, block_size)
    ]

    attention_mask_blocks = [
        attention_mask[i:i + block_size]
        for i in range(0, total_length, block_size)
    ]

    result = {
        "input_ids": input_blocks,
        "attention_mask": attention_mask_blocks,
        "labels": label_blocks,
    }
    if "masked_token_num" in examples:
        token_num_blocks = [sum(block) for block in attention_mask_blocks]
        masked_token_num_blocks = [
            sum(label == -100 and mask == 1 for label, mask in zip(labels, masks))
            for labels, masks in zip(label_blocks, attention_mask_blocks)
        ]
        result["token_num"] = token_num_blocks
        result["masked_token_num"] = masked_token_num_blocks
        result["masked_token_ratio"] = [
            masked / token_num if token_num else 0.0
            for masked, token_num in zip(masked_token_num_blocks, token_num_blocks)
        ]
    return result


def summarize_masking_metrics(dataset, batch_size: int = 8192) -> dict[str, float]:
    count = 0
    token_num_sum = 0.0
    masked_token_num_sum = 0.0
    ratio_mean = 0.0
    ratio_m2 = 0.0

    with tqdm(total=len(dataset), desc="Summarizing mask statistics", unit="samples") as progress:
        for batch in dataset.iter(batch_size=batch_size):
            for token_num, masked_token_num, masked_token_ratio in zip(
                batch["token_num"],
                batch["masked_token_num"],
                batch["masked_token_ratio"],
            ):
                count += 1
                token_num_sum += token_num
                masked_token_num_sum += masked_token_num
                delta = masked_token_ratio - ratio_mean
                ratio_mean += delta / count
                ratio_m2 += delta * (masked_token_ratio - ratio_mean)
            progress.update(len(batch["token_num"]))

    if count == 0:
        return {
            "token_num_mean": 0.0,
            "masked_token_num_mean": 0.0,
            "masked_token_ratio_mean": 0.0,
            "masked_token_ratio_std": 0.0,
        }

    return {
        "token_num_mean": token_num_sum / count,
        "masked_token_num_mean": masked_token_num_sum / count,
        "masked_token_ratio_mean": ratio_mean,
        "masked_token_ratio_std": (ratio_m2 / count) ** 0.5,
    }


def main():
    args = read_args()
    validate_args(args)
    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    print(">>> Loading data ...")
    datasets = load_custom_dataset(args.data_path, args.data_type, args.load_from)
    if isinstance(datasets, dict):
        dataset = datasets[args.split]
    else:
        dataset = datasets
    print(f"  -> Dataset size: {len(dataset)}")

    kept_indices = None
    if args.kept_indices and Path(args.kept_indices).is_file():
        with open(args.kept_indices, "r") as f:
            kept_indices = json.load(f)
        print(f"  -> {len(kept_indices)} examples will be kept based on the provided indices.")
        print(">>> Filtering dataset based on kept indices ...")
        dataset = dataset.select(kept_indices)
        print(f"  -> Dataset size after filtering: {len(dataset)}")

    dataset = slice_dataset(dataset, args.start_from, args.data_limit)
    dataset = maybe_shuffle_dataset(dataset, shuffle=args.shuffle, seed=args.random_seed)

    # === TOKENIZATION ===
    tokenized_dataset = dataset
    if args.tokenize:
        print(">>> Tokenizing ...")
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

        # add special tokens if they are not already present
        tokenizer = add_tokens(tokenizer)

        padding = True
        if args.slice:
            padding = False

        known_words = {}
        unknown_words = {}
        if args.mask_mode == "AOA":
            with open(args.aoa, "r") as f:
                known_words = load_aoa(f, AOA_THRESHOLD)
            for word in CONTRACTIONS:
                known_words[word.lower()] = "0.0"  # Add contractions to known words with a dummy AoA value
        elif args.mask_mode == "RND_ID":
            unknown_words = {f"<{i}>": "100.0" for i in range(args.rnd_id_range)}

        map_func = partial(
            tokenize_examples,
            tokenizer=tokenizer,
            column_name=args.data_column,
            padding=padding,
            max_length=args.block_size,
            mask_mode=args.mask_mode,
            known_words=known_words,
            unknown_words=unknown_words,
            mask_ratio=args.mask_ratio,
            random_seed=args.random_seed,
        )
        tokenized_dataset = dataset.map(
            map_func,
            batched=True,
            batch_size=args.tokenize_batch_size,
            num_proc=args.num_proc,
            remove_columns=dataset.column_names,
            desc="Tokenizing data"
        )
        print(f"  -> {len(tokenized_dataset)} samples after tokenization.")
        tokenizer.save_pretrained(output_path / "tokenizer")
        print(f"  -> Tokenizer saved to: {output_path / 'tokenizer'}")
        if not args.slice:
            tokenized_path = output_path
            print(f">>> Save tokenized dataset to: {tokenized_path}")
            tokenized_dataset.save_to_disk(str(tokenized_path))

    # === BINARIZATION / SLICE ===
    if args.slice:
        print(f">>> Concact and Slice to blocks with size {args.block_size}...")
        print(f"  -> block_size = {args.block_size}")
        pad_token_id = tokenizer.pad_token_id if args.tokenize else 0
        map_func = partial(
            chunk_texts_to_blocks,
            block_size=args.block_size,
            pad_token_id=pad_token_id,
        )

        lm_dataset = tokenized_dataset.map(
            map_func,
            batched=True,
            batch_size=args.slice_batch_size,
            num_proc=args.num_proc,
            desc=f"Chunking to blocks ({args.block_size})",
            remove_columns=tokenized_dataset.column_names
        )

        bin_path = output_path
        print(f"  -> Save to: {bin_path}")
        lm_dataset.save_to_disk(str(bin_path))

    if args.tokenize and args.mask_mode != "NONE":
        metrics_dataset = lm_dataset if args.slice else tokenized_dataset
        metrics = summarize_masking_metrics(metrics_dataset)
        print("Masking statistics (means over samples/blocks):")
        print(f"  token_num_mean: {metrics['token_num_mean']:.6f}")
        print(f"  masked_token_num_mean: {metrics['masked_token_num_mean']:.6f}")
        print(f"  masked_token_ratio_mean: {metrics['masked_token_ratio_mean']:.6f}")
        print(f"  masked_token_ratio_std: {metrics['masked_token_ratio_std']:.6f}")

    print("✅ Done！")


if __name__ == "__main__":
    main()
