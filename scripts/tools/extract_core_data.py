
import argparse
import re
import nltk
from nltk.tokenize import sent_tokenize
from datasets import load_from_disk
from datasets.utils.logging import enable_progress_bar


# Special token: <1234>
SPECIAL_TOKEN_PATTERN = re.compile(r"<\d+>")

# Sentence splitting
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+|\n+")


def filter_by_replacement_rate(ds, threshold, num_proc):
    """Extract samples with a replacement rate below threshold."""
    enable_progress_bar()

    def condition(example):
        token_num = example["token_num"]

        if token_num == 0:
            return False

        rate = (
            example["replaced_ent_num"]
            + example["replaced_unk_num"]
        ) / token_num

        # if rate <= threshold:
            # print(f"Token num: {token_num}, Content_words_num: {example['content_words_num']}, Replaced ent num: {example['replaced_ent_num']}, Replaced unk num: {example['replaced_unk_num']}")
            # print(f"Replacement rate: {rate:.4f}")

        return rate <= threshold

    return ds.filter(
        condition,
        num_proc=num_proc,
        desc="Filtering low-replacement samples"
    )

def init_nltk():
    for resource in ["punkt", "punkt_tab"]:
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)

def split_into_sentences(text):
    """Split text into sentences using NLTK."""
    return [
        s.strip()
        for s in sent_tokenize(text, language="english")
        if s.strip()
    ]


def extract_clean_sentences(ds, num_proc, batch_size=1000):
    """Extract sentences without special tokens."""
    enable_progress_bar()

    def process_batch(batch, indices):
        output = {
            "text": [],
            "source_idx": []
        }

        for text, core, idx in zip(
            batch["text"],
            batch["core"],
            indices
        ):
            text_sentences = split_into_sentences(text)
            core_sentences = split_into_sentences(core)

            # Avoid incorrect sentence alignment
            if len(text_sentences) != len(core_sentences):
                # print(
                #     f"Skipping sample {idx} due to sentence count mismatch: "
                #     f"text has {len(text_sentences)} sentences, "
                #     f"core has {len(core_sentences)} sentences."
                # )
                continue

            for text_sent, core_sent in zip(
                text_sentences,
                core_sentences
            ):
                if SPECIAL_TOKEN_PATTERN.search(core_sent):
                    continue

                if len(text_sent.split()) < 2:
                    continue
                output["text"].append(text_sent)
                output["source_idx"].append(idx)

        return output

    return ds.map(
        process_batch,
        batched=True,
        with_indices=True,
        batch_size=batch_size,
        remove_columns=ds.column_names,
        num_proc=num_proc,
        desc="Extracting clean sentences"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Dataset filtering and sentence extraction"
    )

    parser.add_argument(
        "--input-data",
        type=str,
        required=True,
        help="Input Hugging Face Dataset path"
    )

    parser.add_argument(
        "--data-limit",
        type=int,
        default=0,
        help="Maximum number of samples (0 means unlimited)"
    )

    parser.add_argument(
        "--low-replace",
        type=float,
        default=0.1,
        help="Replacement rate threshold"
    )

    parser.add_argument(
        "--ds-replace",
        type=str,
        required=True,
        help="Output path for low-replacement dataset"
    )

    parser.add_argument(
        "--ds-sent",
        type=str,
        required=True,
        help="Output path for clean sentence dataset"
    )

    parser.add_argument(
        "--num-proc",
        type=int,
        default=8,
        help="Number of processes"
    )

    return parser.parse_args()


def main():
    args = parse_args()
    init_nltk()

    if args.data_limit < 0:
        raise ValueError("--data-limit must be >= 0")

    if args.low_replace < 0:
        raise ValueError("--low-replace must be >= 0")

    print(f"Loading dataset from {args.input_data}")
    ds = load_from_disk(args.input_data)

    # Apply data limit
    if args.data_limit > 0:
        ds = ds.select(range(min(args.data_limit, len(ds))))

    print(f"Input dataset size: {len(ds)}")

    # 1. Low-replacement subset
    print("\nExtracting low-replacement subset...")

    ds_replace = filter_by_replacement_rate(
        ds,
        threshold=args.low_replace,
        num_proc=args.num_proc
    )

    ds_replace.save_to_disk(args.ds_replace)

    low_ratio = len(ds_replace) / len(ds)
    print(f"Low-replacement dataset size: {len(ds_replace)}({low_ratio:.2%} of original)")
    print(f"Saved to: {args.ds_replace}")

    # 2. Clean sentence subset
    # print("\nExtracting clean sentences...")

    # ds_sent = extract_clean_sentences(
    #     ds,
    #     num_proc=args.num_proc
    # )

    # ds_sent.save_to_disk(args.ds_sent)

    # print(f"Sentence dataset size: {len(ds_sent)}")
    # print(f"Saved to: {args.ds_sent}")


if __name__ == "__main__":
    main()
