"""Embed a CSV/JSON/JSONL text column and add PCA/UMAP coordinates."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from umap import UMAP


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to a local Hugging Face model.")
    parser.add_argument(
        "--input", "--csv", dest="input_path", required=True,
        help="Input CSV, JSON, or JSONL file.",
    )
    parser.add_argument(
        "--column", default="text", help="Column containing the text to encode (default: text)."
    )
    parser.add_argument(
        "--output", default=None,
        help="Output path (default: <input_stem>_hidden_states with the input extension).",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--device", default=None, help="Device such as cuda, cuda:0, or cpu.")
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def encode_texts(texts, tokenizer, model, device, batch_size, max_length):
    embeddings = []
    for start in tqdm(range(0, len(texts), batch_size), desc="Encoding texts", unit="batch"):
        batch_texts = ["" if pd.isna(text) else str(text) for text in texts[start:start + batch_size]]
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)

        with torch.inference_mode():
            outputs = model(**inputs, return_dict=True)
            hidden_states = outputs.last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden_states.dtype)
            pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        embeddings.append(pooled.float().cpu().numpy())

    if not embeddings:
        raise ValueError("The input CSV contains no rows to encode.")
    return np.concatenate(embeddings, axis=0)


def add_coordinates(frame, embeddings, random_state):
    if len(embeddings) < 3:
        raise ValueError("At least 3 CSV rows are required to calculate 3D PCA and UMAP coordinates.")
    if embeddings.shape[1] < 3:
        raise ValueError(f"The model returned only {embeddings.shape[1]} hidden dimensions; 3 are required.")

    for n_components in (2, 3):
        coordinates = PCA(n_components=n_components).fit_transform(embeddings)
        axis_names = ("x", "y", "z")[:n_components]
        for axis, values in zip(axis_names, coordinates.T):
            frame[f"pca_{n_components}d_{axis}"] = values

        reducer = UMAP(
            n_components=n_components,
            n_neighbors=min(15, len(embeddings) - 1),
            init="random",
            random_state=random_state,
        )
        coordinates = reducer.fit_transform(embeddings)
        for axis, values in zip(axis_names, coordinates.T):
            frame[f"umap_{n_components}d_{axis}"] = values


def main():
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.max_length <= 0:
        raise ValueError("--max-length must be positive.")

    input_path = Path(args.input_path)
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(input_path)
    elif suffix in {".json", ".jsonl", ".ndjson"}:
        frame = pd.read_json(input_path, lines=suffix in {".jsonl", ".ndjson"})
    else:
        raise ValueError("Input file must have a .csv, .json, .jsonl, or .ndjson extension.")
    if args.column not in frame.columns:
        raise ValueError(f"Input file must contain a {args.column!r} column.")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype="auto",
    ).to(device)
    model.eval()
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has no pad token or EOS token for batching.")
        tokenizer.pad_token = tokenizer.eos_token

    embeddings = encode_texts(
        frame[args.column].tolist(), tokenizer, model, device, args.batch_size, args.max_length
    )
    add_coordinates(frame, embeddings, args.random_state)

    output_path = Path(args.output) if args.output else input_path.with_name(
        f"{input_path.stem}_hidden_states{input_path.suffix}"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".csv":
        frame.to_csv(output_path, index=False)
    elif output_path.suffix.lower() == ".json":
        frame.to_json(output_path, orient="records", force_ascii=False, indent=2)
    elif output_path.suffix.lower() in {".jsonl", ".ndjson"}:
        frame.to_json(output_path, orient="records", lines=True, force_ascii=False)
    else:
        raise ValueError("Output file must have a .csv, .json, .jsonl, or .ndjson extension.")
    print(f"Saved {len(frame)} rows with PCA and UMAP coordinates to {output_path}.")


if __name__ == "__main__":
    main()
