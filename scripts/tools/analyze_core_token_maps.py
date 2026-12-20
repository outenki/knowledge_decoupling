"""Recover per-sample original-word to random-ID maps from core JSON/JSONL data."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import spacy


PLACEHOLDER_RE = re.compile(r"<\d+>")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "-i", required=True, help="Input JSON or JSONL file with text and core fields.")
    parser.add_argument("--output", "-o", default=None, help="Output JSON report path.")
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    return parser.parse_args()


def load_records(path: Path):
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        with path.open(encoding="utf-8") as input_file:
            return [json.loads(line) for line in input_file if line.strip()]
    if path.suffix.lower() == ".json":
        with path.open(encoding="utf-8") as input_file:
            value = json.load(input_file)
        if isinstance(value, list):
            return value
        if isinstance(value, dict) and "text" in value and "core" in value:
            return [value]
        raise ValueError("JSON input must be a record with text/core fields or a list of such records.")
    raise ValueError("Input must have a .json, .jsonl, or .ndjson extension.")


def token_texts_in_core(core: str, nlp):
    """Tokenize normal spans while keeping each <ID> placeholder as one token."""
    tokens = []
    cursor = 0
    for match in PLACEHOLDER_RE.finditer(core):
        tokens.extend(token.text for token in nlp.make_doc(core[cursor:match.start()]))
        tokens.append(match.group())
        cursor = match.end()
    tokens.extend(token.text for token in nlp.make_doc(core[cursor:]))
    return tokens


def recover_mapping(text: str, core: str, nlp):
    source_tokens = [token.text for token in nlp.make_doc(text)]
    core_tokens = token_texts_in_core(core, nlp)
    if len(source_tokens) != len(core_tokens):
        raise ValueError(
            f"token alignment failed: text has {len(source_tokens)} tokens, "
            f"core has {len(core_tokens)} tokens"
        )

    mapping = defaultdict(set)
    replacement_count = 0
    for word, core_token in zip(source_tokens, core_tokens):
        if PLACEHOLDER_RE.fullmatch(core_token):
            mapping[word.lower()].add(core_token)
            replacement_count += 1
    return mapping, replacement_count


def main():
    args = parse_args()
    input_path = Path(args.input)
    records = load_records(input_path)
    nlp = spacy.load(args.spacy_model, disable=["tagger", "parser", "ner", "lemmatizer"])

    samples = []
    global_word_ids = defaultdict(set)
    signature_to_samples = defaultdict(list)
    alignment_errors = []

    for index, record in enumerate(records):
        text = record.get("text")
        core = record.get("core")
        if not isinstance(text, str) or not isinstance(core, str):
            alignment_errors.append({
                "sample_index": index,
                "error": "record must contain string-valued text and core fields",
            })
            continue

        try:
            mapping, replacement_count = recover_mapping(text, core, nlp)
        except ValueError as error:
            alignment_errors.append({"sample_index": index, "error": str(error)})
            continue

        mapping_json = {word: sorted(ids, key=lambda value: int(value[1:-1])) for word, ids in sorted(mapping.items())}
        conflicts = {word: ids for word, ids in mapping_json.items() if len(ids) > 1}
        signature = json.dumps(mapping_json, ensure_ascii=False, sort_keys=True)
        signature_to_samples[signature].append(index)
        for word, ids in mapping.items():
            global_word_ids[word].update(ids)
        samples.append({
            "sample_index": index,
            "replaced_word_count": len(mapping),
            "replacement_occurrence_count": replacement_count,
            "mapping": mapping_json,
            "within_sample_conflicts": conflicts,
        })

    duplicate_map_groups = [
        {"sample_indices": indices, "mapping": json.loads(signature)}
        for signature, indices in signature_to_samples.items()
        if len(indices) > 1
    ]
    shared_word_ids = {
        word: sorted(ids, key=lambda value: int(value[1:-1]))
        for word, ids in sorted(global_word_ids.items())
        if len(ids) > 1
    }
    report = {
        "input": str(input_path),
        "sample_count": len(records),
        "analyzed_sample_count": len(samples),
        "alignment_error_count": len(alignment_errors),
        "summary": {
            "all_analyzed_samples_have_unique_maps": len(signature_to_samples) == len(samples),
            "duplicate_map_groups": duplicate_map_groups,
            "words_with_multiple_ids_across_samples": shared_word_ids,
            "all_shared_words_keep_the_same_ids_across_samples": not shared_word_ids,
        },
        "alignment_errors": alignment_errors,
        "samples": samples,
    }

    output_path = Path(args.output) if args.output else input_path.with_name(
        f"{input_path.stem}_map_analysis.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(report, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")

    print(f"Analyzed {len(samples)} of {len(records)} samples; alignment errors: {len(alignment_errors)}.")
    print(
        "Every sample has a unique complete map: "
        f"{report['summary']['all_analyzed_samples_have_unique_maps']}"
    )
    print(
        "Shared words always keep the same ID across samples: "
        f"{report['summary']['all_shared_words_keep_the_same_ids_across_samples']}"
    )
    print(f"Saved report to {output_path}.")


if __name__ == "__main__":
    main()
