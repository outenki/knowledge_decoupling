"""Recover per-sample original-word to random-ID maps from core JSON/JSONL data."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm

import spacy


PLACEHOLDER_RE = re.compile(r"<\d+>")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "-i", required=True, help="Input JSON or JSONL file with text and core fields.")
    parser.add_argument("--output", "-o", default=None, help="Output JSON report path.")
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    return parser.parse_args()


def load_records(path: Path):
    def load_json_lines():
        records = []
        with path.open(encoding="utf-8") as input_file:
            for line_number, line in enumerate(input_file, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON on line {line_number} of {path}: {error}"
                    ) from error
        return records

    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return load_json_lines()
    if path.suffix.lower() == ".json":
        with path.open(encoding="utf-8") as input_file:
            try:
                value = json.load(input_file)
            except json.JSONDecodeError:
                # Some datasets use a .json extension for JSONL files.
                return load_json_lines()
        if isinstance(value, list):
            return value
        if isinstance(value, dict) and "text" in value and "core" in value:
            return [value]
        raise ValueError("JSON input must be a record with text/core fields or a list of such records.")
    raise ValueError("Input must have a .json, .jsonl, or .ndjson extension.")


def recover_mapping(text: str, core: str, nlp):
    """Use unchanged core substrings as anchors to locate replaced text spans."""
    matches = list(PLACEHOLDER_RE.finditer(core))
    mapping = defaultdict(set)
    if not matches:
        if text != core:
            print(f"Text: {text}")
            print(f"Core: {core}")
            print("No <ID> placeholders found in core, but text differs from core.")
            raise ValueError("core has no <ID> placeholders, and text differs from core")
        return mapping, 0

    # Consecutive placeholders with no unchanged characters between them form
    # one capture span; spaCy then splits that original span into source tokens.
    pattern_parts = ["^"]
    groups = []
    cursor = 0
    for match in tqdm(matches, desc="Recovering replacement spans", unit="span", leave=False):
        unchanged = core[cursor:match.start()]
        pattern_parts.append(re.escape(unchanged))
        if groups and not unchanged:
            groups[-1][1].append(match.group())
        else:
            group_name = f"replaced_{len(groups)}"
            pattern_parts.append(f"(?P<{group_name}>.*?)")
            groups.append([group_name, [match.group()]])
        cursor = match.end()
    pattern_parts.append(re.escape(core[cursor:]))
    pattern_parts.append("$")

    anchor_match = re.match("".join(pattern_parts), text, flags=re.DOTALL)
    if anchor_match is None:
        raise ValueError("could not match unchanged core text against the original text")

    replacement_count = 0
    for group_name, ids in tqdm(
        groups,
        desc="Recovering replacement spans",
        unit="span",
        leave=False,
    ):
        source_tokens = [token.text for token in nlp.make_doc(anchor_match.group(group_name))]
        if len(source_tokens) != len(ids):
            raise ValueError(
                f"replacement span has {len(source_tokens)} source tokens but "
                f"{len(ids)} placeholders ({anchor_match.group(group_name)!r})"
            )
        for word, placeholder in zip(source_tokens, ids):
            mapping[word.lower()].add(placeholder)
            replacement_count += 1
    print(f"Recovered {replacement_count} replaced words from {len(mapping)} unique words.")
    return mapping, replacement_count


def main():
    args = parse_args()
    input_path = Path(args.input)
    print(f"Loading records from {input_path}...")
    records = load_records(input_path)
    nlp = spacy.load(args.spacy_model, disable=["tagger", "parser", "ner", "lemmatizer"])

    samples = []
    global_word_ids = defaultdict(set)
    signature_to_samples = defaultdict(list)
    alignment_errors = []

    print(f"Analyzing {len(records)} samples...")
    for index, record in enumerate(records):
        text = record.get("text")
        core = record.get("core")
        if not isinstance(text, str) or not isinstance(core, str):
            alignment_errors.append({
                "sample_index": index,
                "error": "record must contain string-valued text and core fields",
            })
            print(f"Skipping sample {index + 1}/{len(records)} due to missing or invalid text/core fields.")
            continue

        try:
            print(f"Recovering mapping for sample {index + 1}/{len(records)}...")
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
