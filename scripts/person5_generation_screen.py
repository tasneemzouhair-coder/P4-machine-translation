"""Aggregate diagnostic candidate repetition without exporting translations or IDs."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

STAGES = {"B1": {"direct"}, "B2": {"stage1_to_english", "stage2_from_english"}}
DIRECTIONS = {"fa_ko", "ko_fa"}
SPLITS = {"in_domain", "cross_domain", "flores_devtest"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def repeated_fourgram(text):
    words = text.split()
    counts = Counter(tuple(words[i:i + 4]) for i in range(max(0, len(words) - 3)))
    return max(counts.values(), default=0) >= 3


def csv_rows(stream, required):
    reader = csv.DictReader(stream)
    if not reader.fieldnames or not required.issubset(reader.fieldnames):
        raise ValueError("Missing required CSV columns")
    return list(reader)


def screen(flags_path, predictions_path):
    with open(flags_path, encoding="utf-8-sig", newline="") as stream:
        flags = csv_rows(stream, {"sample_id", "model_id", "direction", "split", "stage"})
    if not flags:
        raise ValueError("Candidate file is empty")
    groups = defaultdict(lambda: [0, 0])
    files, seen, unique_items = {}, set(), set()
    with zipfile.ZipFile(predictions_path) as archive:
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Duplicate archive member")
        for row in flags:
            model, direction, split, stage, sample = (row[k] for k in ("model_id", "direction", "split", "stage", "sample_id"))
            if model not in STAGES or stage not in STAGES[model] or direction not in DIRECTIONS or split not in SPLITS or not sample:
                raise ValueError("Invalid candidate metadata")
            key = (model, direction, split, sample, stage)
            if key in seen:
                raise ValueError("Duplicate candidate event")
            seen.add(key)
            unique_items.add(key[:-1])
            name = f"{model}_{direction}_{split}.csv"
            if name not in files:
                with archive.open(name) as raw:
                    predictions = csv_rows(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""), {"sample_id", "model_id", "direction", "prediction"} | ({"pivot_text"} if model == "B2" else set()))
                index = {}
                for prediction in predictions:
                    item = prediction["sample_id"]
                    if not item or item in index or prediction["model_id"] != model or prediction["direction"] != direction:
                        raise ValueError("Invalid or duplicate prediction metadata")
                    index[item] = prediction
                files[name] = index
            if sample not in files[name]:
                raise ValueError("Candidate missing from predictions")
            prediction = files[name][sample]
            text = prediction["pivot_text"] if stage == "stage1_to_english" else prediction["prediction"]
            if not text.strip():
                raise ValueError("Candidate stage text is empty")
            group = groups[(model, stage)]
            group[0] += 1
            group[1] += int(repeated_fourgram(text))
    summary = [{"model_id": model, "stage": stage, "candidate_events": counts[0], "repeated_4gram_events": counts[1]} for (model, stage), counts in sorted(groups.items())]
    return summary, len(seen), len(unique_items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("flags", "predictions", "summary", "manifest"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.flags, args.predictions, args.summary, args.manifest)]
    if len(set(paths)) != len(paths):
        parser.error("Inputs and outputs must be distinct paths")
    rows, events, unique = screen(args.flags, args.predictions)
    for path in (args.summary, args.manifest):
        path.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model_id", "stage", "candidate_events", "repeated_4gram_events"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    manifest = {"candidate_file_sha256": sha256(args.flags), "predictions_zip_sha256": sha256(args.predictions), "candidate_events": events, "unique_model_direction_split_items": unique, "repeated_4gram_events": sum(row["repeated_4gram_events"] for row in rows), "method": "whitespace-split, exact four-word window appears at least three times within the stage text"}
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
