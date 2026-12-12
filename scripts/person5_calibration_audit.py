"""Check private calibration forms; print aggregate integrity counts only."""
import argparse
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

REQUIRED = {
    "mapping": {"review_id", "sample_id", "direction", "split", "candidate_A_system", "candidate_B_system"},
    "target": {"review_id", "direction", "split", "reference", "candidate_A", "candidate_B"},
    "source": {"review_id", "direction", "split", "source", "reference", "source_english_gloss", "reference_english_gloss", "reference_status_VALID_DEFECTIVE_UNCERTAIN"},
    "manifest": {"sample_id", "split"},
}


def read_csv(stream, required):
    reader = csv.DictReader(stream)
    if not reader.fieldnames or not required <= set(reader.fieldnames):
        raise ValueError("Missing required CSV columns")
    rows = list(reader)
    if not rows:
        raise ValueError("Empty CSV")
    return rows


def indexed(rows, key):
    out = {}
    for row in rows:
        value = row[key]
        if not value or value in out:
            raise ValueError("Missing or duplicate key")
        out[value] = row
    return out


def audit(paths, predictions=None):
    data = {}
    for kind, path in paths.items():
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            data[kind] = read_csv(stream, REQUIRED[kind])
    for kind in ("target", "source"):
        if {"candidate_A_system", "candidate_B_system", "model_id"} & set(data[kind][0]):
            raise ValueError("Reviewer form contains a system identity column")
    mapping = indexed(data["mapping"], "review_id")
    target = indexed(data["target"], "review_id")
    source = indexed(data["source"], "review_id")
    manifest = indexed(data["manifest"], "sample_id")
    if set(mapping) != set(target) or set(mapping) != set(source):
        raise ValueError("Review IDs differ across files")
    pairs = defaultdict(set)
    counts = Counter()
    texts = defaultdict(dict)
    identical = 0
    blank_candidates = 0
    for key, m in mapping.items():
        t, s = target[key], source[key]
        if m["sample_id"] not in manifest or manifest[m["sample_id"]]["split"] != m["split"]:
            raise ValueError("Manifest sample or split mismatch")
        if m["direction"] not in {"fa_ko", "ko_fa"} or m["split"] not in {"in_domain", "cross_domain", "flores_devtest"}:
            raise ValueError("Unexpected direction or split")
        if any(m[col] != row[col] for row in (s, t) for col in ("direction", "split")):
            raise ValueError("Form metadata mismatch")
        if {m["candidate_A_system"], m["candidate_B_system"]} != {"B1", "B2"}:
            raise ValueError("Mapping is not B1 versus B2")
        if not s["source"].strip() or not s["reference"].strip() or not t["reference"].strip():
            raise ValueError("Empty source or reference")
        if s["reference"] != t["reference"]:
            raise ValueError("Reference differs between forms")
        if m["direction"] in pairs[m["sample_id"]]:
            raise ValueError("Repeated directional sample")
        pairs[m["sample_id"]].add(m["direction"])
        texts[m["sample_id"]][m["direction"]] = (s["source"], s["reference"])
        counts[(m["split"], m["direction"])] += 1
        identical += t["candidate_A"] == t["candidate_B"]
        blank_candidates += sum(not t[f"candidate_{letter}"].strip() for letter in ("A", "B"))
    if set(pairs) != set(manifest) or any(v != {"fa_ko", "ko_fa"} for v in pairs.values()):
        raise ValueError("Manifest coverage or reverse-direction pairing mismatch")
    if any(v["fa_ko"] != tuple(reversed(v["ko_fa"])) for v in texts.values()):
        raise ValueError("Source/reference texts do not reverse consistently")
    candidate_checks = None
    if predictions:
        candidate_checks = 0
        cache = {}
        with ZipFile(predictions) as z:
            if len(z.namelist()) != len(set(z.namelist())):
                raise ValueError("Duplicate prediction archive member")
            for key, m in mapping.items():
                for letter in ("A", "B"):
                    model = m[f"candidate_{letter}_system"]
                    name = f"{model}_{m['direction']}_{m['split']}.csv"
                    if name not in cache:
                        with z.open(name) as raw:
                            rows = read_csv(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""), {"sample_id", "model_id", "direction", "prediction"})
                        cache[name] = indexed(rows, "sample_id")
                        if any(row["model_id"] != model or row["direction"] != m["direction"] for row in rows):
                            raise ValueError("Prediction metadata mismatch")
                    if m["sample_id"] not in cache[name] or cache[name][m["sample_id"]]["prediction"] != target[key][f"candidate_{letter}"]:
                        raise ValueError("Candidate prediction missing or mismatched")
                    candidate_checks += 1
    return {"bilingual_pairs": len(pairs), "directional_items": len(mapping), "counts_by_split_direction": {f"{a}:{b}": n for (a,b),n in sorted(counts.items())}, "identical_candidate_items": identical, "blank_candidate_outputs": blank_candidates, "candidate_predictions_checked": candidate_checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in REQUIRED:
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--predictions", help="optional private Person 2 prediction ZIP")
    args = parser.parse_args()
    try:
        print(json.dumps(audit({key: getattr(args, key) for key in REQUIRED}, args.predictions), indent=2))
    except (ValueError, KeyError, OSError) as e:
        parser.exit(1, f"Audit failed: {e}\n")


if __name__ == "__main__":
    main()
