"""Reconstruct diagnostic candidate IDs for the generation-limit counts of the historical B1/B2 run.

The historical baseline run recorded only the NUMBER of outputs that reached max_new_tokens
without an end-of-sentence token, not their sample IDs. This script re-tokenizes the saved
outputs with the pinned NLLB tokenizer and lists those whose length is consistent with hitting
the limit. The result is a list of DIAGNOSTIC CANDIDATES for review. Recovered counts that equal
the recorded counts are a consistency check only; they do not prove that the same sentences were
flagged in the original run. (The updated notebook logs these IDs directly during generation.)

A candidate means "review this output"; it does not by itself show a repetition loop or a
truncated translation.

Inputs are private (sentence-level predictions). The output CSV contains sample IDs and
diagnostics only, but it is written outside version control and shared privately.

Usage (Colab or any machine with access to the Hugging Face Hub):
    pip install transformers==5.24.1 sentencepiece==0.2.3
    python scripts/recover_generation_limit_ids.py \
        --predictions baselines_predictions_PRIVATE.zip \
        --metadata-dir results/baselines \
        --output results/predictions/baselines/generation_limit_ids_PRIVATE.csv
"""

import argparse
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

MODEL_NAME = "facebook/nllb-200-distilled-600M"
MODEL_REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
MAX_NEW_TOKENS = 128
# Generated sequence = forced target-language token + content tokens (+ EOS if finished).
# Hitting the limit without EOS therefore leaves MAX_NEW_TOKENS - 1 content tokens.
CONTENT_LIMIT = MAX_NEW_TOKENS - 1

LANG = {"fa": "pes_Arab", "ko": "kor_Hang", "en": "eng_Latn"}
DIRECTIONS = {"fa_ko": ("fa", "ko"), "ko_fa": ("ko", "fa")}
SPLITS = ["in_domain", "cross_domain", "flores_devtest"]


def repeated_4gram_share(tokens):
    grams = [tuple(tokens[i:i + 4]) for i in range(len(tokens) - 3)]
    if not grams:
        return 0.0
    counts = Counter(grams)
    return round(sum(c for c in counts.values() if c > 1) / len(grams), 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    metadata = {e: json.loads((args.metadata_dir / f"{e}_metadata.json").read_text(encoding="utf-8"))
                for e in ("B1", "B2")}

    records, checks = [], []
    with zipfile.ZipFile(args.predictions) as archive:
        for exp_id in ("B1", "B2"):
            for direction, (src, tgt) in DIRECTIONS.items():
                for split in SPLITS:
                    name = f"{exp_id}_{direction}_{split}.csv"
                    df = pd.read_csv(io.BytesIO(archive.read(name)), dtype={"sample_id": str},
                                     keep_default_na=False)
                    truncation = metadata[exp_id]["runs"][f"{direction}/{split}"]["truncation_counts"]

                    if exp_id == "B1":
                        stages = [("direct", "prediction", LANG[tgt], truncation["output_hit_limit"])]
                    else:
                        stages = [
                            ("stage1_to_english", "pivot_text", LANG["en"],
                             truncation["stage1_to_english"]["output_hit_limit"]),
                            ("stage2_from_english", "prediction", LANG[tgt],
                             truncation["stage2_from_english"]["output_hit_limit"]),
                        ]

                    for stage, column, lang_code, recorded in stages:
                        flagged = 0
                        for sample_id, text in zip(df["sample_id"], df[column]):
                            tokenizer.src_lang = lang_code
                            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                            if len(ids) >= CONTENT_LIMIT:
                                flagged += 1
                                records.append({
                                    "sample_id": sample_id, "model_id": exp_id, "direction": direction,
                                    "split": split, "stage": stage, "retokenized_content_tokens": len(ids),
                                    "repeated_4gram_share": repeated_4gram_share(ids),
                                })
                        checks.append({"model_id": exp_id, "direction": direction, "split": split,
                                       "stage": stage, "recorded": recorded, "recovered": flagged,
                                       "match": recorded == flagged})

    check_df = pd.DataFrame(checks)
    print(check_df.to_string(index=False))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.output, index=False)
    check_path = args.output.with_name(args.output.stem + "_count_check.csv")
    check_df.to_csv(check_path, index=False)

    if check_df["match"].all():
        print(f"\nRecovered counts equal the recorded counts for every file and stage. "
              f"{len(records)} diagnostic candidate IDs written to {args.output}. Matching counts do not "
              f"prove the original ID membership.")
    else:
        print("\nRecovered counts differ from the recorded counts for the rows marked False (decoding can "
              "drop special tokens, so text length does not always reproduce the generated token count). "
              "All IDs are diagnostic candidates only; see regenerate_generation_limit_ids.py.")


if __name__ == "__main__":
    main()
