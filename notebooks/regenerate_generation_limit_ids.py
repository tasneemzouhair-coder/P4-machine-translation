"""Diagnostic candidate generation-limit IDs for historical direct (B1) runs by regeneration.

recover_generation_limit_ids.py re-tokenizes saved text. That is exact only when decoding is
lossless; outputs containing special tokens (for example <unk>) lose tokens when decoded, so the
recovered count can be lower than the recorded count. For such runs this script regenerates the
outputs with the exact settings and batching of notebooks/05_Baseline_Models.ipynb and reads the
limit flag from the generated token IDs.

The output is a list of DIAGNOSTIC CANDIDATES. Two consistency checks are reported:
  1. whether the regenerated flag count equals the count recorded in the run metadata, and
  2. how many regenerated texts equal the saved predictions.
Passing both supports, but does not prove, that the candidates match the original run's flags,
because the original run recorded counts, not per-ID flags.

Inputs are private. The output CSV holds sample IDs and diagnostics only and is shared privately.

Usage (Colab, T4 GPU):
    python regenerate_generation_limit_ids.py \
        --dataset-zip P4_Persian_Korean_RC2_Team_Datasets.zip \
        --predictions baselines_predictions_PRIVATE.zip \
        --metadata-dir agg \
        --runs B1:fa_ko:in_domain B1:fa_ko:flores_devtest B1:ko_fa:in_domain \
        --output generation_limit_ids_regenerated_PRIVATE.csv
"""

import argparse
import hashlib
import io
import json
import random
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "facebook/nllb-200-distilled-600M"
MODEL_REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
GENERATION = {"num_beams": 4, "max_new_tokens": 128, "do_sample": False, "length_penalty": 1.0}
MAX_INPUT_TOKENS = 512
BATCH_SIZE = 16
SEED = 42
LANG = {"fa": "pes_Arab", "ko": "kor_Hang"}
DIRECTIONS = {"fa_ko": ("fa", "ko"), "ko_fa": ("ko", "fa")}
TEST_FILES = {"in_domain": ("test_in_domain.csv", "c18deb7dfde67ac8d4c5454479e6960f500523752553c01733da00ccb04d63bc"),
              "cross_domain": ("test_cross_domain.csv", "c11655df7047c16c42dc2e574e81e56187175d672ba5f3af1d08296479e13f9a")}
PACKAGE_SHA256 = "15447948bd310c092564f35394609b1d22a795cb0637bd42018aaafccf157a4b"
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES_SHA256 = "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_split(split, package):
    if split == "flores_devtest":
        path = Path("flores200_dataset.tar.gz")
        if not path.exists():
            path.write_bytes(requests.get(FLORES_URL, timeout=300).content)
        assert sha256(path.read_bytes()) == FLORES_SHA256, "FLORES checksum mismatch"
        texts = {}
        with tarfile.open(path, "r:gz") as tar:
            for code in ("pes_Arab", "kor_Hang"):
                member = [m for m in tar.getmembers() if m.isfile() and Path(m.name).name == f"{code}.devtest"][0]
                texts[code] = [l.rstrip("\r\n") for l in tar.extractfile(member).read().decode("utf-8").splitlines()]
        return pd.DataFrame({"sample_id": [f"FLORES200_devtest_{i:08d}" for i in range(len(texts["pes_Arab"]))],
                             "source": texts["pes_Arab"], "target": texts["kor_Hang"]})
    filename, expected = TEST_FILES[split]
    name = next(n for n in package.namelist() if Path(n).name == filename)
    raw = package.read(name)
    assert sha256(raw) == expected, f"{filename} checksum mismatch"
    return pd.read_csv(io.BytesIO(raw), dtype={"sample_id": str}, keep_default_na=False)


@torch.inference_mode()
def generate(model, tokenizer, texts, src_code, tgt_code, device):
    # Same procedure as translate_texts() in the baseline notebook
    tokenizer.src_lang = src_code
    forced_bos = tokenizer.convert_tokens_to_ids(tgt_code)
    lengths = [len(ids) for ids in tokenizer(list(texts), truncation=False, verbose=False)["input_ids"]]
    order = np.argsort(lengths, kind="stable")[::-1]
    predictions, hit = [None] * len(texts), [False] * len(texts)
    for start in range(0, len(texts), BATCH_SIZE):
        idx = order[start:start + BATCH_SIZE]
        enc = tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True,
                        truncation=True, max_length=MAX_INPUT_TOKENS).to(device)
        out = model.generate(**enc, forced_bos_token_id=forced_bos, **GENERATION)
        ended = (out[:, 1:] == tokenizer.eos_token_id).any(dim=1).tolist()
        for i, text, e in zip(idx, tokenizer.batch_decode(out, skip_special_tokens=True), ended):
            predictions[i] = text.strip()
            hit[i] = not e
    return predictions, hit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-zip", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True, help="B1:<direction>:<split>")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    package_bytes = args.dataset_zip.read_bytes()
    assert sha256(package_bytes) == PACKAGE_SHA256, "Team package checksum mismatch"
    package = zipfile.ZipFile(io.BytesIO(package_bytes))
    preds_zip = zipfile.ZipFile(args.predictions)
    meta = json.loads((args.metadata_dir / "B1_metadata.json").read_text(encoding="utf-8"))

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "Run on the same GPU type (Tesla T4) as the baseline run"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, revision=MODEL_REVISION,
                                                  dtype=torch.float16).to(device).eval()
    model.generation_config.max_length = None
    print("GPU:", torch.cuda.get_device_name(0))

    records, checks = [], []
    for run in args.runs:
        exp_id, direction, split = run.split(":")
        assert exp_id == "B1", "Only direct (B1) runs are supported"
        src, tgt = DIRECTIONS[direction]
        df = load_split(split, package)
        inputs = df["source"].tolist() if direction == "fa_ko" else df["target"].tolist()
        regenerated, hit = generate(model, tokenizer, inputs, LANG[src], LANG[tgt], device)

        saved = pd.read_csv(io.BytesIO(preds_zip.read(f"{exp_id}_{direction}_{split}.csv")),
                            dtype={"sample_id": str}, keep_default_na=False).set_index("sample_id")
        saved_text = saved.loc[df["sample_id"], "prediction"].tolist()
        identical = sum(a == b for a, b in zip(regenerated, saved_text))
        recorded = meta["runs"][f"{direction}/{split}"]["truncation_counts"]["output_hit_limit"]

        for sid, flag, text, old in zip(df["sample_id"], hit, regenerated, saved_text):
            if flag:
                records.append({"sample_id": sid, "model_id": exp_id, "direction": direction, "split": split,
                                "stage": "direct", "method": "regeneration",
                                "regenerated_text_matches_saved": text == old})
        checks.append({"run": run, "recorded": recorded, "regenerated_flags": int(sum(hit)),
                       "count_match": recorded == int(sum(hit)),
                       "identical_texts": identical, "total": len(df)})
        print(checks[-1])

    check_df = pd.DataFrame(checks)
    print("\n" + check_df.to_string(index=False))
    pd.DataFrame(records).to_csv(args.output, index=False)
    check_df.to_csv(args.output.with_name(args.output.stem + "_check.csv"), index=False)
    if check_df["count_match"].all() and (check_df["identical_texts"] == check_df["total"]).all():
        print(f"\nConsistency checks passed: counts equal the recorded counts and every regenerated text "
              f"equals the saved prediction. {len(records)} diagnostic candidate IDs written to {args.output}. "
              f"This supports, but does not prove, the original ID membership.")
    elif check_df["count_match"].all():
        print("\nCounts equal the recorded counts, but some regenerated texts differ from the saved predictions "
              "(GPU non-determinism). Treat the IDs as diagnostic candidates; see the per-ID column.")
    else:
        print("\nRegenerated counts differ from the recorded counts. Treat the IDs as weak diagnostic candidates only.")


if __name__ == "__main__":
    main()
