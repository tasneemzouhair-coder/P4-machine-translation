"""Generate direction-tagged NLLB predictions and an integrity report."""

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_rows(path):
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [row.get("sample_id", "") for row in rows]
    if not rows or any(not sample_id for sample_id in ids):
        raise ValueError(f"Missing rows or sample_id values in {path}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate sample_id values in {path}")
    return rows


def generate_batch(model, tokenizer, sources, device, tgt_lang, max_input,
                   max_new_tokens, num_beams):
    tokenizer.tgt_lang = tgt_lang
    forced_bos = tokenizer.convert_tokens_to_ids(tgt_lang)
    full = tokenizer(sources, truncation=False, padding=False)
    truncated = sum(len(ids) > max_input for ids in full["input_ids"])
    encoded = tokenizer(
        sources, return_tensors="pt", truncation=True,
        max_length=max_input, padding=True,
    ).to(device)
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            length_penalty=1.0,
            forced_bos_token_id=forced_bos,
        )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
    limit_hits = sum(len(sequence) >= max_new_tokens + 1 for sequence in generated)
    return decoded, truncated, limit_hits, elapsed_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Fine-tuned checkpoint directory")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "persian_korean_config.json"))
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--mode", default="smoke", choices=["smoke", "standard"])
    parser.add_argument("--experiment", required=True, choices=["E1", "E2", "E3"])
    parser.add_argument("--direction", required=True, choices=["fa_ko", "ko_fa", "both"])
    parser.add_argument("--splits", default="test_in_domain,test_cross_domain")
    parser.add_argument("--output-dir", default=os.environ.get(
        "P4_PRIVATE_OUTPUT_ROOT", str(PROJECT_ROOT / "results" / "fine_tuning" / "predictions")
    ))
    parser.add_argument("--num-beams", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--max-samples", type=int, help="Limit smoke generation for checkpoint verification")
    args = parser.parse_args()

    if args.mode == "standard" and "P4_PRIVATE_OUTPUT_ROOT" not in os.environ:
        # An explicit --output-dir is accepted; otherwise don't write sentence-level
        # final predictions into the repository checkout.
        import sys
        if "--output-dir" not in sys.argv:
            parser.error("Set P4_PRIVATE_OUTPUT_ROOT or pass an approved private --output-dir for standard runs")

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    if (Path(args.checkpoint) / "adapter_config.json").exists():
        from peft import PeftModel
        base = AutoModelForSeq2SeqLM.from_pretrained(
            config["tokenizer"]["model_id"],
            revision=config["tokenizer"]["revision"],
        )
        model = PeftModel.from_pretrained(base, args.checkpoint).to(device)
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(args.checkpoint).to(device)
    model.eval()

    source_codes = {
        "fa_ko": (config["languages"]["source"]["nllb_code"], config["languages"]["target"]["nllb_code"]),
        "ko_fa": (config["languages"]["target"]["nllb_code"], config["languages"]["source"]["nllb_code"]),
    }
    directions = ["fa_ko", "ko_fa"] if args.direction == "both" else [args.direction]
    eval_config = config.get("evaluation", {})
    max_input = int(eval_config.get("max_input_length", 512))
    max_new_tokens = args.max_new_tokens or int(eval_config.get("max_new_tokens", 128))
    num_beams = args.num_beams or int(eval_config.get("num_beams", 4))
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    for split in [part.strip() for part in args.splits.split(",") if part.strip()]:
        test_path = Path(args.data_root) / "processed" / args.mode / f"{split}.csv"
        rows = load_rows(test_path)
        if args.max_samples is not None:
            if args.mode != "smoke":
                parser.error("--max-samples is only allowed in smoke mode")
            rows = rows[:args.max_samples]
        for direction in directions:
            src_lang, tgt_lang = source_codes[direction]
            tokenizer.src_lang = src_lang
            all_predictions = []
            report = {
                "model": args.experiment,
                "direction": direction,
                "split": split,
                "device": device,
                "precision": "fp32",
                "hardware": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
                "torch_version": str(torch.__version__),
                "transformers_version": transformers.__version__,
                "tokenizer": str(Path(args.checkpoint).resolve()),
                "timer_boundary": "model.generate only; excludes tokenization, model load and warm-up",
                "warmup_batches": 0,
                "batch_size": args.batch_size,
                "num_beams": num_beams,
                "max_input_tokens": max_input,
                "max_new_tokens": max_new_tokens,
                "expected_ids": [row["sample_id"] for row in rows],
                "completed_ids": [],
                "input_truncation_count": 0,
                "generation_limit_hit_count": 0,
                "empty_output_ids": [],
                "failed_ids": [],
                "retries": 0,
                "latency_ms_total": 0.0,
            }
            for start in range(0, len(rows), args.batch_size):
                batch = rows[start:start + args.batch_size]
                sources = [row["target"] if direction == "ko_fa" else row["source"] for row in batch]
                try:
                    predictions, truncated, limit_hits, elapsed = generate_batch(
                        model, tokenizer, sources, device, tgt_lang, max_input,
                        max_new_tokens, num_beams,
                    )
                except Exception as batch_error:
                    report["retries"] += 1
                    predictions = []
                    truncated = limit_hits = elapsed = 0
                    for row, source in zip(batch, sources):
                        try:
                            one, one_truncated, one_hits, one_elapsed = generate_batch(
                                model, tokenizer, [source], device, tgt_lang, max_input,
                                max_new_tokens, num_beams,
                            )
                            predictions.extend(one)
                            truncated += one_truncated
                            limit_hits += one_hits
                            elapsed += one_elapsed
                        except Exception as item_error:
                            report["failed_ids"].append({
                                "sample_id": row["sample_id"],
                                "batch_error": repr(batch_error),
                                "retry_error": repr(item_error),
                            })
                            predictions.append(None)
                report["input_truncation_count"] += truncated
                report["generation_limit_hit_count"] += limit_hits
                report["latency_ms_total"] += elapsed
                for row, prediction in zip(batch, predictions):
                    all_predictions.append((row, prediction or "", elapsed / max(1, len(batch))))
                    if prediction is not None:
                        report["completed_ids"].append(row["sample_id"])
                    if prediction == "":
                        report["empty_output_ids"].append(row["sample_id"])

            out_path = output_root / f"{args.experiment}_{direction}_{split.replace('test_', '')}.csv"
            with out_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(["sample_id", "model_id", "direction", "prediction", "latency_ms"])
                for row, prediction, latency in all_predictions:
                    writer.writerow([row["sample_id"], args.experiment, direction, prediction, f"{latency:.2f}"])
            report["duplicate_completed_ids"] = len(report["completed_ids"]) - len(set(report["completed_ids"]))
            report["missing_ids"] = sorted(set(report["expected_ids"]) - set(report["completed_ids"]))
            report["checkpoint"] = str(Path(args.checkpoint).resolve())
            report["test_data_sha256"] = __import__("hashlib").sha256(test_path.read_bytes()).hexdigest()
            report["code_sha256"] = __import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest()
            report_path = out_path.with_suffix(".report.json")
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Wrote {out_path} ({len(all_predictions)} predictions); report: {report_path}")


if __name__ == "__main__":
    main()
