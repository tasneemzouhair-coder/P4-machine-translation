"""Train one bidirectional NLLB checkpoint for a selected P4 condition.

Standard runs require the agreed, overlap-corrected RC2 release. Smoke runs
use a deterministic small subset and freeze the encoder on CPU.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import psutil
import sacrebleu
import torch
import transformers

try:
    from .audit_training_overlap import pair_key
except ImportError:
    from audit_training_overlap import pair_key
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


EXPERIMENT_FILES = {
    "E1": "train_unfiltered_{size}.csv",
    "E2": "train_quality_070_{size}.csv",
    "E3": "train_quality_080_{size}.csv",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path):
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"sample_id", "source", "target", "corpus", "pair_id"}
    missing = required - set(rows[0]) if rows else required
    if missing:
        raise ValueError(f"{path} is empty or missing required columns: {sorted(missing)}")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate sample_id values in {path}")
    return rows


def expand_directions(rows):
    """Return both directions while retaining a stable source-pair identity."""
    expanded = []
    for row in rows:
        for direction, source, target in (
            ("fa_ko", row["source"], row["target"]),
            ("ko_fa", row["target"], row["source"]),
        ):
            expanded.append({
                **row,
                "source": source,
                "target": target,
                "direction": direction,
                "directional_id": f"{row['sample_id']}::{direction}",
            })
    return expanded


def collate_translation(batch, pad_id):
    return {
        "input_ids": pad_sequence(
            [item["input_ids"] for item in batch], batch_first=True,
            padding_value=pad_id,
        ),
        "attention_mask": pad_sequence(
            [item["attention_mask"] for item in batch], batch_first=True,
            padding_value=0,
        ),
        "labels": pad_sequence(
            [item["labels"] for item in batch], batch_first=True,
            padding_value=-100,
        ),
        "directions": [item["direction"] for item in batch],
        "references": [item["reference"] for item in batch],
        "sample_ids": [item["sample_id"] for item in batch],
    }


class EncodedPairs(Dataset):
    def __init__(self, rows, tokenizer, directions, max_source, max_target):
        self.examples = []
        self.length_stats = {
            "source_tokens": [], "target_tokens": [],
            "source_truncated": 0, "target_truncated": 0,
        }
        for row in rows:
            direction = row["direction"]
            langs = directions[direction]
            tokenizer.src_lang = langs["source"]
            tokenizer.tgt_lang = langs["target"]
            src_full = tokenizer(row["source"], add_special_tokens=True)["input_ids"]
            tgt_full = tokenizer(text_target=row["target"], add_special_tokens=True)["input_ids"]
            src = tokenizer(
                row["source"], truncation=True, max_length=max_source,
                add_special_tokens=True,
            )["input_ids"]
            tgt = tokenizer(
                text_target=row["target"], truncation=True, max_length=max_target,
                add_special_tokens=True,
            )["input_ids"]
            self.length_stats["source_tokens"].append(len(src))
            self.length_stats["target_tokens"].append(len(tgt))
            self.length_stats["source_truncated"] += len(src_full) > max_source
            self.length_stats["target_truncated"] += len(tgt_full) > max_target
            self.examples.append({
                "input_ids": torch.tensor(src, dtype=torch.long),
                "attention_mask": torch.ones(len(src), dtype=torch.long),
                "labels": torch.tensor(tgt, dtype=torch.long),
                "direction": direction,
                "reference": row["target"],
                "sample_id": row["directional_id"],
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def summarize_lengths(stats):
    result = {}
    for name in ("source_tokens", "target_tokens"):
        values = np.asarray(stats[name], dtype=np.int32)
        result[name] = {
            "count": int(values.size),
            "total": int(values.sum()),
            "mean": float(values.mean()) if values.size else 0.0,
            "p50": float(np.percentile(values, 50)) if values.size else 0.0,
            "p95": float(np.percentile(values, 95)) if values.size else 0.0,
            "max": int(values.max()) if values.size else 0,
        }
    result["source_truncated"] = int(stats["source_truncated"])
    result["target_truncated"] = int(stats["target_truncated"])
    return result


def validation_report(model, tokenizer, validation_rows, directions, device,
                      batch_size, max_source, max_target, max_new_tokens,
                      max_generation_input,
                      generation_pair_limit=None):
    directed = expand_directions(validation_rows)
    loss_sum = {"fa_ko": 0.0, "ko_fa": 0.0}
    loss_n = {"fa_ko": 0, "ko_fa": 0}
    model.eval()
    with torch.inference_mode():
        for direction in ("fa_ko", "ko_fa"):
            direction_rows = [row for row in directed if row["direction"] == direction]
            dataset = EncodedPairs(direction_rows, tokenizer, directions, max_source, max_target)
            loader = DataLoader(
                dataset, batch_size=batch_size, shuffle=False,
                collate_fn=lambda batch: collate_translation(batch, tokenizer.pad_token_id),
            )
            for batch in loader:
                output = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                )
                count = len(batch["directions"])
                loss_sum[direction] += float(output.loss.item()) * count
                loss_n[direction] += count

    chrf = sacrebleu.metrics.CHRF(char_order=6, word_order=2, beta=2)
    predictions, references, ids = {}, {}, {}
    for direction in ("fa_ko", "ko_fa"):
        subset = [r for r in directed if r["direction"] == direction]
        if generation_pair_limit is not None:
            subset = subset[:generation_pair_limit]
        langs = directions[direction]
        tokenizer.src_lang = langs["source"]
        tokenizer.tgt_lang = langs["target"]
        forced_bos = tokenizer.convert_tokens_to_ids(langs["target"])
        predictions[direction], references[direction], ids[direction] = [], [], []
        for start in range(0, len(subset), batch_size):
            batch = subset[start:start + batch_size]
            enc = tokenizer(
                [row["source"] for row in batch], padding=True, truncation=True,
                max_length=max_generation_input, return_tensors="pt",
            ).to(device)
            output = model.generate(
                **enc, num_beams=4 if generation_pair_limit is None else 2,
                max_new_tokens=max_new_tokens, do_sample=False,
                length_penalty=1.0, forced_bos_token_id=forced_bos,
            )
            predictions[direction].extend(
                tokenizer.batch_decode(output, skip_special_tokens=True)
            )
            references[direction].extend(row["target"] for row in batch)
            ids[direction].extend(row["directional_id"] for row in batch)

    scores = {}
    for direction in ("fa_ko", "ko_fa"):
        scores[direction] = {
            "validation_loss": loss_sum[direction] / max(1, loss_n[direction]),
            "chrfpp": chrf.corpus_score(
                predictions[direction], [references[direction]]
            ).score if predictions[direction] else 0.0,
            "generated_ids": ids[direction],
            "empty_outputs": sum(not value.strip() for value in predictions[direction]),
        }
    scores["macro_chrfpp"] = (scores["fa_ko"]["chrfpp"] + scores["ko_fa"]["chrfpp"]) / 2
    scores["generation_pairs_per_direction"] = len(predictions["fa_ko"])
    model.train()
    return scores


def train(args):
    repo = Path(__file__).resolve().parent.parent
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    train_cfg = config["training"]
    if args.mode == "standard":
        approval = config["data_release"]["agreement_status"]
        selection = config["checkpoint_selection"]["agreement_status"]
        licensing = config["data_release"].get("legal_clearance_status") == "approved"
        if approval != "approved" or selection != "approved" or not licensing:
            raise RuntimeError(
                "Standard training is gated: corrected RC2 approval, Person 4 "
                "checkpoint-selection approval, and corpus legal clearance are required."
            )

    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data_root = Path(args.data_root)
    size = args.training_size or (
        int(train_cfg["pairs_per_condition"]) if args.mode == "standard" else 50
    )
    split_dir = data_root / "processed" / args.mode
    train_path = split_dir / EXPERIMENT_FILES[args.experiment].format(size=size)
    validation_path = split_dir / "validation.csv"
    train_pairs = read_rows(train_path)
    validation_pairs = read_rows(validation_path)
    parent_path = split_dir / "train.csv"
    parent_verified = False
    if parent_path.exists():
        parent_ids = {row["sample_id"] for row in read_rows(parent_path)}
        missing_parent_ids = {row["sample_id"] for row in train_pairs} - parent_ids
        if missing_parent_ids:
            raise ValueError(f"{len(missing_parent_ids)} condition rows are absent from parent training pool")
        parent_verified = True
    elif args.mode == "standard":
        raise FileNotFoundError(f"Missing parent training pool required for membership check: {parent_path}")
    test_rows = {}
    for filename in ("test_in_domain.csv", "test_cross_domain.csv", "test_flores_devtest.csv"):
        path = split_dir / filename
        if path.exists():
            test_rows[filename] = read_rows(path)
    if args.mode == "smoke":
        rng = random.Random(seed)
        selected = sorted(rng.sample(range(len(train_pairs)), min(args.smoke_pairs, len(train_pairs))))
        train_pairs = [train_pairs[index] for index in selected]
        validation_pairs = validation_pairs[:max(2, args.smoke_validation_pairs)]

    train_rows = expand_directions(train_pairs)
    validation_rows = expand_directions(validation_pairs)
    if len(train_rows) != 2 * len(train_pairs):
        raise AssertionError("Bidirectional expansion did not produce two examples per pair")
    if set(row["sample_id"] for row in train_pairs) & set(row["sample_id"] for row in validation_pairs):
        raise ValueError("Training and validation sample IDs overlap")
    train_pair_keys = {pair_key(row) for row in train_pairs}
    training_ids = {row["sample_id"] for row in train_pairs}
    for filename, rows in {"validation.csv": validation_pairs, **test_rows}.items():
        eval_id_overlap = training_ids & {row["sample_id"] for row in rows}
        if eval_id_overlap:
            raise ValueError(f"Training/evaluation sample_id overlap in {filename}: {len(eval_id_overlap)} item(s)")
        overlaps = train_pair_keys & {pair_key(row) for row in rows}
        if overlaps:
            raise ValueError(
                f"Training/evaluation pair overlap after punctuation and whitespace "
                f"normalization in {filename}: {len(overlaps)} pair(s); correct the release first."
            )

    if args.mode == "standard":
        expected_pairs = int(train_cfg["pairs_per_condition"])
        expected_corpora = train_cfg["corpus_counts"]
        actual_corpora = Counter(row.get("corpus", "") for row in train_pairs)
        if len(train_pairs) != expected_pairs or dict(actual_corpora) != expected_corpora:
            raise ValueError(
                f"Expected {expected_pairs} pairs with corpus counts {expected_corpora}; "
                f"found {len(train_pairs)} with {dict(actual_corpora)}."
            )

    tokenizer = AutoTokenizer.from_pretrained(config["base_model"], revision=config["revision"])
    directions = config["directions"]
    train_ds = EncodedPairs(
        train_rows, tokenizer, directions,
        train_cfg["max_source_tokens"], train_cfg["max_target_tokens"],
    )
    val_ds = EncodedPairs(
        validation_rows, tokenizer, directions,
        train_cfg["max_source_tokens"], train_cfg["max_target_tokens"],
    )

    smoke = args.mode == "smoke"
    batch_size = args.batch_size or (train_cfg["smoke_batch_size"] if smoke else train_cfg["per_device_batch_size"])
    accumulation = 1 if smoke else train_cfg["gradient_accumulation_steps"]
    epochs = args.epochs or (train_cfg["smoke_epochs"] if smoke else train_cfg["epochs"])
    loader_rng = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=loader_rng,
        collate_fn=lambda batch: collate_translation(batch, tokenizer.pad_token_id),
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(config["base_model"], revision=config["revision"])
    model.to(device)
    method = train_cfg.get("method", "full")
    if method == "lora":
        import peft
        from peft import LoraConfig, TaskType, get_peft_model
        lora = train_cfg["lora"]
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            target_modules=lora["target_modules"],
            r=int(lora["rank"]),
            lora_alpha=int(lora["alpha"]),
            lora_dropout=float(lora["dropout"]),
            bias=lora["bias"],
        ))
        model.print_trainable_parameters()
    elif smoke and device == "cpu":
        for parameter in model.get_encoder().parameters():
            parameter.requires_grad = False
    if train_cfg["gradient_checkpointing"] and not smoke:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"],
    )
    total_updates = math.ceil(len(train_loader) / accumulation) * epochs
    warmup = int(total_updates * train_cfg["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_updates)
    use_fp16 = bool(device == "cuda" and train_cfg["fp16_if_cuda"] and not smoke)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    output_root = Path(args.output_dir)
    output_dir = output_root / f"{args.experiment}_{args.mode}_bidirectional"
    output_dir.mkdir(parents=True, exist_ok=True)
    best_score = -math.inf
    history = []
    global_step = 0
    epoch_start = 0
    prior_elapsed_seconds = 0.0
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False, mmap=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        best_score = state["best_score"]
        history = state["history"]
        global_step = state["global_step"]
        epoch_start = state["completed_epoch"]
        prior_elapsed_seconds = state.get(
            "cumulative_training_seconds",
            history[-1].get("elapsed_seconds", 0.0) if history else 0.0,
        )
        torch.set_rng_state(state["torch_rng_state"])
        np.random.set_state(state["numpy_rng_state"])
        random.setstate(state["python_rng_state"])
        del state

    parameter_probes = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            parameter_probes.append((name, parameter.detach().reshape(-1)[:2048].clone()))
            if len(parameter_probes) == 3:
                break

    run_config = {
        **config,
        "experiment": args.experiment,
        "mode": args.mode,
        "training_pairs": len(train_pairs),
        "directional_examples": len(train_rows),
        "validation_pairs": len(validation_pairs),
        "parent_training_membership_verified": parent_verified,
        "train_corpus_counts": dict(Counter(row.get("corpus", "") for row in train_pairs)),
        "dropped_training_rows": 0,
        "validation_directional_examples": len(validation_rows),
        "device": device,
        "hardware": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
        "precision": "fp16" if use_fp16 else "fp32",
        "torch_version": str(torch.__version__),
        "transformers_version": transformers.__version__,
        "sacrebleu_version": sacrebleu.__version__,
        "tokenizer_name": config["base_model"],
        "batch_size": batch_size,
        "gradient_accumulation_steps": accumulation,
        "effective_batch_size": batch_size * accumulation,
        "training_method": method,
        "lora_config": train_cfg.get("lora") if method == "lora" else None,
        "peft_version": peft.__version__ if method == "lora" else None,
        "optimizer_updates_planned": total_updates,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "train_lengths": summarize_lengths(train_ds.length_stats),
        "validation_lengths": summarize_lengths(val_ds.length_stats),
        "train_data_sha256": sha256_file(train_path),
        "validation_data_sha256": sha256_file(validation_path),
        "checkpoint_selection": config["checkpoint_selection"],
    }
    (output_dir / "training_config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )
    start_time = time.perf_counter()
    process = psutil.Process(os.getpid())
    model.train()
    stop_at = min(epochs, epoch_start + args.stop_after_epochs) if args.stop_after_epochs else epochs
    for epoch in range(epoch_start, stop_at):
        optimizer.zero_grad(set_to_none=True)
        loss_sum, seen = 0.0, 0
        for batch_index, batch in enumerate(train_loader):
            is_partial = (batch_index + 1 == len(train_loader)) and ((batch_index + 1) % accumulation != 0)
            divisor = (batch_index + 1) % accumulation if is_partial else accumulation
            inputs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "labels": batch["labels"].to(device),
            }
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
                loss = model(**inputs).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}, batch {batch_index + 1}")
            scaler.scale(loss / divisor).backward()
            if (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            loss_sum += float(loss.detach().cpu()) * len(batch["directions"])
            seen += len(batch["directions"])
        report = validation_report(
            model, tokenizer, validation_pairs, directions, device, batch_size,
            train_cfg["max_source_tokens"], train_cfg["max_target_tokens"],
            int(train_cfg["smoke_max_new_tokens"] if smoke else config.get("evaluation", {}).get("max_new_tokens", 128)),
            int(config.get("evaluation", {}).get("max_input_length", 512)),
            generation_pair_limit=(train_cfg["smoke_validation_generation_pairs_per_direction"] if smoke else None),
        )
        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / max(1, seen),
            "validation": report,
            "optimizer_updates": global_step,
            "elapsed_seconds": prior_elapsed_seconds + time.perf_counter() - start_time,
            "process_elapsed_seconds": time.perf_counter() - start_time,
            "process_rss_bytes": process.memory_info().rss,
            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else 0,
        }
        history.append(epoch_record)
        score = report["macro_chrfpp"]
        print(json.dumps(epoch_record, ensure_ascii=False))
        if score > best_score:
            best_score = score
            model.save_pretrained(output_dir / "best")
            tokenizer.save_pretrained(output_dir / "best")
            (output_dir / "best_epoch.json").write_text(json.dumps(epoch_record, indent=2), encoding="utf-8")
        # Use epoch-specific names: on Windows, a resumed mmap checkpoint can
        # remain mapped until process exit and cannot safely be overwritten.
        state_path = output_dir / f"last_training_state_epoch_{epoch + 1}.pt"
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "best_score": best_score, "history": history,
            "global_step": global_step, "completed_epoch": epoch + 1,
            "cumulative_training_seconds": prior_elapsed_seconds + time.perf_counter() - start_time,
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
        }, state_path)
        (output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    changed_probes = [
        name for name, before in parameter_probes
        if not torch.equal(before, dict(model.named_parameters())[name].detach().reshape(-1)[:2048])
    ]
    (output_dir / "run_summary.json").write_text(json.dumps({
        **run_config,
        "completed_epochs": len(history),
        "training_complete": stop_at >= epochs,
        "best_macro_chrfpp": best_score,
        "changed_trainable_parameter_probes": changed_probes,
        "total_elapsed_seconds": prior_elapsed_seconds + time.perf_counter() - start_time,
        "history": history,
        "checkpoint": str(output_dir / "best"),
    }, indent=2), encoding="utf-8")
    manifest = {}
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name != "checkpoint_manifest.json":
            manifest[str(path.relative_to(output_dir))] = {
                "sha256": sha256_file(path), "size_bytes": path.stat().st_size,
            }
    (output_dir / "checkpoint_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Completed {args.experiment} bidirectional run. Best macro validation chrF++: {best_score:.4f}")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/training.json")
    parser.add_argument("--experiment", choices=tuple(EXPERIMENT_FILES), required=True)
    parser.add_argument("--mode", choices=("smoke", "standard"), required=True)
    parser.add_argument("--training-size", type=int)
    parser.add_argument("--smoke-pairs", type=int, default=8)
    parser.add_argument("--smoke-validation-pairs", type=int, default=2)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="models/fine_tuned_lora")
    parser.add_argument("--resume")
    parser.add_argument("--stop-after-epochs", type=int)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
