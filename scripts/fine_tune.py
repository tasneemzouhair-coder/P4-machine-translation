"""Fine-tuning NLLB-200-distilled-600M for Persian↔Korean (P4)."""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, default_data_collator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


class TranslationDataset(Dataset):
    """Tokenized translation dataset for NLLB fine-tuning."""

    def __init__(self, pairs, tokenizer, max_src_len=128, max_tgt_len=128,
                 src_lang="pes_Arab", tgt_lang="kor_Hang"):
        self.examples = []
        for pair in pairs:
            src_text = pair.get("source", "")
            tgt_text = pair.get("target", "")
            if not src_text or not tgt_text:
                continue
            self.examples.append((src_text, tgt_text))
        self.tokenizer = tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        src_text, tgt_text = self.examples[idx]
        encoding = self.tokenizer(
            src_text,
            text_target=tgt_text,
            max_length=max(self.max_src_len, self.max_tgt_len),
            truncation=True,
            padding=False,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": encoding["labels"].squeeze(0),
        }


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_data(path: Path):
    import csv as _csv
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = _csv.DictReader(f)
        for row in reader:
            rows.append({
                "sample_id": row.get("sample_id", ""),
                "source": row.get("source", ""),
                "target": row.get("target", ""),
                "corpus": row.get("corpus", ""),
                "pair_id": row.get("pair_id", ""),
            })
    return rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train(args):
    config_path = Path(args.config)
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    experiment_id = args.experiment
    direction = args.direction
    mode = args.mode

    # Set random seeds
    seed = int(config.get("random_seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = get_device()
    print(f"Device: {device}")

    # ---- load NLLB ----
    tokenizer = AutoTokenizer.from_pretrained(
        config["tokenizer"]["model_id"],
        revision=config["tokenizer"]["revision"]
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        config["tokenizer"]["model_id"],
        revision=config["tokenizer"]["revision"]
    ).to(device)

    src_lang = config["languages"]["source"]["nllb_code"]
    tgt_lang = config["languages"]["target"]["nllb_code"]
    tokenizer.src_lang = src_lang
    tokenizer.tgt_lang = tgt_lang

    max_src_len = int(config["tokenizer"]["training_max_source_length"])
    max_tgt_len = int(config["tokenizer"]["training_max_target_length"])

    # ---- datasets ----
    processed_root = Path(args.data_root) / "processed"
    exp_dir = processed_root / mode

    exp_map = {"E1": "unfiltered", "E2": "quality_070", "E3": "quality_080"}
    train_file = exp_dir / f"train_{exp_map.get(experiment_id, experiment_id.lower())}_{args.training_size}.csv"
    val_file = exp_dir / "validation.csv"

    train_pairs = load_data(train_file)
    val_pairs = load_data(val_file)

    print(f"Train examples ({experiment_id}, size={args.training_size}): {len(train_pairs)}")
    print(f"Validation examples: {len(val_pairs)}")

    # Bidirectional: swap source/target if ko_fa
    if direction == "ko_fa":
        for p in train_pairs:
            p["source"], p["target"] = p["target"], p["source"]
        for p in val_pairs:
            p["source"], p["target"] = p["target"], p["source"]
        tokenizer.src_lang = tgt_lang
        tokenizer.tgt_lang = src_lang

    train_ds = TranslationDataset(train_pairs, tokenizer, max_src_len, max_tgt_len,
                                  tokenizer.src_lang, tokenizer.tgt_lang)
    val_ds = TranslationDataset(val_pairs, tokenizer, max_src_len, max_tgt_len,
                                tokenizer.src_lang, tokenizer.tgt_lang)

    batch_size = int(args.batch_size)
    from torch.nn.utils.rnn import pad_sequence
    def collate_fn(batch):
        input_ids = pad_sequence([b["input_ids"] for b in batch], batch_first=True,
                                 padding_value=tokenizer.pad_token_id)
        attention_mask = pad_sequence([b["attention_mask"] for b in batch], batch_first=True,
                                      padding_value=0)
        labels = pad_sequence([b["labels"] for b in batch], batch_first=True,
                              padding_value=-100)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_fn)

    # ---- smoke-only freeze strategy (documented) ----
    if mode == "smoke":
        print("Smoke mode: freezing encoder to keep training lightweight.")
        for param in model.get_encoder().parameters():
            param.requires_grad = False
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"Trainable params: {trainable:,} / {total:,}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay)
    )

    epochs = int(args.epochs)
    gradient_accumulation_steps = max(1, args.batch_accumulate)

    output_dir = Path(args.output_dir) / f"{mode}_{experiment_id}_{direction}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- training state ----
    history = {"train_loss": [], "val_loss": []}
    best_val_loss = math.inf
    best_step = -1
    best_checkpoint_path = None

    # metrics / hardware logging
    process = psutil.Process(os.getpid())
    gpu_available = torch.cuda.is_available()
    start_wall = time.perf_counter()

    step = 0
    global_step = 0
    model.train()

    # logging every N steps
    log_every = max(1, len(train_loader) // 10)

    hyperparams = {
        "model_id": config["tokenizer"]["model_id"],
        "revision": config["tokenizer"]["revision"],
        "direction": direction,
        "experiment": experiment_id,
        "mode": mode,
        "train_size": args.training_size,
        "seed": seed,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "epochs": epochs,
        "max_src_len": max_src_len,
        "max_tgt_len": max_tgt_len,
        "freeze_encoder_smoke": mode == "smoke",
        "device": device,
        "torch_version": str(torch.__version__),
    }

    print("Starting training...")
    for epoch in range(epochs):
        epoch_loss = 0.0
        batch_count = 0

        for batch in train_loader:
            step += 1
            global_step += 1

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss / gradient_accumulation_steps
            loss.backward()

            if step % gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

            epoch_loss += outputs.loss.item()
            batch_count += 1

            if step % log_every == 0:
                elapsed = time.perf_counter() - start_wall
                ram_mb = process.memory_info().rss / (1024 * 1024)
                gpu_mem_mb = (
                    torch.cuda.memory_allocated(device) / (1024 * 1024)
                    if gpu_available else 0
                )
                print(
                    f"  epoch {epoch+1}/{epochs} | step {global_step} | "
                    f"train_loss {outputs.loss.item():.4f} | "
                    f"elapsed {elapsed:.1f}s | RAM {ram_mb:.1f} MB | "
                    f"GPU {gpu_mem_mb:.1f} MB"
                )

        avg_train_loss = epoch_loss / max(batch_count, 1)
        history["train_loss"].append(avg_train_loss)

        # ---- validation ----
        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                val_loss_sum += outputs.loss.item()
                val_batches += 1
        avg_val_loss = val_loss_sum / max(val_batches, 1)
        history["val_loss"].append(avg_val_loss)
        model.train()

        elapsed = time.perf_counter() - start_wall
        ram_mb = process.memory_info().rss / (1024 * 1024)
        print(
            f"Epoch {epoch+1}/{epochs} complete | "
            f"train_loss {avg_train_loss:.4f} | val_loss {avg_val_loss:.4f} | "
            f"elapsed {elapsed:.1f}s | RAM {ram_mb:.1f} MB"
        )

        # checkpoint selection on validation loss
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_step = global_step
            best_checkpoint_path = output_dir / "best"
            if best_checkpoint_path.exists():
                shutil.rmtree(best_checkpoint_path)
            model.save_pretrained(best_checkpoint_path)
            tokenizer.save_pretrained(best_checkpoint_path)
            print(f"  -> new best checkpoint saved (val_loss {avg_val_loss:.4f})")

    # ---- save training config + history ----
    with (output_dir / "training_config.json").open("w", encoding="utf-8") as f:
        json.dump(hyperparams, f, indent=2)

    with (output_dir / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # ---- SHA-256 manifest ----
    manifest = {}
    for p in sorted(output_dir.rglob("*")):
        if p.is_file():
            manifest[str(p.relative_to(output_dir))] = {
                "sha256": sha256_file(p),
                "size_bytes": p.stat().st_size,
            }
    with (output_dir / "checkpoint_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    total_wall = time.perf_counter() - start_wall
    summary = {
        "mode": mode,
        "experiment": experiment_id,
        "direction": direction,
        "train_examples": len(train_pairs),
        "val_examples": len(val_pairs),
        "epochs": epochs,
        "best_val_loss": best_val_loss,
        "best_step": best_step,
        "best_checkpoint": str(best_checkpoint_path),
        "total_wall_seconds": total_wall,
        "gpu_available": gpu_available,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
        "hyperparams": hyperparams,
        "history": history,
    }
    with (output_dir / "training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nTraining complete.")
    print(f"Best val loss: {best_val_loss:.4f} at step {best_step}")
    print(f"Best checkpoint: {best_checkpoint_path}")
    print(f"Total wall time: {total_wall:.1f}s")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Fine-tune NLLB-200-distilled-600M")
    parser.add_argument("--config", required=True,
                        default=str(PROJECT_ROOT / "configs/persian_korean_config.json"))
    parser.add_argument("--experiment", required=True, choices=["E1", "E2", "E3"])
    parser.add_argument("--direction", required=True, choices=["fa_ko", "ko_fa"])
    parser.add_argument("--mode", required=True, choices=["smoke", "standard"])
    parser.add_argument("--data-root", required=True, default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--output-dir", required=True,
                        default=str(PROJECT_ROOT / "models" / "fine_tuned"))
    parser.add_argument("--training-size", type=int, required=True, default=50)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batch-accumulate", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
