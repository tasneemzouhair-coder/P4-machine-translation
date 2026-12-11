# Fine-tuning smoke run recovery

## Completed run

The initial directional smoke run trained E1 (without semantic filtering), Persian to Korean, on 50 examples for three epochs. It ran on CPU with the encoder frozen to fit the available memory. The best checkpoint was selected by validation loss: 2.4919 at step 39. The run took 1,326 seconds. This is a feasibility run, not a final model.

Checkpoint: `models/fine_tuned/smoke_E1_fa_ko/best/`

Run metadata and loss history are in `models/fine_tuned/smoke_E1_fa_ko/training_summary.json`. The optimizer and model state are not included in the inference checkpoint; this checkpoint is for evaluation and generation, not exact optimizer-state continuation.

## Resume after interruption

The trainer currently saves the best model for inference, but does not save optimizer state or a last-step training checkpoint. Restart the command below to rerun training from the base model. Use a different `--output-dir` if you need to preserve the existing run.

```powershell
python -u scripts/fine_tune.py `
  --config configs/persian_korean_config.json `
  --experiment E1 --direction fa_ko --mode smoke `
  --data-root data --output-dir models/fine_tuned `
  --training-size 50 --epochs 3 --batch-size 4 `
  --learning-rate 3e-5 --weight-decay 0.01
```

## Reproduce predictions

```powershell
python scripts/predict.py `
  --checkpoint models/fine_tuned/smoke_E1_fa_ko/best `
  --mode smoke --experiment E1 --direction fa_ko `
  --splits test_in_domain,test_cross_domain --num-beams 2 `
  --batch-size 4 --max-new-tokens 48
```

Predictions are written to `results/fine_tuning/predictions/`. Both test splits are evaluation-only and are not used for checkpoint selection.

## Bidirectional implementation smoke

The reusable bidirectional LoRA path is `scripts/fine_tune_bidirectional.py`, configured by `configs/training.json`. Each source pair is expanded into stable Persian→Korean and Korean→Persian examples. E1 and E2 were both smoke-tested with 8 pairs (16 directional examples) using PEFT 0.22.0, q/v projection adapters, rank 8, alpha 16 and dropout 0.05. Each adapter trained 1,179,648 of 616,253,440 parameters. Both reloaded and generated nonempty predictions in both directions. Their checkpoints and manifests are under `models/fine_tuned_lora/E1_smoke_bidirectional/` and `models/fine_tuned_lora/E2_smoke_bidirectional/`.

To resume a run interrupted after epoch 1, pass its epoch-1 state file and keep the original planned epoch count and training arguments:

```powershell
python scripts/fine_tune_bidirectional.py --experiment E1 --mode smoke --training-size 50 --smoke-pairs 8 --epochs 2 --batch-size 2 --output-dir models/fine_tuned_bidirectional --resume models/fine_tuned_bidirectional/E1_smoke_bidirectional/last_training_state_epoch_1.pt
```

The earlier encoder-frozen feasibility run retains `last_training_state_epoch_2.pt` as its latest state. LoRA smoke runs retain their epoch-specific resume states in their respective E1/E2 run directories.

The run writes `last_training_state_epoch_N.pt`, a validation-selected `best/` checkpoint, per-epoch metrics, and SHA-256 manifests. For checkpoint-load and bidirectional generation verification on a small smoke sample:

```powershell
python scripts/predict.py --checkpoint models/fine_tuned_lora/E1_smoke_bidirectional/best --mode smoke --experiment E1 --direction both --splits test_in_domain --max-samples 2 --num-beams 2 --max-new-tokens 32 --output-dir results/fine_tuning/lora_smoke_predictions
```

Standard training intentionally fails closed until the corrected RC2 data release, corpus legal clearance and checkpoint-selection rule are marked approved in `configs/training.json`.

## Full training limitations

The available machine has no CUDA GPU and 6.94 GiB RAM. The E1/E2 LoRA runs are smoke tests only; standard data-size training and E3/B3 were not run. A rough CPU projection is about 28.5 hours for E1 and 37.4 hours for E2 at 5,000 pairs and 3 epochs; see `docs/person4_handoff.md` for caveats. Inspect each run's `training_config.json`, `training_summary.json` and checkpoint manifest for recorded settings and metrics.
