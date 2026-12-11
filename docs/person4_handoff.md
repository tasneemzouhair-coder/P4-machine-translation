# Person 4 handoff — current fine-tuning state

## Completed local smoke evidence

- **Bidirectional LoRA smoke:** E1 and E2 each trained 8 pairs expanded to 16 directional examples for 1 epoch on CPU, using the same method and config. Both started independently from `facebook/nllb-200-distilled-600M` revision `f8d333a098d19b4fd9a8b18f94170487ad3f821d`.
- **LoRA settings:** PEFT 0.22.0, `q_proj`/`v_proj`, rank 8, alpha 16, dropout 0.05. E1 trained 1,179,648 of 616,253,440 parameters and took 54.6 seconds. E2 used the same trainable parameter count and took 71.8 seconds. FP32; no CUDA GPU, GPU memory use 0.
- **Validation smoke metrics:** E1 macro chrF++ 54.3037 over 2 validation pairs per direction. These tiny validation samples are implementation checks only and must not be reported as final model quality.
- **Prediction smoke integrity:** E1 and E2 each reloaded the adapter checkpoint and generated 2 in-domain IDs per direction, with no missing or duplicate IDs, empty outputs, truncation, generation-limit hits or failures. Reports and CSVs are in the local smoke prediction directory.
- **Resume verification:** epoch-level save/resume and checkpoint reload completed on an earlier E1 feasibility run. The selected standard method is LoRA; final E1/E2 must use LoRA consistently.

## Local artifacts

- LoRA checkpoints: `models/fine_tuned_lora/E1_smoke_bidirectional/best/` and `models/fine_tuned_lora/E2_smoke_bidirectional/best/`
- Summary, history, configuration and SHA-256 manifests: same run directories.
- Training figures: `figures/fine_tuning_lora_smoke_E1_E2_loss.png` and `figures/fine_tuning_lora_smoke_E1_E2_chrfpp.png`.
- Notebook: `notebooks/05_Model_Fine_Tuning.ipynb`
- Prediction code: `scripts/predict.py`
- Reproduction/recovery: `docs/fine_tuning_recovery.md`
- Hardware and runtime estimate: `docs/training_feasibility.md`

| Smoke artifact | SHA-256 |
|---|---|
| E1 adapter weights | `d8ca5a1f734fbf80cfcfe6065022a5964577d1dc8858ba0d67902dca636bc11d` |
| E2 adapter weights | `78c999d2ac029013be6f8483581b2eefc715582f6f0d23115e2adee743471723` |
| E1 training CSV | `85537bd4aad5c34263ff81a3e405daf998b64f9a191fcbf989da1c31878eca0c` |
| E2 training CSV | `9800186cf24ceba047df43bdbfd59cd4418e3e4f2e910daa32dd7bc8c547f3e5` |

Sentence-level predictions and model weights are local/private and ignored by Git. Their locations are configurable; standard prediction runs require `P4_PRIVATE_OUTPUT_ROOT` or an explicit private `--output-dir`.

Available RAM was 6.94 GiB, with 2.11 GiB free at the environment check. There was no CUDA GPU or GPU memory. A linear extrapolation from the tiny LoRA smoke runs to 5,000 pairs × 3 epochs is about 28.5 CPU hours for E1 and 37.4 CPU hours for E2. Treat these as rough planning estimates: the smoke samples are small, actual token lengths can differ, and full validation generation/data preparation are excluded.

## Not ready for final comparison

The checkout contains only the smoke RC2 data release. Its normalized punctuation/spacing overlap audit found zero overlaps in E1/E2/E3 smoke training files, but that does not resolve the flagged standard-release overlap. It does not contain the team-approved corrected training files, Person 2's exact baseline IDs/predictions, or the approved original FLORES devtest export. Standard training is gated until `configs/training.json` records corrected-data approval, corpus legal clearance and the checkpoint-selection rule. No Person 4 metric or significance analysis has been run.

E1/E2 standard runs, six final prediction files per completed model, E3, B3, final integrity reports, and the team handoff remain pending. The selected checkpoint rule in `configs/training.json` is a proposal (macro-average validation chrF++ across directions, maximize, earliest epoch on ties), not a recorded team agreement.
