# Baseline Experiments B1 and B2 — Run Record

**Issue:** #2 · **Owner:** Person 2, Muhammet Çelik · **Branch:** `feature/baselines`
**Status:** mandatory baselines complete; submitted for review.

This folder holds only aggregate, repository-safe outputs of the final T4 run.
Sentence-level predictions, English intermediates, RC2 sentences and FLORES text are
kept in private team storage and are not committed.

| File | Content |
|---|---|
| `B1_metadata.json`, `B2_metadata.json` | Full run record per system: model and tokenizer revision, language paths, dataset hashes, software and hardware, generation settings, per-run timing, peak memory, truncation and generation-limit counts, prediction-file SHA-256 |
| `baselines_config_used.json` | Settings in effect during the run; identical to `configs/baselines.json` |
| `compute_summary.csv` | Per system, direction and split: rows, total runtime, sentences per second, amortized generation time per sentence, peak GPU memory, empty outputs |
| `latency_benchmark.csv` | Batch-size-1 generation-timing benchmark (100 in-domain sentences per direction) |
| `sanity_metrics.csv` | Corpus BLEU and chrF++ with SacreBLEU signatures, plus a target-script diagnostic. Not the official evaluation |
| `run_evidence/05_Baseline_Models_executed_redacted.ipynb` | Executed notebook from the final run, sentence-level outputs removed |
| `integrity_report.csv` | Per system, direction and split: row counts, ID coverage, file hashes, empty outputs, input truncation, generation-limit counts, script diagnostics |

---

## 1. How to reproduce

1. Open `notebooks/05_Baseline_Models.ipynb` in Google Colab and select a **T4 GPU** runtime.
2. Run all cells. When asked, upload the private team package `P4_Persian_Korean_RC2_Team_Datasets.zip`.
   The notebook checks the package SHA-256 and both test-file SHA-256 values against the reference
   manifest before any translation. FLORES-200 is downloaded and checked against its pinned SHA-256.
3. First run with `SMOKE_TEST = True` (24 sentences per split, outputs in `smoke/` subfolders),
   then set `SMOKE_TEST = False` for the full run.
4. The last cell produces `baselines_aggregate.zip` (this folder) and
   `baselines_predictions_PRIVATE.zip` (private handoff only).
5. If the runtime disconnects, run all cells again; completed runs are reused (see §8 for limits).

No Google Drive paths, credentials or personal file paths are used.

## 2. Exact run identity

| Item | Value |
|---|---|
| Repository commit at run time | `9ca2aeaeba4e0abeb81c35a66836844a0a5f89b4` (`feature/baselines`) |
| Notebook used for the run | `notebooks/05_Baseline_Models.ipynb`, SHA-256 `75673f713b354a7b8a5313cc4f595279cd675e7284708cf42e5a715f907d83f1` (committed unchanged) |
| Run timestamps (UTC, metadata written) | B1 `2026-12-10T19:28:39Z`, B2 `2026-12-10T19:39:25Z` |
| Model | `facebook/nllb-200-distilled-600M`, revision `f8d333a098d19b4fd9a8b18f94170487ad3f821d` |
| Tokenizer | same repository and revision `f8d333a098d19b4fd9a8b18f94170487ad3f821d` |
| Parameters | 615,073,792 |
| Hardware | Tesla T4, 14.56 GiB total memory, CUDA 13.0 |
| Software | Python 3.13.18, PyTorch 2.14.1+cu130, Transformers 5.24.1, Tokenizers 0.23.3, SentencePiece 0.2.3, SacreBLEU 2.5.1 |
| Precision / batch size | float16 / 16 |
| Model load time (excluded from all inference timing) | 64.43 s; weights occupy 1.15 GiB of GPU memory |

## 3. Generation settings and language handling

Seed 42 · beams 4 · maximum input 512 tokens · maximum new tokens 128 · length penalty 1.0 ·
sampling disabled · `generation_config.max_length` cleared so that only `max_new_tokens` applies.

For every leg, `tokenizer.src_lang` is set to the source-language code and the target is forced
with `forced_bos_token_id = tokenizer.convert_tokens_to_ids(<target code>)`. The notebook asserts
that the target token is not the unknown token.

| System | Direction | Leg | `src_lang` | Forced target token |
|---|---|---|---|---|
| B1 | fa_ko | direct | `pes_Arab` | `kor_Hang` |
| B1 | ko_fa | direct | `kor_Hang` | `pes_Arab` |
| B2 | fa_ko | stage 1 | `pes_Arab` | `eng_Latn` |
| B2 | fa_ko | stage 2 | `eng_Latn` | `kor_Hang` |
| B2 | ko_fa | stage 1 | `kor_Hang` | `eng_Latn` |
| B2 | ko_fa | stage 2 | `eng_Latn` | `pes_Arab` |

**Pivot method confirmation.** Stage 2 translates exactly the English strings produced by stage 1
in the same run; those strings are saved in the `pivot_text` column exactly as passed to stage 2.
Both stages use the same loaded model object, so the same checkpoint and revision. The only
processing between stages is removal of leading and trailing whitespace after decoding, which is
applied to every output; no English text is edited, filtered or replaced.

For ko_fa the Korean `target` column of the RC2 file is used as input and the Persian `source`
column as the reference; `sample_id` values are unchanged.

## 4. Datasets and hashes

| Item | Value |
|---|---|
| RC2 dataset version / mode | `2.0.0-rc2` / standard |
| Team package `P4_Persian_Korean_RC2_Team_Datasets.zip` | `15447948bd310c092564f35394609b1d22a795cb0637bd42018aaafccf157a4b` |
| `test_in_domain.csv` (1,551 pairs) | `c18deb7dfde67ac8d4c5454479e6960f500523752553c01733da00ccb04d63bc` |
| `test_cross_domain.csv` (WikiMatrix, 500 pairs) | `c11655df7047c16c42dc2e574e81e56187175d672ba5f3af1d08296479e13f9a` |
| FLORES-200 archive `flores200_dataset.tar.gz` (devtest, 1,012 pairs) | `b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6` |

FLORES IDs follow `scripts/download_flores.py`: `FLORES200_devtest_<8-digit row index>`.

**Cross-domain change from TED2020 to WikiMatrix.** Issue #2 originally named TED2020 as the
cross-domain test set. RC2 excluded TED2020 because permission for the intended use is
unresolved (README §5 and §25). The RC2 cross-domain set `test_cross_domain.csv` is built from
WikiMatrix and is used here, as specified in `docs/data_formats.md`. No TED2020 data was used.

## 5. Prediction coverage and integrity

Full details per file: `integrity_report.csv`.

- 12 prediction files (2 systems × 2 directions × 3 splits).
- **12,252** predictions in total (4 × 3,063) and **6,126** saved English intermediates (B2 only, 2 × 3,063).
- Every file contains exactly the expected `sample_id` set: 0 missing, 0 unexpected, 0 duplicates.
- Every file's SHA-256 matches the value recorded in the run metadata.
- Empty outputs: 0 predictions and 0 English intermediates.
- Failed batches or failed runs: none. A failed batch stops the notebook with an error, and all
  12 runs completed in one pass. The executed notebook log (`run_evidence/`) shows all 12 runs
  generated in this session; none printed `reused from checkpoint`.
- Input truncation (> 512 tokens): 0 in every run and stage.

### Generation-limit flags (output reached 128 new tokens without an end token)

| System | in_domain fa_ko / ko_fa | cross_domain fa_ko / ko_fa | flores_devtest fa_ko / ko_fa | Total |
|---|---|---|---|---|
| B1 direct | 14 / 11 | 1 / 3 | 5 / 1 | **35** |
| B2 stage 1 (→ English) | 2 / 0 | 0 / 0 | 0 / 0 | **2** |
| B2 stage 2 (English →) | 7 / 2 | 0 / 1 | 1 / 0 | **11** |
| B2 total | | | | **13** |

*Correction:* an earlier team message reported 14 pivot flags; the metadata total is 13
(2 in stage 1, 11 in stage 2). These are event counts per stage; one sentence could in
principle be flagged in both stages.

A flag marks an output for review only. Inspection of a few flagged outputs showed
repeated-token patterns, but no output is classified as a repetition loop or a truncated
translation without manual review.

**Sample IDs of flagged outputs.** The run recorded counts, not IDs. All 48 flagged IDs
(B1: 35, B2: 13) were recovered after the run and match the recorded counts in every file and stage:

- `scripts/baselines/recover_generation_limit_ids.py` re-tokenizes the saved outputs with the pinned
  tokenizer. Its counts matched the metadata for all 12 B2 stage rows and for 3 of the 6 B1 runs.
  For the other 3 B1 runs (fa_ko in_domain, fa_ko flores_devtest, ko_fa in_domain) it found fewer
  flags (28 of 35 in total), because decoding drops special tokens such as `<unk>`, so text
  length does not always reproduce the generated token count.
- `scripts/baselines/regenerate_generation_limit_ids.py` regenerated those 3 B1 runs on a Tesla T4
  with identical settings and batching and read the flag from the generated token IDs. The
  regenerated counts equal the recorded counts (14, 5 and 11), and every flagged regenerated output
  is identical to the saved prediction.

The 13 B2 flags cover 11 distinct sentences: 2 sentences were flagged in both pivot stages.
One in-domain fa_ko sentence was flagged in both B1 and B2. The ID list
(`generation_limit_ids_FINAL_PRIVATE.csv`) is shared privately and is not committed.

### Script diagnostic

`no_target_script_outputs` counts predictions that contain no character of the target script
(Hangul for fa_ko, Arabic script for ko_fa): 17 of 12,252 in total, 13 of which contain only
Latin-script text. These are candidates for unexpected-language review. A script check does not
establish that the language or meaning is correct.

## 6. Timing and speed

### What the timers measure

- **Per-sentence `latency_ms` in prediction files and `mean_latency_ms` in `compute_summary.csv`:**
  for each batch, tokenization and the transfer of inputs to the GPU happen *before* the timer;
  the timer covers `model.generate(...)` between two `torch.cuda.synchronize()` calls; decoding
  of output IDs to text happens *after* the timer. The batch time is divided equally over the
  sentences in the batch, so these values are **amortized model-generation time at batch size 16**,
  not individual request latency. For B2 the value is the sum of both stages.
- **`total_runtime_s` in `compute_summary.csv`:** wall time per system, direction and split from
  the start of the first stage to the end of the last stage, including tokenization, length
  checks, generation, decoding and both pivot stages. It excludes model loading, warm-up, writing
  CSV files and hashing.
- **`latency_benchmark.csv`:** the same 100 in-domain sentences per direction translated one at a
  time (batch size 1), with the same timer boundaries. These are **model-generation timings for
  this 100-sentence batch-size-1 benchmark**; for B2 both stages are included.
- **Synchronization:** `torch.cuda.synchronize()` immediately before and after each `generate` call.
- **Peak GPU memory:** `torch.cuda.reset_peak_memory_stats()` before each run,
  `torch.cuda.max_memory_allocated()` after it; includes the model weights.
- **Warm-up:** one untimed single-sentence call per leg before timing: fa→ko, ko→fa, fa→en, en→ko.
  ko→en and en→fa were not warmed up separately (see §8).
- All timings are **single measurements**; no repeated runs were made, so run-to-run variation is
  not reported.

### Results

Full-run wall times (batch size 16, all three splits, 3,063 sentences per direction):

| System | fa_ko | ko_fa | Total (6,126 sentences) |
|---|---|---|---|
| B1 direct | 201.5 s | 201.2 s | 402.7 s |
| B2 pivot (both stages) | 321.2 s | 324.4 s | 645.5 s |

At batch size 16, B2 took **1.60×** the total wall time of B1. Sentences per second per run are in
`compute_summary.csv` (B1 about 13–17, B2 about 8–11). Peak GPU memory was 1.93–2.23 GiB for all runs.

Batch-size-1 generation-timing benchmark (100 in-domain sentences, single measurement):

| Direction | B1 mean | B2 mean (both stages) | B2 / B1 |
|---|---|---|---|
| fa_ko | 344.3 ms | 661.1 ms | 1.92× |
| ko_fa | 407.7 ms | 718.1 ms | 1.76× |

Fine-tuned systems (E1–E3) should be compared with these numbers only on the same hardware with
the same timer boundaries, batch sizes and precision; otherwise the differences must be stated.

## 7. Sanity metrics (point estimates, not the official evaluation)

BLEU uses `char` tokenization for Korean targets and `intl` for Persian targets; chrF++ uses word
order 2. SacreBLEU signatures are stored in `sanity_metrics.csv`. BLEU must not be compared across
directions. These are point estimates. Person 4's paired bootstrap and randomization tests with
Holm correction are required before any difference is described as statistically supported.

| Direction | Split | B1 BLEU / chrF++ | B2 BLEU / chrF++ |
|---|---|---|---|
| fa_ko | in_domain | 35.44 / 29.75 | 33.94 / 28.54 |
| fa_ko | cross_domain | 39.85 / 33.85 | 35.02 / 30.04 |
| fa_ko | flores_devtest | 31.38 / 25.80 | 31.89 / 26.16 |
| ko_fa | in_domain | 20.71 / 42.27 | 19.61 / 40.27 |
| ko_fa | cross_domain | 15.98 / 37.74 | 13.55 / 34.98 |
| ko_fa | flores_devtest | 11.79 / 36.53 | 13.14 / 37.56 |

## 8. Known limitations

- **Checkpoint recovery** reuses a completed run when its prediction file hash matches the saved
  checkpoint record and its `sample_id` set matches the test set. It does not yet check model
  revision, generation settings, input or reference hashes, runtime settings or batch size.
  Until that is added, use a fresh output directory whenever any of these change.
- **Warm-up** did not include the ko→en and en→fa legs. Future benchmarking should warm up all
  six legs.
- **Timing** values are single measurements on one Colab T4 session.
- **Generation-limit IDs** were not logged during the run; they were recovered and verified
  afterwards (§5). Future runs should log the IDs directly.
- **Run evidence.** `run_evidence/05_Baseline_Models_executed_redacted.ipynb` is the executed
  notebook from the final run with the example-sentence preview output, widgets and progress
  bars removed. Its source cells equal the committed notebook except `SMOKE_TEST = False`, and
  execution counts 1–16 show one in-order pass. The unredacted executed copy stays private.
- **Experiment record template.** The course's experiment record template was not available to
  the team; these tables follow `docs/data_formats.md`.
- Pretrained-model contamination of the test sets cannot be ruled out (README §24).

## 9. Handoff

- **Person 4:** `baselines_predictions_PRIVATE.zip` (12 files, 12,252 predictions with
  `sample_id`, `model_id`, `direction`, `prediction`, `latency_ms`, and `pivot_text` for B2),
  plus the metadata, SacreBLEU signatures and file hashes in this folder. Join by `sample_id`.
- **Person 3:** use `configs/baselines.json` for decoding so E1–E3 are comparable with B1/B2.
- **Person 5:** generation-limit IDs (private) and the script-diagnostic cases.
