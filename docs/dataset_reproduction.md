# Dataset Reproduction Guide

## 1. Overview

- Project: Persian–Korean Machine Translation (COE025).
- Dataset version: `2.0.0-rc1`.
- Status: provisional; pipeline implemented, execution and reproduction verification pending.
- Random seed: 42.

The archived Gaelic–Irish reproduction results do not validate this implementation.

## 2. Execution Environment

| Component | Preliminary feasibility environment |
|---|---|
| Python | 3.13.18 |
| PyTorch | 2.14.1+cpu |
| Transformers | 5.24.1 |
| SentenceTransformers | 5.7.0 |
| SacreBLEU | 2.5.1 |
| Device | CPU |

Install PyTorch separately for the intended CPU or CUDA environment. CUDA is recommended for standard semantic scoring and training. Record actual hardware, software versions and Git commit for every run. The table describes feasibility experiments, not a verified end-to-end preparation environment.

## 3. Repository Setup

```bash
git clone --branch feature/persian-korean-migration https://github.com/tasneemzouhair-coder/P4-machine-translation.git
cd P4-machine-translation
git rev-parse HEAD
git status --short
```

Private repository access is required. Authenticate using an approved Git credential mechanism; never embed tokens in notebooks, clone URLs or committed files. After the migration is reviewed and merged, use the appropriate main-branch commit.

## 4. Dependencies and Unit Tests

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

Record dependency versions and test exit codes. Resolve pipeline-related dependency conflicts and failing tests before continuing. Synthetic unit tests alone do not verify real-corpus processing or model inference.

## 5. Corpus Acquisition

```bash
python scripts/download_data.py
```

| Corpus | Version | Expected raw pairs | Role |
|---|---|---:|---|
| CCMatrix | v1 | 1,561,939 | Training candidate pool |
| MultiCCAligned | v1.1 | 909,664 | Training candidate pool |
| TED2020 | v1 | 296,108 | Cross-domain evaluation |
| KDE4 | v2 | 54,922 | Optional analysis |
| WikiMatrix | v1 | 26,573 | Optional analysis |
| **Total** | | **2,849,206** | |

The acquisition script checks configured SHA-256 values and ZIP integrity. Existing archives should only be reused after validation. To force reacquisition:

```bash
python scripts/download_data.py --force
```

Archive hashes are recorded in the [configuration](../configs/persian_korean_config.json) and feasibility evidence. These are locally recorded reference hashes, not independently authenticated publisher signatures. A mismatch must be investigated rather than bypassed.

FLORES-200 is acquired by the preparation workflow using the pinned archive hash. Development data supports calibration; devtest is reserved for final evaluation, with automated exact-match decontamination permitted. Neither split is training data.

## 6. Prepare the Dataset

First run the reduced smoke configuration:

```bash
python scripts/prepare_data.py --mode smoke --device cpu
```

After successful verification and licensing review, run the standard configuration on a CUDA-enabled environment:

```bash
python scripts/prepare_data.py --mode standard --device cuda
```

| Setting | Smoke | Standard |
|---|---:|---:|
| CCMatrix candidate budget | 300 | 12,000 |
| MultiCCAligned candidate budget | 200 | 8,000 |
| TED candidate budget | 150 | 2,000 |
| Cross-domain test target | 50 | 500 |
| Training subset target per condition | 50 | 5,000 |

These are configured budgets and targets, not verified output counts. Even smoke mode scans large corpora and may require substantial time and storage. Actual retained counts depend on eligibility, leakage checks and splitting. Do not silently reduce subset sizes or alter thresholds to force success.

### Pipeline stages

1. Acquire and validate archives and aligned sentence streams.
2. Normalize text for matching while retaining original text for export.
3. Reject empty, identical and script-inconsistent pairs; audit numerical and placeholder consistency.
4. Perform normalized exact deduplication and protected evaluation overlap filtering.
5. Sample candidate pools deterministically.
6. Score candidates with LaBSE and reject truncated semantic inputs.
7. Apply semantic quality conditions and NLLB token-length checks.
8. Construct group-aware training, validation and in-domain test splits.
9. Construct a protected TED cross-domain test set.
10. Export training subsets, datasets, checksums and audit reports.

Near-duplicate and document-level leakage checks are not yet integrated into the full pipeline. Matched corpus composition across training conditions remains to be verified.

## 7. Expected Outputs

For each mode (`smoke` or `standard`), inspect `data/processed/<mode>/`:

| File | Purpose |
|---|---|
| `train.csv` | Training pool |
| `validation.csv` | Validation split |
| `test_in_domain.csv` | Held-out primary-corpus test |
| `test_cross_domain.csv` | TED cross-domain test |
| `train_unfiltered_<N>.csv` | Structurally eligible training subset |
| `train_quality_070_<N>.csv` | Training subset with similarity >= 0.70 |
| `train_quality_080_<N>.csv` | Training subset with similarity >= 0.80 |
| `dataset_manifest.json` | Generated dataset integrity metadata |

`N` is 50 in smoke mode and 5000 in standard mode. Subsets may not be generated if insufficient eligible candidates remain; verify their existence and counts explicitly. Do not reuse stale outputs from earlier runs.

CSV encoding: UTF-8. Columns: `sample_id`, `source`, `target`, `corpus`, `pair_id`. Source is Persian; target is Korean. Reverse-direction experiments swap input and reference consistently without changing the underlying split membership.

See [data format documentation](data_formats.md), which is being updated for this implementation.

## 8. Reference Checksums and Reproduction Verification

No validated Persian–Korean processed dataset reference checksums are available yet. Do not reuse Gaelic–Irish checksums.

After a successful run, record the generated manifest, file row counts and SHA-256 hashes. For example, on a Linux/Colab runtime:

```bash
sha256sum data/processed/smoke/*.csv
```

Repeat the same mode in a fresh isolated checkout at the same Git commit, using identical configuration, raw archives and pinned model revisions. Compare corresponding file names, row counts and SHA-256 values. Verify required subsets, sample identifiers and split integrity. Record discrepancies and investigate before declaring reproduction successful.

Cross-device comparison is a separate verification step. Floating-point differences near semantic thresholds may change retained samples.

## 9. Pinned Model Revisions

| Purpose | Model | Revision |
|---|---|---|
| Semantic filtering | `sentence-transformers/LaBSE` | `836121a0533e5664b21c7aacc5d22951f2b8b25b` |
| Translation tokenizer | `facebook/nllb-200-distilled-600M` | `f8d333a098d19b4fd9a8b18f94170487ad3f821d` |

LaBSE uses normalized embeddings, cosine similarity and a 256-token limit. The primary calibrated threshold is 0.70; the stricter experimental condition is 0.80. Dataset preparation uses a configured NLLB token-length limit of 128. These limits are distinct from the preliminary translation benchmark decoding configuration.

## 10. Verification Status

| Verification | Status |
|---|---|
| Five feasibility corpus archives downloaded and integrity checked | Passed in feasibility study |
| Structural corpus inspection | Completed |
| FLORES development threshold calibration | Completed |
| Representative semantic sampling | Completed |
| Modular preparation pipeline implementation | Completed |
| Automated unit test execution | Pending confirmation |
| End-to-end smoke run | Pending |
| Standard dataset preparation | Pending |
| Final processed dataset reference checksums | Pending |
| Fresh-checkout reproduction | Pending |
| CPU/GPU cross-device reproduction | Pending |
| Near-duplicate and document-level leakage verification | Pending |

No end-to-end execution time or final split count is claimed for the new pipeline.

## 11. Generated Research Artifacts

Inspect `data/audits/<mode>/` for generated acquisition and dataset manifests, environment records, semantic summaries, filtering and leakage reports, verification reports, statistics and figures. Semantic scoring checkpoints are stored under `data/semantic/` in mode-specific directories.

Keep local text-containing artifacts private. Aggregate evidence from the completed feasibility study is available in:

- [Feasibility report](feasibility/persian_korean/feasibility_report.md)
- [Aggregate results](../results/feasibility/persian_korean/)
- [Research figures](../figures/feasibility/persian_korean/)
- [Feasibility notebook](../notebooks/02_Persian_Korean_Feasibility.ipynb)

These are feasibility artifacts, not final dataset reproduction reports.

## 12. Configuration and Team Coordination

Principal settings are in [`configs/persian_korean_config.json`](../configs/persian_korean_config.json). Record the exact configuration and commit used. Do not independently change corpus versions, normalization rules, filtering thresholds, sample budgets, seeds or splits. Coordinate changes with the dataset engineer and version the resulting dataset appropriately.

All training conditions must share finalized evaluation sets. Equal training counts and comparable corpus composition should be verified before controlled quality comparisons.

## 13. Licensing and Distribution

Corpus and model licensing review remains outstanding. Verify intended use and attribution requirements before training or redistribution. Do not commit raw corpora, processed datasets, sentence-level audit files, credentials or model checkpoints. Private repository access does not itself establish distribution permission.

## 14. Limitations

- Feasibility retention projections are not final dataset counts.
- Script checks do not establish language identity.
- Semantic scores do not establish translation correctness.
- Calibration may not generalize to noisy web corpora.
- Exact overlap checks do not eliminate near-duplicate or pretraining contamination.
- Independent bilingual validation remains outstanding.
- Hardware-dependent numerical differences may affect threshold decisions.
- Checkpoint recovery, output completeness and cross-device reproducibility still require testing.

The previous Gaelic–Irish implementation and its separate reproducibility evidence remain in `archive/gaelic-irish` and release `v0.1.0-gaelic-irish`.

## 15. Troubleshooting

1. Confirm repository access, branch and exact commit.
2. Check available storage, RAM and device compatibility.
3. Verify dependency versions and unit test results.
4. Check corpus archive availability, SHA-256 values and ZIP integrity.
5. Confirm pinned model revisions and model download access.
6. Review pipeline logs and checkpoint metadata; do not reuse incompatible checkpoints.
7. Check for insufficient eligible candidates, missing subsets or stale outputs.
8. Inspect split validation and leakage reports.
9. Compare generated manifests, row counts and file hashes across runs.
10. Document failures and corrective changes before repeating verification.

Do not silently accept mismatched checksums, missing outputs or failed validation checks.
