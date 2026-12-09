# Dataset Reproduction Guide

## 1. Overview

- Project: Persian–Korean Machine Translation (COE025).
- Dataset version: `2.0.0-rc2`.
- Status: provisional research release; standard preparation verified and fresh-runtime smoke reproduction passed.
- Random seed: 42.

The archived Gaelic–Irish reproduction results do not validate this implementation.

## 2. Execution Environment

| Component | Original GPU runtime | Fresh CPU runtime |
|---|---|---|
| Python | 3.13.18 | 3.13.18 |
| PyTorch | 2.14.1+cu130 | 2.14.1+cpu |
| Transformers | 5.24.1 | 5.24.1 |
| SentenceTransformers | 5.7.0 | 5.7.0 |
| SacreBLEU | 2.5.1 | 2.5.1 |
| Device | Tesla T4 | CPU |
| GPU memory | 14.56 GiB | Not applicable |
| CUDA | 13.0 | Unavailable |

Install PyTorch separately for the intended CPU or CUDA environment. CUDA is recommended for standard semantic scoring and training. Record actual hardware, software versions and Git commit for every run. Both environments completed real-model smoke execution. The GPU environment also completed standard-mode dataset preparation.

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

The original RC2 implementation passed 58 tests. The subsequent downloader correction added 31 tests, bringing the complete regression suite to 89/89 passing tests. All 17 unique pinned project dependencies were verified.

The fresh Colab runtime reported an IPython warning concerning the missing optional environment dependency `jedi`. Project dependency verification and pipeline tests passed. Investigate new dependency conflicts rather than automatically ignoring warnings.

## 5. Corpus Acquisition

```bash
python scripts/download_data.py --config configs/persian_korean_config.json
```

| Corpus | Version | Expected raw pairs | RC2 role |
|---|---|---:|---|
| CCMatrix | v1 | 1,561,939 | Active training corpus |
| MultiCCAligned | v1.1 | 909,664 | Active training corpus |
| WikiMatrix | v1 | 26,573 | Active cross-domain evaluation |
| TED2020 | v1 | 296,108 | Excluded |
| KDE4 | v2 | 54,922 | Excluded |
| **Active total** | | **2,498,176** | |
| **Historical feasibility total** | | **2,849,206** | |

The corrected downloader reads the active corpus selection from the configuration and skips TED2020 and KDE4. Existing inactive archives are not deleted.

The three active archives occupy approximately 187.28 MiB in compressed form. Their configured SHA-256 values and ZIP integrity were independently verified.

The acquisition script checks configured SHA-256 values and ZIP integrity. Existing archives should only be reused after validation. To force reacquisition:

```bash
python scripts/download_data.py --config configs/persian_korean_config.json --force
```

Archive hashes are recorded in the [configuration](../configs/persian_korean_config.json) and feasibility evidence. These are locally recorded reference hashes, not independently authenticated publisher signatures. A mismatch must be investigated rather than bypassed.

FLORES-200 is acquired by the preparation workflow using the pinned archive hash. Development data supports calibration; devtest is reserved for final evaluation, with automated exact-match decontamination permitted. Neither split is training data.

## 6. Prepare the Dataset

First run the reduced smoke configuration:

```bash
python scripts/prepare_data.py --config configs/persian_korean_config.json --mode smoke --device cpu --data-root data
```

After successful verification and licensing review, run the standard configuration on a CUDA-enabled environment:

```bash
python scripts/prepare_data.py --config configs/persian_korean_config.json --mode standard --device cuda --data-root data
```

| Setting | Smoke | Standard |
|---|---:|---:|
| CCMatrix candidate budget | 300 | 12,000 |
| MultiCCAligned candidate budget | 200 | 8,000 |
| WikiMatrix candidate budget | 200 | 2,000 |
| Cross-domain test target | 50 | 500 |
| Training subset target per condition | 50 | 5,000 |

These are configured sampling budgets and targets. Both execution modes successfully produced the required experimental subset sizes. Even smoke mode scans large corpora and may require substantial time and storage. Actual retained counts depend on eligibility, leakage checks and splitting. Do not silently reduce subset sizes or alter thresholds to force success.

### Pipeline stages

1. Acquire and validate archives and aligned sentence streams.
2. Normalize text for matching while retaining original text for export.
3. Reject empty, identical and script-inconsistent pairs; audit numerical and placeholder consistency.
4. Perform normalized exact deduplication and protected evaluation overlap filtering.
5. Sample candidate pools deterministically.
6. Score candidates with LaBSE and reject truncated semantic inputs.
7. Apply semantic quality conditions and NLLB token-length checks.
8. Construct group-aware training, validation and in-domain test splits.
9. Construct a protected WikiMatrix cross-domain test set.
10. Export training subsets, datasets, checksums and audit reports.

Near-duplicate and document-level leakage checks are not yet integrated into the full pipeline. Matched corpus composition was verified independently for all three experimental conditions in both execution modes. Each condition contains exactly 60% CCMatrix and 40% MultiCCAligned pairs.

## 7. Expected Outputs

For each mode (`smoke` or `standard`), inspect `data/processed/<mode>/`:

| File | Purpose |
|---|---|
| `train.csv` | Training pool |
| `validation.csv` | Validation split |
| `test_in_domain.csv` | Held-out primary-corpus test |
| `test_cross_domain.csv` | WikiMatrix cross-domain test |
| `train_unfiltered_<N>.csv` | Structurally eligible training subset |
| `train_quality_070_<N>.csv` | Training subset with similarity >= 0.70 |
| `train_quality_080_<N>.csv` | Training subset with similarity >= 0.80 |
| `dataset_manifest.json` | Generated dataset integrity metadata |
| `_SUCCESS.json` | Successful completion marker |

`N` is 50 in smoke mode and 5000 in standard mode. The pipeline fails explicitly if insufficient eligible candidates remain. Verify subset existence, counts, corpus quotas and manifest integrity before use. Do not reuse stale outputs from earlier runs.

CSV encoding: UTF-8. Columns: `sample_id`, `source`, `target`, `corpus`, `pair_id`. Source is Persian; target is Korean. Reverse-direction experiments swap input and reference consistently without changing the underlying split membership.

See the RC2 [data format documentation](data_formats.md).

### Verified output counts

| Dataset | Smoke | Standard |
|---|---:|---:|
| Training pool | 399 | 15,928 |
| Validation | 39 | 1,542 |
| In-domain test | 39 | 1,551 |
| Cross-domain test | 50 | 500 |
| E1 subset | 50 | 5,000 |
| E2 subset | 50 | 5,000 |
| E3 subset | 50 | 5,000 |

Each standard experimental subset contains 3,000 CCMatrix and 2,000 MultiCCAligned pairs. Each smoke subset contains 30 and 20 respectively.

## 8. Reference Checksums and Reproduction Verification

Verified Persian-Korean RC2 reference manifests are available:

- [Smoke manifest](dataset/persian_korean/reproduction/smoke_dataset_manifest.json)
- [Standard manifest](dataset/persian_korean/dataset_manifest.json)

Smoke manifest SHA-256:

`15be68ec96a0616f7ba7c4adb4ed3156aa51683206e5faf85d3809e23e0deb45`

Standard manifest SHA-256:

`f9d661c9eaa9953682103466150c0cb5d9536156124bbe75dc24163de07270ea`

Both reference manifests contain integrity metadata for seven CSV files. Do not reuse Gaelic-Irish checksums.

After a successful run, record the generated manifest, file row counts and SHA-256 hashes. For example, on a Linux/Colab runtime:

```bash
sha256sum data/processed/smoke/*.csv
```

Repeat the same mode in a fresh isolated checkout at the same Git commit, using identical configuration, raw archives and pinned model revisions. Compare corresponding file names, row counts and SHA-256 values. Verify required subsets, sample identifiers and split integrity. Record discrepancies and investigate before declaring reproduction successful.

Cross-device smoke comparison passed: all seven CSV files were byte-identical between the original GPU and fresh CPU executions. The smoke manifest checksum also matched exactly.

Minor floating-point differences in semantic scores were observed. Exact floating-point equality is not claimed, and full standard-mode fresh-runtime reproduction remains outstanding.

## 9. Pinned Model Revisions

| Purpose | Model | Revision |
|---|---|---|
| Semantic filtering | `sentence-transformers/LaBSE` | `836121a0533e5664b21c7aacc5d22951f2b8b25b` |
| Translation tokenizer | `facebook/nllb-200-distilled-600M` | `f8d333a098d19b4fd9a8b18f94170487ad3f821d` |

LaBSE uses normalized embeddings, cosine similarity and a 256-token limit. The primary calibrated threshold is 0.70; the stricter experimental condition is 0.80. Dataset preparation uses a configured NLLB token-length limit of 128. These limits are distinct from the preliminary translation benchmark decoding configuration.

## 10. Verification Status

| Verification | Status |
|---|---|
| Five historical feasibility archives | Passed |
| Structural corpus inspection | Completed |
| FLORES development threshold calibration | Completed |
| Representative semantic sampling | Completed |
| Modular RC2 preparation pipeline | Completed |
| Original regression suite | 58/58 passed |
| Synthetic end-to-end integration | Passed |
| Original real-model GPU smoke execution | Passed |
| Original real-model GPU standard execution | Passed |
| Independent standard dataset verification | Passed |
| Standard reference checksums | Recorded and verified |
| Fresh CPU checkout and dependency verification | Passed |
| Fresh CPU real-model smoke execution | Passed |
| Cross-hardware smoke CSV reproduction | 7/7 byte-identical |
| Corrected downloader regression suite | 89/89 passed |
| Corrected downloader real-archive CLI verification | Passed |
| Corrected downloader fresh live-network acquisition | Not performed |
| Full fresh-runtime standard reproduction | Outstanding |
| Near-duplicate and document-level verification | Outstanding |
| Sanitized notebook end-to-end re-execution | Outstanding |
| Formal licensing clearance | Not established |

### Observed execution times

| Execution | Hardware | Wall time |
|---|---|---:|
| Original smoke | Tesla T4 | 8.05 min |
| Original standard | Tesla T4 | 9.97 min |
| Fresh-runtime smoke | CPU | 11.12 min |
| Corrected downloader archive reuse | CPU | 5.04 sec |

These times are descriptive observations, not a
controlled CPU/GPU performance benchmark.

### Execution provenance

Original dataset preparation and fresh CPU reproduction
used commit:

`d5ce02811c88a23aacb6d5458556b35617631c34`

The subsequent downloader correction was verified
separately through 31 additional regression tests
and a real-archive reuse CLI test.

The corrected downloader did not change the dataset
configuration or existing smoke dataset checksums.

Original evidence manifests retain their historical
execution status and commit identifiers.

See the
[final reproduction report](dataset/persian_korean/reproduction/fresh_runtime_reproduction_report.md)
for the completed cross-hardware smoke verification.

## 11. Generated Research Artifacts

Inspect `data/audits/<mode>/` for generated acquisition and dataset manifests, environment records, semantic summaries, filtering and leakage reports, verification reports, statistics and figures. Semantic scoring checkpoints are stored under `data/semantic/` in mode-specific directories.

Keep local text-containing artifacts private. Aggregate evidence from the completed feasibility study is available in:

- [Feasibility report](feasibility/persian_korean/feasibility_report.md)
- [Aggregate results](../results/feasibility/persian_korean/)
- [Research figures](../figures/feasibility/persian_korean/)
- [Feasibility notebook](../notebooks/02_Persian_Korean_Feasibility.ipynb)

These are historical feasibility artifacts.

Completed RC2 evidence is available separately:

- [Dataset preparation summary](dataset/persian_korean/dataset_preparation_summary.md)
- [Independent standard verification](dataset/persian_korean/final_verification_report.json)
- [Fresh-runtime reproduction evidence](dataset/persian_korean/reproduction/)
- [Aggregate dataset results](../results/dataset/persian_korean/)
- [Dataset figures](../figures/dataset/persian_korean/)
- [Dataset preparation notebook](../notebooks/03_Dataset_Preparation.ipynb)
- [Fresh-runtime reproduction notebook](../notebooks/04_Fresh_Runtime_Reproduction.ipynb)

The sanitized notebooks are historical research records. They passed structure and syntax verification but were not independently re-executed end to end. Use the command-line scripts for routine reproduction.

## 12. Configuration and Team Coordination

Principal settings are in [`configs/persian_korean_config.json`](../configs/persian_korean_config.json). Record the exact configuration and commit used. Do not independently change corpus versions, normalization rules, filtering thresholds, sample budgets, seeds or splits. Coordinate changes with the dataset engineer and version the resulting dataset appropriately.

All training conditions must share finalized evaluation sets. Equal training counts and comparable corpus composition should be verified before controlled quality comparisons.

## 13. Licensing and Distribution

A corpus and model usage assessment has been completed, but formal licensing clearance has not been established. RC2 is restricted to non-commercial academic research, subject to applicable permissions.

CCMatrix and MultiCCAligned remain conditional research resources with unresolved underlying source rights. WikiMatrix is used for cross-domain evaluation. TED2020 and KDE4 are excluded. FLORES is restricted to calibration and evaluation, never training.

See the [research usage decision](dataset/persian_korean/research_usage_decision.json) and the licensing section of the [README](../README.md).

Public dataset, sentence-level prediction and checkpoint redistribution are not approved. Verify intended use and attribution requirements before training or redistribution. Do not commit raw corpora, processed datasets, sentence-level audit files, credentials or model checkpoints. Private repository access does not itself establish distribution permission.

## 14. Limitations

- Feasibility retention projections are not final dataset counts.
- Script checks do not establish language identity.
- Semantic scores do not establish translation correctness.
- Calibration may not generalize to noisy web corpora.
- Exact overlap checks do not eliminate near-duplicate or pretraining contamination.
- Independent bilingual validation remains outstanding.
- Hardware-dependent numerical differences may affect threshold decisions.
- Synthetic execution recovery and output completeness checks passed.
- Fresh-runtime smoke reproduction passed across CPU and GPU with seven byte-identical CSV files.
- Full fresh-runtime standard-mode reproduction remains outstanding.
- The corrected downloader passed real-archive reuse verification, but fresh live-network acquisition using the corrected version was not performed.
- Sanitized notebooks have not been independently re-executed end to end.
- Formal licensing clearance remains unresolved.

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
