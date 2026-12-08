# Dataset Reproduction Guide

## 1. Overview

Project: Scottish Gaelic to Irish Machine Translation

Dataset version: 1.0.0-rc1

Status: Provisional research release.

The standalone pipeline reproduced all four processed
dataset files with identical SHA-256 checksums.

## 2. Verified Environment

| Component | Version |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.14.1+cu130 |
| CUDA | 13.0 |
| cuDNN | 92801 |
| GPU | Tesla T4 |
| GPU memory | 14.563 GiB |
| Random seed | 42 |

A compatible CUDA-enabled PyTorch installation is recommended.
PyTorch is recorded separately from the pinned requirements.

## 3. Repository Setup

```bash
git clone https://github.com/tasneemzouhair-coder/P4-gaelic-machine-translation.git
cd P4-gaelic-machine-translation
git checkout feature/dataset
```

Repository access is required because the repository is private.

After the dataset pull request is merged, use the main branch.

## 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

The requirements file contains 17 pinned project dependencies.

## 5. Download Original Corpora

```bash
python scripts/download_data.py
```

The download script:

- Downloads specified OPUS corpus releases.
- Verifies archive SHA-256 checksums.
- Validates ZIP archive integrity.
- Reuses existing archives only when validation passes.

To force a fresh download:

```bash
python scripts/download_data.py --force
```

## 6. Prepare the Dataset

```bash
python scripts/prepare_data.py
```

The preparation pipeline performs:

1. Corpus loading and alignment validation.
2. Structural quality filtering.
3. LaBSE semantic similarity filtering.
4. Software identifier cleaning.
5. Cross-corpus deduplication.
6. Cross-domain leakage prevention.
7. In-domain near-duplicate detection.
8. Leakage-aware group construction.
9. Group-aware dataset splitting.
10. Comprehensive split validation.
11. NLLB tokenizer compatibility checks.
12. Sequence length analysis.
13. Stable sample identifier generation.
14. Dataset export and checksum verification.
15. Audit, statistics and visualization generation.
16. Dataset card generation.

## 7. Expected Dataset Outputs

| File | Translation pairs |
|---|---:|
| data/processed/train.csv | 14,510 |
| data/processed/validation.csv | 1,801 |
| data/processed/test_in_domain.csv | 1,801 |
| data/processed/test_cross_domain.csv | 609 |
| Total | 18,721 |

All files use UTF-8 encoding.

Dataset schema:

- sample_id
- source
- target
- corpus
- pair_id

Source language: Scottish Gaelic.

Target language: Irish.

## 8. Reference SHA-256 Checksums


### train.csv

```text
f86acbb6ba453f7fa9887f20e0d9ccf9fa738824fde1385a6aebc25326c072c0
```


### validation.csv

```text
02e9dddb2863506c9ae07aa9e2f3190c890cd7ba3456e5fd74ab691cd1b5acd9
```


### test_in_domain.csv

```text
cb1c185ab9bbacffdffcdab1e15448a442a0f9a0176ff4b2cc21c5041244782a
```


### test_cross_domain.csv

```text
8aece7b328b073285fc1f1981d3478d95eb1e967a6ecadfbc26326a92f0ff546
```


## 9. Pinned Model Revisions

### Semantic Filtering Model

Model: sentence-transformers/LaBSE

Revision: 836121a0533e5664b21c7aacc5d22951f2b8b25b

### Translation Tokenizer

Model: facebook/nllb-200-distilled-600M

Revision: f8d333a098d19b4fd9a8b18f94170487ad3f821d

## 10. Successful Reproduction Test

| Validation | Result |
|---|---|
| Process return code | 0 |
| Execution time | 247.27 seconds |
| Dataset count matches | 4/4 |
| Dataset checksum matches | 4/4 |
| Original dataset preservation | PASSED |
| Exact dataset reproduction | PASSED |

The test was conducted in an isolated directory using
the same software environment and verified raw archives.

## 11. Generated Research Artifacts

- Four processed dataset CSV files.
- Seventeen audit CSV files.
- Eight research figures.
- Dataset statistics JSON.
- Processed dataset manifest.
- Audit manifest.
- Dataset card.

## 12. Configuration

All principal preparation settings are documented in:

configs/dataset_config.json

Do not independently modify filtering thresholds,
random seeds, corpus versions or dataset splits.

Changes require coordination with the dataset engineer
and a new dataset release version.

## 13. Licensing and Distribution

Corpus licensing verification remains outstanding
for the relevant underlying source materials.

Do not commit raw corpora, processed datasets or
text-containing audit files to GitHub until applicable
distribution permissions are confirmed.

The dataset remains provisional pending licensing
verification and independent bilingual validation.

## 14. Reproducibility Status and Limitations

### Verified Reproducibility

- Same-environment GPU reproduction: PASSED.
- Independent fresh-runtime CPU reproduction: PASSED.
- Cross-device final dataset reproduction: PASSED.
- Pinned dependency verification: 17/17 PASSED.
- Raw corpus archive integrity: 3/3 PASSED.
- Final dataset SHA-256 verification: 4/4 PASSED.
- Total reproduced translation pairs: 18,721.

| Execution environment | Runtime | Result |
|---|---:|---|
| Tesla T4 GPU | 247.27 seconds | PASSED |
| Fresh CPU runtime | 2778.78 seconds | PASSED |

Tested repository commit:
`1a68200b5668c451361bcfcd9d003361fb9e8bf3`

### Reproducibility Evidence

- [Original GPU Reproducibility Report](reproducibility_report.json)
- [Fresh-Runtime CPU Reproducibility Report](fresh_runtime_reproducibility.json)

### Remaining Limitations

- Cross-device reproducibility was established for the tested
  environments, not for all possible hardware configurations.
- Floating-point differences may affect semantic filtering
  in other execution environments.
- Exact reproducibility applies to the four final processed
  datasets, not every intermediate audit artifact.
- CPU and GPU execution times do not constitute a controlled
  hardware benchmark.
- Automated filtering cannot guarantee translation correctness.
- Leakage checks cannot establish absence from model pretraining.
- Independent bilingual reference validation remains outstanding.
- Corpus licensing verification remains outstanding.

## 15. Troubleshooting

If reproduction fails:

1. Confirm corpus archive availability.
2. Verify archive SHA-256 checksums.
3. Confirm installed dependency versions.
4. Confirm PyTorch and CUDA compatibility.
5. Confirm pinned model revisions.
6. Review the standalone execution log.
7. Compare all four processed dataset checksums.

Do not silently accept mismatched dataset checksums.
