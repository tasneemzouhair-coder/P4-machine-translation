# Project 4 — Persian–Korean Machine Translation

**Course:** COE025 — Natural Language Processing  
**University:** İstinye University  
**Presentation:** December 14, 2026  
**Dataset version:** `2.0.0-rc2` (verified preparation; restricted research use)

## 1. Project Overview

This project investigates bidirectional Persian–Korean machine translation using NLLB-200, comparing direct translation, English-pivot translation and quality-aware fine-tuning.

**Primary research question:** Can quality-aware direct fine-tuning approach or exceed English-pivot translation quality while retaining the computational advantages of direct translation?

## 2. Research Questions

- How do direct and pivot translation compare in both directions?
- Does semantic filtering improve training data usefulness and translation quality?
- How does the filtering threshold affect generalization?
- Which linguistic errors occur most frequently?
- What are the computational trade-offs and statistical uncertainties?

## 3. Languages

| Language | OPUS | NLLB | Role |
|---|---|---|---|
| Persian | fa | pes_Arab | Source / target |
| Korean | ko | kor_Hang | Source / target |
| English | en | eng_Latn | Pivot |

Both Persian and Korean commonly exhibit subject–object–verb order, but differ in writing systems, morphology and grammatical constructions. Korean honorifics and Persian orthographic conventions are relevant to error analysis.

## 4. Language-Pair Selection

| Criterion | Georgian–Vietnamese | Persian–Korean |
|---|---:|---:|
| Investigated corpora | 5 | 5 |
| Raw pairs | 372,126 | 2,849,206 |
| Estimated pairs with LaBSE similarity ≥0.70 | 86,084 | 2,159,399 |

These are sample-based semantic retention projections, not finalized dataset counts. Persian–Korean was selected for its larger estimated aligned candidate pool and feasibility within the project timeline. The original Scottish Gaelic–Irish implementation is archived separately.

## 5. Dataset Sources

Parallel corpora were acquired through [OPUS](https://opus.nlpl.eu/).

| Corpus | Version | Raw pairs | RC2 role |
|---|---|---:|---|
| CCMatrix | v1 | 1,561,939 | Active training corpus |
| MultiCCAligned | v1.1 | 909,664 | Active training corpus |
| WikiMatrix | v1 | 26,573 | Active cross-domain evaluation |
| TED2020 | v1 | 296,108 | Excluded; permission unresolved |
| KDE4 | v2 | 54,922 | Excluded from RC2 |
| **Feasibility total** | | **2,849,206** | |
| **Active RC2 total** | | **2,498,176** | |

The active training corpora contain 2,471,603 raw sentence
pairs before structural filtering and deduplication.

CCMatrix and WikiMatrix contain mined parallel data.
MultiCCAligned includes English-aligned non-English pairs.
TED2020 and KDE4 were inspected during feasibility but
are not included in the RC2 preparation workflow.

The corrected acquisition script selects only the active
training and cross-domain evaluation corpora.

Corpus availability does not establish permission for
training or redistribution. See Section 25.

## 6. Structural Quality Assessment

| Corpus | Duplicates | Empty pairs | Identical pairs |
|---|---:|---:|---:|
| CCMatrix | 0 | 0 | 0 |
| MultiCCAligned | 17,325 | 1 | 1 |
| TED2020 | 6,763 | 2,922 | 2,924 |
| KDE4 | 10,095 | 0 | 4,091 |
| WikiMatrix | 0 | 1 | 1 |
| **Total** | **34,183** | **2,924** | **7,017** |

Categories can overlap. Checks include line alignment, script consistency, sentence lengths, duplication, normalization, numerical and placeholder consistency, and token lengths. Script consistency is not definitive language identification.

## 7. Semantic Quality Assessment

- Model: `sentence-transformers/LaBSE`
- Revision: `836121a0533e5664b21c7aacc5d22951f2b8b25b`
- Cosine similarity; maximum length 256 tokens; seed 42.

Calibration used 997 FLORES-200 development pairs, random negatives, hard negatives and identity controls.

| Calibration metric | Result |
|---|---:|
| Positive mean | 0.8546 |
| Random negative mean | 0.2977 |
| Hard negative mean | 0.5371 |
| Combined ROC-AUC | 0.9985 |
| Selected threshold | 0.70 |
| Precision | 97.89% |
| Recall | 97.79% |
| F1 | 97.84% |
| False-positive rate | 1.05% |

The threshold maximized F1 among investigated thresholds while maintaining recall above 95%. Domain transfer remains uncertain.

| Corpus | Sample | Mean | Median | Retained ≥0.70 | Estimated jointly eligible |
|---|---:|---:|---:|---:|---:|
| CCMatrix | 1,000 | .7690 | .8296 | 73.4% | 1,146,463 |
| MultiCCAligned | 1,000 | .8109 | .8782 | 83.1% | 755,931 |
| TED2020 | 500 | .7578 | .7797 | 72.8% | 213,198 |
| KDE4 | 300 | .6856 | .7313 | 56.0% | 26,546 |
| WikiMatrix | 500 | .6271 | .6396 | 40.2% | 10,682 |
| **Total** | **3,300** | | | | **2,152,820** |

Joint eligibility combines semantic and structural checks; projections are not exact globally deduplicated counts.

| Threshold | Estimated CCMatrix + MultiCCAligned candidates |
|---|---:|
| 0.60 | 2,084,556 |
| 0.65 | 1,991,647 |
| 0.70 | 1,902,394 |
| 0.75 | 1,760,688 |
| 0.80 | 1,551,871 |

## 8. Deduplication and Leakage Prevention

### Historical feasibility assessment

| Metric | Result |
|---|---:|
| Sum of individually normalized unique nonempty pairs | 2,814,963 |
| Globally normalized unique nonempty pairs | 2,795,052 |
| Redundant cross-corpus pairs | 19,911 |
| TED2020 overlap with primary training corpora | 379 |
| Exact normalized FLORES dev pair overlap | 0 |

These historical results describe the five-corpus
feasibility assessment, not the final RC2 dataset.

### RC2 verification

The preparation pipeline implements:

- Normalized exact pair deduplication.
- Protected WikiMatrix evaluation indexing.
- Automated exact-match FLORES dev and devtest decontamination.
- Source- and target-aware group construction.
- Group-aware training, validation and test splitting.
- Independent verification of exported dataset membership.

The standard dataset passed all six pairwise split
comparisons with zero exact sample ID, normalized source,
normalized target or normalized pair overlap.

Exact FLORES dev and devtest overlap checks against the
training, validation and in-domain test splits also passed.

Near-duplicate and document-level leakage prevention are
not integrated into the complete preparation workflow.
Pretrained-model contamination cannot be ruled out.

## 9. Dataset Preparation

Configuration:
[persian_korean_config.json](configs/persian_korean_config.json).

The RC2 pipeline performs archive verification, aligned
loading, normalization, structural filtering, deduplication,
protected evaluation filtering, deterministic sampling,
LaBSE scoring, token-length checks, group-aware splitting,
matched subset construction, export and reporting.

### Standard-mode preparation results

| Processing stage | Sentence pairs |
|---|---:|
| Raw training corpus population | 2,471,603 |
| Eligible training population | 2,431,136 |
| Sampled training candidates | 20,000 |
| Semantically scored candidates | 20,000 |
| Similarity >= 0.70 | 15,360 |
| Non-truncated semantic candidates | 19,997 |
| NLLB length-eligible candidates | 19,900 |

The similarity threshold count describes semantic quality,
not a sequential exclusion applied to every training condition.

### Verified dataset outputs

| Dataset | Smoke mode | Standard mode |
|---|---:|---:|
| Training pool | 399 | 15,928 |
| Validation | 39 | 1,542 |
| In-domain test | 39 | 1,551 |
| WikiMatrix cross-domain test | 50 | 500 |
| E1 training subset | 50 | 5,000 |
| E2 training subset | 50 | 5,000 |
| E3 training subset | 50 | 5,000 |

Training, validation and in-domain test data originate
from CCMatrix and MultiCCAligned. WikiMatrix is reserved
for cross-domain evaluation.

Validation, in-domain test and cross-domain test data
meet the primary semantic threshold of 0.70.

FLORES-200 dev supports calibration and preliminary
experiments. FLORES devtest is reserved for final
evaluation, with automated exact-match decontamination
permitted. Neither FLORES split is training data.

All seven standard-mode CSV files passed independent
manifest, structure and dataset membership verification.

Reference checksums:
[standard dataset manifest](docs/dataset/persian_korean/dataset_manifest.json).

## 10. Translation Models

- Model: `facebook/nllb-200-distilled-600M`
- Revision: `f8d333a098d19b4fd9a8b18f94170487ad3f821d`
- Parameters: 615,073,792
- Architecture: multilingual encoder–decoder Transformer.

```text
Direct: Persian ↔ Korean
Pivot:  Persian ↔ English ↔ Korean
```

## 11. Experimental Design

| ID | Approach | Status |
|---|---|---|
| B1 | Pretrained NLLB direct | Preliminary benchmark complete |
| B2 | Pretrained NLLB English pivot | Preliminary benchmark complete |
| E1 | Fine-tuning without semantic filtering | 50-pair one-direction feasibility run and 8-pair bidirectional resume smoke complete; standard training pending |
| E2 | Fine-tuning on similarity >= 0.70 | Dataset prepared; training pending |
| E3 | Fine-tuning on similarity >= 0.80 | Dataset prepared; training pending |

### Matched standard-mode training subsets

| Property | E1 | E2 | E3 |
|---|---:|---:|---:|
| Sentence pairs | 5,000 | 5,000 | 5,000 |
| CCMatrix pairs | 3,000 | 3,000 | 3,000 |
| MultiCCAligned pairs | 2,000 | 2,000 | 2,000 |
| CCMatrix proportion | 60% | 60% | 60% |
| MultiCCAligned proportion | 40% | 40% | 40% |
| Minimum required similarity | None | 0.70 | 0.80 |
| Mean observed similarity | 0.7800 | 0.8705 | 0.8947 |
| Median observed similarity | 0.8515 | 0.8839 | 0.8978 |

All conditions share the same underlying training pool
and finalized evaluation sets.

Bidirectional expansion produces 10,000 directional
training examples per condition if each sentence pair
is used once in each direction.

E1 remains structurally filtered, deduplicated and
token-length eligible; it is unfiltered only with
respect to a minimum semantic similarity threshold.

The experimental subsets are matched in size and corpus
composition, but they are not identical or fully nested.

| Condition comparison | Shared sentence pairs |
|---|---:|
| E1 and E2 | 1,527 |
| E1 and E3 | 1,594 |
| E2 and E3 | 2,069 |

The conditions contain 10,428 distinct sentence pairs
collectively.

Control model initialization, hyperparameters, training
budgets, decoding, evaluation sets and random seeds
where feasible. Different subset membership remains
a potential source of experimental variation.

Higher training-set LaBSE similarity does not itself
establish improved translation performance.

### Fine-tuning implementation and run gate

`configs/training.json` contains the pinned base revision,
bidirectional LoRA setup, checkpoint-selection proposal
and release approvals. Full-model training exceeds available
system memory; LoRA is the selected fallback, with q/v
projections, rank 8, alpha 16 and dropout 0.05. The same
method is configured for E1 and E2. `scripts/fine_tune_bidirectional.py`
expands each pair in both directions, logs token lengths and
hashes, evaluates both directions, and supports epoch-level
resume. CPU LoRA smoke runs completed for E1 and E2 on 8
pairs per condition; they are not final comparisons. Run one with:

```powershell
python scripts/fine_tune_bidirectional.py --experiment E1 --mode smoke --training-size 50 --smoke-pairs 8 --epochs 1 --batch-size 2
```

Standard training remains blocked until the corrected RC2
release, legal clearance and Person 4's checkpoint-selection
rule are approved in `configs/training.json`. See
`docs/person4_handoff.md` for the completed smoke evidence
and missing final inputs.

## 12. Preliminary Baseline Results

100 reproducibly sampled FLORES dev pairs, evaluated in both directions; 400 predictions total. CPU inference, batch size 4, beam size 4, maximum 128 new tokens.

| Direction | Strategy | BLEU | chrF++ | Reference similarity | Source similarity | Seconds/sentence |
|---|---|---:|---:|---:|---:|---:|
| fa→ko | Direct | 34.1994 | 27.9083 | .8673 | .8949 | 8.1232 |
| fa→ko | Pivot | 35.9366 | 29.1442 | .8727 | .8906 | 16.0956 |
| ko→fa | Direct | 14.4839 | 38.8811 | .8652 | .8915 | 8.6955 |
| ko→fa | Pivot | 15.7430 | 39.6181 | .8695 | .8871 | 15.6781 |

BLEU uses character tokenization for Korean and international tokenization for Persian; compare within direction only. Times are amortized batched CPU processing times, not interactive latency. Pivot costs 1.98× and 1.80× direct inference respectively. Pivot improves lexical and reference similarity point estimates, while direct has higher source similarity. No paired randomization comparison reached significance.

## 13. Statistical Evaluation

Paired percentile bootstrap (10,000 iterations, 95% CI), two-sided paired approximate randomization (10,000 iterations), Holm correction across eight comparisons, seed 42. Differences are pivot minus direct.

| Direction | Metric | Difference | 95% CI | Raw p | Holm p |
|---|---|---:|---|---:|---:|
| fa→ko | BLEU | 1.7372 | [0.0196, 3.4521] | .0549 | .4392 |
| fa→ko | chrF++ | 1.2359 | [-.2559, 2.7239] | .1104 | .7727 |
| fa→ko | Reference similarity | .0054 | [-.0047, .0151] | .2949 | 1 |
| fa→ko | Source similarity | -.0044 | [-.0138, .0048] | .3770 | 1 |
| ko→fa | BLEU | 1.2591 | [-.5718, 3.0219] | .1798 | 1 |
| ko→fa | chrF++ | .7371 | [-.7147, 2.1706] | .3164 | 1 |
| ko→fa | Reference similarity | .0043 | [-.0039, .0126] | .3150 | 1 |
| ko→fa | Source similarity | -.0044 | [-.0122, .0033] | .2798 | 1 |

The unadjusted fa→ko BLEU bootstrap interval narrowly excludes zero, but its randomization p-value exceeds .05. These methods use different statistical constructions. Non-significance does not establish equivalence.

## 14. Evaluation Methodology

- Automatic: BLEU, chrF++, source/reference LaBSE similarity, numerical indicators, output lengths, empty outputs and potential truncation.
- Linguistic (planned): named entities, numbers, negation, omissions/additions, morphology, word order, honorifics, Persian orthography, pivot drift and bilingual human validation where available.
- Statistical: paired intervals, significance tests, multiplicity correction and sentence-level win/tie/loss.
- Computational: throughput, inference time, training duration, GPU memory and hardware/software configuration.

All final systems must use identical evaluation sets.

## 15. Research Evidence

### Language-pair feasibility

- [Feasibility report](docs/feasibility/persian_korean/feasibility_report.md)
- [Machine-readable report](docs/feasibility/persian_korean/feasibility_report.json)
- [Artifact inventory](docs/feasibility/persian_korean/artifact_inventory.csv)
- [Repository manifest](docs/feasibility/persian_korean/repository_manifest.json)
- [Aggregate feasibility results](results/feasibility/persian_korean/)
- [Nine feasibility figures](figures/feasibility/persian_korean/)

### RC2 dataset preparation

- [Dataset preparation summary](docs/dataset/persian_korean/dataset_preparation_summary.md)
- [Standard dataset manifest](docs/dataset/persian_korean/dataset_manifest.json)
- [Standard execution report](docs/dataset/persian_korean/standard_execution_report.json)
- [Smoke execution report](docs/dataset/persian_korean/smoke_execution_report.json)
- [Independent standard verification](docs/dataset/persian_korean/final_verification_report.json)
- [Independent smoke verification](docs/dataset/persian_korean/independent_smoke_verification.json)
- [Research usage decision](docs/dataset/persian_korean/research_usage_decision.json)
- [Research evidence manifest](docs/dataset/persian_korean/research_evidence_manifest.json)
- [Aggregate dataset statistics](results/dataset/persian_korean/)
- [Dataset preparation figures](figures/dataset/persian_korean/)

### Fresh-runtime reproduction

- [Reproduction report](docs/dataset/persian_korean/reproduction/fresh_runtime_reproduction_report.md)
- [Machine-readable reproduction report](docs/dataset/persian_korean/reproduction/fresh_runtime_reproduction_report.json)
- [Fresh environment record](docs/dataset/persian_korean/reproduction/fresh_environment_report.json)
- [Fresh checkout verification](docs/dataset/persian_korean/reproduction/fresh_checkout_report.json)
- [Independent reproduction verification](docs/dataset/persian_korean/reproduction/fresh_independent_verification.json)
- [Smoke dataset reference manifest](docs/dataset/persian_korean/reproduction/smoke_dataset_manifest.json)
- [Reproduction evidence manifest](docs/dataset/persian_korean/reproduction/reproduction_evidence_manifest.json)
- [Cross-hardware comparison results](results/dataset/persian_korean/reproduction/)

The original GPU smoke run, GPU standard run and
fresh CPU smoke reproduction were executed at commit:

`d5ce02811c88a23aacb6d5458556b35617631c34`

All seven smoke-mode CSV files were reproduced
byte-for-byte across the GPU and CPU environments.

The subsequent downloader correction excludes inactive
corpora without changing the dataset configuration,
existing dataset artifacts or original execution evidence.

The corrected implementation passed 89 automated tests
and a separate CLI verification.

Original research manifests and execution reports are
preserved as historical evidence. Subsequent verification
does not retroactively modify their recorded status.

Full fresh-runtime standard-mode reproduction remains
outstanding.

Only approved aggregate evidence and repository-safe
notebooks are included in the repository.

## 16. Repository Structure

```text
P4-machine-translation/
├── configs/
│   └── persian_korean_config.json
├── data/
├── docs/
│   ├── feasibility/persian_korean/
│   ├── dataset/persian_korean/
│   │   └── reproduction/
│   ├── data_formats.md
│   └── dataset_reproduction.md
├── figures/
│   ├── feasibility/persian_korean/
│   └── dataset/persian_korean/
├── models/
├── notebooks/
│   ├── 02_Persian_Korean_Feasibility.ipynb
│   ├── 03_Dataset_Preparation.ipynb
│   └── 04_Fresh_Runtime_Reproduction.ipynb
├── results/
│   ├── feasibility/persian_korean/
│   └── dataset/persian_korean/
│       └── reproduction/
├── scripts/
│   ├── dataset/
│   │   ├── loading.py
│   │   ├── normalization.py
│   │   ├── structural_filtering.py
│   │   ├── deduplication.py
│   │   ├── semantic_filtering.py
│   │   ├── leakage_prevention.py
│   │   ├── splitting.py
│   │   └── reporting.py
│   ├── download_data.py
│   ├── download_flores.py
│   └── prepare_data.py
├── tests/
│   ├── test_dataset_pipeline.py
│   ├── test_pipeline_rc2.py
│   └── test_download_data.py
├── .gitignore
├── requirements.txt
└── README.md
```


The repository contains modular dataset preparation code,
configuration, automated tests, approved notebooks and
aggregate research evidence.

Generated raw archives, processed sentence-level datasets,
semantic scoring caches, sentence-level predictions,
model weights and training checkpoints remain outside
version control.

The private team dataset package is managed separately
from the repository and remains subject to applicable
corpus and model usage restrictions.

The automated regression suite contains 89 tests:

- 30 original dataset pipeline tests.
- 28 additional RC2 pipeline tests.
- 31 downloader-specific tests.

The two dataset preparation and reproduction notebooks
are sanitized copies with saved outputs removed.

Their Python source syntax and notebook structures
have been verified. End-to-end execution of the
sanitized notebooks has not been independently tested.

## 17. Notebook Organization

### Dataset engineering notebooks

| Notebook | Purpose | Status |
|---|---|---|
| `01_Georgian_Vietnamese_Feasibility.ipynb` | Comparative language-pair feasibility | Historical investigation; integration pending |
| `02_Persian_Korean_Feasibility.ipynb` | Persian-Korean feasibility and preliminary baselines | Available |
| `03_Dataset_Preparation.ipynb` | RC2 dataset preparation and independent verification | Completed; sanitized and approved |
| `04_Fresh_Runtime_Reproduction.ipynb` | Fresh CPU reproduction and downloader correction | Completed; sanitized and approved |

### Remaining experimental notebooks

The remaining notebooks will cover:

- Final direct and English-pivot baselines.
- Quality-aware model fine-tuning.
- Final evaluation and statistical comparisons.
- Linguistic analysis and error categorization.

Notebook filenames and numbering for these remaining
experiments should be coordinated between team members
to avoid conflicts with the completed dataset notebooks.

### Notebook verification

| Verification | Result |
|---|---:|
| Approved dataset notebooks | 2/2 |
| Preserved source cells | 144/144 |
| Verified Python code cells | 72/72 |
| Removed saved outputs | 119 |
| Remaining saved outputs | 0 |
| Credential screening findings | 0 |
| Personal storage dependency findings | 0 |
| Resolved manual screening findings | 4/4 |
| Unresolved screening findings | 0 |

The original notebooks are preserved separately.

The repository versions retain the original source cells
but remove saved execution outputs and execution counts.

Notebook 04 records the original fresh-runtime smoke
reproduction followed by the downloader correction
and regression verification.

The sanitized notebooks passed structure and Python
syntax verification. Their complete end-to-end execution
has not been independently repeated.

The command-line scripts are the primary dataset
reproduction interface.

## 18. Reproducing the Dataset

### Step 1 — Repository setup

Private repository access is required. Authenticate using
an approved Git credential mechanism without embedding
credentials in clone URLs, notebooks or repository files.

During migration, use the integration branch:

```bash
git clone --branch feature/persian-korean-migration https://github.com/tasneemzouhair-coder/P4-machine-translation.git
cd P4-machine-translation
git rev-parse HEAD
git status --short
```

After migration is merged, use the appropriate reviewed
main-branch commit. Record the exact commit for every run.

### Step 2 — Environment and dependencies

Install PyTorch separately for the intended CPU or CUDA
environment, then install the pinned project dependencies.

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

The corrected implementation passed 89/89 automated tests.

The verified Colab environment reported an unrelated
IPython dependency warning concerning `jedi`. Pipeline
dependencies and regression tests passed independently.

Investigate any new dependency conflicts rather than
assuming all warnings are harmless.

### Step 3 — Acquire active corpora

```bash
python scripts/download_data.py --config configs/persian_korean_config.json
```

The corrected downloader selects only:

- CCMatrix.
- MultiCCAligned.
- WikiMatrix.

TED2020 and KDE4 are excluded from RC2 acquisition.

The active archives contain 2,498,176 raw pairs and
occupy approximately 187.28 MiB in compressed form.

Existing archives are reused only after SHA-256 and
ZIP integrity verification.

FLORES-200 is acquired automatically by the preparation
workflow using its pinned archive checksum.

### Step 4 — Execute smoke mode

```bash
python scripts/prepare_data.py --config configs/persian_korean_config.json --mode smoke --device cpu --data-root data
```

Smoke mode uses 500 training candidates and 200
WikiMatrix candidates, producing 50 sentence pairs
per experimental training condition.

Smoke mode still scans the full active corpus population
and requires model acquisition and semantic scoring.

### Step 5 — Execute standard mode

After successful smoke verification and appropriate
usage review, execute the standard configuration on
a CUDA-enabled environment:

```bash
python scripts/prepare_data.py --config configs/persian_korean_config.json --mode standard --device cuda --data-root data
```

Standard mode uses 20,000 training candidates and
2,000 WikiMatrix candidates, producing 5,000 pairs
per experimental training condition.

The standard configuration has already been executed
successfully on a Tesla T4 GPU.

### Step 6 — Verify generated datasets

Inspect the mode-specific output directory:

- `data/processed/smoke/`
- `data/processed/standard/`

Verify the dataset manifest, all seven CSV files,
split membership, experimental quotas and the
successful completion marker.

For example, in a Linux or Colab environment:

```bash
sha256sum data/processed/smoke/*.csv
sha256sum data/processed/smoke/dataset_manifest.json
```

Compare the generated files against the appropriate
reference manifest:

- [Smoke reference manifest](docs/dataset/persian_korean/reproduction/smoke_dataset_manifest.json)
- [Standard reference manifest](docs/dataset/persian_korean/dataset_manifest.json)

### Verified execution results

| Execution | Hardware | Wall time | Status |
|---|---|---:|---|
| Original smoke preparation | Tesla T4 GPU | 8.05 min | Passed |
| Original standard preparation | Tesla T4 GPU | 9.97 min | Passed |
| Fresh-runtime smoke reproduction | CPU | 11.12 min | Passed |
| Corrected downloader CLI | CPU | 5.04 sec | Passed |

The corrected downloader CLI timing measures reuse
and verification of existing archives, not fresh
network acquisition.

The CPU and GPU preparation times describe observed
runs under different runtime conditions. They are not
a controlled hardware performance benchmark.

### Reference manifest checksums

Smoke-mode dataset manifest:

`15be68ec96a0616f7ba7c4adb4ed3156aa51683206e5faf85d3809e23e0deb45`

Standard-mode dataset manifest:

`f9d661c9eaa9953682103466150c0cb5d9536156124bbe75dc24163de07270ea`

### Reproduction verification status

| Verification | Status |
|---|---|
| Real-model GPU smoke execution | Passed |
| Real-model GPU standard execution | Passed |
| Independent standard dataset verification | Passed |
| Fresh CPU checkout and dependency verification | Passed |
| Fresh CPU smoke execution | Passed |
| Cross-hardware smoke CSV reproduction | 7/7 byte-identical |
| Corrected downloader regression suite | 89/89 passed |
| Corrected downloader CLI verification | Passed |
| Fresh-runtime standard reproduction | Outstanding |

The original dataset executions used commit:

`d5ce02811c88a23aacb6d5458556b35617631c34`

The subsequent downloader correction was verified
separately without changing the dataset configuration
or the seven existing smoke-mode CSV files.

Small hardware-dependent semantic score differences
were observed, but they did not change the reproduced
smoke-mode dataset files.

Full fresh-runtime standard-mode reproduction was
deferred because GPU resources were unavailable.

See the detailed [reproduction guide](docs/dataset_reproduction.md)
and [shared data standards](docs/data_formats.md).

## 19. Reproducibility Requirements

- Fixed seeds, pinned dependencies, exact model revisions and dataset checksums.
- Shared splits, sample identifiers and prediction formats.
- Document hardware, hyperparameters and decoding configurations.
- No personal Google Drive dependencies.
- Fresh-checkout instructions and transparent reporting of incomplete experiments.

## 20. Team Responsibilities

| Member | Responsibility | Branch |
|---|---|---|
| Person 1 | Dataset engineering and quality assurance | `feature/dataset` |
| Person 2 | Baseline models | `feature/baselines` |
| Person 3 | Model fine-tuning | `feature/fine-tuning` |
| Person 4 | Evaluation and statistical analysis | `feature/evaluation` |
| Person 5 | Literature review and linguistic analysis | `feature/linguistic-analysis` |

Migration is coordinated on `feature/persian-korean-migration`. Existing branches require review before reuse; responsibilities remain unchanged unless explicitly reassigned.

## 21. Collaboration Rules

- Use assigned branches and pull requests; preserve teammates' files.
- Document methodological decisions and use shared dataset versions.
- Do not independently change finalized splits or use test results for tuning.
- Never commit credentials, unauthorized sentence-level data or large checkpoints.
- Verify licensing before training or redistribution; review before merging.

## 22. Project Timeline

| Date | Milestone |
|---|---|
| December 7–9 | Feasibility and repository migration |
| December 9–10 | Dataset preparation and training smoke tests |
| December 10–11 | Controlled fine-tuning |
| December 11–12 | Final evaluation and statistics |
| December 12–13 | Linguistic analysis and presentation preparation |
| December 14 | Presentation |

Provisional, dependent on resources, licensing and pipeline verification.

## 23. Current Progress

### Language-pair feasibility

- [x] Archive the original Gaelic-Irish implementation.
- [x] Compare alternative language pairs.
- [x] Select Persian-Korean.
- [x] Acquire and inspect five feasibility corpora.
- [x] Record corpus checksums and archive integrity.
- [x] Perform structural quality assessment.
- [x] Calibrate LaBSE semantic similarity thresholds.
- [x] Conduct representative semantic sampling.
- [x] Estimate semantic retention across thresholds.
- [x] Assess preliminary corpus duplication and leakage.
- [x] Verify NLLB compatibility in both directions.
- [x] Complete preliminary direct and pivot baselines.
- [x] Calculate preliminary lexical and semantic metrics.
- [x] Perform paired statistical comparisons.
- [x] Generate preliminary error diagnostics.
- [x] Preserve feasibility reports and figures.

### RC2 dataset engineering

- [x] Implement the modular dataset preparation pipeline.
- [x] Review corpus and model usage restrictions.
- [x] Select active training and evaluation corpora.
- [x] Exclude TED2020 and KDE4 from RC2.
- [x] Implement matched experimental training subsets.
- [x] Implement protected evaluation indexing.
- [x] Implement group-aware dataset splitting.
- [x] Implement deterministic sampling and export.
- [x] Implement checkpoint validation and execution safety.
- [x] Pass synthetic end-to-end integration testing.
- [x] Complete real-model GPU smoke execution.
- [x] Complete real-model GPU standard execution.
- [x] Generate all seven standard dataset CSV files.
- [x] Verify dataset structure, counts and checksums.
- [x] Verify exact split isolation.
- [x] Verify exact FLORES overlap checks.
- [x] Verify semantic thresholds and training quotas.
- [x] Generate matched E1, E2 and E3 training subsets.
- [x] Prepare restricted team dataset package.
- [x] Prepare aggregate research evidence.
- [x] Preserve runtime backup and original execution evidence.

### Reproducibility and quality assurance

- [x] Verify a fresh repository checkout.
- [x] Verify pinned project dependencies.
- [x] Acquire and verify active corpus archives.
- [x] Complete fresh-runtime CPU smoke execution.
- [x] Reproduce all seven smoke CSV files byte-for-byte.
- [x] Verify cross-hardware smoke dataset reproduction.
- [x] Correct inactive corpus acquisition behavior.
- [x] Implement 31 downloader-specific regression tests.
- [x] Pass the complete 89-test regression suite.
- [x] Verify corrected downloader CLI behavior.
- [x] Confirm existing datasets remain unchanged.
- [x] Sanitize and approve dataset notebooks.
- [x] Verify aggregate evidence manifests.
- [x] Resolve automated content screening findings.
- [x] Complete visual review of dataset figures.
- [ ] Complete fresh-runtime standard-mode reproduction.
- [ ] Independently rerun sanitized notebooks end-to-end.

### Repository integration

- [x] Prepare approved repository-safe research artifacts.
- [ ] Complete final documentation integration.
- [ ] Commit and push the final integration changes.
- [ ] Review and merge the migration pull request.
- [ ] Synchronize active team branches.
- [ ] Complete restricted team dataset handover.

### Remaining experimental work

- [ ] Complete final direct and English-pivot baselines.
- [x] Smoke-test bidirectional fine-tuning, checkpoint reload and epoch-level resume (E1; 8 pairs).
- [x] Complete E1 one-direction feasibility run (Persian to Korean; 50 pairs).
- [ ] Complete E2/E3 fine-tuning smoke tests.
- [ ] Train the E1, E2 and E3 experimental conditions.
- [ ] Evaluate all systems on shared in-domain data.
- [ ] Evaluate all systems on shared cross-domain data.
- [ ] Complete final FLORES devtest evaluation.
- [ ] Complete final statistical comparisons.
- [ ] Complete linguistic error analysis.
- [ ] Conduct independent bilingual validation where feasible.
- [ ] Complete near-duplicate and document-level verification.
- [ ] Resolve outstanding usage and licensing permissions.
- [ ] Prepare final report and presentation.

Dataset preparation and bidirectional E1 smoke behavior have been
verified. Standard E1/E2/E3 training and final comparative
evaluation remain outstanding. The smoke checkpoint,
training history, prediction files, notebook and recovery
instructions are recorded in the repository.

## 24. Known Limitations

### Dataset quality

- Mined parallel corpora may contain incorrect translations,
  partial alignments, noise and inconsistent language usage.
- Feasibility retention estimates are sample-based projections,
  not exhaustive semantic scoring of the full corpus population.
- The standard dataset is constructed from 20,000 sampled
  training candidates rather than the entire eligible population.
- Script consistency does not establish language identity.
- Semantic similarity does not establish translation correctness,
  factual accuracy or grammatical quality.
- Numerical and placeholder diagnostics are incomplete
  indicators of translation correctness.
- Independent bilingual validation remains outstanding.

### Semantic filtering and experimental design

- LaBSE is used for both data filtering and supplementary
  evaluation, introducing potential metric dependence.
- FLORES-based threshold calibration may not generalize
  to noisy web-mined parallel data.
- E1, E2 and E3 are matched in size and corpus composition,
  but differ in sentence membership.
- The experimental conditions are not fully nested.
- Differences in sentence content, length and difficulty
  may influence experimental outcomes.
- Higher training-set similarity does not establish
  improved downstream translation performance.
- Fine-tuning experiments have not yet been completed.

### Leakage prevention

- Exact normalized source, target and pair checks do not
  eliminate semantic near-duplicates or paraphrases.
- Near-duplicate detection is not integrated into the
  complete dataset preparation workflow.
- Document-level overlap verification is not implemented.
- Independent standard verification does not establish
  the absence of every possible evaluation overlap.
- Potential contamination in pretrained models cannot
  be ruled out.

### Preliminary evaluation

- Preliminary translation experiments use only 100
  reproducibly sampled FLORES development pairs.
- Final in-domain, cross-domain and FLORES devtest
  translation evaluations remain outstanding.
- Direction-specific BLEU tokenization prevents direct
  comparison of BLEU values across translation directions.
- Non-significant statistical results do not establish
  equivalence between translation strategies.
- Preliminary CPU timing is not representative of all
  deployment environments.

### Reproducibility

- Fresh-runtime smoke reproduction passed with all seven
  CSV files byte-identical across CPU and GPU.
- Small hardware-dependent semantic score differences
  were observed.
- Exact floating-point reproducibility is not claimed.
- Full fresh-runtime standard-mode reproduction remains
  outstanding because GPU resources were unavailable.
- Observed CPU and GPU execution times do not constitute
  a controlled hardware performance benchmark.
- The corrected downloader was verified separately from
  the original dataset execution.
- Sanitized notebooks passed structural and syntax checks,
  but their complete end-to-end execution was not repeated.

### Licensing and distribution

- Formal legal clearance has not been established.
- Underlying source rights for mined web corpora remain
  incompletely resolved.
- Restricted academic research use does not establish
  permission for redistribution or commercial use.
- Public release of processed datasets, sentence-level
  predictions and model checkpoints is not approved.

These limitations must remain visible in the final
research report and interpretation of experimental results.

## 25. Licensing and Responsible Research

Dataset version `2.0.0-rc2` remains a provisional
research release.

The project is scoped to restricted, non-commercial
academic research. Formal legal clearance has not
been established.

### Corpus and model usage decisions

| Resource | RC2 role | Usage decision |
|---|---|---|
| CCMatrix | Training candidates | Conditional research use; underlying source rights unresolved |
| MultiCCAligned | Training candidates | Conditional research use; underlying source rights unresolved |
| WikiMatrix | Cross-domain evaluation | Selected for restricted evaluation; attribution and applicable terms must be respected |
| TED2020 | Excluded | Permission for intended standalone use unresolved |
| KDE4 | Excluded | Not required for the RC2 experimental design |
| FLORES-200 | Calibration and external evaluation | Restricted evaluation use; excluded from training |
| NLLB-200 distilled 600M | Translation model | Non-commercial research use under applicable model terms |
| LaBSE | Semantic scoring | Apache 2.0 model license; applicable notices must be retained |

CCMatrix and MultiCCAligned contain mined web data.
Availability through OPUS does not establish a blanket
license covering every underlying sentence.

TED2020 is excluded from both training and evaluation
in RC2 because permission for the intended use remains
unresolved.

FLORES development data is used for calibration and
preliminary evaluation. FLORES devtest is reserved
for final external evaluation, with automated exact-match
decontamination permitted by the research protocol.

Neither FLORES split is used for model training.

### Distribution policy

| Artifact | Project distribution policy |
|---|---|
| Dataset preparation code | Repository inclusion permitted, subject to applicable code terms |
| Aggregate research metrics | Approved for repository integration |
| Aggregate figures and verification reports | Approved for repository integration |
| Sanitized research notebooks | Approved for repository integration |
| Raw corpus archives | Do not redistribute |
| Processed sentence-level datasets | Restricted internal research use only, subject to permissions |
| Sentence-level predictions | No public release |
| Semantic scoring caches containing restricted content | No public release |
| FLORES sentence-level data | No repository redistribution |
| Fine-tuned model checkpoints | No public release without additional review |
| Credentials and authentication tokens | Never commit or distribute |

The private team dataset package is maintained separately
from the repository. Any internal transfer must comply
with the applicable corpus and model terms.

Private repository access alone does not establish
permission to redistribute restricted material.

### Responsible research requirements

- Preserve original source attribution and required notices.
- Verify applicable terms before additional training or sharing.
- Do not use the research model for commercial deployment.
- Do not publish restricted sentence-level material.
- Do not treat automated content screening as legal review.
- Document unresolved permissions and methodological risks.
- Preserve original execution evidence and research provenance.
- Reassess usage permissions before any external release.

The recorded
[research usage decision](docs/dataset/persian_korean/research_usage_decision.json)
documents the restricted research scope.

The project does not claim unrestricted dataset ownership,
formal licensing clearance or authorization for public
dataset and checkpoint redistribution.

## 26. Development Environment

The project uses Google Colab, Python, PyTorch,
Hugging Face Transformers and Datasets,
SentenceTransformers, SacreBLEU, NumPy, Pandas,
SciPy, scikit-learn, Matplotlib, Git and GitHub.

### Verified execution environments

| Component | Original GPU runtime | Fresh CPU runtime |
|---|---|---|
| Python | 3.13.18 | 3.13.18 |
| PyTorch | 2.14.1+cu130 | 2.14.1+cpu |
| Device | NVIDIA Tesla T4 | CPU |
| GPU memory | 14.56 GiB | Not applicable |
| CUDA | 13.0 | Unavailable |
| Transformers | 5.24.1 | 5.24.1 |
| SentenceTransformers | 5.7.0 | 5.7.0 |
| SacreBLEU | 2.5.1 | 2.5.1 |
| Random seed | 42 | 42 |

The project requirements file pins 17 unique
dependencies. PyTorch is installed separately
according to the intended hardware environment.

The original GPU runtime completed both smoke-mode
and standard-mode dataset preparation.

The fresh CPU runtime independently reproduced
all seven smoke-mode dataset CSV files.

CUDA is recommended for standard semantic scoring
and model fine-tuning.

Record the actual hardware, software versions,
numerical precision, memory usage and repository
commit for every subsequent experiment.

Environment records are available in the
[reproduction evidence](docs/dataset/persian_korean/reproduction/).

## 27. Archived Implementation

- Branch: `archive/gaelic-irish`
- Release: `v0.1.0-gaelic-irish`

The archived Scottish Gaelic–Irish implementation retains its original dataset workflow and reproducibility evidence. Its results do not verify the new Persian–Korean pipeline.

---

**COE025 — Natural Language Processing · İstinye University · December 2026**
