# Project 4 — Persian–Korean Machine Translation

**Course:** COE025 — Natural Language Processing  
**University:** İstinye University  
**Presentation:** December 14, 2026  
**Dataset version:** `2.0.0-rc1` (provisional)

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

All selected parallel corpora were acquired through [OPUS](https://opus.nlpl.eu/).

| Corpus | Version | Raw pairs | Intended purpose |
|---|---|---:|---|
| CCMatrix | v1 | 1,561,939 | Primary training |
| MultiCCAligned | v1.1 | 909,664 | Supplementary training |
| TED2020 | v1 | 296,108 | Cross-domain evaluation |
| KDE4 | v2 | 54,922 | Optional technical analysis |
| WikiMatrix | v1 | 26,573 | Optional corpus analysis |
| **Total** | | **2,849,206** | |

CCMatrix and WikiMatrix are mined parallel data; MultiCCAligned includes English-aligned non-English pairs; TED2020 contains translated talk transcripts; KDE4 contains software localization text. Inclusion is subject to licensing review.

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

| Metric | Result |
|---|---:|
| Sum of individually normalized unique nonempty pairs | 2,814,963 |
| Globally normalized unique nonempty pairs | 2,795,052 |
| Redundant cross-corpus pairs | 19,911 |
| TED2020 overlap with primary training corpora | 379 |
| Exact normalized FLORES dev pair overlap | 0 |

The pipeline implements exact pair, source and target overlap checks, protected evaluation indexing and group-aware splitting. Near-duplicate and document-level verification remain outstanding.

## 9. Dataset Preparation

Configuration: [persian_korean_config.json](configs/persian_korean_config.json).

Pipeline: acquisition and SHA-256 verification → loading → normalization → structural filtering → deduplication → protected evaluation filtering → deterministic sampling → LaBSE scoring → token-length checks → group-aware splitting → training subsets → export and reporting.

| Split | Intended source |
|---|---|
| Training | CCMatrix and MultiCCAligned |
| Validation | Held-out primary corpus data |
| In-domain test | Held-out primary corpus data |
| Cross-domain test | TED2020 |
| External benchmark | FLORES-200 devtest |

Final counts and checksums are pending. FLORES dev is used for calibration and preliminary experiments; devtest is reserved for final evaluation, with automated exact-match decontamination permitted but no training or model selection.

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
| E1 | Fine-tuning on structurally eligible, semantically unfiltered data | Planned |
| E2 | Fine-tuning on similarity ≥0.70 | Planned |
| E3 | Fine-tuning on similarity ≥0.80 | Planned |

Controlled comparisons should match training sample counts, corpus composition, initialization, hyperparameters, evaluation sets, decoding and seeds where feasible. Final training sizes remain provisional.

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

- [Feasibility report](docs/feasibility/persian_korean/feasibility_report.md)
- [Machine-readable report](docs/feasibility/persian_korean/feasibility_report.json)
- [Artifact inventory](docs/feasibility/persian_korean/artifact_inventory.csv)
- [Repository manifest](docs/feasibility/persian_korean/repository_manifest.json)
- [Aggregate results and methodology metadata](results/feasibility/persian_korean/)
- [Nine research figures](figures/feasibility/persian_korean/)

## 16. Repository Structure

```text
P4-machine-translation/
├── configs/
│   └── persian_korean_config.json
├── data/
├── docs/
│   └── feasibility/persian_korean/
├── figures/
│   └── feasibility/persian_korean/
├── models/
├── notebooks/
├── results/
│   └── feasibility/persian_korean/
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
│   └── test_dataset_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

Raw and processed sentence-level data, model weights and checkpoints are not redistributed.

## 17. Notebook Organization

| Notebook | Purpose | Status |
|---|---|---|
| `01_Georgian_Vietnamese_Feasibility.ipynb` | Comparative feasibility | Integration planned |
| `02_Persian_Korean_Feasibility.ipynb` | Persian–Korean feasibility | Available |
| `03_Dataset_Preparation.ipynb` | Dataset preparation | In progress |
| `04_Baseline_Models.ipynb` | Final baselines | Planned |
| `05_Model_Fine_Tuning.ipynb` | Quality-aware training | Planned |
| `06_Evaluation_and_Statistics.ipynb` | Final evaluation | Planned |
| `07_Fresh_Runtime_Reproduction_Test.ipynb` | Independent reproduction | Planned |

## 18. Reproducing the Dataset

Install PyTorch appropriate to the hardware, then install pinned dependencies:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/download_data.py
```

Smoke test:

```bash
python scripts/prepare_data.py --mode smoke --device cpu
```

Standard execution (CUDA environment):

```bash
python scripts/prepare_data.py --mode standard --device cuda
```

Smoke mode reduces sampling sizes but still requires corpus acquisition and scanning. Commands are implemented but fresh-runtime verification is pending. See [configuration](configs/persian_korean_config.json), [reproduction guide](docs/dataset_reproduction.md) and [data formats](docs/data_formats.md); the latter two are pending migration updates.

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

- [x] Language-pair feasibility and archived Gaelic–Irish implementation
- [x] Corpus acquisition, structural inspection and checksum recording
- [x] Semantic calibration, representative sampling and retention projections
- [x] Preliminary duplication and FLORES dev overlap analysis
- [x] NLLB compatibility and preliminary bidirectional baselines
- [x] Lexical, semantic and statistical evaluation; preliminary error diagnostics
- [x] Feasibility documentation, figures and modular pipeline implementation
- [x] Unit test implementation
- [ ] Unit test execution verification and repository migration verification
- [ ] Updated reproduction and data format documentation
- [ ] Licensing, near-duplicate and document-level verification
- [ ] Final dataset preparation, checksums and fresh-runtime reproduction
- [ ] Controlled subsets, training smoke test and fine-tuning
- [ ] Final in-domain, cross-domain and FLORES devtest evaluation
- [ ] Final statistical and linguistic analysis, bilingual validation and presentation

## 24. Known Limitations

- Noisy mined data; projected retention is not exhaustive scoring.
- Script checks are not language identification; semantic similarity is not factual or linguistic correctness.
- LaBSE is used for filtering and evaluation, introducing metric dependence.
- FLORES calibration may not transfer to noisy web data.
- Exact leakage checks do not exclude near-duplicates, document overlap or pretrained-model contamination.
- Preliminary benchmark uses 100 dev pairs; non-significance does not imply equivalence.
- Direction-specific BLEU tokenization and CPU timing limit comparisons.
- Numerical diagnostics do not establish factual correctness.
- Human bilingual validation, licensing, fine-tuning and cross-device reproduction remain outstanding.

## 25. Licensing and Responsible Research

Academic research use remains subject to corpus and model terms. Verify permissions before training or redistribution, preserve required attribution and document unresolved restrictions. Only aggregate evidence is intended for repository distribution. Dataset version `2.0.0-rc1` remains provisional.

## 26. Development Environment

Google Colab, Python, PyTorch, Hugging Face Transformers and Datasets, SentenceTransformers, SacreBLEU, NumPy, Pandas, SciPy, scikit-learn, Matplotlib, Git and GitHub. Preliminary Persian–Korean feasibility used CPU; CUDA is recommended for final filtering and training.

## 27. Archived Implementation

- Branch: `archive/gaelic-irish`
- Release: `v0.1.0-gaelic-irish`

The archived Scottish Gaelic–Irish implementation retains its original dataset workflow and reproducibility evidence. Its results do not verify the new Persian–Korean pipeline.

---

**COE025 — Natural Language Processing · İstinye University · December 2026**
