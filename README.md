Project 4 — Scottish Gaelic to Irish Machine Translation

Course: COE025 — Natural Language Processing
University: İstinye University
Presentation: December 14, 2026

1. Project Overview

This project investigates machine translation between Scottish Gaelic and Irish, two closely related, low-resource Celtic languages.

We compare direct translation, English-pivot translation and domain-aware fine-tuning using NLLB-200.

The objective is to investigate whether fine-tuning improves translation quality and whether supplementary technical-domain data improves cross-domain generalization.

2. Research Questions

* Does direct translation outperform English-pivot translation?
* Can fine-tuning improve translation quality?
* Does supplementary technical-domain data improve generalization?
* Which linguistic errors are most common between these languages?
* What are the computational trade-offs between translation approaches?

3. Languages

Language	NLLB Language Code	Role
Scottish Gaelic	gla_Latn	Source
Irish	gle_Latn	Target
English	eng_Latn	Pivot

4. Datasets

All datasets were obtained through OPUS.

Corpus	Original Pairs	Retained Candidates	Purpose
OpenSubtitles	21,401	17,127	Primary training corpus
GNOME	5,404	986	Supplementary technical corpus
Wikimedia	1,075	609	Cross-domain evaluation
XLEnt	12,256	Excluded	Optional future research

Preliminary Dataset Splits

Split	Pairs
Training	14,482
Validation	1,817
In-domain test	1,814
Cross-domain test	609
Total	18,722

These counts are preliminary and subject to final quality and licensing verification.

Dataset Preparation

* Structural quality assessment
* Text normalization
* Duplicate removal
* Length-ratio filtering
* Numerical consistency checking
* Placeholder consistency checking
* LaBSE semantic similarity analysis
* Corpus-specific semantic filtering
* Software identifier removal
* Exact sentence leakage prevention
* Token-length verification
* Group-aware dataset splitting

5. Experimental Design

ID	Model	Approach	Priority
B1	NLLB-200 Distilled 600M	Direct translation	Mandatory
B2	NLLB-200 Distilled 600M	English-pivot translation	Mandatory
B3	NLLB-200 1.3B	Direct translation	Optional
P1	Fine-tuned NLLB-200 600M	OpenSubtitles	Mandatory
P2	Fine-tuned NLLB-200 600M	OpenSubtitles + GNOME	Recommended

All systems must use identical finalized evaluation sets.

6. Evaluation Methodology

* BLEU
* chrF++
* Supplementary semantic similarity
* Named-entity preservation
* Numerical preservation
* Negation preservation
* Human linguistic evaluation
* 95% confidence intervals
* Paired statistical significance testing
* Inference latency
* GPU memory consumption

7. Team Responsibilities

Member	Responsibility	Branch
Person 1	Dataset engineering and quality assurance	feature/dataset
Person 2	Baseline models	feature/baselines
Person 3	Model fine-tuning	feature/fine-tuning
Person 4	Evaluation and statistical analysis	feature/evaluation
Person 5	Literature review and linguistic analysis	feature/linguistic-analysis

8. Notebook Organization

Notebook	Purpose
01_Dataset_and_Model_Feasibility.ipynb	Preliminary research and feasibility
02_Dataset_Preparation.ipynb	Final reproducible dataset preparation
03_Baseline_Models.ipynb	Baseline experiments
04_Model_Fine_Tuning.ipynb	Proposed model training
05_Evaluation_and_Statistics.ipynb	Quantitative evaluation
06_Linguistic_Error_Analysis.ipynb	Qualitative evaluation

9. Reproducibility Requirements

All experiments must:

* Use fixed random seeds.
* Record software versions.
* Record model and dataset revisions.
* Record hardware configurations.
* Use shared dataset splits.
* Export predictions in a consistent format.
* Document hyperparameters.
* Avoid personal Google Drive dependencies.
* Provide instructions for execution from a fresh checkout.

10. Collaboration Rules

* Work on your assigned feature branch.
* Do not overwrite another member’s files.
* Submit changes through pull requests.
* Document significant methodological decisions.
* Do not use test results for hyperparameter selection.
* Do not commit credentials, access tokens, raw datasets or large model checkpoints.
* Verify licensing before training on or redistributing datasets.

11. Project Timeline

Date	Milestone
December 7	Feasibility assessment and repository setup
December 8	Final dataset preparation
December 9	Baseline experiments and training smoke test
December 10	Model fine-tuning
December 11	Evaluation and statistical analysis
December 12	Linguistic analysis and final results
December 13	Presentation preparation
December 14	Final presentation

12. Current Progress

* Language pair selection
* Dataset sourcing
* Model compatibility verification
* Direct translation feasibility
* Pivot translation feasibility
* Structural quality assessment
* Semantic similarity investigation
* Preliminary data filtering
* Exact leakage detection
* Preliminary dataset splitting
* Licensing verification
* Near-duplicate leakage verification
* Bilingual reference validation
* Final dataset preparation
* Baseline experiments
* Fine-tuning
* Statistical evaluation
* Linguistic error analysis
* Final presentation

13. Known Limitations

* Parallel corpora contain noisy or imperfect translations.
* Semantic similarity does not guarantee linguistic correctness.
* Exact leakage checks do not guarantee the absence of near-duplicates.
* Potential contamination from pretrained model data cannot be ruled out.
* Training and redistribution permissions require verification.
* Human bilingual validation remains necessary.


  ## Dataset Preparation

### Dataset Overview

The project uses Scottish Gaelic–Irish parallel corpora
from three OPUS sources:

- OpenSubtitles v2024
- GNOME v1
- Wikimedia v20260327

Dataset version: `1.0.0-rc1`

| Dataset | Translation pairs |
|---|---:|
| Raw corpora | 27,880 |
| Training | 14,510 |
| Validation | 1,801 |
| In-domain test | 1,801 |
| Cross-domain test | 609 |
| Total processed | 18,721 |

### Reproduce the Dataset

A CUDA-compatible PyTorch environment is recommended.

Install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

Download and verify the original corpora:

```bash
python scripts/download_data.py
```

Run the dataset preparation pipeline:

```bash
python scripts/prepare_data.py
```

The pipeline automatically performs structural filtering,
semantic filtering, deduplication, leakage prevention,
group-aware splitting, tokenization analysis and dataset
checksum verification.

### Dataset Engineering Documentation

- [Dataset Card](docs/dataset_card.md)
- [Reproduction Guide](docs/dataset_reproduction.md)
- [Dataset Statistics](docs/dataset_statistics.json)
- [Dataset Configuration](configs/dataset_config.json)
- [Environment Information](docs/environment.json)
- [Reproducibility Report](docs/reproducibility_report.json)
- [Preparation Notebook](notebooks/02_Dataset_Preparation.ipynb)

### Dataset Reproducibility Status

Dataset release: `1.0.0-rc1`

The standalone dataset preparation pipeline has been successfully
validated across two execution environments.

| Verification | GPU (Tesla T4) | Fresh CPU Runtime |
|---|---:|---:|
| Execution time | 4.12 min | 46.31 min |
| Final translation pairs | 18,721 | 18,721 |
| Matching dataset checksums | 4/4 | 4/4 |
| Dataset integrity checks | PASSED | PASSED |
| Leakage prevention checks | PASSED | PASSED |

The fresh-runtime test additionally verified:

- Successful cloning of the repository.
- All 17 pinned dependencies.
- SHA-256 integrity of all three raw corpus archives.
- Automatic dataset preparation without manual dataset uploads.
- Exact reproduction of all four processed dataset files.
- Compatibility with CPU-only execution.

**Tested commit:** `1a68200b5668c451361bcfcd9d003361fb9e8bf3`

#### Reproducibility Evidence

- [Dataset reproduction instructions](docs/dataset_reproduction.md)
- [Original GPU reproducibility report](docs/reproducibility_report.json)
- [Fresh-runtime CPU reproducibility report](docs/fresh_runtime_reproducibility.json)
- [Dataset configuration](configs/dataset_config.json)
- [Dataset card](docs/dataset_card.md)
- [Processed dataset manifest](docs/processed_dataset_manifest.json)

#### Limitations

- CPU and GPU execution times are not a controlled hardware benchmark.
- Exact reproducibility applies to the four final processed datasets,
  not necessarily every intermediate audit artifact.
- Corpus licensing verification and independent bilingual reference
  validation remain outstanding.
- Raw corpora, processed datasets and text-containing audit files
  are not redistributed through this repository.

### Team Coordination

All model training and evaluation experiments must use
the same dataset version and sample identifiers.

Do not independently modify dataset splits, filtering
thresholds or random seeds.

### Licensing and Validation

The dataset remains provisional pending corpus licensing
verification and independent bilingual reference validation.

Raw corpora, processed datasets and text-containing audit
files must not be committed to the repository until the
applicable distribution permissions are confirmed.
* Fine-tuning feasibility and performance have not yet been established.

14. Development Environment

Google Colab, Python, PyTorch, Hugging Face Transformers, SentenceTransformers, SacreBLEU and NVIDIA Tesla T4 GPU.
