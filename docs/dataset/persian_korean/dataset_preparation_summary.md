# Persian-Korean Dataset Preparation

## Dataset version

- Version: 2.0.0-rc2
- Random seed: 42
- Pipeline commit: d5ce02811c88a23aacb6d5458556b35617631c34
- Device: NVIDIA Tesla T4
- Standard execution: 9.97 minutes

## Corpus processing

- Raw training pairs: 2,471,603
- Eligible CCMatrix pairs: 1,558,432
- Eligible MultiCCAligned pairs: 872,704
- Total eligible training pairs: 2,431,136
- Within-corpus duplicates: 18,311
- Cross-corpus duplicates: 19,020
- Total identified duplicates: 37,331

## Semantic processing

- Training candidates: 20,000
- WikiMatrix candidates: 2,000
- Total semantic scores: 22,000
- Training candidates passing 0.70: 15,360
- Semantic truncation rejections: 3
- NLLB length rejections: 97

## Final datasets

| Dataset | Sentence pairs |
|---|---:|
| Parent training pool | 15,928 |
| E1 unfiltered | 5,000 |
| E2 threshold 0.70 | 5,000 |
| E3 threshold 0.80 | 5,000 |
| Validation | 1,542 |
| In-domain test | 1,551 |
| WikiMatrix test | 500 |
| FLORES devtest benchmark | 1,012 |

## Controlled experimental design

Each experimental condition contains 3,000 CCMatrix
and 2,000 MultiCCAligned sentence pairs.

| Condition | Mean similarity | Median similarity |
|---|---:|---:|
| E1 | 0.7800 | 0.8515 |
| E2 | 0.8705 | 0.8839 |
| E3 | 0.8947 | 0.8978 |

There are 10,428 unique sentence pairs across the
three experimental conditions.

The conditions are separately sampled rather than
strictly nested across semantic thresholds.

## Verification

- Automated regression tests: 58/58 passed.
- Real-model smoke execution: passed.
- Independent smoke verification: passed.
- Standard dataset generation: passed.
- Independent standard verification: passed.
- Dataset manifest: 7/7 verified.
- Semantic checkpoint scores: 22,000 verified.
- Exact normalized split overlap: zero.
- Exact FLORES overlap: zero across checked splits.
- Team dataset package: 21/21 payload files verified.

## Reproduction

From the repository root, after installing the pinned
requirements and acquiring the active corpus archives,
run the following command:

    python scripts/prepare_data.py --config configs/persian_korean_config.json --mode standard --device cuda

Fresh-runtime standard reproduction is pending.

## Limitations

- Near-duplicate detection was not executed.
- Document-level leakage was not checked.
- Exact FLORES checks covered train, validation and
  in-domain test splits.
- Semantic verification checked stored scores rather
  than independently recomputing all embeddings.
- Underlying web-mined corpus rights remain
  source-dependent.
- Formal legal clearance has not been established.
- Increased semantic similarity does not itself
  establish improved translation performance.

## Distribution policy

This repository evidence package contains aggregate
research results and verification metadata.

It does not contain raw corpora, processed sentence
pairs, FLORES benchmark sentences, model checkpoints
or sentence-level predictions.
