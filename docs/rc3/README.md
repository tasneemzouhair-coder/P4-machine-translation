# Persian–Korean Machine Translation Dataset — RC3

## Project

COE025 Natural Language Processing — Project 4

## Release identification

- Dataset version: RC3
- Parent version: RC2
- Release type: Controlled dataset correction
- Random seed: 42
- Language pair: Persian–Korean
- Translation directions: Persian to Korean and Korean to Persian
- NLLB language tags: pes_Arab and kor_Hang

RC3 corrects confirmed training-evaluation overlap
identified through an independent extended audit of RC2.

It is not a complete regeneration of the original
dataset preparation pipeline.

## Dataset sources

- CCMatrix v1
- MultiCCAligned v1.1
- WikiMatrix v1
- FLORES-200 external benchmark

CCMatrix and MultiCCAligned supply the training pool.

WikiMatrix is reserved for cross-domain evaluation.

FLORES-200 is used for external benchmarking only.

## Dataset inventory

| Dataset | Sentence pairs | Removed | Added | Unchanged from RC2 |
|---|---:|---:|---:|---|
| Training Pool | 15,921 | 7 | 0 | No |
| Validation | 1,542 | 0 | 0 | Yes |
| In-domain Test | 1,551 | 0 | 0 | Yes |
| WikiMatrix Test | 500 | 0 | 0 | Yes |
| E1 | 5,000 | 4 | 4 | No |
| E2 | 5,000 | 2 | 2 | No |
| E3 | 5,000 | 0 | 0 | Yes |

### Dataset totals

- Raw active corpus pairs: 2,498,176
- Unique prepared sentence pairs: 19,514
- Dataset row instances including experimental subsets: 34,514
- FLORES dev pairs: 997
- FLORES devtest pairs: 1,012
- Total external benchmark pairs: 2,009

Experimental subsets are drawn from the training pool
and must not be counted as additional unique prepared pairs.

## Experimental design

| Experiment | Pairs | CCMatrix | MultiCCAligned | LaBSE threshold |
|---|---:|---:|---:|---|
| E1 | 5,000 | 3,000 | 2,000 | None |
| E2 | 5,000 | 3,000 | 2,000 | 0.70 |
| E3 | 5,000 | 3,000 | 2,000 | 0.80 |

Each experiment provides 10,000 bidirectional training examples.

E1 has no minimum semantic similarity threshold, but retains
the original structural, length and truncation eligibility rules.

## RC3 corrections

- Independently reviewed overlap candidates: 23
- Confirmed leakage removals: 7
- Reviewed retained candidates: 16
- E1 replacements: 4
- E2 replacements: 2
- E3 changes: 0
- Evaluation changes: 0

All replacements originate from the existing training pool.

Replacement selection preserves corpus composition,
deterministic selection and experiment-specific eligibility.

## Verification results

| Verification | Result |
|---|---|
| Original implementation tests | 89/89 passed |
| RC3 dataset regression tests | 126/126 passed |
| Confirmed audit candidates remaining after removal | 0 |
| New post-correction candidates | 0 |
| Normalized internal overlap | 0 |
| FLORES normalized comparisons | 70 |
| FLORES near-duplicate coverage comparisons | 14 |
| FLORES overlap candidates | 0 |
| Replacement semantic checks | 6/6 passed |
| Replacement directional length checks | 12/12 passed |
| Frozen evaluation files | 3/3 byte-identical |
| E3 integrity | Byte-identical to RC2 |

The 89 original tests verify the recovered implementation.

The 126 additional regression tests verify the exported
RC3 dataset collection.

The two test suites have different verification scopes.

## File integrity

The restricted dataset archive contains DATASET_SHA256SUMS.txt at its root and verification/dataset_manifest.json. Use these to verify dataset files before training; neither is included in this public documentation collection.

Do not substitute RC2 E1 or E2 files for their RC3 versions.

## Semantic statistics

Semantic eligibility is verified using the original RC2
evidence for unchanged records and independent scoring
of the six replacements.

Full updated semantic distributions have not been
recomputed for the training pool, E1 or E2.

Original RC2 semantic statistics remain applicable only
to byte-identical datasets.

## Access restrictions

Formal dataset redistribution clearance remains unresolved.

Sentence-level datasets, detailed audit records,
sample identifiers and sentence-level predictions must
not be published without appropriate authorization.

See ACCESS_AND_PERMISSIONS.md.

## Additional documentation

- RELEASE_NOTES.md
- KNOWN_LIMITATIONS.md
- ACCESS_AND_PERMISSIONS.md
- TRAINING_HANDOVER.md
- RELEASE_ACCEPTANCE_CHECKLIST.md

## Audit scope

Zero remaining confirmed candidates refers only to the independent audit protocol (normalized matching and character-level similarity at 0.90), not proof of absence of all semantic leakage. Sixteen reviewed candidates were retained.
