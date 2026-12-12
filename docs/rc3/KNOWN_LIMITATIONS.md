# Known Limitations

## 1. External candidate reconciliation

The original externally reported eight-candidate list
was unavailable.

The independent audit identified 23 candidates and
classified seven for removal.

Direct correspondence between the two candidate lists
cannot currently be established.

## 2. Candidate review

Sentence-level candidate decisions were AI-assisted.

Independent human bilingual validation was not completed.

Sixteen reviewed candidates remain, including
distinct records and shared-template content.

## 3. Detection coverage

The near-duplicate audit uses character-level similarity
with a threshold of 0.90 and selected normalization methods.

The results do not establish the absence of every possible
semantic, document-level or paraphrased overlap.

## 4. WikiMatrix reference quality

The WikiMatrix evaluation set contains 500 sentence pairs.

A numerical consistency heuristic flagged 163 pairs,
representing 32.6% of the evaluation set.

Twenty flagged pairs were sampled for AI-assisted review.

| Review outcome | Count |
|---|---:|
| Acceptable numerical representation differences | 10 |
| Partial alignment | 7 |
| Semantic misalignment | 2 |
| Numerical translation error | 1 |

The sample was drawn from flagged records only.

These proportions must not be interpreted as an estimated
error rate for the complete WikiMatrix evaluation set.

The numerical heuristic also does not directly measure
translation correctness.

## 5. WikiMatrix sequence length

Two pre-existing WikiMatrix pairs exceed the configured
128-token limit in at least one language.

These correspond to four affected directional records.

They were preserved because evaluation splits are frozen.

The evaluation team must document input truncation and
generation-limit handling.

## 6. Token-budget differences

Although E1, E2 and E3 contain equal numbers of sentence pairs,
their unpadded NLLB token totals differ.

| Experiment | Bidirectional tokens | Relative to E1 |
|---|---:|---:|
| E1 | 399,842 | Baseline |
| E2 | 421,476 | +5.41% |
| E3 | 448,920 | +12.27% |

These are unpadded token totals, not measured training workloads.

Padding, batching and optimization settings may affect
actual computational cost.

The differences are associated with the experimental
subsets and do not independently establish causation.

## 7. Semantic statistics

Full RC3 semantic rescoring was not performed.

The six replacement records were independently rescored
using the original pinned LaBSE model and implementation.

Surviving record content was verified against RC2.

Updated full semantic means, medians and distributions
are unavailable for the training pool, E1 and E2.

## 8. Reproducibility scope

RC3 is a correction of the exported RC2 datasets.

The full original data acquisition and preparation
pipeline was not rerun from raw archives.

The original 89 implementation tests and 126 RC3-specific
regression checks were executed successfully.

## 9. Licensing

Formal dataset redistribution clearance remains unresolved.

Technical verification does not constitute legal
authorization to redistribute the datasets.
