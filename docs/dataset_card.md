# Scottish Gaelic-Irish Parallel Corpus

## 1. Dataset Overview

| Property | Value |
|---|---|
| Dataset version | 1.0.0-rc1 |
| Status | Provisional release candidate |
| Task | Neural Machine Translation |
| Source language | Scottish Gaelic (gd) |
| Target language | Irish (ga) |
| Language family | Celtic |
| Language branch | Goidelic |
| Original translation pairs | 27,880 |
| Prepared translation pairs | 18,721 |
| Overall retention | 67.15% |
| Random seed | 42 |
| Prepared by | Tasnim Alibraheem |
| Course | COE025 - Natural Language Processing |

## 2. Research Objective

This dataset supports the investigation of direct and
English-pivot machine translation between closely related,
low-resource Celtic languages.

The experimental design compares pretrained multilingual
translation systems and domain-aware fine-tuning approaches.

The intended application is a translation assistant supporting
Celtic-language speakers, educational communities and digital
localization activities.

The dataset is intended for academic experimentation rather
than production translation deployment.

## 3. Dataset Sources

All three parallel corpora were obtained through OPUS.

| Corpus | Version | Domain | Original pairs | Retained pairs |
|---|---|---|---:|---:|
| OpenSubtitles | 2024 | Conversational subtitles | 21,401 | 17,126 |
| GNOME | 1 | Software localization | 5,404 | 986 |
| Wikimedia | 20260327 | Encyclopedic content | 1,075 | 609 |
| Total | | | 27,880 | 18,721 |

OpenSubtitles provides the primary conversational training data.

GNOME provides supplementary technical and software localization
data.

Wikimedia is reserved exclusively for cross-domain evaluation.

Original archive URLs, corpus versions and SHA-256 checksums
are recorded in `dataset_manifest.json`.

## 4. Dataset Preparation Pipeline

### 4.1 Structural Filtering

The following conditions were investigated:

- Empty sentences.
- Normalized duplicate translation pairs.
- Identical source and target sentences.
- Excessively short or long sentences.
- Source-target word length imbalance.
- Numerical inconsistencies.
- Placeholder inconsistencies.

Corpus-specific structural thresholds were used to account
for differences between conversational, technical and
encyclopedic text.

| Corpus | Minimum words | Maximum words | Maximum length ratio |
|---|---:|---:|---:|
| OpenSubtitles | 1 | 100 | 2.0 |
| GNOME | 1 | 100 | 3.0 |
| Wikimedia | 5 | 100 | 1.5 |

Structural filtering removed 7,420 translation pairs.

Identical source and target sentences were excluded as a
conservative filtering decision. Some excluded identical
sentences may nevertheless be valid translations.

### 4.2 Semantic Filtering

Semantic similarity was estimated using:

- Model: sentence-transformers/LaBSE
- Revision: 836121a0533e5664b21c7aacc5d22951f2b8b25b
- Embedding dimension: 768
- Similarity measure: cosine similarity

Corpus-specific thresholds were selected using preliminary
inspection and calibration experiments.

| Corpus | Similarity threshold |
|---|---:|
| OpenSubtitles | 0.50 |
| GNOME | 0.70 |
| Wikimedia | 0.90 |

Semantic filtering removed 1,520 additional translation pairs.

Semantic similarity is used as a screening heuristic rather
than definitive evidence of translation correctness.

### 4.3 Domain-Specific Cleaning

GNOME translation pairs containing selected software action
and blending identifiers were excluded using regular
expression matching.

This stage removed 218 translation pairs.

### 4.4 Cross-Corpus Deduplication

Normalized source-target pairs were compared across
OpenSubtitles and GNOME.

No additional exact duplicate translation pairs were found
at this stage.

## 5. Data Leakage Prevention

### 5.1 Cross-Domain Separation

The complete original Wikimedia corpus was compared against
the in-domain data pool.

The methodology included:

- Exact normalized source sentence comparison.
- Exact normalized target sentence comparison.
- Exact translation pair comparison.
- Character-level TF-IDF similarity.
- Character n-grams of lengths 3 to 5.
- Lexical similarity threshold of 0.70.

One OpenSubtitles translation pair was conservatively
excluded because of a shared named-entity expression
with a Wikimedia sentence.

The relationship was not confirmed to be an actual duplicate.

### 5.2 In-Domain Leakage Prevention

Potential near-duplicate relationships were detected using
character-level TF-IDF cosine similarity.

A grouping threshold of 0.85 was selected following
preliminary inspection of 39 sentence relationships.

Detected relationships:

- Scottish Gaelic source: 557
- Irish target: 471
- Total: 1,028

A Union-Find algorithm grouped translation pairs connected
through exact or near-duplicate sentence relationships.

| Group statistic | Value |
|---|---:|
| In-domain translation pairs | 18,112 |
| Independent groups | 17,147 |
| Singleton groups | 16,503 |
| Multi-pair groups | 644 |
| Pairs in multi-pair groups | 1,609 |
| Largest connected group | 26 |

No translation pairs were removed during group construction.

Connected groups were assigned exclusively to one
in-domain dataset split.

## 6. Dataset Preparation Summary

| Stage | Remaining pairs | Removed |
|---|---:|---:|
| Original dataset | 27,880 | 0 |
| Structural filtering | 20,460 | 7,420 |
| Semantic filtering | 18,940 | 1,520 |
| Domain-specific cleaning | 18,722 | 218 |
| Cross-corpus deduplication | 18,722 | 0 |
| Exact leakage prevention | 18,722 | 0 |
| Near-duplicate leakage prevention | 18,721 | 1 |

Overall, 9,159 translation pairs were excluded.

## 7. Dataset Splits

GroupShuffleSplit was used with random seed 42.

| Split | OpenSubtitles | GNOME | Wikimedia | Total |
|---|---:|---:|---:|---:|
| Training | 13,721 | 789 | 0 | 14,510 |
| Validation | 1,698 | 103 | 0 | 1,801 |
| In-domain test | 1,707 | 94 | 0 | 1,801 |
| Cross-domain test | 0 | 0 | 609 | 609 |
| Total | 17,126 | 986 | 609 | 18,721 |

Actual in-domain allocation:

- Training: 80.11%
- Validation: 9.94%
- In-domain test: 9.94%

The Wikimedia cross-domain test dataset must not be used
for fine-tuning, hyperparameter selection or model selection.

## 8. Dataset Schema

All exported datasets use UTF-8 encoded CSV files.

| Column | Type | Description |
|---|---|---|
| sample_id | String | Stable unique sample identifier |
| source | String | Scottish Gaelic source sentence |
| target | String | Irish reference translation |
| corpus | String | Original corpus name |
| pair_id | Integer | Original zero-based corpus pair index |

Sample identifiers follow the format:

`corpus_version_originalPairID`

All 18,721 sample identifiers are globally unique.

## 9. Tokenizer and Sequence Configuration

Tokenizer:

- Model: facebook/nllb-200-distilled-600M
- Revision: f8d333a098d19b4fd9a8b18f94170487ad3f821d
- Scottish Gaelic: gla_Latn
- Irish: gle_Latn
- English: eng_Latn

| Parameter | Value |
|---|---:|
| Training maximum source length | 128 |
| Training maximum target length | 128 |
| Evaluation maximum input length | 256 |
| Evaluation maximum new tokens | 256 |
| Proposed beam search size | 4 |

Dynamic padding is recommended.

No training source or reference sequence exceeds 128 tokens.
No evaluation source or reference sequence exceeds 256 tokens.

Generated translations and intermediate English pivot
sequences must be checked separately for truncation.

## 10. Validation Results

The following checks passed:

- Dataset size conservation.
- Global sample identifier uniqueness.
- Zero shared groups across in-domain splits.
- Zero exact normalized source overlap.
- Zero exact normalized target overlap.
- Zero detected near-duplicate cross-split violations.
- Zero flagged lexical overlap with Wikimedia.
- CSV export and content preservation.
- SHA-256 integrity verification.

These results apply to the implemented detection methodology
and do not establish the complete absence of data leakage.

## 11. Known Limitations

- Corpus filtering relies on heuristic thresholds.
- Semantic similarity does not guarantee translation accuracy.
- Preliminary manual inspection was not independently
  validated by a qualified bilingual reviewer.
- Some valid translation pairs may have been excluded.
- Some incorrect translation pairs may remain.
- Character-level similarity may miss semantic paraphrases.
- Document-level overlap was not explicitly evaluated.
- Pretrained model exposure to original corpus content
  cannot be ruled out.
- Wikimedia differs from the in-domain data in both subject
  matter and sequence length.
- OpenSubtitles dominates the in-domain corpus.
- GNOME represents only a small proportion of the
  training and evaluation datasets.
- Using LaBSE for both filtering and evaluation may introduce
  metric-dependent selection bias.

## 12. Licensing and Responsible Usage

The original corpus licensing conditions remain applicable.

### OpenSubtitles

OPUS provides access to the parallel corpus but does not
claim ownership of the underlying subtitle content.

Downstream training and redistribution permissions require
further verification.

### GNOME

The corpus inherits licensing conditions from the original
software localization resources.

The applicable source licenses require further verification.

### Wikimedia

The downloaded corpus documentation identifies the
Creative Commons Attribution-ShareAlike 4.0 license.

Applicable attribution and share-alike obligations must
be respected when redistributing adapted material.

### Release Status

This dataset is a provisional research release candidate.

Raw corpora, processed text, text-containing audit files
and trained model artifacts must not be redistributed
without confirming the applicable permissions.

Formal training remains subject to licensing verification.

## 13. Reproducibility

The dataset preparation workflow records:

- Original archive URLs and SHA-256 checksums.
- Corpus versions.
- Software environment.
- Semantic model and tokenizer revisions.
- Filtering thresholds.
- Random seed.
- Stable sample identifiers.
- Dataset split assignments.
- Processed dataset checksums.
- Intermediate audit records.
- Statistical summaries.

Relevant documentation:

- dataset_manifest.json
- processed_dataset_manifest.json
- dataset_statistics.json
- audit_manifest.json
- environment.json

Fresh runtime reproduction remains to be verified.

## 14. References and Acknowledgements

- Tiedemann, J. (2012). Parallel Data, Tools and Interfaces
  in OPUS. Proceedings of LREC 2012.
- Lison, P. and Tiedemann, J. (2016). OpenSubtitles2016:
  Extracting Large Parallel Corpora from Movie and TV
  Subtitles. Proceedings of LREC 2016.
- Feng, F. et al. (2022). Language-agnostic BERT Sentence
  Embedding. Proceedings of ACL 2022.
- NLLB Team et al. (2022). No Language Left Behind:
  Scaling Human-Centered Machine Translation.

Original resources:

- OPUS: https://opus.nlpl.eu/
- OpenSubtitles: https://www.opensubtitles.org/
- GNOME Localization: https://l10n.gnome.org/
- Wikimedia: https://www.wikimedia.org/

## 15. Outstanding Requirements

- Verify original corpus licensing conditions.
- Conduct independent bilingual reference validation.
- Verify reproduction from a fresh runtime.
- Freeze the final dataset release version.
