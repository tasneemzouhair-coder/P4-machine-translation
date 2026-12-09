# Persian-Korean Machine Translation
## Preliminary Feasibility Report

### 1. Research Objective

Can quality-aware fine-tuning improve direct Persian-Korean translation while retaining its computational efficiency relative to English-pivot translation?

### 2. Research Configuration

- **Selected Language Pair:** Persian-Korean
- **Translation Directions:** ['Persian to Korean', 'Korean to Persian']
- **Pivot Language:** English
- **Primary Training Corpus:** CCMatrix
- **Supplementary Training Corpus:** MultiCCAligned
- **Cross Domain Evaluation Corpus:** TED2020
- **Development Benchmark:** FLORES-200 dev
- **Final Benchmark:** FLORES-200 devtest
- **Primary Semantic Threshold:** 0.7
- **Strict Semantic Threshold:** 0.8
- **Semantic Model:** sentence-transformers/LaBSE
- **Semantic Model Revision:** 836121a0533e5664b21c7aacc5d22951f2b8b25b
- **Translation Model:** facebook/nllb-200-distilled-600M
- **Translation Model Revision:** f8d333a098d19b4fd9a8b18f94170487ad3f821d
- **Random Seed:** 42
- **Decision Status:** provisional experimental design

### 3. Structural Corpus Inspection

| corpus | reported_pairs | source_sentences | target_sentences | actual_pairs | count_difference | structural_alignment | source_only_rows | target_only_rows | empty_source | empty_target | empty_pairs | exact_duplicates | duplicate_pct | unique_pairs | identical_pairs | identical_pct | source_without_arabic_script | arabic_script_pct | target_without_hangul | hangul_script_pct | metadata_files | source_mean_words | source_median_words | source_p95_words | source_max_words | source_single_word | source_over_100_words | target_mean_words | target_median_words | target_p95_words | target_max_words | target_single_word | target_over_100_words | inspection_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CCMatrix | 1561939 | 1561939 | 1561939 | 1561939 | 0 | True | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 | 1561939 | 0 | 0.0 | 0 | 100.0 | 0 | 100.0 | 1 | 12.5346 | 10.0 | 31.0 | 124 | 2297 | 135 | 8.8879 | 7.0 | 21.0 | 205 | 4404 | 45 | 27.4919 |
| MultiCCAligned | 909664 | 909664 | 909664 | 909664 | 0 | True | 0 | 0 | 1 | 1 | 1 | 17325 | 1.9045 | 892339 | 1 | 0.0001 | 5 | 99.9995 | 271 | 99.9702 | 1 | 13.6714 | 8.0 | 49.0 | 252 | 16100 | 2309 | 10.6224 | 6.0 | 38.0 | 341 | 23018 | 1392 | 16.5579 |
| TED2020 | 296108 | 296108 | 296108 | 296108 | 0 | True | 0 | 0 | 2922 | 2922 | 2922 | 6763 | 2.284 | 289345 | 2924 | 0.9875 | 2942 | 99.0064 | 2966 | 98.9983 | 1 | 18.4339 | 15.0 | 45.0 | 610 | 3205 | 754 | 11.5831 | 10.0 | 27.0 | 568 | 5154 | 79 | 6.7038 |
| KDE4 | 54922 | 54922 | 54922 | 54922 | 0 | True | 0 | 0 | 0 | 0 | 0 | 10095 | 18.3806 | 44827 | 4091 | 7.4487 | 7804 | 85.7908 | 15143 | 72.4282 | 1 | 5.2636 | 3.0 | 15.0 | 1151 | 9603 | 56 | 4.0274 | 3.0 | 10.0 | 1143 | 9042 | 17 | 0.6205 |
| WikiMatrix | 26573 | 26573 | 26573 | 26573 | 0 | True | 0 | 0 | 1 | 1 | 1 | 0 | 0.0 | 26573 | 1 | 0.0038 | 4 | 99.9849 | 10 | 99.9624 | 1 | 14.0604 | 10.0 | 29.0 | 4788 | 235 | 71 | 10.566 | 7.0 | 20.0 | 4371 | 352 | 66 | 0.4647 |

### 4. Semantic Threshold Calibration

| threshold | precision | recall | f1 | false_positive_rate | false_negative_rate | positive_retention_pct | random_negative_retention_pct | hard_negative_retention_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.3 | 0.4023 | 1.0 | 0.5738 | 0.7427 | 0.0 | 100.0 | 48.7462 | 99.7994 |
| 0.35 | 0.4479 | 1.0 | 0.6187 | 0.6163 | 0.0 | 100.0 | 23.8716 | 99.3982 |
| 0.4 | 0.4852 | 1.0 | 0.6533 | 0.5306 | 0.0 | 100.0 | 9.2277 | 96.8907 |
| 0.45 | 0.5295 | 1.0 | 0.6924 | 0.4443 | 0.0 | 100.0 | 2.8084 | 86.0582 |
| 0.5 | 0.5882 | 1.0 | 0.7407 | 0.3501 | 0.0 | 100.0 | 0.6018 | 69.4082 |
| 0.55 | 0.6955 | 0.999 | 0.8201 | 0.2187 | 0.001 | 99.8997 | 0.2006 | 43.5306 |
| 0.6 | 0.8381 | 0.997 | 0.9107 | 0.0963 | 0.003 | 99.6991 | 0.0 | 19.2578 |
| 0.65 | 0.9321 | 0.992 | 0.9611 | 0.0361 | 0.008 | 99.1976 | 0.0 | 7.2217 |
| 0.7 | 0.9789 | 0.9779 | 0.9784 | 0.0105 | 0.0221 | 97.7934 | 0.0 | 2.1063 |
| 0.75 | 0.9947 | 0.9358 | 0.9643 | 0.0025 | 0.0642 | 93.5807 | 0.0 | 0.5015 |
| 0.8 | 1.0 | 0.8305 | 0.9074 | 0.0 | 0.1695 | 83.0491 | 0.0 | 0.0 |
| 0.85 | 1.0 | 0.6078 | 0.7561 | 0.0 | 0.3922 | 60.7823 | 0.0 | 0.0 |
| 0.9 | 1.0 | 0.2367 | 0.3828 | 0.0 | 0.7633 | 23.671 | 0.0 | 0.0 |
| 0.95 | 1.0 | 0.008 | 0.0159 | 0.0 | 0.992 | 0.8024 | 0.0 | 0.0 |

### 5. Representative Corpus Quality

| corpus | population | sample_size | mean | median | std | p05 | p95 | below_0.50_pct | empty_pairs | identical_pairs | truncated_pairs | ge_0.50_pct | ge_0.60_pct | ge_0.65_pct | ge_0.70_pct | ge_0.75_pct | ge_0.80_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CCMatrix | 1561939 | 1000 | 0.769 | 0.8296 | 0.1765 | 0.3986 | 0.9461 | 11.0 | 0 | 0 | 0 | 89.0 | 82.5 | 77.6 | 73.4 | 65.9 | 56.2 |
| MultiCCAligned | 909664 | 1000 | 0.8109 | 0.8782 | 0.1932 | 0.3101 | 0.9733 | 9.5 | 0 | 0 | 1 | 90.5 | 87.6 | 85.7 | 83.1 | 80.4 | 74.1 |
| TED2020 | 296108 | 500 | 0.7578 | 0.7797 | 0.1231 | 0.525 | 0.9163 | 3.6 | 4 | 4 | 0 | 96.4 | 89.8 | 83.4 | 72.8 | 58.2 | 42.0 |
| KDE4 | 54922 | 300 | 0.6856 | 0.7313 | 0.2247 | 0.2772 | 0.9947 | 23.6667 | 0 | 15 | 0 | 76.3333 | 67.6667 | 63.0 | 56.0 | 46.3333 | 38.0 |
| WikiMatrix | 26573 | 500 | 0.6271 | 0.6396 | 0.2117 | 0.2535 | 0.9251 | 29.6 | 0 | 0 | 0 | 70.4 | 54.8 | 48.8 | 40.2 | 34.8 | 28.0 |

### 6. Refined Retention Projections

| corpus | threshold | population | sample_size | semantic_pass | joint_pass | joint_retention_pct | ci_lower_pct | ci_upper_pct | estimated_eligible_pairs | estimated_lower | estimated_upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CCMatrix | 0.6 | 1561939 | 1000 | 825 | 825 | 82.5 | 80.0218 | 84.7294 | 1288600 | 1249892 | 1323422 |
| CCMatrix | 0.65 | 1561939 | 1000 | 776 | 776 | 77.6 | 74.9131 | 80.0757 | 1212065 | 1170097 | 1250733 |
| CCMatrix | 0.7 | 1561939 | 1000 | 734 | 734 | 73.4 | 70.5756 | 76.0453 | 1146463 | 1102348 | 1187782 |
| CCMatrix | 0.75 | 1561939 | 1000 | 659 | 659 | 65.9 | 62.906 | 68.7723 | 1029318 | 982554 | 1074181 |
| CCMatrix | 0.8 | 1561939 | 1000 | 562 | 562 | 56.2 | 53.107 | 59.2455 | 877810 | 829499 | 925379 |
| MultiCCAligned | 0.6 | 909664 | 1000 | 876 | 875 | 87.5 | 85.3056 | 89.4074 | 795956 | 775994 | 813307 |
| MultiCCAligned | 0.65 | 909664 | 1000 | 857 | 857 | 85.7 | 83.3935 | 87.7333 | 779582 | 758601 | 798078 |
| MultiCCAligned | 0.7 | 909664 | 1000 | 831 | 831 | 83.1 | 80.6516 | 85.295 | 755931 | 733659 | 775898 |
| MultiCCAligned | 0.75 | 909664 | 1000 | 804 | 804 | 80.4 | 77.8252 | 82.7421 | 731370 | 707948 | 752675 |
| MultiCCAligned | 0.8 | 909664 | 1000 | 741 | 741 | 74.1 | 71.2962 | 76.7194 | 674061 | 648556 | 697889 |
| TED2020 | 0.6 | 296108 | 500 | 449 | 445 | 89.0 | 85.9544 | 91.4509 | 263536 | 254518 | 270793 |
| TED2020 | 0.65 | 296108 | 500 | 417 | 413 | 82.6 | 79.0318 | 85.6711 | 244585 | 234020 | 253679 |
| TED2020 | 0.7 | 296108 | 500 | 364 | 360 | 72.0 | 67.9081 | 75.7564 | 213198 | 201081 | 224321 |
| TED2020 | 0.75 | 296108 | 500 | 291 | 287 | 57.4 | 53.0254 | 61.6617 | 169966 | 157013 | 182585 |
| TED2020 | 0.8 | 296108 | 500 | 210 | 206 | 41.2 | 36.9688 | 45.5653 | 121996 | 109468 | 134923 |
| KDE4 | 0.6 | 54922 | 300 | 203 | 177 | 59.0 | 53.3548 | 64.4176 | 32404 | 29304 | 35379 |
| KDE4 | 0.65 | 54922 | 300 | 189 | 165 | 55.0 | 49.3426 | 60.531 | 30207 | 27100 | 33245 |
| KDE4 | 0.7 | 54922 | 300 | 168 | 145 | 48.3333 | 42.7354 | 53.9734 | 26546 | 23471 | 29643 |
| KDE4 | 0.75 | 54922 | 300 | 139 | 119 | 39.6667 | 34.2951 | 45.2995 | 21786 | 18836 | 24879 |
| KDE4 | 0.8 | 54922 | 300 | 114 | 96 | 32.0 | 26.9775 | 37.4776 | 17575 | 14817 | 20583 |
| WikiMatrix | 0.6 | 26573 | 500 | 274 | 273 | 54.6 | 50.2174 | 58.9124 | 14509 | 13344 | 15655 |
| WikiMatrix | 0.65 | 26573 | 500 | 244 | 243 | 48.6 | 44.2465 | 52.9748 | 12914 | 11758 | 14077 |
| WikiMatrix | 0.7 | 26573 | 500 | 201 | 201 | 40.2 | 35.9929 | 44.5566 | 10682 | 9564 | 11840 |
| WikiMatrix | 0.75 | 26573 | 500 | 174 | 174 | 34.8 | 30.755 | 39.0767 | 9247 | 8173 | 10384 |
| WikiMatrix | 0.8 | 26573 | 500 | 140 | 140 | 28.0 | 24.2436 | 32.0919 | 7440 | 6442 | 8528 |

### 7. Normalized Corpus Inventory

| corpus | raw_pairs | nonempty_pairs | exact_unique_nonempty | normalized_unique_nonempty | exact_duplicate_nonempty_rows | normalized_duplicate_nonempty_rows |
| --- | --- | --- | --- | --- | --- | --- |
| CCMatrix | 1561939 | 1561939 | 1561939 | 1561883 | 0 | 56 |
| MultiCCAligned | 909664 | 909663 | 892338 | 892337 | 17325 | 17326 |
| TED2020 | 296108 | 293186 | 289344 | 289344 | 3842 | 3842 |
| KDE4 | 54922 | 54922 | 44827 | 44827 | 10095 | 10095 |
| WikiMatrix | 26573 | 26572 | 26572 | 26572 | 0 | 0 |

### 8. Cross-Corpus Overlap

| corpus_a | corpus_b | exact_overlap | normalized_overlap | pct_of_corpus_a | pct_of_corpus_b |
| --- | --- | --- | --- | --- | --- |
| CCMatrix | MultiCCAligned | 0 | 18776 | 1.2021 | 2.1041 |
| CCMatrix | TED2020 | 0 | 362 | 0.0232 | 0.1251 |
| CCMatrix | KDE4 | 0 | 0 | 0.0 | 0.0 |
| CCMatrix | WikiMatrix | 0 | 710 | 0.0455 | 2.672 |
| MultiCCAligned | TED2020 | 17 | 17 | 0.0019 | 0.0059 |
| MultiCCAligned | KDE4 | 0 | 33 | 0.0037 | 0.0736 |
| MultiCCAligned | WikiMatrix | 0 | 0 | 0.0 | 0.0 |
| TED2020 | KDE4 | 0 | 3 | 0.001 | 0.0067 |
| TED2020 | WikiMatrix | 2 | 2 | 0.0007 | 0.0075 |
| KDE4 | WikiMatrix | 0 | 8 | 0.0178 | 0.0301 |

### 9. FLORES Development Overlap

| corpus | flores_dev_overlap |
| --- | --- |
| CCMatrix | 0 |
| MultiCCAligned | 0 |
| TED2020 | 0 |
| KDE4 | 0 |
| WikiMatrix | 0 |

### 10. Training Threshold Sensitivity

| threshold | estimated_eligible_pairs |
| --- | --- |
| 0.6 | 2084556 |
| 0.65 | 1991647 |
| 0.7 | 1902394 |
| 0.75 | 1760688 |
| 0.8 | 1551871 |

### 11. Translation Baselines

| experiment | samples | bleu | chrf_plus_plus | reference_mean | source_mean | mean_amortized_seconds |
| --- | --- | --- | --- | --- | --- | --- |
| fa_ko_direct | 100 | 34.1994 | 27.9083 | 0.8673 | 0.8949 | 8.1232 |
| fa_ko_pivot | 100 | 35.9366 | 29.1442 | 0.8727 | 0.8906 | 16.0956 |
| ko_fa_direct | 100 | 14.4839 | 38.8811 | 0.8652 | 0.8915 | 8.6955 |
| ko_fa_pivot | 100 | 15.743 | 39.6181 | 0.8695 | 0.8871 | 15.6781 |

### 12. Direct versus Pivot Comparison

| direction | pivot_bleu_change | pivot_chrf_change | pivot_reference_similarity_change | pivot_source_similarity_change | pivot_computational_cost_ratio |
| --- | --- | --- | --- | --- | --- |
| fa_ko | 1.7372 | 1.2359 | 0.0054 | -0.0043 | 1.9814 |
| ko_fa | 1.2591 | 0.737 | 0.0043 | -0.0044 | 1.803 |

### 13. Statistical Significance

| direction | metric | observed_difference | ci_lower | ci_upper | p_value_raw | p_value_holm | significant_corrected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fa_ko | BLEU | 1.73719 | 0.01958 | 3.45207 | 0.05489 | 0.43916 | False |
| fa_ko | chrF++ | 1.23591 | -0.25586 | 2.7239 | 0.11039 | 0.77272 | False |
| fa_ko | reference_similarity | 0.00539 | -0.00473 | 0.01507 | 0.29487 | 1.0 | False |
| fa_ko | source_similarity | -0.00435 | -0.01375 | 0.00484 | 0.37696 | 1.0 | False |
| ko_fa | BLEU | 1.25912 | -0.57184 | 3.02194 | 0.17978 | 1.0 | False |
| ko_fa | chrF++ | 0.73705 | -0.71473 | 2.17063 | 0.31637 | 1.0 | False |
| ko_fa | reference_similarity | 0.00428 | -0.00385 | 0.01257 | 0.31497 | 1.0 | False |
| ko_fa | source_similarity | -0.00439 | -0.01222 | 0.00331 | 0.27977 | 1.0 | False |

### 14. Sentence-Level Diagnostics

| experiment | samples | mean_sentence_chrf | numeric_source_samples | source_numeric_mismatch_count | reference_numeric_mismatch_count | median_length_ratio | unusual_length_count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fa_ko_direct | 100 | 28.1691 | 22 | 4 | 8 | 0.9388 | 1 |
| fa_ko_pivot | 100 | 29.6338 | 22 | 6 | 7 | 0.9484 | 2 |
| ko_fa_direct | 100 | 38.1735 | 31 | 17 | 10 | 0.9706 | 2 |
| ko_fa_pivot | 100 | 38.9024 | 31 | 16 | 7 | 0.9426 | 1 |

### 15. Win/Tie/Loss Analysis

| direction | metric | tie_margin | direct_wins | ties | pivot_wins | samples |
| --- | --- | --- | --- | --- | --- | --- |
| fa_ko | chrF++ | 1.0 | 27 | 18 | 55 | 100 |
| fa_ko | reference_similarity | 0.01 | 29 | 31 | 40 | 100 |
| fa_ko | source_similarity | 0.01 | 35 | 37 | 28 | 100 |
| ko_fa | chrF++ | 1.0 | 39 | 16 | 45 | 100 |
| ko_fa | reference_similarity | 0.01 | 33 | 28 | 39 | 100 |
| ko_fa | source_similarity | 0.01 | 40 | 33 | 27 | 100 |

### 16. Proposed Experiments

| id | method | status |
| --- | --- | --- |
| B1 | Pretrained direct NLLB | preliminary baseline evaluated |
| B2 | Pretrained English-pivot NLLB | preliminary baseline evaluated |
| E1 | Direct NLLB fine-tuned on structurally filtered but semantically unfiltered data | proposed |
| E2 | Direct NLLB fine-tuned on LaBSE similarity >= 0.70 data | proposed |
| E3 | Direct NLLB fine-tuned on LaBSE similarity >= 0.80 data | proposed |

### 17. Research Limitations

- Corpus retention estimates are sample-based projections, not final cleaned dataset counts.
- Arabic-script detection does not independently establish Persian language identity.
- LaBSE threshold calibration uses FLORES development data and may not generalize uniformly across corpus domains.
- MultiCCAligned non-English sentence pairs may originate from English-pivot alignment.
- Near-duplicate and document-level leakage checks require additional validation.
- The translation benchmark contains only 100 development sentence pairs.
- No statistically significant translation quality differences were established.
- Non-significant results do not establish translation strategy equivalence.
- LaBSE semantic similarity is an automatic proxy rather than human translation assessment.
- Numerical mismatches are diagnostic flags rather than confirmed translation errors.
- CPU timing results are hardware- and configuration-specific.
- No fine-tuning has been performed.
- Corpus and model usage and redistribution conditions require review.

### 18. Conclusion

Persian-Korean is a technically feasible language pair for further machine translation experiments. The corpus investigation supports the availability of substantial candidate training data, subject to final filtering and validation.

English-pivot translation achieved higher observed lexical and reference semantic scores in both directions. Direct translation achieved higher observed source semantic similarity and lower computational cost.

None of the eight translation quality comparisons reached statistical significance. These findings motivate further investigation of quality-aware fine-tuning for direct translation.

The findings are preliminary and do not establish the effectiveness of fine-tuning or equivalence between translation strategies.

### 19. Reproducibility

- Verified research artifacts: 68
- Critical artifacts verified: 17
- Checksum algorithm: SHA-256
- Random seed: 42
- FLORES devtest accessed: No
- Fine-tuning performed: No
- Human evaluation performed: No
