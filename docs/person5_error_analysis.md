# Person 5: initial baseline error analysis

This is a starting diagnostic screen for the submitted NLLB-200 B1 direct and B2 English-pivot predictions. Human evaluation, linguistic error categories, and E1/E2 comparisons remain outstanding. See issue #20. The private source sentences, references, predictions, candidate IDs and reviewer mapping are not included.

## Scope and result

Person 2's recovered generation-limit list contains **48 candidate stage events** corresponding to **46 unique model/direction/split/item combinations**; two pivot items appear at both stages. These IDs were reconstructed after the historical run. A match to the original total counts does not establish that each ID was flagged by the original run, nor prove actual truncation for a particular item.

| Candidate stage | Events | Repeated four-word window |
| --- | ---: | ---: |
| B1 direct | 35 | 32 |
| B2 first stage to English | 2 | 2 |
| B2 second stage from English | 11 | 11 |
| Total | 48 | 45 |

The screen splits each relevant stage output on whitespace, then flags it if any exact consecutive four-word window occurs at least three times. It can identify repetition worth examining; it does not judge translation quality, establish a linguistic error, or confirm a generation limit. Tokenization is simplistic and can miss or misclassify repetition. Because the sample was selected for suspected generation-limit behavior, these figures **are not error rates**, and they do not support conclusions about relative model quality or prevalence. No reviewer has confirmed the meaning or severity of these cases.

## Reproduce

Use Python 3 and the standard library. Obtain the private candidate CSV and Person 2's original private prediction ZIP through the team's approved channel. Keep them outside the repository and do not submit their text to an external AI service without confirmed permission. Run from the repository root, replacing the paths:

```sh
python scripts/person5_generation_screen.py --flags /private/generation_limit_ids_FINAL_PRIVATE.csv --predictions /private/baselines_predictions_PRIVATE.zip --summary results/person5/generation_limit_summary.csv --manifest results/person5/generation_limit_manifest.json
python -m unittest discover -s tests -p 'test_person5_generation_screen.py' -v
```

The aggregate CSV contains only model, stage and counts. The manifest records input SHA-256 hashes and totals to identify the files used; it does not independently establish provenance. The script checks required columns, stage/model combinations, duplicate event IDs, duplicate prediction IDs, matching metadata, missing rows and empty stage text. It does not validate translations, test-set integrity, dataset permissions, or historical generation flags. Verify these separately.

## Next steps

- Agree with Person 4 on the existing 50-item sample, blind A/B mapping and authorized sharing. Do not substitute diagnostic items after observing their outputs or disclose identities to reviewers. Keep this targeted screen separate from the calibration sample; if there is overlap, document prior exposure and coordinate its handling without silently changing the sample.
- Have the appropriate readers check references and independently evaluate blinded candidates using the professor's approved procedure. Record uncertain or defective references, reviewer decisions and limitations privately; preserve anonymity. Person 4 handles the LLM judging and agreement analysis.
- Inspect a documented, appropriately sampled set for linguistic error categories and keep selected illustrative cases separate from any estimate of frequency. Do not infer correctness from fluency or from repetition alone. Assess reference uncertainty and the English gloss when applicable.
- Add E1/E2 comparisons only after their predictions are available and independently aligned with the agreed test IDs. Report unavailable work as pending, not complete.
- Clear corpus and output sharing permissions before sending text to reviewers or external tools; keep private candidate examples, reviewer information and model mapping out of the public repository.

## Calibration file integrity check

The four private files supplied by Person 4 contain 50 pair records and 100 directional review records (50 per direction). In this local check, review IDs matched across the mapping and both forms, each pair appeared in both directions, and the candidate texts matched the B1/B2 baseline archive under the private mapping. Source and reference text matched the local test files. Six directional items have identical A and B text; reviewers can select a tie. The 100 directional items had no overlap with the supplied recovered generation-limit candidate list. This check does not establish random sampling, permission to share data, reference accuracy, or reviewer suitability.

The English-gloss fields were empty at inspection. Sampling, permission, gloss production and validation, and the handoff to Person 4 need agreement before reviewer distribution. Reviewers must not receive the hidden system mapping. Record potential prior exposure and preserve the original sample rather than silently substituting items.
