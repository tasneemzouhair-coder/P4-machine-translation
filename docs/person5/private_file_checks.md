# Verify private reviewer files without publishing them

Before the final sample is frozen, a custodian with access to the private mapping can run the aggregate-only audit. Its inputs stay in private local storage; do not add them or stdout containing sensitive information to Git. The tool prints counts, not sentences or individual IDs. It checks required columns, unique review/sample IDs, consistent direction and split, two reverse directions per pair, reversed source/reference text, matching reference fields, B1/B2 mapping and obvious model-identity columns in reviewer forms. If the private Person 2 ZIP is supplied it additionally checks all A/B text against the mapped baseline outputs.

```powershell
python scripts/person5_calibration_audit.py `
  --mapping C:/private/calibration_hidden_mapping_PRIVATE.csv `
  --target C:/private/calibration_target_review_PRIVATE.csv `
  --source C:/private/calibration_source_review_PRIVATE.csv `
  --manifest C:/private/calibration_manifest_PRIVATE.csv `
  --predictions C:/private/baselines_predictions_PRIVATE.zip
```

`--predictions` may be omitted, in which case prediction text has not been checked. The mapping contains identities and must be inaccessible to reviewers. Run only on a trusted device; stdout is aggregate but output logs and paths must still follow team policy. For the observed files the expected totals were 50 pairs, 100 directional rows, 25/8/17 pairs per split, six identical A/B directional cases, zero empty candidate outputs and 200 mapped candidate checks. Any new release must be checked anew.

The script does **not** validate random selection, permissions, suitability of references, reviewer identity, actual translation quality, identity leaks in arbitrary free-text columns, or whether sample text matches original dataset files. A passing report does not substitute for these checks. Agree with Saleh how to split and reassemble forms before making reviewer-facing copies. Keep blank/invalid reviewer decisions and reference exclusions visible; do not treat blank candidate text as a lost row.

Run synthetic unit tests from the repository root:

```sh
python -m unittest discover -s tests -p 'test_person5*.py' -v
```
