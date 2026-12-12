# Person 5 handover: reference checks and error analysis

**Owner:** Azza (after the team switched responsibilities); Raneem is now responsible for fine-tuning. Person 4 (Saleh) owns automatic metric evaluation, LLM judging, sample/mapping alignment, kappa and statistical analysis. This handover starts work; it is not evidence of completed human review. Confirm the switch with the team and update the issue assignment if appropriate.

## First actions in priority order

1. Obtain Saleh's four private CSVs through an approved team channel and his sampling record, seed and exclusion log. Read [reviewer_workflow.md](reviewer_workflow.md). Do not upload their content to this public repository.
2. Record whether corpus and output terms permit sharing each split with the two reviewers, and separately with each external AI service. Until checked, prepare the process without distributing text. Record approver, source terms, scope and date; an AI subscription does not establish permission.
3. With Saleh agree whether to freeze his proposed 50 pairs, the B1/B2 mapping, and the treatment of excluded/uncertain cases before distribution. Do not alter or replace cases after seeing outputs. Retain the two conflicting pair-ID exclusions in the sampling record; the frozen automatic test data remains unchanged.
4. Confirm a Persian–English and a Korean–English reviewer can participate, without asking them to disclose identity. Record only the language proficiency and task-relevant capability they agree to share, availability, consent, and an anonymous role ID. Avoid claiming formal qualifications without evidence.
5. Once sharing is permitted and the procedure agreed, collect independent glosses and blind A/B preferences as described in the workflow. Keep Saleh's original IDs and forms intact; return completed originals to him privately. Track missing and uncertain items; don't invent answers or report a completed study early.
6. Analyze a documented sample of B1/B2 outputs and later E1/E2 when available. Use [error_analysis.md](error_analysis.md), keep targeted examples separate from the sampled calibration set, and request language-reader support for meaning claims.
7. Record evidence and outstanding work in [handoff_checklist.md](handoff_checklist.md). Deliver a concise report and permitted presentation examples. Coordinate results and denominators with Saleh before making claims.

## Current evidence and boundaries

- The current comparison is B1 direct vs B2 pivot in each direction, not E1/E2. Saleh reports a seed-42 stratified sample: 25 in-domain, 8 WikiMatrix, 17 FLORES devtest bilingual pairs. Both directions give 100 directional items. This is his proposed sample, not evidence of team approval.
- A local cross-file check matched the 100 review IDs and candidates to the baseline outputs and found six directional items with identical A/B. See [the initial screen](../person5_error_analysis.md). It did not verify sampling procedure, legal permission, reviewer competence, reference validity, or completion. Identical outputs may be judged tie; do not drop or replace them.
- English glosses and human answers were empty when inspected. The reviewer names and qualifications have not been verified here. The observed project policy restricts sentence-level datasets, outputs, intermediate translations, mapping and checkpoints; use approved private storage.
- E1/E2 training and predictions are pending. Never claim improvements or state-of-the-art results without measurements. If the prior Person 5 issue refers to TED2020, that item is stale for this release: the current cross-domain set is WikiMatrix.
- The lecture audit is based on supplied slides, inspected frames and machine transcripts, which may contain errors. The lecturer's follow-up on separate reviewers and 30–50 pairs is a user-supplied screenshot; record it as such rather than claiming independent email verification. See [requirements_and_research.md](requirements_and_research.md).

## Files to request, not publish

| Private item | Custodian / purpose |
| --- | --- |
| `calibration_target_review_PRIVATE.csv` | Saleh: blinded A/B and references |
| `calibration_source_review_PRIVATE.csv` | Saleh: source/reference and blank gloss/status fields |
| `calibration_manifest_PRIVATE.csv` | Saleh: selection/provenance and pair identities; restricted to coordinators |
| `calibration_hidden_mapping_PRIVATE.csv` | Saleh: identity mapping; keep hidden from reviewers and from anyone performing blinded decisions |
| B1/B2 predictions and pivot English | Person 2: approved private diagnostic analysis and alignment; not needed to begin reviewer coordination |
| E1/E2 predictions and manifest | Raneem when available; needed for additional comparisons |
| Person 5 private initial diagnostic notes | Raneem: exploratory leads with model identities, not reviewer forms |

No personal reviewer contact details are required for the repository. If a language reviewer cannot be found, use the professor-reported AI-council fallback only after coordinating with Saleh; state explicitly that no human calibration exists for the affected direction and that the screenshot warns of fewer points.

## Handoff priority and outputs

Must-have: sample/provenance decision and permission status; private completed forms or documented blocker; reference-check results; blind B1/B2 decisions; handoff to Person 4; qualitative error analysis with clear uncertainty; report/presentation limitations. Optional if time permits: an independently designed E2/B2 human comparison, additional AI judges, E3 analysis, or additional diagnostic samples. Ask Person 4 before expanding; the existing B1/B2 labels do not evaluate E2.

Public artifacts may contain procedure, scripts, aggregate counts, and evidence links only if permitted. Do not commit per-item IDs, sentences, references, glosses, reviewer decisions, model mappings, names, raw data, intermediate English, individual outputs or model weights. Consult [requirements and research](requirements_and_research.md) and [error taxonomy](error_analysis.md).
