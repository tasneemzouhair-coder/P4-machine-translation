# Person 5 evidence and handoff checklist

Use `NOT STARTED`, `IN PROGRESS`, `BLOCKED`, `READY FOR REVIEW`, or `VERIFIED`. For each item record owner, date and a permitted evidence location. VERIFIED means the specified evidence was inspected; it does not imply a grade guarantee. Never put private file contents, model mapping or reviewer identity in this public tracker.

## Current known status

| Item | Status | Evidence / next action |
| --- | --- | --- |
| Course rules | IN PROGRESS | Recording audit and professor-reported screenshot; inspect source if ambiguous |
| Sample proposal | IN PROGRESS | Saleh reports seed 42, stratified 25/8/17; team approval and original selection script not verified |
| Four form alignment | VERIFIED for supplied snapshot | 50 pairs, 100 directional IDs, source/reference reversal, matching B1/B2 candidate texts; six identical directional A/B pairs. Recheck new files. |
| Human/LLM sharing permissions | BLOCKED | Confirm by dataset, output type and channel |
| Reviewers and qualifications | IN PROGRESS | Confirm both readers' availability, consent and relevant proficiency without collecting identifying data |
| English glosses and reference status | NOT STARTED | Columns were blank in the snapshot |
| Human A/B responses | NOT STARTED | Do not distribute until conditions are met |
| B1/B2 automatic diagnostics | IN PROGRESS | Separate selected generation-limit candidates from sampled comparisons |
| E1/E2 linguistic comparison | BLOCKED | Raneem's fine-tuned predictions and final ID checks pending |
| AI judging / kappa | BLOCKED | Saleh owns; permissions, human decisions and method finalization pending |
| Presentation and release | NOT STARTED | Permissions and evidence-bound conclusions needed |

## Ready-to-execute checklist

- [ ] Confirm the professor's requirements and team role switch; primary direction, use case and class registration verified by team.
- [ ] Obtain private source/target forms, manifest and current sample-selection record from Saleh. The hidden mapping remains with him unless needed by an authorized custodian for an integrity audit.
- [ ] Verify hashes, 50 distinct pairs, directions, per-split counts, duplicate IDs, mapping and candidate alignment. Use the audit command in [private_file_checks.md](private_file_checks.md); protect its inputs and outputs.
- [ ] Verify terms and actual authorization for private reviewer sharing and separately for each AI provider and public example. Record uncertainties, licenses, links and limits.
- [ ] Fix the chosen sample once agreed; record exclusions made before selection and any prior exposure. Do not silently replace items.
- [ ] Confirm Persian–English and Korean–English reviewer availability and proficiency with consent; no identifying details requested in data files.
- [ ] Have reviewers independently provide English meanings without AI/MT; compare glosses, document rationale and uncertainty. Do not use generated pivot English as a gold gloss.
- [ ] Obtain independently blinded target-language A/B/TIE/REVIEW decisions, retain six identical-output cases and all originally selected rows. Log incomplete and uncertain cases.
- [ ] Return original-structure source and target forms and IDs to Saleh privately; agree reference validity and exclusions. Never disclose model identities to reviewers.
- [ ] Saleh documents the exact three-round judging, predeclared selected comparison round, swap mapping, review/tie handling, denominators, confusion matrices, percent agreement and per-direction Cohen's kappa; sample size and undefined results are visible. AI-only alternative is labeled unvalidated by humans.
- [ ] Produce a separate MQM-inspired error analysis with taxonomy, sample design, uncertainty and domain/direction-specific denominators. Distinguish targeted diagnostic examples from the sampled set and source/reference evidence from fluency.
- [ ] Add E1/E2 only if predictions are ready and aligned. Do not reinterpret B1/B2 human judgments as if they evaluated E2.
- [ ] Prepare concise contribution and limitations for presentation; obtain permissions for any example. Verify aggregate claims against the actual results and signed-off run metadata.

## Issue review log template

| Field | Record |
| --- | --- |
| Work reviewed and owner | |
| Date and reviewer | |
| Version, commit, hashes | |
| Inputs and source | |
| Checks actually run | |
| Result and limitations | |
| Issues / owner / next action | |
| Status and evidence path | |
