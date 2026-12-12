# Reviewer workflow: 50 bilingual pairs, two directions

## Before distributing any sentence

- Verify permissions by corpus/split and channel for the specific recipients, forms, outputs and any later presentation. Keep a written scope and source; pending means do not send externally.
- Saleh's proposed sample is 25 in-domain, 8 WikiMatrix, 17 FLORES devtest; one underlying pair yields one item per direction. Confirm the seed-42 stratified selection, two excluded conflicting-ID records, fixed sample and private A/B mapping with Saleh. Do not change the automatic test files or silently replace cases. If exposure to any sample occurred, log who saw what and when; discuss implications without exposing model identities to reviewers.
- Agree the handoff mechanism and whether the private source form can be safely divided by direction and reassembled without changing IDs or structure. Test it with synthetic rows before distributing real material. Return original-structure CSVs to Saleh. Only the custodians who require it should hold the mapping.
- Explain participation, estimated time, voluntary withdrawal, agreed use of anonymized results and no public identity. Do not ask for names, contact details or identity documents in the research files. Record only role and relevant language ability with consent. Seek direction-specific human review; proficiency and availability remain to be confirmed.

## Human instructions — source/reference meaning

For each original bilingual pair, the Persian–English reviewer independently explains the Persian sentence in English; the Korean–English reviewer independently explains the Korean sentence in English. Do not use AI or machine translation. Reviewers may write `uncertain` and explain if context is missing. Keep their original glosses, provenance and dates; do not use B2's generated English as the independent gloss.

Azza and Saleh compare the two glosses, consult the reviewers where necessary and mark reference status **VALID**, **DEFECTIVE**, or **UNCERTAIN** with rationale. A gloss mismatch is a reason to investigate, not automatic proof of an incorrect reference; matching glosses do not guarantee accuracy. Two separate English-mediated readers are not equivalent to a direct Persian–Korean bilingual expert. When meaning or the English gloss is ambiguous, retain uncertainty. Keep every row and ID; record any analysis exclusions and reasons. Frozen test references are not edited.

The existing `source_review` CSV has a row for each direction. Coordinate with Saleh how the reviewer-produced glosses are associated with both directional review IDs and how `source_english_gloss` and `reference_english_gloss` are filled. Do not assume that IDs for reverse directions are identical. Do not have a reviewer judge the language they cannot read. Keep the pair-to-direction linkage private.

## Human instructions — blind target preference

For Persian→Korean, the Korean reader sees the Korean reference and blinded Korean translations A and B. For Korean→Persian, the Persian reader sees the Persian reference and blinded Persian translations A and B. For each item they independently choose **A**, **B**, **TIE** or **REVIEW**, and optionally give short error notes. Use REVIEW when context is inadequate or a fair preference cannot be made. If A and B are identical, TIE is appropriate. The six identical cases stay in the sample.

Show neither system name nor other people's answers or AI judgments. Compare translation quality against the given reference; a target-only reader cannot independently establish every source meaning or identify all reference defects. Collect responses separately from the gloss task where practical. Refer source-meaning questions to both readers via the gloss procedure. Record abstentions and incomplete rows.

## Person 4 handoff

Return the original-structure private CSVs, 100 directional review IDs, submitted decisions and reference statuses to Saleh using the agreed protected channel. Keep a private backup and file checksums. Do not remove uncertain or defective items, rewrite labels, reorder associations, infer missing decisions or send reviewers the hidden mapping. Saleh aligns human/LLM judgments, preserves all three LLM rounds, chooses and discloses the comparison round and exclusion policy, and reports sample counts, agreement, kappa and disagreement separately by direction. Any excluded item must have a reason. Report undefined or unstable kappa and small-sample uncertainty rather than substituting zero or calling it accuracy.

If either reviewer is unavailable, disclose exactly which direction lacks human calibration. The professor-reported alternative is an LLM council with inter-judge kappa and reference-based error analysis, after relevant permissions; it cannot establish human-validated accuracy and reportedly earns fewer points. An LLM council is an optional additional analysis when human checks exist, not a replacement for them.

## Ready-to-send reviewer instructions, after permission

> Thank you for helping with our translation project. Please work independently and do not use AI or machine translation. Read only the language you know. For the English-meaning task, explain each sentence in English and mark it uncertain if its meaning or context is unclear. For the comparison task, read the reference and translations A and B, then choose A, B, TIE or REVIEW; add a short reason if useful. Keep the existing IDs and rows. Your name and contact details are not requested in the form. Please return the file privately and do not share its contents elsewhere.
