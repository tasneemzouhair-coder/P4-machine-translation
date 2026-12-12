# Linguistic error analysis protocol

## Scope and sample

Work on B1/B2 first; incorporate E1/E2 only when Raneem has delivered the corresponding predictions and Saleh has checked IDs and settings. Make each comparison within one direction and dataset, on matched IDs. Keep B1 vs B2, E1 vs B1, E2 vs B1, E1 vs E2 and E2 vs B2 distinct. Do not compare raw scores across directions or unrelated test sets. These comparisons do not by themselves establish global best performance or equivalence.

Document sample selection before reading the examples: source, split, number available, sampling unit, seed, selection rule, system pairs and exclusions. Preserve the locked 50-pair calibration sample. Use a representative sample if making descriptive statements about a population; a small stratified sample has unequal selection probabilities across domains, so do not pool its raw counts into a population rate without an appropriate design and weights. Describe n and denominators by direction and split, selection and sampling uncertainty. No percent from hand-picked failures is a corpus prevalence estimate.

Use the generation-limit candidates from the initial screen as a **separate targeted diagnostic set**. The 48 records are reconstructed stage events, not verified original flag membership, and include repeated items across pivot stages. They were selected because of suspected length behavior. Automated 4-word repetition catches candidates; inspect with context, not proof of an error or general system rate. If a diagnostic item overlaps a calibration sample, document prior exposure and do not silently replace it. The checked current sample had zero overlap with the supplied candidate list; recheck if files change.

## Blinding and review

Where feasible have the target-language reader annotate anonymous A/B outputs without seeing system names or AI judgments. Fix the rubric before review and record reviewer role, material, decision, confidence, missing context and uncertainty. Preserve the private A/B mapping with Saleh. For possible factual errors the source language and correct meaning matter: coordinate the two reviewer glosses or a qualified bilingual expert. A target-only reference comparison cannot confirm a source-faithfulness error when the reference may be defective. Do not call AI-generated interpretation human validation.

A small held-out human sample may use the professor's approved procedure without assuming reviewers are professional translators. This is **MQM-inspired**, not the full WMT expert MQM protocol: independent source understanding, context availability, annotator expertise and adjudication differ. Compare reference validity separately from system errors. Identify which system and pivot stage only after decisions are locked and the mapping is unblinded by the custodian.

## Compact taxonomy

Allow multiple categories per output; record the exact span only in private records and do not invent evidence. Use `uncertain` if meaning or context cannot be verified.

| Category | What to look for | Caution |
| --- | --- | --- |
| Meaning / role | Changed meaning, actor, relationship or contradiction | Needs source-aware confirmation |
| Omission | Source content missing | Shorter text alone is not proof |
| Addition | Unsupported content | Context may justify an explicit pronoun |
| Negation, number, date, name | Changed factual detail | Digits and transliterations have valid variants |
| Morphology / word order | Wrong or awkward inflection, particles or syntax | Mark natural variants appropriately |
| Register / honorifics | Unsupported or inappropriate level of formality | Context may not specify an intended level |
| Orthography / script | Spelling, spacing, ZWNJ or wrong language | Script check alone does not identify language |
| Repetition / incomplete output | Repeated phrases or visibly unfinished output | A flag does not prove the generation cap caused it |
| Reference issue | The reference appears incorrect, ambiguous or incomplete | Record separately from candidate error; consult reviewers |
| Pivot-stage drift | Source→English or English→target change | Attribute stage only with evidence for each step |

Use severity `minor`, `major`, `critical`, or `uncertain`, defined before annotation: minor affects readability or nuance with core meaning retained; major materially alters meaning or usability; critical reverses or destroys crucial meaning or factual content. Do not invent weighted MQM scores. For each private item record sample ID, split, direction, sample-selection method, anonymized system label, source/reference/output and pivot English where permitted, category, severity, evidence, reviewer role, uncertainty, reference status and any adjudication. A sample may have multiple labels. Restrict access and never publish individual records without clearance.

## Analysis and communication

1. Check duplicate, missing and failed output IDs and preserve empty outputs; request corrections rather than silently dropping them.
2. Review examples and record observations separately from confirmed language-reader judgments. If an example is not understood, label uncertain.
3. For each fixed sample report the actual number examined, selection method, direction, dataset, system comparison, categories and missing/uncertain counts. Use a consistent denominator; avoid summing multi-label percentages as if mutually exclusive.
4. When presenting a case, explain the source meaning and reference uncertainty, show both comparable candidates only when distribution is authorized, and distinguish a confirmed issue from a hypothesis. Quotes and raw examples require permissions. Avoid examples chosen only to favor one system.
5. Discuss findings with Saleh alongside his BLEU/chrF++, semantic score, confidence intervals and corrected significance tests. LaBSE was used in data filtering and is not independent proof that filtered training improved meaning. Non-significance is not evidence of equality. Say when English-origin references, missing document context, test contamination or pretraining exposure limit interpretation.
6. If E1/E2 outputs never arrive, clearly mark comparisons pending. If no qualified reader can assess meaning, report visible diagnostics and the missing human validation; do not substitute a fabricated assessment.
