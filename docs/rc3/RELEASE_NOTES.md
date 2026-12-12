# RC3 Release Notes

## Release lineage

RC3 is a controlled correction of the RC2 dataset collection.

Original RC2 execution commit:

d5ce02811c88a23aacb6d5458556b35617631c34

Original final integration commit:

9fef0e27911b9e2700847bb5fcb900b4499b4af4

## Overlap investigation

An independent audit identified 23 unique candidate comparisons
using normalized matching and character-level near-duplicate
detection at a similarity threshold of 0.90.

Seven candidates were classified for removal.

Sixteen candidates were retained following review because
they represented distinct content or template-related similarities
rather than confirmed duplicate sentence pairs.

The original externally reported eight-candidate list was
unavailable for direct reconciliation.

## Dataset changes

### Training pool

- Previous size: 15,928
- Corrected size: 15,921
- Removed: 7
- Added: 0

### E1

- Removed: 4
- Replaced: 4
- Final size: 5,000
- Semantic threshold: None

### E2

- Removed: 2
- Replaced: 2
- Final size: 5,000
- Semantic threshold: 0.70

### E3

- Removed: 0
- Replaced: 0
- Final size: 5,000
- Semantic threshold: 0.80
- Byte-identical to RC2

All experiment replacements are MultiCCAligned records
selected deterministically from the existing training pool.

## Evaluation preservation

Validation, in-domain test and WikiMatrix test remain
byte-identical to RC2.

No evaluation sentence was removed, replaced or edited.

## Additional analyses

- Expanded internal overlap audit.
- Expanded FLORES overlap verification.
- Explicit WikiMatrix versus FLORES verification.
- WikiMatrix numerical consistency investigation.
- Full bidirectional NLLB token-length distributions.
- Experiment token-budget comparison.
- Independent replacement semantic verification.
- Complete original 89-test execution log.
- 126 RC3 dataset-specific regression checks.

## Experiment membership overlap

| Experiment pair | RC2 shared pairs | RC3 shared pairs |
|---|---:|---:|
| E1/E2 | 1,527 | 1,527 |
| E1/E3 | 1,594 | 1,595 |
| E2/E3 | 2,069 | 2,071 |

These small membership changes result from deterministic
replacement selection.

Experiment membership overlap is intentional because
the experiments draw from a common training pool.
