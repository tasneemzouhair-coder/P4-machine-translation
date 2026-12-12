# RC3 Fine-Tuning and Evaluation Handover

## Dataset version

Use RC3 for subsequent controlled experiments.

Verify dataset hashes before training.

## Experiment files

| Experiment | Dataset file | Sentence pairs |
|---|---|---:|
| E1 | train_unfiltered_5000.csv | 5,000 |
| E2 | train_quality_070_5000.csv | 5,000 |
| E3 | train_quality_080_5000.csv | 5,000 |

Each experiment contains:

- 3,000 CCMatrix pairs.
- 2,000 MultiCCAligned pairs.
- 10,000 bidirectional training examples.

## Changes requiring attention

E1 and E2 differ from RC2.

Any existing training run using RC2 E1 or E2 must
retain its original dataset version label.

Do not silently resume an RC2 checkpoint and describe
the resulting run as a clean RC3 experiment.

The training team must decide and document whether
affected experiments require restarting.

E3 is byte-identical to RC2.

Evaluation datasets are byte-identical to RC2.

## Training comparability

The experiments have equal sentence-pair counts but
different unpadded token budgets.

The training team should report:

- Dataset version and SHA-256.
- Model checkpoint and revision.
- Training configuration.
- Batch size and gradient accumulation.
- Optimization steps and epochs.
- Padding and truncation behavior.
- Training duration.
- Checkpoint selection criteria.

## Evaluation considerations

Two WikiMatrix sentence pairs exceed the configured
128-token limit.

Document any input truncation, output generation limits
and generation-limit flags.

Do not modify the frozen evaluation datasets without
an explicitly versioned evaluation protocol.

FLORES dev and devtest remain external benchmarks.

## Completed dataset responsibilities

- Independent overlap investigation.
- Candidate review and correction.
- Deterministic replacement selection.
- Frozen evaluation preservation.
- Semantic eligibility verification.
- Bidirectional token-length analysis.
- WikiMatrix reference-quality investigation.
- Post-correction internal overlap verification.
- Post-correction FLORES verification.
- Original implementation test execution.
- RC3 dataset regression testing.
- Versioned manifests and correction documentation.

## Separate training and evaluation responsibilities

- Training preflight and smoke runs.
- Model fine-tuning and LoRA configuration.
- Checkpoint resume decisions.
- Checkpoint selection.
- Training speed and computational comparisons.
- Generation-limit handling.
- Direct and pivot translation inference.
- FLORES predictions and downstream metrics.
- LLM judge evaluation and human calibration.
- Linguistic error analysis.

Completion of dataset verification does not imply
completion of these downstream tasks.
