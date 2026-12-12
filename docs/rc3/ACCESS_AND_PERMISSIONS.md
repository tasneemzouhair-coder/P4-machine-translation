# Dataset Access and Permissions

## Clearance status

Formal redistribution clearance: UNRESOLVED.

This document defines proposed handling restrictions.
It does not establish legal permission to distribute
third-party dataset content.

## Restricted materials

The following must remain in authorized restricted storage:

- Sentence-level training and evaluation datasets.
- Sample identifiers and detailed candidate decisions.
- Removed and replacement sentence pairs.
- Private overlap findings.
- Detailed WikiMatrix reference-quality findings.
- Sentence-level predictions.
- Raw corpus archives.
- Benchmark sentence text.
- Model checkpoints and adapters pending applicable
  license and redistribution review.

## Public documentation candidates

The following may be considered for public publication
after checking applicable terms and inspecting the files:

- Original project code.
- Aggregate dataset counts.
- Aggregate overlap results.
- Aggregate token-length statistics.
- Aggregate test results.
- Non-sensitive release documentation.
- Dataset checksums and aggregate manifests.

## Source-specific considerations

CCMatrix and MultiCCAligned:

Underlying web-content rights require consideration.

WikiMatrix:

Applicable attribution and share-alike requirements
must be reviewed before redistribution.

FLORES-200:

Used as an external evaluation benchmark only.
Its applicable terms must be respected.

LaBSE and NLLB:

Model-specific license conditions remain applicable.

## GitHub restrictions

Do not commit restricted dataset files or private
sentence-level audit evidence to the public repository.

A project software license does not automatically
grant redistribution rights over third-party datasets.

## Team handover

Use restricted project storage only where the relevant
dataset terms and institutional permissions permit it.

A restricted ZIP archive is not encrypted merely because
its filename contains PRIVATE or RESTRICTED.

## Authorization boundary

This release does not grant new permissions or override
the original corpus and model license conditions.
