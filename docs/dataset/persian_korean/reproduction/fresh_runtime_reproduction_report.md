# Persian-Korean Dataset Reproducibility Report

## 1. Reproduction outcome

**Status: PASSED**

The RC2 dataset preparation pipeline was successfully
executed from a fresh GitHub checkout on a CPU runtime.

All seven generated smoke-mode datasets were
byte-for-byte identical to the original Tesla T4 GPU
outputs.

## 2. Implementation provenance

- Dataset version: 2.0.0-rc2
- Tested commit: `d5ce02811c88a23aacb6d5458556b35617631c34`
- Configuration SHA-256: `19d1d85ee42db45f5427cfe2027e4da3a3143a86dca09c43d1d9d077c51e9d1c`
- Random seed: 42
- Execution mode: smoke

## 3. Verification results

| Verification | Result |
|---|---|
| Environment isolation | Passed |
| Exact repository checkout | Passed |
| Pinned dependencies | 17/17 |
| Automated regression tests | 58/58 |
| Active corpus archives | 3/3 |
| Real-model pipeline execution | Passed |
| Dataset checksums | 7/7 identical |
| Dataset row counts | 7/7 identical |
| Dataset file sizes | 7/7 identical |
| Exact split isolation | 6/6 passed |
| Matched experimental subsets | 3/3 passed |
| Cross-domain corpus isolation | Passed |

## 4. Cross-hardware dataset reproduction

The original GPU and fresh CPU dataset manifests
have the same SHA-256 checksum:

`15be68ec96a0616f7ba7c4adb4ed3156aa51683206e5faf85d3809e23e0deb45`

Every generated CSV was independently checked
against the reproduced manifest.

| Dataset | Sentence pairs | Bytes |
|---|---:|---:|
| train.csv | 399 | 93,190 |
| validation.csv | 39 | 9,750 |
| test_in_domain.csv | 39 | 10,216 |
| test_cross_domain.csv | 50 | 15,094 |
| train_unfiltered_50.csv | 50 | 12,773 |
| train_quality_070_50.csv | 50 | 10,800 |
| train_quality_080_50.csv | 50 | 12,004 |


## 5. Execution performance

| Environment | Wall time |
|---|---:|
| Original Tesla T4 GPU | 8.05 min |
| Fresh CPU runtime | 11.12 min |

The CPU pipeline took 1.38 times the
original GPU wall time.

This is an observed end-to-end comparison, not a
controlled hardware benchmark.

## 6. Implementation findings

The committed downloader acquired TED2020 and KDE4
even though both were excluded from RC2 preparation.

Both archives were removed before pipeline execution.

A pre-existing Colab IPython/Jedi dependency warning
was recorded. It did not prevent the regression tests
or real-model pipeline execution.

## 7. Research limitations

- Exact reproduction is established for smoke mode.
- Full standard-mode fresh reproduction is deferred.
- Exact floating-point semantic score equality is
  not claimed.
- Near-duplicate detection was not executed.
- Document-level leakage was not checked.
- Formal legal clearance has not been established.
- Public release of datasets and checkpoints remains
  prohibited by project policy.

## 8. Conclusion

The Persian-Korean dataset preparation pipeline
demonstrates fresh-checkout executability and
cross-hardware byte-for-byte reproducibility for
all seven smoke-mode datasets without reusing
previously generated artifacts.

The original standard datasets were successfully
generated and independently verified, but their
full fresh-runtime reproduction remains outstanding.
