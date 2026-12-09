"""Evaluation leakage prevention for parallel translation datasets."""

from collections import defaultdict, Counter
from typing import Iterable, Iterator

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer

from .normalization import normalize_pair

from .deduplication import (
    text_fingerprint,
    pair_fingerprint
)


class EvaluationLeakageIndex:
    """Index protected evaluation sentences and sentence pairs."""

    def __init__(self, config: dict):

        self.config = config
        self.settings = config["leakage_prevention"]

        self.source_index = defaultdict(set)
        self.target_index = defaultdict(set)
        self.pair_index = defaultdict(set)

        self.protected_counts = Counter()
        self.rejection_counts = Counter()

        self.checked_records = 0
        self.rejected_records = 0

    def add_record(
        self,
        record: dict,
        evaluation_name: str
    ) -> None:
        """Register a protected evaluation example."""

        normalized = normalize_pair(
            record,
            self.config
        )

        source = normalized["source_normalized"]
        target = normalized["target_normalized"]

        if source:

            self.source_index[
                text_fingerprint(source)
            ].add(evaluation_name)

        if target:

            self.target_index[
                text_fingerprint(target)
            ].add(evaluation_name)

        if source and target:

            self.pair_index[
                pair_fingerprint(source, target)
            ].add(evaluation_name)

        self.protected_counts[evaluation_name] += 1

    def add_records(
        self,
        records: Iterable[dict],
        evaluation_name: str
    ) -> None:
        """Register an entire protected evaluation corpus."""

        for record in records:

            self.add_record(
                record,
                evaluation_name
            )

    def check_record(self, record: dict) -> dict:
        """Check a candidate training record for exact leakage."""

        normalized = normalize_pair(
            record,
            self.config
        )

        source = normalized["source_normalized"]
        target = normalized["target_normalized"]

        reasons = []
        matched_corpora = set()

        self.checked_records += 1

        if self.settings.get(
            "exact_source_matching",
            True
        ) and source:

            matches = self.source_index.get(
                text_fingerprint(source),
                set()
            )

            if matches:

                reasons.append("exact_source_overlap")
                matched_corpora.update(matches)

        if self.settings.get(
            "exact_target_matching",
            True
        ) and target:

            matches = self.target_index.get(
                text_fingerprint(target),
                set()
            )

            if matches:

                reasons.append("exact_target_overlap")
                matched_corpora.update(matches)

        if self.settings.get(
            "exact_pair_matching",
            True
        ) and source and target:

            matches = self.pair_index.get(
                pair_fingerprint(source, target),
                set()
            )

            if matches:

                reasons.append("exact_pair_overlap")
                matched_corpora.update(matches)

        if reasons:

            self.rejected_records += 1
            self.rejection_counts.update(reasons)

        return {
            **normalized,
            "leakage_detected": bool(reasons),
            "leakage_reasons": reasons,
            "matched_evaluation_corpora": sorted(
                matched_corpora
            ),
            "leakage_eligible": not reasons
        }

    def filter_records(
        self,
        records: Iterable[dict],
        keep_rejected: bool = False
    ) -> Iterator[dict]:
        """Stream training records through the leakage index."""

        for record in records:

            checked = self.check_record(record)

            if (
                checked["leakage_detected"]
                and not keep_rejected
            ):
                continue

            yield checked

    def get_statistics(self) -> dict:
        """Return aggregate leakage statistics."""

        return {
            "protected_records": dict(
                self.protected_counts
            ),
            "unique_protected_sources": len(
                self.source_index
            ),
            "unique_protected_targets": len(
                self.target_index
            ),
            "unique_protected_pairs": len(
                self.pair_index
            ),
            "checked_records": self.checked_records,
            "rejected_records": self.rejected_records,
            "rejection_reasons": dict(
                self.rejection_counts
            )
        }


def find_near_duplicate_matches(
    candidate_texts: list[str],
    reference_texts: list[str],
    threshold: float = 0.85,
    batch_size: int = 128,
    max_comparisons: int = 20_000_000
) -> list[dict]:
    """Detect lexical near-duplicates in bounded collections."""

    if not 0 < threshold <= 1:

        raise ValueError(
            "threshold must be between 0 and 1"
        )

    if batch_size < 1:

        raise ValueError(
            "batch_size must be positive"
        )

    if not candidate_texts or not reference_texts:
        return []

    comparison_count = (
        len(candidate_texts)
        * len(reference_texts)
    )

    if comparison_count > max_comparisons:

        raise ValueError(
            f"Requested {comparison_count:,} comparisons. "
            f"Maximum allowed: {max_comparisons:,}. "
            "Use bounded subsets or scalable retrieval."
        )

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        lowercase=False,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32
    )

    try:

        reference_matrix = vectorizer.fit_transform(
            reference_texts
        )

    except ValueError as error:

        if "empty vocabulary" in str(error).lower():
            return []

        raise

    candidate_matrix = vectorizer.transform(
        candidate_texts
    )

    reference_transposed = reference_matrix.T

    matches = []

    for start in range(
        0,
        len(candidate_texts),
        batch_size
    ):

        stop = min(
            start + batch_size,
            len(candidate_texts)
        )

        similarities = (
            candidate_matrix[start:stop]
            @ reference_transposed
        ).tocoo()

        for row, column, score in zip(
            similarities.row,
            similarities.col,
            similarities.data
        ):

            if score >= threshold:

                matches.append({
                    "candidate_index": int(start + row),
                    "reference_index": int(column),
                    "similarity": float(score)
                })

    return sorted(
        matches,
        key=lambda match: (
            match["candidate_index"],
            -match["similarity"],
            match["reference_index"]
        )
    )