"""Deterministic group-aware splitting and training subset construction."""

from collections import Counter
from typing import Iterable

import hashlib
import numpy as np

from sklearn.model_selection import GroupShuffleSplit

from .deduplication import text_fingerprint


class UnionFind:
    """Disjoint-set structure for grouping related examples."""

    def __init__(self, size: int):

        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, index: int) -> int:

        while self.parent[index] != index:

            self.parent[index] = self.parent[
                self.parent[index]
            ]

            index = self.parent[index]

        return index

    def union(self, first: int, second: int) -> None:

        first_root = self.find(first)
        second_root = self.find(second)

        if first_root == second_root:
            return

        if self.rank[first_root] < self.rank[second_root]:

            self.parent[first_root] = second_root

        elif self.rank[first_root] > self.rank[second_root]:

            self.parent[second_root] = first_root

        else:

            self.parent[second_root] = first_root
            self.rank[first_root] += 1


def build_leakage_groups(
    records: list[dict],
    near_duplicate_edges: Iterable[tuple[int, int]] | None = None
) -> list[str]:
    """Group records sharing source, target or detected near-duplicates."""

    union_find = UnionFind(len(records))

    source_index = {}
    target_index = {}

    for index, record in enumerate(records):

        source_hash = text_fingerprint(
            record["source_normalized"]
        )

        target_hash = text_fingerprint(
            record["target_normalized"]
        )

        if source_hash in source_index:

            union_find.union(
                index,
                source_index[source_hash]
            )

        else:

            source_index[source_hash] = index

        if target_hash in target_index:

            union_find.union(
                index,
                target_index[target_hash]
            )

        else:

            target_index[target_hash] = index

    if near_duplicate_edges is not None:

        for first, second in near_duplicate_edges:

            if not (
                0 <= first < len(records)
                and 0 <= second < len(records)
            ):

                raise IndexError(
                    "Invalid near-duplicate group index"
                )

            union_find.union(first, second)

    group_members = {}

    for index, record in enumerate(records):

        root = union_find.find(index)

        group_members.setdefault(
            root,
            []
        ).append(record["sample_id"])

    group_ids = {}

    for root, members in group_members.items():

        payload = "\n".join(
            sorted(members)
        ).encode("utf-8")

        group_ids[root] = hashlib.sha256(
            payload
        ).hexdigest()[:24]

    return [
        group_ids[union_find.find(index)]
        for index in range(len(records))
    ]


def create_group_splits(
    records: list[dict],
    config: dict,
    near_duplicate_edges: Iterable[tuple[int, int]] | None = None
) -> dict[str, list[dict]]:
    """Create deterministic group-aware train, validation and test splits."""

    if not records:

        raise ValueError(
            "Cannot split an empty dataset"
        )

    settings = config["splitting"]

    seed = int(settings["random_seed"])

    train_fraction = float(
        settings["train_proportion"]
    )

    validation_fraction = float(
        settings["validation_proportion"]
    )

    test_fraction = float(
        settings["test_proportion"]
    )

    fractions = [
        train_fraction,
        validation_fraction,
        test_fraction
    ]

    if any(fraction <= 0 for fraction in fractions):

        raise ValueError(
            "All split proportions must be positive"
        )

    if not np.isclose(sum(fractions), 1.0):

        raise ValueError(
            "Split proportions must sum to 1"
        )

    sample_ids = [
        record["sample_id"]
        for record in records
    ]

    if len(sample_ids) != len(set(sample_ids)):

        raise ValueError(
            "Duplicate sample IDs detected"
        )

    group_ids = np.asarray(
        build_leakage_groups(
            records,
            near_duplicate_edges
        )
    )

    if len(set(group_ids)) < 3:

        raise ValueError(
            "At least three independent groups are required"
        )

    indices = np.arange(len(records))

    holdout_fraction = (
        validation_fraction + test_fraction
    )

    first_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=holdout_fraction,
        random_state=seed
    )

    train_indices, holdout_indices = next(
        first_splitter.split(
            indices,
            groups=group_ids
        )
    )

    relative_test_fraction = (
        test_fraction / holdout_fraction
    )

    second_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=relative_test_fraction,
        random_state=seed
    )

    validation_local, test_local = next(
        second_splitter.split(
            holdout_indices,
            groups=group_ids[holdout_indices]
        )
    )

    validation_indices = holdout_indices[
        validation_local
    ]

    test_indices = holdout_indices[
        test_local
    ]

    split_indices = {
        "train": train_indices,
        "validation": validation_indices,
        "test_in_domain": test_indices
    }

    splits = {}

    for split_name, selected_indices in split_indices.items():

        splits[split_name] = [
            {
                **records[index],
                "group_id": str(group_ids[index]),
                "split": split_name
            }
            for index in sorted(selected_indices)
        ]

    verify_splits(splits)

    total_exported = sum(
        len(split)
        for split in splits.values()
    )

    if total_exported != len(records):

        raise AssertionError(
            "Dataset records were lost during splitting"
        )

    return splits


def verify_splits(
    splits: dict[str, list[dict]]
) -> dict:
    """Verify split isolation using IDs, groups and normalized text."""

    sample_owners = {}
    group_owners = {}
    source_owners = {}
    target_owners = {}

    def register(
        index: dict,
        key,
        split_name: str,
        category: str
    ):

        previous_split = index.get(key)

        if (
            previous_split is not None
            and previous_split != split_name
        ):

            raise AssertionError(
                f"{category} leakage detected between "
                f"{previous_split} and {split_name}"
            )

        index[key] = split_name

    for split_name, records in splits.items():

        if not records:

            raise AssertionError(
                f"Empty split: {split_name}"
            )

        for record in records:

            sample_id = record["sample_id"]

            if sample_id in sample_owners:

                raise AssertionError(
                    f"Repeated sample ID: {sample_id}"
                )

            register(
                sample_owners,
                sample_id,
                split_name,
                "Sample ID"
            )

            register(
                group_owners,
                record["group_id"],
                split_name,
                "Group"
            )

            register(
                source_owners,
                text_fingerprint(
                    record["source_normalized"]
                ),
                split_name,
                "Source sentence"
            )

            register(
                target_owners,
                text_fingerprint(
                    record["target_normalized"]
                ),
                split_name,
                "Target sentence"
            )

    return {
        "verification_passed": True,
        "total_records": len(sample_owners),
        "total_groups": len(group_owners),
        "unique_sources": len(source_owners),
        "unique_targets": len(target_owners),
        "split_sizes": {
            name: len(records)
            for name, records in splits.items()
        }
    }


def create_nested_training_subsets(
    training_records: list[dict],
    sizes: list[int],
    seed: int = 42,
    minimum_similarity: float | None = None
) -> dict[int, list[dict]]:
    """Create deterministic nested subsets from the training split."""

    eligible_records = []

    for record in training_records:

        if record.get("split") != "train":

            raise ValueError(
                "Training subsets must contain training records only"
            )

        if record.get("potentially_truncated", False):
            continue

        if minimum_similarity is not None:

            if "semantic_similarity" not in record:

                raise ValueError(
                    "Semantic similarity score is missing"
                )

            if (
                record["semantic_similarity"]
                < minimum_similarity
            ):
                continue

        eligible_records.append(record)

    eligible_records.sort(
        key=lambda record: record["sample_id"]
    )

    rng = np.random.default_rng(seed)

    permutation = rng.permutation(
        len(eligible_records)
    )

    subsets = {}

    for size in sorted(set(sizes)):

        if size <= 0:

            raise ValueError(
                "Subset sizes must be positive"
            )

        if size > len(eligible_records):

            raise ValueError(
                f"Requested {size:,} records, but only "
                f"{len(eligible_records):,} are eligible"
            )

        subsets[size] = [
            eligible_records[index]
            for index in permutation[:size]
        ]

    return subsets


def summarize_splits(
    splits: dict[str, list[dict]]
) -> dict:
    """Summarize dataset sizes, corpus composition and semantic quality."""

    total_records = sum(
        len(records)
        for records in splits.values()
    )

    summary = {}

    for split_name, records in splits.items():

        semantic_scores = [
            record["semantic_similarity"]
            for record in records
            if "semantic_similarity" in record
        ]

        group_sizes = Counter(
            record["group_id"]
            for record in records
        )

        summary[split_name] = {
            "records": len(records),
            "proportion": (
                len(records) / total_records
                if total_records else 0.0
            ),
            "independent_groups": len(group_sizes),
            "largest_group": max(
                group_sizes.values(),
                default=0
            ),
            "corpus_distribution": dict(
                Counter(
                    record["corpus"]
                    for record in records
                )
            ),
            "mean_semantic_similarity": (
                float(np.mean(semantic_scores))
                if semantic_scores else None
            ),
            "median_semantic_similarity": (
                float(np.median(semantic_scores))
                if semantic_scores else None
            )
        }

    return summary

def create_matched_training_subsets(
    training_records: list[dict],
    sizes: list[int],
    corpus_proportions: dict[str, float],
    seed: int = 42,
    minimum_similarity: float | None = None
) -> dict[int, list[dict]]:
    """Create deterministic, corpus-matched nested training subsets."""

    if not sizes:
        raise ValueError("No training sizes specified")

    if any(size <= 0 for size in sizes):
        raise ValueError("Training sizes must be positive")

    if not corpus_proportions:
        raise ValueError("No corpus proportions specified")

    if any(
        proportion <= 0
        for proportion in corpus_proportions.values()
    ):
        raise ValueError("Corpus proportions must be positive")

    if not np.isclose(
        sum(corpus_proportions.values()), 1.0
    ):
        raise ValueError("Corpus proportions must sum to 1")

    if minimum_similarity is not None:
        if not -1.0 <= minimum_similarity <= 1.0:
            raise ValueError("Invalid cosine similarity threshold")

    eligible_by_corpus = {
        corpus: []
        for corpus in corpus_proportions
    }

    seen_ids = set()

    for record in training_records:

        if record.get("split") != "train":
            raise ValueError(
                "Training subsets must contain training records only"
            )

        sample_id = record["sample_id"]

        if sample_id in seen_ids:
            raise ValueError(
                f"Duplicate training sample ID: {sample_id}"
            )

        seen_ids.add(sample_id)

        corpus = record["corpus"]

        if corpus not in eligible_by_corpus:
            raise ValueError(
                f"Unexpected training corpus: {corpus}"
            )

        if record.get("potentially_truncated", False):
            continue

        if "semantic_similarity" not in record:
            raise ValueError(
                f"Missing semantic similarity: {sample_id}"
            )

        similarity = float(record["semantic_similarity"])

        if not np.isfinite(similarity):
            raise ValueError(
                f"Invalid semantic similarity: {sample_id}"
            )

        if (
            minimum_similarity is not None
            and similarity < minimum_similarity
        ):
            continue

        eligible_by_corpus[corpus].append(record)

    # Independent deterministic random ordering per corpus.

    ordered_by_corpus = {}

    for corpus, records in eligible_by_corpus.items():

        records = sorted(
            records,
            key=lambda record: record["sample_id"]
        )

        payload = f"{seed}:{corpus}".encode("utf-8")

        corpus_seed = int.from_bytes(
            hashlib.sha256(payload).digest()[:8],
            "big"
        )

        rng = np.random.default_rng(corpus_seed)

        permutation = rng.permutation(len(records))

        ordered_by_corpus[corpus] = [
            records[index]
            for index in permutation
        ]

    subsets = {}

    for size in sorted(set(sizes)):

        quotas = {}

        for corpus, proportion in corpus_proportions.items():

            exact_quota = size * proportion

            if not np.isclose(
                exact_quota,
                round(exact_quota),
                rtol=0,
                atol=1e-9
            ):
                raise ValueError(
                    f"Non-integer quota for {corpus}: "
                    f"{exact_quota}"
                )

            quotas[corpus] = int(round(exact_quota))

        if sum(quotas.values()) != size:
            raise AssertionError("Corpus quotas do not sum to size")

        selected = []

        for corpus, quota in quotas.items():

            available = len(ordered_by_corpus[corpus])

            if available < quota:
                raise ValueError(
                    f"Insufficient eligible {corpus} records: "
                    f"{available:,} available, "
                    f"{quota:,} required, "
                    f"threshold={minimum_similarity}"
                )

            selected.extend(
                ordered_by_corpus[corpus][:quota]
            )

        # Deterministic mixed-corpus ordering.

        selected.sort(
            key=lambda record: (
                hashlib.sha256(
                    f"{seed}:{record['sample_id']}".encode("utf-8")
                ).hexdigest(),
                record["sample_id"]
            )
        )

        observed = dict(
            Counter(
                record["corpus"]
                for record in selected
            )
        )

        if observed != {
            corpus: quota
            for corpus, quota in quotas.items()
            if quota > 0
        }:
            raise AssertionError("Corpus composition mismatch")

        if len(selected) != size:
            raise AssertionError("Training subset size mismatch")

        selected_ids = {
            record["sample_id"]
            for record in selected
        }

        if len(selected_ids) != size:
            raise AssertionError("Duplicate selected sample IDs")

        subsets[size] = selected

    # Verify nested membership across sizes.

    previous_ids = set()

    for size in sorted(subsets):

        current_ids = {
            record["sample_id"]
            for record in subsets[size]
        }

        if not previous_ids.issubset(current_ids):
            raise AssertionError("Nested subset verification failed")

        previous_ids = current_ids

    return subsets
