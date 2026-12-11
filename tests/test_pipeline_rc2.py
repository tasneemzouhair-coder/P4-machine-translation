"""Regression tests for Persian-Korean dataset pipeline RC2."""

import copy
import json
import math
import os
import sys
import tempfile
import unittest

from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "scripts")
)

from dataset.splitting import (
    create_matched_training_subsets
)

from dataset.semantic_filtering import (
    validate_cached_scores
)

from dataset.deduplication import (
    DeduplicationIndex
)

from dataset.reporting import (
    export_dataset_collection,
    verify_dataset_manifest
)

from prepare_data import (
    execution_lock,
    reset_generated_directory,
    construct_training_subsets
)


CONFIG_PATH = (
    PROJECT_ROOT
    / "configs"
    / "persian_korean_config.json"
)

with CONFIG_PATH.open(encoding="utf-8") as file:
    CONFIG = json.load(file)


PROPORTIONS = {
    "CCMatrix": 0.60,
    "MultiCCAligned": 0.40
}


def make_training_records():

    records = []

    for corpus in PROPORTIONS:

        for index in range(100):

            records.append({
                "sample_id": f"{corpus}_{index:04d}",
                "corpus": corpus,
                "split": "train",
                "semantic_similarity": 0.50 + index / 200,
                "potentially_truncated": False
            })

    return records


def make_cached_score():

    return {
        "sample_id": "sample_001",
        "semantic_similarity": 0.85,
        "source_semantic_token_length": 20,
        "target_semantic_token_length": 25,
        "potentially_truncated": False
    }


def make_export_records():

    return [
        {
            "sample_id": "synthetic_001",
            "source": "synthetic source one",
            "target": "synthetic target one",
            "corpus": "CCMatrix",
            "pair_id": 0
        },
        {
            "sample_id": "synthetic_002",
            "source": "synthetic source two",
            "target": "synthetic target two",
            "corpus": "MultiCCAligned",
            "pair_id": 1
        }
    ]


class TestMatchedTrainingSubsets(unittest.TestCase):

    def setUp(self):

        self.records = make_training_records()

    def select(self, records=None, sizes=None, threshold=None):

        return create_matched_training_subsets(
            self.records if records is None else records,
            sizes=[50] if sizes is None else sizes,
            corpus_proportions=PROPORTIONS,
            seed=42,
            minimum_similarity=threshold
        )

    def test_exact_corpus_quotas(self):

        for threshold in [None, 0.70, 0.80]:

            selected = self.select(
                threshold=threshold
            )[50]

            self.assertEqual(len(selected), 50)

            self.assertEqual(
                Counter(
                    record["corpus"]
                    for record in selected
                ),
                {
                    "CCMatrix": 30,
                    "MultiCCAligned": 20
                }
            )

    def test_input_order_independence(self):

        first = self.select()[50]

        second = self.select(
            records=list(reversed(self.records))
        )[50]

        self.assertEqual(
            [record["sample_id"] for record in first],
            [record["sample_id"] for record in second]
        )

    def test_nested_membership(self):

        subsets = self.select(
            sizes=[10, 20, 50]
        )

        previous = set()

        for size in sorted(subsets):

            current = {
                record["sample_id"]
                for record in subsets[size]
            }

            self.assertTrue(
                previous.issubset(current)
            )

            previous = current

    def test_semantic_threshold(self):

        selected = self.select(
            threshold=0.80
        )[50]

        self.assertTrue(
            all(
                record["semantic_similarity"] >= 0.80
                for record in selected
            )
        )

    def test_truncated_records_excluded(self):

        self.records[0]["potentially_truncated"] = True

        selected = self.select()[50]

        self.assertNotIn(
            self.records[0]["sample_id"],
            {
                record["sample_id"]
                for record in selected
            }
        )

    def test_non_training_record_rejected(self):

        self.records[0]["split"] = "validation"

        with self.assertRaises(ValueError):

            self.select()

    def test_duplicate_sample_id_rejected(self):

        self.records.append(
            copy.deepcopy(self.records[0])
        )

        with self.assertRaises(ValueError):

            self.select()

    def test_insufficient_corpus_quota_rejected(self):

        with self.assertRaisesRegex(
            ValueError,
            "Insufficient eligible"
        ):

            self.select(
                sizes=[500],
                threshold=0.80
            )

    def test_pipeline_experiment_constructor(self):

        subsets, availability, statistics = (
            construct_training_subsets(
                self.records,
                sizes=[50],
                seed=42,
                config=CONFIG
            )
        )

        expected = {
            "train_unfiltered_50",
            "train_quality_070_50",
            "train_quality_080_50"
        }

        self.assertEqual(
            set(subsets),
            expected
        )

        for name in expected:

            self.assertEqual(
                statistics[name]["sentence_pairs"],
                50
            )

            self.assertEqual(
                statistics[name]["bidirectional_examples"],
                100
            )

            self.assertEqual(
                statistics[name]["corpus_distribution"],
                {
                    "CCMatrix": 30,
                    "MultiCCAligned": 20
                }
            )


class TestSemanticCheckpointValidation(unittest.TestCase):

    def setUp(self):

        self.records = [
            {"sample_id": "sample_001"}
        ]

        self.score = make_cached_score()

    def validate(self, scores):

        return validate_cached_scores(
            scores,
            self.records,
            max_sequence_length=256
        )

    def test_valid_checkpoint(self):

        self.assertTrue(
            self.validate([self.score])
        )

    def test_missing_field(self):

        del self.score["semantic_similarity"]

        self.assertFalse(
            self.validate([self.score])
        )

    def test_wrong_sample_id(self):

        self.score["sample_id"] = "wrong_id"

        self.assertFalse(
            self.validate([self.score])
        )

    def test_non_finite_similarity(self):

        for value in [
            float("nan"),
            float("inf"),
            float("-inf")
        ]:

            self.score["semantic_similarity"] = value

            self.assertFalse(
                self.validate([self.score])
            )

    def test_out_of_range_similarity(self):

        for value in [-1.01, 1.01]:

            self.score["semantic_similarity"] = value

            self.assertFalse(
                self.validate([self.score])
            )

    def test_invalid_token_length(self):

        for value in [0, -1, 2.5, True]:

            self.score[
                "source_semantic_token_length"
            ] = value

            self.assertFalse(
                self.validate([self.score])
            )

    def test_inconsistent_truncation(self):

        self.score[
            "source_semantic_token_length"
        ] = 300

        self.score["potentially_truncated"] = False

        self.assertFalse(
            self.validate([self.score])
        )

        self.score["potentially_truncated"] = True

        self.assertTrue(
            self.validate([self.score])
        )

    def test_invalid_score_collection(self):

        for invalid in [
            None,
            {},
            [],
            [None],
            [self.score, self.score]
        ]:

            self.assertFalse(
                self.validate(invalid)
            )


class TestExecutionSafety(unittest.TestCase):

    def test_generated_directory_reset(self):

        with tempfile.TemporaryDirectory() as temporary:

            root = Path(temporary)

            parent = root / "processed"

            output = parent / "smoke"

            output.mkdir(parents=True)

            stale = output / "stale.csv"

            stale.write_text("old data")

            reset_generated_directory(
                output,
                parent
            )

            self.assertTrue(output.is_dir())

            self.assertFalse(stale.exists())

            self.assertEqual(
                list(output.iterdir()),
                []
            )

    def test_unsafe_directory_rejected(self):

        with tempfile.TemporaryDirectory() as temporary:

            root = Path(temporary)

            allowed_parent = root / "processed"

            unrelated = root / "raw"

            unrelated.mkdir()

            with self.assertRaises(ValueError):

                reset_generated_directory(
                    unrelated,
                    allowed_parent
                )

            self.assertTrue(unrelated.exists())

    def test_symbolic_link_rejected(self):

        with tempfile.TemporaryDirectory() as temporary:

            root = Path(temporary)

            parent = root / "processed"

            parent.mkdir()

            target = root / "raw"

            target.mkdir()

            link = parent / "smoke"

            try:
                link.symlink_to(
                    target,
                    target_is_directory=True
                )
            except OSError as error:
                if os.name == "nt" and getattr(error, "winerror", None) == 1314:
                    self.skipTest("Windows symlink creation requires Developer Mode or elevation")
                raise

            with self.assertRaises(ValueError):

                reset_generated_directory(
                    link,
                    parent
                )

            self.assertTrue(target.exists())

    def test_concurrent_same_mode_rejected(self):

        with tempfile.TemporaryDirectory() as temporary:

            root = Path(temporary)

            with execution_lock(root, "smoke"):

                with self.assertRaises(RuntimeError):

                    with execution_lock(root, "smoke"):

                        pass

    def test_lock_release_and_mode_isolation(self):

        with tempfile.TemporaryDirectory() as temporary:

            root = Path(temporary)

            with self.assertRaises(ValueError):

                with execution_lock(root, "smoke"):

                    with execution_lock(root, "standard"):

                        pass

                    raise ValueError("synthetic failure")

            with execution_lock(root, "smoke"):

                pass


class TestDeduplicationReset(unittest.TestCase):

    def test_repeated_execution_resets_database(self):

        record = {
            "sample_id": "synthetic_001",
            "source_normalized": "source",
            "target_normalized": "target",
            "corpus": "CCMatrix"
        }

        with tempfile.TemporaryDirectory() as temporary:

            database = (
                Path(temporary) / "dedup.sqlite"
            )

            with DeduplicationIndex(database) as index:

                self.assertFalse(
                    index.register(record)["is_duplicate"]
                )

                self.assertTrue(
                    index.register(record)["is_duplicate"]
                )

            with DeduplicationIndex(database) as index:

                self.assertFalse(
                    index.register(record)["is_duplicate"]
                )


class TestManifestVerification(unittest.TestCase):

    def test_valid_dataset_collection(self):

        with tempfile.TemporaryDirectory() as temporary:

            directory = Path(temporary)

            manifest = export_dataset_collection(
                {"train": make_export_records()},
                directory,
                CONFIG
            )

            result = verify_dataset_manifest(
                manifest,
                directory
            )

            self.assertTrue(
                result["verification_passed"]
            )

    def test_unexpected_csv_rejected(self):

        with tempfile.TemporaryDirectory() as temporary:

            directory = Path(temporary)

            manifest = export_dataset_collection(
                {"train": make_export_records()},
                directory,
                CONFIG
            )

            (directory / "stale.csv").write_text(
                "unexpected data"
            )

            with self.assertRaisesRegex(
                AssertionError,
                "Unexpected dataset files"
            ):

                verify_dataset_manifest(
                    manifest,
                    directory
                )


class TestConfigurationConsistency(unittest.TestCase):

    def test_active_and_excluded_corpora(self):

        active = CONFIG["active_corpora"]

        training = set(active["training"])

        excluded = set(active["excluded"])

        cross_domain = active[
            "cross_domain_evaluation"
        ]

        self.assertFalse(
            training.intersection(excluded)
        )

        self.assertNotIn(
            cross_domain,
            training
        )

        self.assertNotIn(
            cross_domain,
            excluded
        )

        self.assertEqual(
            cross_domain,
            "WikiMatrix"
        )

    def test_protected_evaluation_corpora(self):

        self.assertEqual(
            set(
                CONFIG["leakage_prevention"][
                    "protected_evaluation_corpora"
                ]
            ),
            {
                "WikiMatrix",
                "FLORES-200"
            }
        )

        self.assertFalse(
            CONFIG["external_benchmark"][
                "allow_training"
            ]
        )

    def test_experiment_and_mode_consistency(self):

        settings = CONFIG["training_experiments"]

        self.assertTrue(
            settings["match_training_sizes"]
        )

        self.assertTrue(
            settings["match_corpus_composition"]
        )

        self.assertAlmostEqual(
            sum(
                settings["corpus_proportions"].values()
            ),
            1.0
        )

        for mode in CONFIG["execution_modes"].values():

            for size in mode["training_sizes"]:

                for corpus, proportion in (
                    settings["corpus_proportions"].items()
                ):

                    quota = size * proportion

                    self.assertAlmostEqual(
                        quota,
                        round(quota)
                    )

                    self.assertGreaterEqual(
                        mode["training_candidates"][corpus],
                        quota
                    )


if __name__ == "__main__":

    unittest.main()
