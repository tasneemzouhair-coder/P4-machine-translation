"""Automated tests for the Persian-Korean dataset pipeline."""

import json
import sys
import tempfile
import unittest
import zipfile

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "scripts")
)

from dataset.loading import stream_parallel_corpus

from dataset.normalization import (
    normalize_text,
    normalize_pair,
    contains_arabic_script,
    contains_hangul
)

from dataset.structural_filtering import (
    assess_pair,
    extract_numbers
)

from dataset.deduplication import (
    DeduplicationIndex,
    pair_fingerprint
)

from dataset.leakage_prevention import (
    EvaluationLeakageIndex,
    find_near_duplicate_matches
)

from dataset.splitting import (
    UnionFind,
    build_leakage_groups,
    create_group_splits,
    create_nested_training_subsets,
    verify_splits
)

from dataset.reporting import (
    PipelineStatistics,
    export_dataset_collection,
    verify_dataset_manifest
)

from dataset.semantic_filtering import (
    chunk_records,
    calculate_chunk_fingerprint,
    SemanticScorer
)

from prepare_data import reservoir_sample


CONFIG_PATH = (
    PROJECT_ROOT
    / "configs"
    / "persian_korean_config.json"
)

with CONFIG_PATH.open(
    "r",
    encoding="utf-8"
) as file:

    CONFIG = json.load(file)


def make_record(
    pair_id,
    source="سلام دنیا",
    target="안녕하세요 세계",
    corpus="CCMatrix"
):

    return {
        "sample_id": f"{corpus}_1_{pair_id:08d}",
        "source": source,
        "target": target,
        "corpus": corpus,
        "pair_id": pair_id
    }


class LoadingTests(unittest.TestCase):

    def test_aligned_archive(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "test.zip"

            with zipfile.ZipFile(path, "w") as archive:

                archive.writestr(
                    "Test.fa-ko.fa",
                    "سلام\nخداحافظ\n"
                )

                archive.writestr(
                    "Test.fa-ko.ko",
                    "안녕하세요\n안녕히 가세요\n"
                )

            records = list(
                stream_parallel_corpus(
                    path,
                    "Test",
                    "1",
                    expected_pairs=2
                )
            )

            self.assertEqual(len(records), 2)

            self.assertEqual(
                records[0]["pair_id"],
                0
            )

            self.assertEqual(
                records[0]["source"],
                "سلام"
            )

    def test_alignment_mismatch(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "test.zip"

            with zipfile.ZipFile(path, "w") as archive:

                archive.writestr(
                    "Test.fa-ko.fa",
                    "سلام\nخداحافظ\n"
                )

                archive.writestr(
                    "Test.fa-ko.ko",
                    "안녕하세요\n"
                )

            with self.assertRaises(ValueError):

                list(
                    stream_parallel_corpus(
                        path,
                        "Test",
                        "1"
                    )
                )


class NormalizationTests(unittest.TestCase):

    def test_whitespace_normalization(self):

        result = normalize_text(
            "  سلام   دنیا  ",
            "fa",
            CONFIG
        )

        self.assertEqual(
            result,
            "سلام دنیا"
        )

    def test_persian_character_normalization(self):

        result = normalize_text(
            "\u0643\u064a",
            "fa",
            CONFIG
        )

        self.assertEqual(
            result,
            "\u06a9\u06cc"
        )

    def test_zero_width_non_joiner_preserved(self):

        original = "می\u200cروم"

        result = normalize_text(
            original,
            "fa",
            CONFIG
        )

        self.assertIn(
            "\u200c",
            result
        )

    def test_script_detection(self):

        self.assertTrue(
            contains_arabic_script("سلام")
        )

        self.assertTrue(
            contains_hangul("안녕하세요")
        )

        self.assertFalse(
            contains_arabic_script("Hello")
        )

        self.assertFalse(
            contains_hangul("Hello")
        )

    def test_original_text_preserved(self):

        record = make_record(
            0,
            source="  سلام   دنیا  "
        )

        normalized = normalize_pair(
            record,
            CONFIG
        )

        self.assertEqual(
            normalized["source"],
            record["source"]
        )

        self.assertEqual(
            normalized["source_normalized"],
            "سلام دنیا"
        )


class StructuralFilteringTests(unittest.TestCase):

    def test_valid_pair(self):

        result = assess_pair(
            make_record(0),
            CONFIG
        )

        self.assertTrue(
            result["structurally_eligible"]
        )

    def test_empty_pair(self):

        result = assess_pair(
            make_record(0, source=""),
            CONFIG
        )

        self.assertFalse(
            result["structurally_eligible"]
        )

        self.assertTrue(
            result["empty_pair"]
        )

    def test_identical_pair(self):

        result = assess_pair(
            make_record(
                0,
                source="12345",
                target="12345"
            ),
            CONFIG
        )

        self.assertTrue(
            result["identical_pair"]
        )

        self.assertFalse(
            result["structurally_eligible"]
        )

    def test_wrong_script(self):

        result = assess_pair(
            make_record(
                0,
                source="Hello world"
            ),
            CONFIG
        )

        self.assertFalse(
            result["structurally_eligible"]
        )

    def test_unicode_numbers(self):

        self.assertEqual(
            extract_numbers("سال ۲۰۲۶"),
            extract_numbers("2026년")
        )

    def test_numeric_inconsistency(self):

        result = assess_pair(
            make_record(
                0,
                source="سال ۲۰۲۶",
                target="2025년"
            ),
            CONFIG
        )

        self.assertFalse(
            result["numeric_consistent"]
        )


class DeduplicationTests(unittest.TestCase):

    def test_pair_fingerprint_boundaries(self):

        self.assertNotEqual(
            pair_fingerprint("ab", "c"),
            pair_fingerprint("a", "bc")
        )

    def test_within_and_cross_corpus_duplicates(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "dedup.sqlite"

            first = normalize_pair(
                make_record(0),
                CONFIG
            )

            second = normalize_pair(
                make_record(1),
                CONFIG
            )

            third = normalize_pair(
                make_record(
                    2,
                    corpus="MultiCCAligned"
                ),
                CONFIG
            )

            with DeduplicationIndex(path) as index:

                result_1 = index.register(first)
                result_2 = index.register(second)
                result_3 = index.register(third)

                self.assertFalse(
                    result_1["is_duplicate"]
                )

                self.assertTrue(
                    result_2["is_duplicate"]
                )

                self.assertEqual(
                    result_2["duplicate_type"],
                    "within_corpus"
                )

                self.assertEqual(
                    result_3["duplicate_type"],
                    "cross_corpus"
                )

                statistics = index.get_statistics()

                self.assertEqual(
                    statistics["unique_pairs"],
                    1
                )

                self.assertEqual(
                    statistics["duplicate_pairs"],
                    2
                )


class LeakageTests(unittest.TestCase):

    def test_source_overlap(self):

        index = EvaluationLeakageIndex(CONFIG)

        index.add_record(
            make_record(0),
            "FLORES-dev"
        )

        candidate = make_record(
            1,
            target="좋은 아침입니다"
        )

        result = index.check_record(candidate)

        self.assertTrue(
            result["leakage_detected"]
        )

        self.assertIn(
            "exact_source_overlap",
            result["leakage_reasons"]
        )

    def test_target_overlap(self):

        index = EvaluationLeakageIndex(CONFIG)

        index.add_record(
            make_record(0),
            "TED2020"
        )

        candidate = make_record(
            1,
            source="صبح بخیر"
        )

        result = index.check_record(candidate)

        self.assertIn(
            "exact_target_overlap",
            result["leakage_reasons"]
        )

    def test_independent_pair(self):

        index = EvaluationLeakageIndex(CONFIG)

        index.add_record(
            make_record(0),
            "TED2020"
        )

        result = index.check_record(
            make_record(
                1,
                source="صبح بخیر",
                target="좋은 아침입니다"
            )
        )

        self.assertTrue(
            result["leakage_eligible"]
        )

    def test_near_duplicate_detection(self):

        matches = find_near_duplicate_matches(
            ["안녕하세요 세계"],
            ["안녕하세요 세계"],
            threshold=0.85
        )

        self.assertEqual(len(matches), 1)

        self.assertAlmostEqual(
            matches[0]["similarity"],
            1.0,
            places=5
        )


class SemanticTests(unittest.TestCase):

    def test_chunking(self):

        chunks = list(
            chunk_records(
                range(11),
                5
            )
        )

        self.assertEqual(
            [len(chunk) for chunk in chunks],
            [5, 5, 1]
        )

    def test_fingerprint_determinism(self):

        records = [
            make_record(0),
            make_record(1)
        ]

        self.assertEqual(
            calculate_chunk_fingerprint(records),
            calculate_chunk_fingerprint(records)
        )

    def test_fingerprint_order_sensitivity(self):

        records = [
            make_record(0),
            make_record(1)
        ]

        self.assertNotEqual(
            calculate_chunk_fingerprint(records),
            calculate_chunk_fingerprint(
                list(reversed(records))
            )
        )

    def test_threshold_application(self):

        # Bypass model loading for this unit test.

        scorer = SemanticScorer.__new__(
            SemanticScorer
        )

        scorer.threshold = 0.70
        scorer.reject_truncated_pairs = True

        record = make_record(0)

        accepted = scorer.apply_threshold(
            record,
            {
                "semantic_similarity": 0.80,
                "potentially_truncated": False
            }
        )

        rejected = scorer.apply_threshold(
            record,
            {
                "semantic_similarity": 0.50,
                "potentially_truncated": False
            }
        )

        truncated = scorer.apply_threshold(
            record,
            {
                "semantic_similarity": 0.90,
                "potentially_truncated": True
            }
        )

        self.assertTrue(
            accepted["semantic_eligible"]
        )

        self.assertFalse(
            rejected["semantic_eligible"]
        )

        self.assertFalse(
            truncated["semantic_eligible"]
        )


class SplittingTests(unittest.TestCase):

    def test_union_find_transitivity(self):

        groups = UnionFind(3)

        groups.union(0, 1)
        groups.union(1, 2)

        self.assertEqual(
            groups.find(0),
            groups.find(2)
        )

    def test_shared_sentence_grouping(self):

        records = [
            make_record(
                0,
                source="سلام",
                target="안녕하세요"
            ),
            make_record(
                1,
                source="سلام",
                target="반갑습니다"
            ),
            make_record(
                2,
                source="صبح بخیر",
                target="반갑습니다"
            )
        ]

        normalized = [
            normalize_pair(record, CONFIG)
            for record in records
        ]

        groups = build_leakage_groups(
            normalized
        )

        self.assertEqual(
            len(set(groups)),
            1
        )

    def test_deterministic_splits(self):

        records = [
            normalize_pair(
                make_record(
                    index,
                    source=f"سلام {index}",
                    target=f"안녕하세요 {index}"
                ),
                CONFIG
            )
            for index in range(100)
        ]

        first = create_group_splits(
            records,
            CONFIG
        )

        second = create_group_splits(
            records,
            CONFIG
        )

        self.assertEqual(first, second)

        verification = verify_splits(first)

        self.assertTrue(
            verification["verification_passed"]
        )

        self.assertEqual(
            verification["total_records"],
            100
        )

    def test_nested_training_subsets(self):

        records = [
            {
                **make_record(index),
                "split": "train",
                "semantic_similarity": 0.90,
                "potentially_truncated": False
            }
            for index in range(100)
        ]

        subsets = create_nested_training_subsets(
            records,
            sizes=[10, 20, 50],
            seed=42,
            minimum_similarity=0.70
        )

        self.assertEqual(
            subsets[10],
            subsets[20][:10]
        )

        self.assertEqual(
            subsets[20],
            subsets[50][:20]
        )


class SamplingTests(unittest.TestCase):

    def test_reservoir_sampling(self):

        records = [
            make_record(index)
            for index in range(100)
        ]

        first, population = reservoir_sample(
            iter(records),
            10,
            42
        )

        second, _ = reservoir_sample(
            iter(records),
            10,
            42
        )

        self.assertEqual(population, 100)

        self.assertEqual(len(first), 10)

        self.assertEqual(first, second)

        self.assertEqual(
            len({
                record["sample_id"]
                for record in first
            }),
            10
        )


class ReportingTests(unittest.TestCase):

    def test_statistics(self):

        statistics = PipelineStatistics()

        statistics.record_stage(
            "CCMatrix",
            "raw",
            100
        )

        statistics.record_stage(
            "CCMatrix",
            "deduplicated",
            90
        )

        summary = statistics.get_summary()

        self.assertEqual(
            summary["CCMatrix"]["stage_counts"]["raw"],
            100
        )

    def test_export_and_verification(self):

        records = [
            make_record(0),
            make_record(1)
        ]

        with tempfile.TemporaryDirectory() as directory:

            output = Path(directory)

            manifest = export_dataset_collection(
                {"train": records},
                output,
                CONFIG
            )

            verification = verify_dataset_manifest(
                manifest,
                output
            )

            self.assertTrue(
                verification["verification_passed"]
            )

            self.assertEqual(
                manifest["datasets"]["train"]["records"],
                2
            )

            # Confirm that corruption is detected.

            with (output / "train.csv").open(
                "a",
                encoding="utf-8"
            ) as file:

                file.write("corrupted\n")

            with self.assertRaises(AssertionError):

                verify_dataset_manifest(
                    manifest,
                    output
                )


if __name__ == "__main__":

    unittest.main(verbosity=2)