import unittest

import torch

from scripts.fine_tune_bidirectional import collate_translation, expand_directions
from scripts.audit_training_overlap import normalize_for_overlap, pair_key


class BidirectionalFineTuningTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{
            "sample_id": "CCMatrix_v1_12",
            "source": "سلام",
            "target": "안녕하세요",
            "corpus": "CCMatrix",
            "pair_id": "12",
        }]

    def test_expands_each_pair_into_both_directions_with_stable_ids(self):
        expanded = expand_directions(self.rows)
        self.assertEqual([row["direction"] for row in expanded], ["fa_ko", "ko_fa"])
        self.assertEqual([row["source"] for row in expanded], ["سلام", "안녕하세요"])
        self.assertEqual([row["target"] for row in expanded], ["안녕하세요", "سلام"])
        self.assertEqual(
            [row["directional_id"] for row in expanded],
            ["CCMatrix_v1_12::fa_ko", "CCMatrix_v1_12::ko_fa"],
        )
        self.assertEqual(expand_directions(self.rows), expanded)

    def test_collator_masks_label_padding_and_preserves_direction(self):
        batch = [
            {
                "input_ids": torch.tensor([1, 2]),
                "attention_mask": torch.tensor([1, 1]),
                "labels": torch.tensor([4, 5]),
                "direction": "fa_ko",
                "reference": "안녕",
                "sample_id": "id::fa_ko",
            },
            {
                "input_ids": torch.tensor([3]),
                "attention_mask": torch.tensor([1]),
                "labels": torch.tensor([6]),
                "direction": "ko_fa",
                "reference": "سلام",
                "sample_id": "id::ko_fa",
            },
        ]
        result = collate_translation(batch, pad_id=0)
        self.assertEqual(result["input_ids"].tolist(), [[1, 2], [3, 0]])
        self.assertEqual(result["attention_mask"].tolist(), [[1, 1], [1, 0]])
        self.assertEqual(result["labels"].tolist(), [[4, 5], [6, -100]])
        self.assertEqual(result["directions"], ["fa_ko", "ko_fa"])

    def test_overlap_normalizer_ignores_punctuation_and_spacing(self):
        self.assertEqual(normalize_for_overlap(" سلام،  دنیا! "), "سلام دنیا")
        self.assertEqual(
            pair_key({"source": "سلام، دنیا!", "target": "안녕 하세요."}),
            pair_key({"source": "سلام دنیا", "target": "안녕 하세요"}),
        )


if __name__ == "__main__":
    unittest.main()
