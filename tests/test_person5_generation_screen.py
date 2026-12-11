import csv
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from scripts.person5_generation_screen import repeated_fourgram, screen


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


class ScreenTests(unittest.TestCase):
    def test_repetition_boundaries(self):
        self.assertFalse(repeated_fourgram("one two three"))
        self.assertFalse(repeated_fourgram("a b c d a b c d"))
        self.assertTrue(repeated_fourgram("a b c d a b c d a b c d"))
        self.assertTrue(repeated_fourgram("x x x x x x"))

    def fixture(self, directory, flags, predictions):
        flags_file = directory / "flags.csv"
        flags_file.write_text(csv_text(flags), encoding="utf-8")
        archive = directory / "predictions.zip"
        with zipfile.ZipFile(archive, "w") as output:
            output.writestr("B2_fa_ko_in_domain.csv", csv_text(predictions))
        return flags_file, archive

    def test_stage_selection_and_event_accounting(self):
        with tempfile.TemporaryDirectory() as temp:
            base = {"sample_id": "private", "model_id": "B2", "direction": "fa_ko", "split": "in_domain"}
            flags = [{**base, "stage": "stage1_to_english"}, {**base, "stage": "stage2_from_english"}]
            predictions = [{"sample_id": "private", "model_id": "B2", "direction": "fa_ko", "prediction": "short", "pivot_text": "a b c d a b c d a b c d"}]
            rows, count, items = screen(*self.fixture(Path(temp), flags, predictions))
            self.assertEqual((count, items), (2, 1))
            self.assertEqual([r["repeated_4gram_events"] for r in rows], [1, 0])
            self.assertNotIn("private", str(rows))

    def test_duplicate_events_and_missing_ids_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            flag = {"sample_id": "one", "model_id": "B2", "direction": "fa_ko", "split": "in_domain", "stage": "stage1_to_english"}
            pred = {"sample_id": "one", "model_id": "B2", "direction": "fa_ko", "prediction": "short", "pivot_text": "short"}
            with self.assertRaisesRegex(ValueError, "Duplicate candidate"):
                screen(*self.fixture(Path(temp), [flag, flag], [pred]))
            with self.assertRaisesRegex(ValueError, "missing from predictions"):
                screen(*self.fixture(Path(temp), [{**flag, "sample_id": "absent"}], [pred]))
            with self.assertRaisesRegex(ValueError, "duplicate prediction"):
                screen(*self.fixture(Path(temp), [flag], [pred, pred]))
            with self.assertRaisesRegex(ValueError, "empty"):
                screen(*self.fixture(Path(temp), [flag], [{**pred, "pivot_text": ""}]))


if __name__ == "__main__":
    unittest.main()
