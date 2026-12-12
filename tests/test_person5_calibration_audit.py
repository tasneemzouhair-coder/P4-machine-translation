import csv
import tempfile
import unittest
import io
from zipfile import ZipFile
from pathlib import Path
from scripts.person5_calibration_audit import audit


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class CalibrationAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.paths = {key: Path(self.temp.name) / (key + ".csv") for key in ("mapping", "manifest", "target", "source")}
        self.data = {
            "manifest": [{"sample_id": "S", "split": "in_domain"}],
            "mapping": [{"review_id": "R1", "sample_id": "S", "direction": "fa_ko", "split": "in_domain", "candidate_A_system": "B1", "candidate_B_system": "B2"}, {"review_id": "R2", "sample_id": "S", "direction": "ko_fa", "split": "in_domain", "candidate_A_system": "B2", "candidate_B_system": "B1"}],
            "target": [{"review_id": "R1", "direction": "fa_ko", "split": "in_domain", "reference": "KO", "candidate_A": "x", "candidate_B": "y"}, {"review_id": "R2", "direction": "ko_fa", "split": "in_domain", "reference": "FA", "candidate_A": "z", "candidate_B": "z"}],
            "source": [{"review_id": "R1", "direction": "fa_ko", "split": "in_domain", "source": "FA", "reference": "KO", "source_english_gloss": "", "reference_english_gloss": "", "reference_status_VALID_DEFECTIVE_UNCERTAIN": ""}, {"review_id": "R2", "direction": "ko_fa", "split": "in_domain", "source": "KO", "reference": "FA", "source_english_gloss": "", "reference_english_gloss": "", "reference_status_VALID_DEFECTIVE_UNCERTAIN": ""}],
        }

    def run_audit(self):
        for key in self.paths:
            write(self.paths[key], self.data[key])
        return audit(self.paths)

    def test_matched_pair_and_identical_candidates(self):
        out = self.run_audit()
        self.assertEqual((out["bilingual_pairs"], out["directional_items"], out["identical_candidate_items"]), (1, 2, 1))
        self.assertNotIn("R1", str(out))

    def test_duplicate_id_rejected(self):
        self.data["target"].append(dict(self.data["target"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.run_audit()

    def test_reference_mismatch_rejected(self):
        self.data["target"][0]["reference"] = "different"
        with self.assertRaisesRegex(ValueError, "Reference differs"):
            self.run_audit()

    def test_reverse_content_mismatch_rejected(self):
        self.data["source"][1]["source"] = "different"
        with self.assertRaisesRegex(ValueError, "reverse consistently"):
            self.run_audit()

    def test_baseline_predictions_are_compared_using_mapping(self):
        for key in self.paths:
            write(self.paths[key], self.data[key])
        archive = Path(self.temp.name) / "baseline.zip"
        def create_zip(bad=False):
            with ZipFile(archive, "w") as z:
                for model, direction, value in (("B1", "fa_ko", "x"), ("B2", "fa_ko", "y"), ("B1", "ko_fa", "z"), ("B2", "ko_fa", "z")):
                    if bad and model == "B1" and direction == "fa_ko":
                        value = "wrong"
                    buffer = io.StringIO(newline="")
                    writer = csv.DictWriter(buffer, fieldnames=["sample_id", "model_id", "direction", "prediction"])
                    writer.writeheader()
                    writer.writerow({"sample_id": "S", "model_id": model, "direction": direction, "prediction": value})
                    z.writestr(f"{model}_{direction}_in_domain.csv", buffer.getvalue())
        create_zip()
        self.assertEqual(audit(self.paths, archive)["candidate_predictions_checked"], 4)
        create_zip(bad=True)
        with self.assertRaisesRegex(ValueError, "mismatched"):
            audit(self.paths, archive)

    def test_wrong_system_rejected(self):
        self.data["mapping"][0]["candidate_B_system"] = "B1"
        with self.assertRaisesRegex(ValueError, "not B1 versus B2"):
            self.run_audit()

    def test_system_identity_column_in_form_rejected(self):
        for row in self.data["target"]:
            row["candidate_A_system"] = "B1"
        with self.assertRaisesRegex(ValueError, "system identity"):
            self.run_audit()


if __name__ == "__main__":
    unittest.main()
