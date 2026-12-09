"""Regression tests for active OPUS corpus acquisition."""

import copy
import hashlib
import io
import json
import tempfile
import unittest
import zipfile

from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import download_data


def make_config():

    corpora = {}

    for name in [
        "CCMatrix",
        "MultiCCAligned",
        "TED2020",
        "WikiMatrix",
        "KDE4"
    ]:

        corpora[name] = {
            "version": "1",
            "archive_filename": f"{name}.zip",
            "download_url": f"https://example.invalid/{name}.zip",
            "sha256": "placeholder"
        }

    return {
        "corpora": corpora,
        "active_corpora": {
            "training": [
                "CCMatrix",
                "MultiCCAligned"
            ],
            "cross_domain_evaluation": "WikiMatrix",
            "excluded": [
                "TED2020",
                "KDE4"
            ]
        }
    }


class TestCorpusSelection(unittest.TestCase):

    def setUp(self):

        self.config = make_config()

    def test_rc2_active_selection(self):

        selected = download_data.select_corpora(
            self.config
        )

        self.assertEqual(
            set(selected),
            {
                "CCMatrix",
                "MultiCCAligned",
                "WikiMatrix"
            }
        )

    def test_configuration_order_preserved(self):

        self.config["active_corpora"]["training"].reverse()

        selected = download_data.select_corpora(
            self.config
        )

        self.assertEqual(
            list(selected),
            [
                "CCMatrix",
                "MultiCCAligned",
                "WikiMatrix"
            ]
        )

    def test_configuration_not_mutated(self):

        original = copy.deepcopy(self.config)

        download_data.select_corpora(self.config)

        self.assertEqual(
            self.config,
            original
        )

    def test_legacy_configuration(self):

        del self.config["active_corpora"]

        selected = download_data.select_corpora(
            self.config
        )

        self.assertEqual(
            selected,
            self.config["corpora"]
        )

    def test_missing_corpora_mapping(self):

        del self.config["corpora"]

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_empty_corpora_mapping(self):

        self.config["corpora"] = {}

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_invalid_corpora_mapping(self):

        self.config["corpora"] = []

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_invalid_active_mapping(self):

        self.config["active_corpora"] = []

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_empty_training_corpora(self):

        self.config["active_corpora"]["training"] = []

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_invalid_training_type(self):

        self.config["active_corpora"]["training"] = (
            "CCMatrix"
        )

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_invalid_training_name(self):

        self.config["active_corpora"]["training"] = [
            "CCMatrix",
            None
        ]

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_missing_cross_domain_corpus(self):

        del self.config[
            "active_corpora"
        ]["cross_domain_evaluation"]

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_invalid_cross_domain_name(self):

        self.config[
            "active_corpora"
        ]["cross_domain_evaluation"] = " "

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_invalid_excluded_type(self):

        self.config["active_corpora"]["excluded"] = (
            "TED2020"
        )

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_invalid_excluded_name(self):

        self.config["active_corpora"]["excluded"] = [
            "TED2020",
            None
        ]

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_duplicate_training_corpus(self):

        self.config["active_corpora"]["training"].append(
            "CCMatrix"
        )

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_duplicate_excluded_corpus(self):

        self.config["active_corpora"]["excluded"].append(
            "TED2020"
        )

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_training_evaluation_conflict(self):

        self.config[
            "active_corpora"
        ]["cross_domain_evaluation"] = "CCMatrix"

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_active_excluded_conflict(self):

        self.config["active_corpora"]["excluded"].append(
            "CCMatrix"
        )

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_missing_training_definition(self):

        del self.config["corpora"]["CCMatrix"]

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_missing_evaluation_definition(self):

        del self.config["corpora"]["WikiMatrix"]

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_missing_excluded_definition(self):

        del self.config["corpora"]["TED2020"]

        with self.assertRaises(ValueError):

            download_data.select_corpora(
                self.config
            )

    def test_optional_excluded_declarations(self):

        del self.config["active_corpora"]["excluded"]

        selected = download_data.select_corpora(
            self.config
        )

        self.assertEqual(
            len(selected),
            3
        )


class TestDownloaderAcquisition(unittest.TestCase):

    def setUp(self):

        self.temp_directory = tempfile.TemporaryDirectory()

        self.addCleanup(
            self.temp_directory.cleanup
        )

        self.root = Path(
            self.temp_directory.name
        )

        self.raw_dir = self.root / "data/raw"

        self.raw_dir.mkdir(
            parents=True
        )

        self.config = make_config()

        self.archive_payloads = {}

        for name, info in self.config["corpora"].items():

            buffer = io.BytesIO()

            with zipfile.ZipFile(
                buffer,
                "w"
            ) as archive:

                archive.writestr(
                    "synthetic.txt",
                    f"Synthetic archive for {name}"
                )

            payload = buffer.getvalue()

            self.archive_payloads[name] = payload

            info["sha256"] = hashlib.sha256(
                payload
            ).hexdigest()

        self.config_path = (
            self.root / "config.json"
        )

        self.config_path.write_text(
            json.dumps(self.config),
            encoding="utf-8"
        )

    def fake_download(
        self,
        url,
        output_path,
        expected_checksum
    ):

        name = output_path.stem

        output_path.write_bytes(
            self.archive_payloads[name]
        )

    def run_main(self, force=False):

        arguments = [
            "download_data.py",
            "--config",
            str(self.config_path)
        ]

        if force:

            arguments.append("--force")

        output = io.StringIO()

        with patch.object(
            download_data,
            "PROJECT_ROOT",
            self.root
        ), patch(
            "sys.argv",
            arguments
        ), patch.object(
            download_data,
            "download_archive",
            side_effect=self.fake_download
        ) as mocked_download, redirect_stdout(output):

            download_data.main()

        return (
            mocked_download.call_args_list,
            output.getvalue()
        )

    def test_only_active_archives_downloaded(self):

        calls, output = self.run_main()

        self.assertEqual(
            len(calls),
            3
        )

        self.assertEqual(
            {
                path.name
                for path in self.raw_dir.glob("*.zip")
            },
            {
                "CCMatrix.zip",
                "MultiCCAligned.zip",
                "WikiMatrix.zip"
            }
        )

        self.assertIn(
            "Verified corpora: 3/3",
            output
        )

    def test_valid_archives_reused(self):

        self.run_main()

        calls, output = self.run_main()

        self.assertEqual(
            len(calls),
            0
        )

        self.assertEqual(
            output.count("Download skipped."),
            3
        )

    def test_force_redownloads_only_active_archives(self):

        self.run_main()

        calls, output = self.run_main(
            force=True
        )

        self.assertEqual(
            len(calls),
            3
        )

        self.assertNotIn(
            "Download skipped.",
            output
        )

        self.assertFalse(
            (self.raw_dir / "TED2020.zip").exists()
        )

        self.assertFalse(
            (self.raw_dir / "KDE4.zip").exists()
        )

    def test_corrupted_active_archive_replaced(self):

        self.run_main()

        corrupted_path = (
            self.raw_dir / "CCMatrix.zip"
        )

        corrupted_path.write_bytes(
            b"invalid archive"
        )

        calls, output = self.run_main()

        self.assertEqual(
            len(calls),
            1
        )

        self.assertTrue(
            download_data.verify_archive(
                corrupted_path,
                self.config["corpora"]["CCMatrix"]["sha256"]
            )
        )

    def test_existing_inactive_archive_preserved(self):

        inactive_path = (
            self.raw_dir / "TED2020.zip"
        )

        original = b"existing inactive archive"

        inactive_path.write_bytes(original)

        calls, output = self.run_main()

        self.assertEqual(
            len(calls),
            3
        )

        self.assertEqual(
            inactive_path.read_bytes(),
            original
        )

    def test_legacy_acquisition_downloads_all_corpora(self):

        del self.config["active_corpora"]

        self.config_path.write_text(
            json.dumps(self.config),
            encoding="utf-8"
        )

        calls, output = self.run_main()

        self.assertEqual(
            len(calls),
            5
        )

        self.assertIn(
            "Verified corpora: 5/5",
            output
        )

    def test_invalid_configuration_prevents_download(self):

        self.config["active_corpora"]["training"].append(
            "UnknownCorpus"
        )

        self.config_path.write_text(
            json.dumps(self.config),
            encoding="utf-8"
        )

        with patch.object(
            download_data,
            "PROJECT_ROOT",
            self.root
        ), patch(
            "sys.argv",
            [
                "download_data.py",
                "--config",
                str(self.config_path)
            ]
        ), patch.object(
            download_data,
            "download_archive"
        ) as mocked_download:

            with self.assertRaises(ValueError):

                download_data.main()

            mocked_download.assert_not_called()

    def test_invalid_download_fails_final_verification(self):

        def invalid_download(
            url,
            output_path,
            expected_checksum
        ):

            output_path.write_bytes(
                b"invalid download"
            )

        with patch.object(
            download_data,
            "PROJECT_ROOT",
            self.root
        ), patch(
            "sys.argv",
            [
                "download_data.py",
                "--config",
                str(self.config_path)
            ]
        ), patch.object(
            download_data,
            "download_archive",
            side_effect=invalid_download
        ), redirect_stdout(io.StringIO()):

            with self.assertRaises(RuntimeError):

                download_data.main()


if __name__ == "__main__":

    unittest.main()
