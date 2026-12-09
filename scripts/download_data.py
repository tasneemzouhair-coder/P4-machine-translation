"""Download and verify the configured OPUS parallel corpora."""

import argparse
import hashlib
import json
import zipfile

from pathlib import Path

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def calculate_sha256(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(65536),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def verify_archive(path, expected_checksum):

    if not path.is_file():
        return False

    if calculate_sha256(path) != expected_checksum:
        return False

    if not zipfile.is_zipfile(path):
        return False

    with zipfile.ZipFile(path, "r") as archive:

        if archive.testzip() is not None:
            return False

    return True


def download_archive(url, output_path, expected_checksum):

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".part"
    )

    try:

        with requests.get(
            url,
            stream=True,
            timeout=(30, 120)
        ) as response:

            response.raise_for_status()

            with open(temporary_path, "wb") as f:

                for chunk in response.iter_content(
                    chunk_size=65536
                ):

                    if chunk:
                        f.write(chunk)

        if not verify_archive(
            temporary_path,
            expected_checksum
        ):

            raise RuntimeError(
                f"Downloaded archive failed verification: "
                f"{output_path.name}"
            )

        temporary_path.replace(output_path)

    finally:

        if temporary_path.exists():
            temporary_path.unlink()



def select_corpora(config):
    """Select active corpora while preserving configuration order.

    Configurations without active_corpora retain the legacy
    behavior of selecting all configured corpora.
    """

    corpora = config.get("corpora")

    if not isinstance(corpora, dict) or not corpora:
        raise ValueError(
            "Configuration must contain a non-empty corpora mapping."
        )

    if "active_corpora" not in config:
        return dict(corpora)

    active = config["active_corpora"]

    if not isinstance(active, dict):
        raise ValueError(
            "active_corpora must be a mapping."
        )

    training = active.get("training")
    cross_domain = active.get("cross_domain_evaluation")
    excluded = active.get("excluded", [])

    if (
        not isinstance(training, list)
        or not training
        or any(
            not isinstance(name, str) or not name.strip()
            for name in training
        )
    ):
        raise ValueError(
            "Active training corpora must be a non-empty list of names."
        )

    if (
        not isinstance(cross_domain, str)
        or not cross_domain.strip()
    ):
        raise ValueError(
            "A valid cross-domain evaluation corpus is required."
        )

    if (
        not isinstance(excluded, list)
        or any(
            not isinstance(name, str) or not name.strip()
            for name in excluded
        )
    ):
        raise ValueError(
            "Excluded corpora must be a list of corpus names."
        )

    if len(training) != len(set(training)):
        raise ValueError(
            "Duplicate active training corpus declarations."
        )

    if len(excluded) != len(set(excluded)):
        raise ValueError(
            "Duplicate excluded corpus declarations."
        )

    if cross_domain in training:
        raise ValueError(
            "Cross-domain evaluation corpus cannot also be "
            "an active training corpus."
        )

    active_names = set(training) | {cross_domain}
    excluded_names = set(excluded)

    conflicts = active_names & excluded_names

    if conflicts:
        raise ValueError(
            f"Corpora cannot be both active and excluded: "
            f"{sorted(conflicts)}"
        )

    missing = (
        active_names | excluded_names
    ) - set(corpora)

    if missing:
        raise ValueError(
            f"Declared corpora missing from configuration: "
            f"{sorted(missing)}"
        )

    return {
        name: info
        for name, info in corpora.items()
        if name in active_names
    }


def main():

    parser = argparse.ArgumentParser(
        description="Download and verify OPUS corpora."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "persian_korean_config.json"
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Download archives again even if valid copies exist."
    )

    args = parser.parse_args()

    with open(
        args.config,
        "r",
        encoding="utf-8"
    ) as f:

        config = json.load(f)

    selected_corpora = select_corpora(config)

    skipped_corpora = [
        name
        for name in config["corpora"]
        if name not in selected_corpora
    ]

    raw_dir = PROJECT_ROOT / "data/raw"

    raw_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("--- OPUS Dataset Acquisition ---\n")

    verified = 0

    print("Selected corpora:", ", ".join(selected_corpora))

    if skipped_corpora:
        print("Inactive corpora skipped:", ", ".join(skipped_corpora))

    print()

    for name, info in selected_corpora.items():

        output_path = raw_dir / info["archive_filename"]

        expected_checksum = info["sha256"]

        print(f"Corpus: {name}")
        print(f"Version: {info['version']}")
        print(f"Archive: {output_path.name}")

        if (
            not args.force
            and verify_archive(
                output_path,
                expected_checksum
            )
        ):

            print("Existing archive: VALID")
            print("Download skipped.")

        else:

            print("Downloading archive...")

            download_archive(
                info["download_url"],
                output_path,
                expected_checksum
            )

            print("Download completed.")

        if not verify_archive(
            output_path,
            expected_checksum
        ):

            raise RuntimeError(
                f"Final verification failed for {name}"
            )

        print(
            f"File size: "
            f"{output_path.stat().st_size / 1024:.2f} KB"
        )

        print(
            "SHA-256:",
            calculate_sha256(output_path)
        )

        print("ZIP integrity: PASSED")
        print("Archive verification: PASSED")
        print("-" * 65)

        verified += 1

    print(
        f"\nVerified corpora: "
        f"{verified}/{len(selected_corpora)}"
    )

    print("Dataset acquisition: PASSED")


if __name__ == "__main__":
    main()
