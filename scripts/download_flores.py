"""Download, verify and load the FLORES-200 benchmark."""

import argparse
import hashlib
import json
import shutil
import tarfile

from itertools import zip_longest
from pathlib import Path

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG = (
    PROJECT_ROOT
    / "configs"
    / "persian_korean_config.json"
)

DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "flores"

ARCHIVE_FILENAME = "flores200_dataset.tar.gz"

EXPECTED_SPLIT_SIZES = {
    "dev": 997,
    "devtest": 1012
}


def calculate_sha256(path: Path) -> str:
    """Calculate the SHA-256 checksum of a file."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(65536),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def verify_archive(
    archive_path: Path,
    expected_sha256: str
) -> bool:
    """Verify archive existence, checksum and format."""

    if not archive_path.is_file():
        return False

    if calculate_sha256(archive_path) != expected_sha256:
        return False

    return tarfile.is_tarfile(archive_path)


def download_archive(
    url: str,
    destination: Path,
    expected_sha256: str
) -> None:
    """Download and verify the FLORES archive."""

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = destination.with_suffix(
        destination.suffix + ".part"
    )

    try:

        with requests.get(
            url,
            stream=True,
            timeout=(30, 120)
        ) as response:

            response.raise_for_status()

            with temporary_path.open("wb") as file:

                for chunk in response.iter_content(
                    chunk_size=65536
                ):

                    if chunk:
                        file.write(chunk)

        if not verify_archive(
            temporary_path,
            expected_sha256
        ):

            raise ValueError(
                "FLORES archive verification failed"
            )

        temporary_path.replace(destination)

    finally:

        temporary_path.unlink(missing_ok=True)


def extract_language_file(
    archive: tarfile.TarFile,
    language_code: str,
    split: str,
    output_directory: Path
) -> Path:
    """Extract only the requested language and split."""

    expected_filename = (
        f"{language_code}.{split}"
    )

    matches = [
        member
        for member in archive.getmembers()
        if member.isfile()
        and Path(member.name).name == expected_filename
    ]

    if len(matches) != 1:

        raise ValueError(
            f"Expected exactly one archive member "
            f"for {expected_filename}, found {len(matches)}"
        )

    destination = (
        output_directory
        / split
        / expected_filename
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = destination.with_suffix(
        destination.suffix + ".pending"
    )

    try:

        extracted_file = archive.extractfile(
            matches[0]
        )

        if extracted_file is None:

            raise ValueError(
                f"Cannot extract {expected_filename}"
            )

        with extracted_file as source, \
             temporary_path.open("wb") as target:

            shutil.copyfileobj(source, target)

        temporary_path.replace(destination)

    finally:

        temporary_path.unlink(missing_ok=True)

    return destination


def load_flores_split(
    flores_directory: Path,
    split: str,
    config: dict
) -> list[dict]:
    """Load aligned Persian-Korean FLORES sentence pairs."""

    if split not in EXPECTED_SPLIT_SIZES:

        raise ValueError(
            f"Unsupported FLORES split: {split}"
        )

    source_code = config[
        "languages"
    ]["source"]["nllb_code"]

    target_code = config[
        "languages"
    ]["target"]["nllb_code"]

    source_path = (
        Path(flores_directory)
        / split
        / f"{source_code}.{split}"
    )

    target_path = (
        Path(flores_directory)
        / split
        / f"{target_code}.{split}"
    )

    records = []

    with source_path.open(
        "r",
        encoding="utf-8",
        errors="strict"
    ) as source_file, target_path.open(
        "r",
        encoding="utf-8",
        errors="strict"
    ) as target_file:

        for pair_id, (source, target) in enumerate(
            zip_longest(source_file, target_file)
        ):

            if source is None or target is None:

                raise ValueError(
                    f"FLORES alignment mismatch "
                    f"in {split} at pair {pair_id}"
                )

            source = source.rstrip("\r\n")
            target = target.rstrip("\r\n")

            if not source.strip() or not target.strip():

                raise ValueError(
                    f"Empty FLORES pair at {pair_id}"
                )

            records.append({
                "sample_id": (
                    f"FLORES200_{split}_{pair_id:08d}"
                ),
                "source": source,
                "target": target,
                "corpus": "FLORES-200",
                "pair_id": pair_id,
                "benchmark_split": split
            })

    expected_count = EXPECTED_SPLIT_SIZES[split]

    if len(records) != expected_count:

        raise ValueError(
            f"Unexpected FLORES {split} size: "
            f"expected {expected_count}, "
            f"found {len(records)}"
        )

    return records


def prepare_flores(
    config: dict,
    output_directory: Path,
    force: bool = False,
    include_devtest: bool = False
) -> dict:
    """Acquire and validate the requested FLORES splits."""

    settings = config["external_benchmark"]

    output_directory = Path(output_directory)

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    archive_path = (
        output_directory / ARCHIVE_FILENAME
    )

    expected_sha256 = settings["sha256"]

    if force or not verify_archive(
        archive_path,
        expected_sha256
    ):

        print("Downloading FLORES-200...")

        download_archive(
            settings["download_url"],
            archive_path,
            expected_sha256
        )

    else:

        print("Verified existing FLORES archive.")

    language_codes = [
        config["languages"]["source"]["nllb_code"],
        config["languages"]["target"]["nllb_code"],
        config["languages"]["pivot"]["nllb_code"]
    ]

    splits = ["dev"]

    if include_devtest:
        splits.append("devtest")

    manifest = {
        "benchmark": "FLORES-200",
        "archive_filename": ARCHIVE_FILENAME,
        "archive_sha256": calculate_sha256(
            archive_path
        ),
        "archive_size_bytes": (
            archive_path.stat().st_size
        ),
        "download_url": settings["download_url"],
        "splits": {},
        "training_allowed": False
    }

    with tarfile.open(
        archive_path,
        mode="r:gz"
    ) as archive:

        for split in splits:

            split_manifest = {
                "files": {}
            }

            for language_code in language_codes:

                extracted_path = extract_language_file(
                    archive=archive,
                    language_code=language_code,
                    split=split,
                    output_directory=output_directory
                )

                with extracted_path.open(
                    "r",
                    encoding="utf-8",
                    errors="strict"
                ) as file:

                    lines = [
                        line.rstrip("\r\n")
                        for line in file
                    ]

                line_count = len(lines)

                if line_count != EXPECTED_SPLIT_SIZES[split]:

                    raise ValueError(
                        f"Unexpected line count in "
                        f"{extracted_path.name}"
                    )

                if any(not line.strip() for line in lines):

                    raise ValueError(
                        f"Empty sentence in "
                        f"{extracted_path.name}"
                    )

                split_manifest["files"][language_code] = {
                    "filename": extracted_path.name,
                    "records": line_count,
                    "sha256": calculate_sha256(
                        extracted_path
                    )
                }

            records = load_flores_split(
                output_directory,
                split,
                config
            )

            split_manifest["parallel_pairs"] = len(
                records
            )

            manifest["splits"][split] = split_manifest

            print(
                f"FLORES {split}: "
                f"{len(records):,} aligned pairs"
            )

    manifest_path = (
        output_directory / "flores_manifest.json"
    )

    temporary_path = manifest_path.with_suffix(
        ".json.pending"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            ensure_ascii=False,
            indent=2,
            sort_keys=True
        )

        file.write("\n")

    temporary_path.replace(manifest_path)

    return manifest


def main():

    parser = argparse.ArgumentParser(
        description="Acquire and verify FLORES-200."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT
    )

    parser.add_argument(
        "--force",
        action="store_true"
    )

    parser.add_argument(
        "--include-devtest",
        action="store_true",
        help=(
            "Extract devtest for automated leakage "
            "checks or final evaluation."
        )
    )

    args = parser.parse_args()

    with args.config.open(
        "r",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    manifest = prepare_flores(
        config=config,
        output_directory=args.output,
        force=args.force,
        include_devtest=args.include_devtest
    )

    print("\n--- FLORES Verification ---")

    print(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False
        )
    )

    print("\nFLORES acquisition completed.")


if __name__ == "__main__":
    main()