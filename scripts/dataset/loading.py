"""Memory-efficient loading of OPUS parallel corpora."""

from pathlib import Path
from itertools import zip_longest
from typing import Iterator
import zipfile


def find_language_member(
    archive: zipfile.ZipFile,
    language_code: str
) -> str:
    """Identify the archive member for a specific language."""

    matches = [
        name
        for name in archive.namelist()
        if not name.endswith("/")
        and name.endswith(f".{language_code}")
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one member for "
            f"'{language_code}', found {matches}"
        )

    return matches[0]


def stream_parallel_corpus(
    archive_path: Path,
    corpus_name: str,
    corpus_version: str,
    source_language: str = "fa",
    target_language: str = "ko",
    expected_pairs: int | None = None
) -> Iterator[dict]:
    """Stream aligned sentence pairs from an OPUS ZIP archive."""

    archive_path = Path(archive_path)

    if not archive_path.is_file():
        raise FileNotFoundError(
            f"Archive not found: {archive_path}"
        )

    if not zipfile.is_zipfile(archive_path):
        raise ValueError(
            f"Invalid ZIP archive: {archive_path}"
        )

    pair_count = 0

    with zipfile.ZipFile(archive_path, "r") as archive:

        source_member = find_language_member(
            archive,
            source_language
        )

        target_member = find_language_member(
            archive,
            target_language
        )

        with archive.open(source_member) as source_file, \
             archive.open(target_member) as target_file:

            for pair_id, (source_line, target_line) in enumerate(
                zip_longest(source_file, target_file)
            ):

                if source_line is None or target_line is None:
                    raise ValueError(
                        f"Alignment mismatch in {corpus_name} "
                        f"at pair {pair_id}"
                    )

                source = source_line.decode(
                    "utf-8",
                    errors="strict"
                ).rstrip("\r\n")

                target = target_line.decode(
                    "utf-8",
                    errors="strict"
                ).rstrip("\r\n")

                pair_count += 1

                yield {
                    "sample_id": (
                        f"{corpus_name}_"
                        f"{corpus_version}_"
                        f"{pair_id:08d}"
                    ),
                    "source": source,
                    "target": target,
                    "corpus": corpus_name,
                    "pair_id": pair_id
                }

    if expected_pairs is not None:
        if pair_count != expected_pairs:
            raise ValueError(
                f"Unexpected pair count in {corpus_name}: "
                f"expected {expected_pairs:,}, "
                f"found {pair_count:,}"
            )


def stream_configured_corpus(
    raw_directory: Path,
    corpus_name: str,
    config: dict
) -> Iterator[dict]:
    """Load a corpus using the project configuration."""

    if corpus_name not in config["corpora"]:
        raise KeyError(
            f"Unknown corpus: {corpus_name}"
        )

    corpus_config = config["corpora"][corpus_name]

    archive_path = (
        Path(raw_directory)
        / corpus_config["archive_filename"]
    )

    yield from stream_parallel_corpus(
        archive_path=archive_path,
        corpus_name=corpus_name,
        corpus_version=str(corpus_config["version"]),
        source_language=config["languages"]["source"]["iso_code"],
        target_language=config["languages"]["target"]["iso_code"],
        expected_pairs=corpus_config["expected_raw_pairs"]
    )