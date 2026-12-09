"""Memory-efficient exact and normalized pair deduplication."""

import hashlib
import sqlite3

from pathlib import Path
from typing import Iterable, Iterator


def text_fingerprint(text: str) -> bytes:
    """Generate a deterministic 128-bit text fingerprint."""

    return hashlib.blake2b(
        text.encode("utf-8"),
        digest_size=16
    ).digest()


def pair_fingerprint(
    source: str,
    target: str
) -> bytes:
    """Generate an unambiguous fingerprint for a sentence pair."""

    source_bytes = source.encode("utf-8")
    target_bytes = target.encode("utf-8")

    payload = (
        len(source_bytes).to_bytes(8, "big")
        + source_bytes
        + target_bytes
    )

    return hashlib.blake2b(
        payload,
        digest_size=16
    ).digest()


class DeduplicationIndex:
    """Disk-backed index for normalized sentence pairs."""

    def __init__(
        self,
        database_path: Path,
        reset: bool = True,
        commit_interval: int = 10000
    ):

        self.database_path = Path(database_path)

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if commit_interval < 1:
            raise ValueError(
                "commit_interval must be positive"
            )

        self.connection = sqlite3.connect(
            self.database_path
        )

        self.connection.execute(
            "PRAGMA journal_mode=WAL"
        )

        self.connection.execute(
            "PRAGMA synchronous=NORMAL"
        )

        self.connection.execute(
            "PRAGMA temp_store=MEMORY"
        )

        self.commit_interval = commit_interval
        self.pending_operations = 0

        self.statistics = {
            "processed_pairs": 0,
            "unique_pairs": 0,
            "duplicate_pairs": 0,
            "within_corpus_duplicates": 0,
            "cross_corpus_duplicates": 0
        }

        if reset:
            self.connection.execute(
                "DROP TABLE IF EXISTS sentence_pairs"
            )

        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS sentence_pairs (
                pair_hash BLOB PRIMARY KEY,
                corpus TEXT NOT NULL,
                sample_id TEXT NOT NULL
            ) WITHOUT ROWID
        """)

        self.connection.commit()

    def register(self, record: dict) -> dict:
        """Register a pair and identify previous occurrences."""

        source = record["source_normalized"]
        target = record["target_normalized"]

        fingerprint = pair_fingerprint(
            source,
            target
        )

        self.statistics["processed_pairs"] += 1

        existing = self.connection.execute(
            """
            SELECT corpus, sample_id
            FROM sentence_pairs
            WHERE pair_hash = ?
            """,
            (fingerprint,)
        ).fetchone()

        if existing is not None:

            original_corpus, original_sample_id = existing

            duplicate_type = (
                "within_corpus"
                if original_corpus == record["corpus"]
                else "cross_corpus"
            )

            self.statistics["duplicate_pairs"] += 1

            if duplicate_type == "within_corpus":
                self.statistics[
                    "within_corpus_duplicates"
                ] += 1
            else:
                self.statistics[
                    "cross_corpus_duplicates"
                ] += 1

            return {
                **record,
                "is_duplicate": True,
                "duplicate_type": duplicate_type,
                "duplicate_of": original_sample_id,
                "duplicate_original_corpus": original_corpus,
                "normalized_pair_hash": fingerprint.hex()
            }

        self.connection.execute(
            """
            INSERT INTO sentence_pairs (
                pair_hash,
                corpus,
                sample_id
            )
            VALUES (?, ?, ?)
            """,
            (
                fingerprint,
                record["corpus"],
                record["sample_id"]
            )
        )

        self.statistics["unique_pairs"] += 1
        self.pending_operations += 1

        if self.pending_operations >= self.commit_interval:
            self.flush()

        return {
            **record,
            "is_duplicate": False,
            "duplicate_type": None,
            "duplicate_of": None,
            "duplicate_original_corpus": None,
            "normalized_pair_hash": fingerprint.hex()
        }

    def flush(self) -> None:
        """Commit pending database operations."""

        self.connection.commit()
        self.pending_operations = 0

    def get_statistics(self) -> dict:
        """Return deduplication statistics for the current run."""

        return dict(self.statistics)

    def close(self, commit: bool = True) -> None:
        """Finalize database operations and close the connection."""

        try:
            if commit:
                self.flush()
            else:
                self.connection.rollback()
        finally:
            self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):

        self.close(commit=exc_type is None)

        return False


def deduplicate_records(
    records: Iterable[dict],
    index: DeduplicationIndex,
    keep_duplicates: bool = False
) -> Iterator[dict]:
    """Stream structurally eligible records through deduplication."""

    for record in records:

        if not record["structurally_eligible"]:
            continue

        assessed = index.register(record)

        if assessed["is_duplicate"] and not keep_duplicates:
            continue

        yield assessed

    index.flush()