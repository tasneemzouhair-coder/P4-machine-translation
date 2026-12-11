"""Batched semantic quality assessment using LaBSE."""

import hashlib
import json
import time

from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch

from transformers import AutoModel, AutoTokenizer


def atomic_write_json(path: Path, payload: dict) -> None:
    """Write a JSON checkpoint using atomic replacement."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(
        path.suffix + ".pending"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

    temporary_path.replace(path)


def chunk_records(
    records: Iterable[dict],
    chunk_size: int
) -> Iterator[list]:

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    chunk = []

    for record in records:

        chunk.append(record)

        if len(chunk) >= chunk_size:

            yield chunk
            chunk = []

    if chunk:
        yield chunk


def calculate_chunk_fingerprint(
    records: list[dict]
) -> str:
    """Fingerprint ordered sample IDs and sentence contents."""

    digest = hashlib.sha256()

    for record in records:

        payload = json.dumps(
            [
                record["sample_id"],
                record["source"],
                record["target"]
            ],
            ensure_ascii=False,
            separators=(",", ":")
        ).encode("utf-8")

        digest.update(
            len(payload).to_bytes(8, "big")
        )

        digest.update(payload)

    return digest.hexdigest()




def validate_cached_scores(scores, records, max_sequence_length):
    """Validate cached score structure and numerical integrity."""

    if not isinstance(scores, list):
        return False

    if len(scores) != len(records):
        return False

    required_fields = {
        "sample_id",
        "semantic_similarity",
        "source_semantic_token_length",
        "target_semantic_token_length",
        "potentially_truncated"
    }

    for score, record in zip(scores, records):

        if not isinstance(score, dict):
            return False

        if not required_fields.issubset(score):
            return False

        if score["sample_id"] != record["sample_id"]:
            return False

        similarity = score["semantic_similarity"]

        if isinstance(similarity, bool):
            return False

        if not isinstance(similarity, (int, float)):
            return False

        if not np.isfinite(similarity):
            return False

        if not -1.0 <= similarity <= 1.0:
            return False

        source_length = score["source_semantic_token_length"]
        target_length = score["target_semantic_token_length"]

        for length in [source_length, target_length]:

            if type(length) is not int or length < 1:
                return False

        expected_truncation = (
            source_length > max_sequence_length
            or target_length > max_sequence_length
        )

        if type(score["potentially_truncated"]) is not bool:
            return False

        if score["potentially_truncated"] != expected_truncation:
            return False

    return True


class SemanticScorer:
    """Configuration-driven LaBSE semantic scorer."""

    def __init__(
        self,
        config: dict,
        device: str | None = None
    ):

        self.settings = config["semantic_filtering"]

        self.model_id = self.settings["model_id"]
        self.revision = self.settings["revision"]

        self.device = device or (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.max_sequence_length = int(
            self.settings["max_sequence_length"]
        )

        self.batch_size = int(
            self.settings[
                "batch_size_gpu"
                if self.device.startswith("cuda")
                else "batch_size_cpu"
            ]
        )

        self.threshold = float(
            self.settings["primary_threshold"]
        )

        self.reject_truncated_pairs = self.settings.get(
            "reject_truncated_pairs",
            True
        )

        start_time = time.perf_counter()

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            revision=self.revision
        )

        self.model = AutoModel.from_pretrained(
            self.model_id,
            revision=self.revision
        )
        self.model = self.model.to(self.device)
        self.model.max_seq_length = self.max_sequence_length
        self.model.eval()
        self.pooling_mode = "cls_pooler_l2norm"

        self.model_loading_seconds = (
            time.perf_counter() - start_time
        )

    def get_metadata(self) -> dict:
        """Return semantic scoring configuration."""

        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "device": self.device,
            "batch_size": self.batch_size,
            "max_sequence_length": self.max_sequence_length,
            "normalize_embeddings": True,
            "similarity_metric": "cosine",
            "torch_version": str(torch.__version__),
            "pooling_mode": self.pooling_mode,
            "transformers_version": __import__("transformers").__version__,
            "gpu_name": (
                torch.cuda.get_device_name(self.device)
                if self.device.startswith("cuda") and torch.cuda.is_available()
                else None
            )
        }

    def calculate_token_lengths(
        self,
        sentences: list[str]
    ) -> list[int]:
        """Measure token lengths before truncation."""

        lengths = []

        for start in range(
            0,
            len(sentences),
            self.batch_size
        ):

            batch = sentences[
                start:start + self.batch_size
            ]

            encoded = self.tokenizer(
                batch,
                add_special_tokens=True,
                truncation=False,
                padding=False,
                return_attention_mask=False,
                verbose=False
            )

            lengths.extend(
                len(token_ids)
                for token_ids in encoded["input_ids"]
            )

        return lengths


    def _encode_sentences(self, sentences: list[str]) -> np.ndarray:
        """Encode sentences using LaBSE: pooler_output (dense+tanh) then L2-normalize."""
        all_embeddings = []
        for start in range(0, len(sentences), self.batch_size):
            batch = sentences[start:start + self.batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_sequence_length,
                return_tensors="pt"
            )
            input_ids = encoded["input_ids"].to(self.device)
            attention_mask = encoded["attention_mask"].to(self.device)
            token_type_ids = encoded.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(self.device)
            with torch.inference_mode():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids
                )
            pooled = outputs.pooler_output
            normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
            all_embeddings.append(normalized.cpu().numpy())
        return np.vstack(all_embeddings) if all_embeddings else np.empty((0, 768))

    def score_chunk(
        self,
        records: list[dict]
    ) -> list[dict]:
        """Calculate semantic scores for a bounded chunk."""

        if not records:
            return []

        source_sentences = [
            record["source"]
            for record in records
        ]

        target_sentences = [
            record["target"]
            for record in records
        ]

        # Avoid encoding repeated sentences within a chunk.

        unique_sentences = list(
            dict.fromkeys(
                source_sentences + target_sentences
            )
        )

        sentence_to_index = {
            sentence: index
            for index, sentence in enumerate(
                unique_sentences
            )
        }

        token_lengths = self.calculate_token_lengths(
            unique_sentences
        )

        embeddings = self._encode_sentences(unique_sentences)

        source_indices = [
            sentence_to_index[sentence]
            for sentence in source_sentences
        ]

        target_indices = [
            sentence_to_index[sentence]
            for sentence in target_sentences
        ]

        similarities = np.einsum(
            "ij,ij->i",
            embeddings[source_indices],
            embeddings[target_indices]
        )

        if not np.isfinite(similarities).all():

            raise ValueError(
                "Non-finite semantic similarity detected"
            )

        similarities = np.clip(
            similarities,
            -1.0,
            1.0
        )

        results = []

        for index, record in enumerate(records):

            source_length = token_lengths[
                source_indices[index]
            ]

            target_length = token_lengths[
                target_indices[index]
            ]

            potentially_truncated = (
                source_length > self.max_sequence_length
                or target_length > self.max_sequence_length
            )

            results.append({
                "sample_id": record["sample_id"],
                "semantic_similarity": float(
                    similarities[index]
                ),
                "source_semantic_token_length": source_length,
                "target_semantic_token_length": target_length,
                "potentially_truncated": potentially_truncated
            })

        return results

    def apply_threshold(
        self,
        record: dict,
        score: dict
    ) -> dict:
        """Apply current eligibility rules to stored scores."""

        rejection_reasons = []

        if score["semantic_similarity"] < self.threshold:

            rejection_reasons.append(
                "low_semantic_similarity"
            )

        if (
            self.reject_truncated_pairs
            and score["potentially_truncated"]
        ):

            rejection_reasons.append(
                "semantic_tokenizer_truncation"
            )

        return {
            **record,
            **score,
            "semantic_eligible": not rejection_reasons,
            "semantic_rejection_reasons": rejection_reasons
        }

    def score_records(
        self,
        records: Iterable[dict],
        checkpoint_directory: Path,
        run_name: str
    ) -> Iterator[dict]:
        """Score records with validated chunk checkpoints."""

        checkpoint_directory = (
            Path(checkpoint_directory) / run_name
        )

        checkpoint_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        chunk_size = int(
            self.settings["processing_chunk_size"]
        )

        use_checkpoints = self.settings.get(
            "checkpointing",
            True
        )

        metadata = self.get_metadata()

        for chunk_id, chunk in enumerate(
            chunk_records(records, chunk_size)
        ):

            fingerprint = calculate_chunk_fingerprint(
                chunk
            )

            checkpoint_path = (
                checkpoint_directory
                / f"chunk_{chunk_id:06d}.json"
            )

            cached_scores = None

            if use_checkpoints and checkpoint_path.exists():

                try:

                    with checkpoint_path.open(
                        "r",
                        encoding="utf-8"
                    ) as file:

                        checkpoint = json.load(file)

                    expected_ids = [
                        record["sample_id"]
                        for record in chunk
                    ]

                    cached_ids = [
                        score["sample_id"]
                        for score in checkpoint["scores"]
                    ]

                    if (
                        checkpoint["fingerprint"] == fingerprint
                        and checkpoint["metadata"] == metadata
                        and cached_ids == expected_ids
                        and validate_cached_scores(
                            checkpoint["scores"],
                            chunk,
                            self.max_sequence_length
                        )
                    ):

                        cached_scores = checkpoint["scores"]

                except (
                    OSError,
                    ValueError,
                    KeyError,
                    TypeError,
                    AttributeError,
                    OverflowError
                ):

                    cached_scores = None

            if cached_scores is not None:

                scores = cached_scores

                print(
                    f"{run_name} | Chunk {chunk_id}: "
                    f"restored {len(scores):,} scores"
                )

            else:

                start_time = time.perf_counter()

                scores = self.score_chunk(chunk)

                elapsed_seconds = (
                    time.perf_counter() - start_time
                )

                if use_checkpoints:

                    atomic_write_json(
                        checkpoint_path,
                        {
                            "fingerprint": fingerprint,
                            "metadata": metadata,
                            "chunk_id": chunk_id,
                            "elapsed_seconds": elapsed_seconds,
                            "scores": scores
                        }
                    )

                print(
                    f"{run_name} | Chunk {chunk_id}: "
                    f"scored {len(scores):,} pairs "
                    f"in {elapsed_seconds:.2f}s"
                )

            for record, score in zip(chunk, scores):

                yield self.apply_threshold(
                    record,
                    score
                )