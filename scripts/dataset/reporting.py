"""Dataset reporting, export and reproducibility utilities."""

import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import sys

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch


def calculate_sha256(path: Path) -> str:
    """Calculate a file's SHA-256 checksum."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(65536),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def make_json_safe(value):
    """Convert values into JSON-compatible representations."""

    if isinstance(value, dict):

        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, np.generic):

        return make_json_safe(value.item())

    if isinstance(value, float):

        return value if math.isfinite(value) else None

    if isinstance(value, Path):

        return str(value)

    return value


def write_json(path: Path, payload: dict) -> None:
    """Write a JSON report using atomic replacement."""

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(
        path.suffix + ".pending"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            make_json_safe(payload),
            file,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False
        )

        file.write("\n")

    temporary_path.replace(path)


class PipelineStatistics:
    """Track aggregate filtering statistics by corpus."""

    def __init__(self):

        self.stage_counts = {}
        self.rejection_counts = {}
        self.warning_counts = {}

    def record_stage(
        self,
        corpus: str,
        stage: str,
        count: int = 1
    ) -> None:

        self.stage_counts.setdefault(
            corpus,
            Counter()
        )[stage] += count

    def record_rejection(
        self,
        corpus: str,
        reasons: Iterable[str]
    ) -> None:

        self.rejection_counts.setdefault(
            corpus,
            Counter()
        ).update(reasons)

    def record_warnings(
        self,
        corpus: str,
        warnings: Iterable[str]
    ) -> None:

        self.warning_counts.setdefault(
            corpus,
            Counter()
        ).update(warnings)

    def get_summary(self) -> dict:

        corpora = sorted(
            set(self.stage_counts)
            | set(self.rejection_counts)
            | set(self.warning_counts)
        )

        return {
            corpus: {
                "stage_counts": dict(
                    self.stage_counts.get(corpus, {})
                ),
                "rejection_reasons": dict(
                    self.rejection_counts.get(corpus, {})
                ),
                "quality_warnings": dict(
                    self.warning_counts.get(corpus, {})
                )
            }
            for corpus in corpora
        }


def summarize_semantic_scores(
    records: Iterable[dict],
    thresholds: list[float]
) -> dict:
    """Summarize semantic quality without exporting sentence text."""

    corpus_scores = {}

    for record in records:

        if "semantic_similarity" not in record:
            continue

        corpus_scores.setdefault(
            record["corpus"],
            []
        ).append(
            record["semantic_similarity"]
        )

    summary = {}

    for corpus, scores in sorted(
        corpus_scores.items()
    ):

        values = np.asarray(
            scores,
            dtype=np.float64
        )

        if not np.isfinite(values).all():

            raise ValueError(
                f"Invalid semantic scores in {corpus}"
            )

        summary[corpus] = {
            "scored_pairs": len(values),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "standard_deviation": float(
                np.std(values)
            ),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
            "percentile_5": float(
                np.percentile(values, 5)
            ),
            "percentile_25": float(
                np.percentile(values, 25)
            ),
            "percentile_75": float(
                np.percentile(values, 75)
            ),
            "percentile_95": float(
                np.percentile(values, 95)
            ),
            "threshold_retention": {
                str(threshold): {
                    "retained_pairs": int(
                        np.sum(values >= threshold)
                    ),
                    "retention_percentage": float(
                        np.mean(values >= threshold)
                        * 100
                    )
                }
                for threshold in thresholds
            }
        }

    return summary


def export_dataset(
    records: Iterable[dict],
    output_path: Path,
    config: dict
) -> dict:
    """Export a dataset and return its integrity manifest."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    settings = config["export"]

    columns = settings["columns"]

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".pending"
    )

    row_count = 0
    corpus_counts = Counter()

    try:

        with temporary_path.open(
            "w",
            encoding=settings.get(
                "encoding",
                "utf-8"
            ),
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=columns,
                extrasaction="ignore",
                lineterminator=settings.get(
                    "line_terminator",
                    "\n"
                )
            )

            writer.writeheader()

            for record in records:

                missing_columns = [
                    column
                    for column in columns
                    if column not in record
                ]

                if missing_columns:

                    raise KeyError(
                        f"Missing export columns: "
                        f"{missing_columns}"
                    )

                writer.writerow(record)

                row_count += 1

                corpus_counts[
                    record["corpus"]
                ] += 1

        if row_count == 0:

            raise ValueError(
                f"Refusing to export empty dataset: "
                f"{output_path.name}"
            )

        checksum = calculate_sha256(
            temporary_path
        )

        temporary_path.replace(output_path)

    except Exception:

        temporary_path.unlink(
            missing_ok=True
        )

        raise

    return {
        "filename": output_path.name,
        "records": row_count,
        "size_bytes": output_path.stat().st_size,
        "sha256": checksum,
        "columns": columns,
        "corpus_distribution": dict(
            corpus_counts
        )
    }


def export_dataset_collection(
    datasets: dict[str, list[dict]],
    output_directory: Path,
    config: dict
) -> dict:
    """Export named datasets and construct a manifest."""

    output_directory = Path(output_directory)

    manifest = {
        "dataset_version": config["dataset_version"],
        "random_seed": config["random_seed"],
        "languages": config["languages"],
        "datasets": {}
    }

    for name, records in sorted(
        datasets.items()
    ):

        if (
            not name
            or Path(name).name != name
            or name in {".", ".."}
        ):

            raise ValueError(
                f"Invalid dataset name: {name}"
            )

        manifest["datasets"][name] = export_dataset(
            records=records,
            output_path=(
                output_directory / f"{name}.csv"
            ),
            config=config
        )

    write_json(
        output_directory / "dataset_manifest.json",
        manifest
    )

    return manifest


def verify_dataset_manifest(
    manifest: dict,
    dataset_directory: Path
) -> dict:
    """Verify exported dataset files against their manifest."""

    dataset_directory = Path(dataset_directory)

    verification = {}

    expected_files = {
        information["filename"]
        for information in manifest["datasets"].values()
    }

    actual_files = {
        path.name
        for path in dataset_directory.glob("*.csv")
        if path.is_file()
    }

    unexpected_files = actual_files - expected_files

    if unexpected_files:
        raise AssertionError(
            f"Unexpected dataset files: {sorted(unexpected_files)}"
        )

    for name, information in manifest[
        "datasets"
    ].items():

        path = (
            dataset_directory
            / information["filename"]
        )

        if not path.is_file():

            raise FileNotFoundError(path)

        actual_checksum = calculate_sha256(path)

        with path.open(
            "r",
            encoding="utf-8",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            actual_columns = reader.fieldnames

            actual_rows = sum(
                1 for _ in reader
            )

        checks = {
            "checksum_matches": (
                actual_checksum
                == information["sha256"]
            ),
            "row_count_matches": (
                actual_rows
                == information["records"]
            ),
            "columns_match": (
                actual_columns
                == information["columns"]
            ),
            "file_size_matches": (
                path.stat().st_size
                == information["size_bytes"]
            )
        }

        verification[name] = checks

        if not all(checks.values()):

            raise AssertionError(
                f"Dataset verification failed: "
                f"{name}: {checks}"
            )

    return {
        "verification_passed": True,
        "verified_datasets": len(verification),
        "details": verification
    }


def capture_environment() -> dict:
    """Record software and hardware used during execution."""

    packages = [
        "transformers",
        "sentencepiece",
        "accelerate",
        "datasets",
        "sentence-transformers",
        "sacrebleu",
        "pandas",
        "numpy",
        "scikit-learn",
        "scipy",
        "matplotlib",
        "seaborn",
        "requests",
        "tqdm",
        "huggingface-hub",
        "tokenizers",
        "safetensors"
    ]

    versions = {}

    for package in packages:

        try:

            versions[package] = (
                importlib.metadata.version(package)
            )

        except importlib.metadata.PackageNotFoundError:

            versions[package] = None

    cuda_available = torch.cuda.is_available()

    return {
        "captured_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "python_version": sys.version,
        "operating_system": platform.system(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "pytorch_version": str(torch.__version__),
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "gpu_count": (
            torch.cuda.device_count()
            if cuda_available else 0
        ),
        "gpus": [
            {
                "name": torch.cuda.get_device_name(index),
                "memory_gib": round(
                    torch.cuda.get_device_properties(
                        index
                    ).total_memory / (1024 ** 3),
                    2
                )
            }
            for index in range(
                torch.cuda.device_count()
            )
        ] if cuda_available else [],
        "packages": versions
    }


def plot_semantic_distributions(
    records: Iterable[dict],
    output_path: Path,
    threshold: float = 0.70
) -> None:
    """Plot semantic score distributions by corpus."""

    corpus_scores = {}

    for record in records:

        if "semantic_similarity" in record:

            corpus_scores.setdefault(
                record["corpus"],
                []
            ).append(
                record["semantic_similarity"]
            )

    if not corpus_scores:
        return

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bins = np.linspace(
        -1.0,
        1.0,
        81
    )

    for corpus, scores in sorted(
        corpus_scores.items()
    ):

        ax.hist(
            scores,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.8,
            label=f"{corpus} (n={len(scores):,})"
        )

    ax.axvline(
        threshold,
        linestyle="--",
        label=f"Threshold = {threshold:.2f}"
    )

    ax.set_xlabel("LaBSE cosine similarity")
    ax.set_ylabel("Probability density")
    ax.set_title("Corpus semantic quality distributions")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_filtering_funnel(
    stage_counts: dict[str, int],
    output_path: Path
) -> None:
    """Visualize sequential dataset preparation stages."""

    if not stage_counts:
        return

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    labels = list(stage_counts.keys())
    values = list(stage_counts.values())

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars = ax.barh(
        labels,
        values
    )

    ax.invert_yaxis()

    ax.bar_label(
        bars,
        labels=[
            f"{value:,}"
            for value in values
        ],
        padding=4
    )

    ax.set_xlabel("Sentence pairs")
    ax.set_title("Dataset preparation funnel")

    ax.set_xlim(
        0,
        max(values) * 1.18
        if max(values) > 0 else 1
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)