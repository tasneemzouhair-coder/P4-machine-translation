"""Persian-Korean dataset preparation pipeline."""

import argparse
import sys
import os

# Cross-platform file locking
LOCK_EX = 1
LOCK_NB = 2
LOCK_UN = 8
if sys.platform == 'win32':
    import msvcrt

    def flock(fileno, flags):
        # Match the small subset of fcntl flags used by execution_lock.
        os.lseek(fileno, 0, os.SEEK_SET)
        if flags & LOCK_UN:
            msvcrt.locking(fileno, msvcrt.LK_UNLCK, 1)
        elif flags & LOCK_NB:
            try:
                msvcrt.locking(fileno, msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise BlockingIOError(error.errno, error.strerror) from error
        else:
            msvcrt.locking(fileno, msvcrt.LK_LOCK, 1)
else:
    import fcntl
    def flock(fileno, flags):
        native_flags = 0
        if flags & LOCK_EX:
            native_flags |= fcntl.LOCK_EX
        if flags & LOCK_NB:
            native_flags |= fcntl.LOCK_NB
        if flags & LOCK_UN:
            native_flags |= fcntl.LOCK_UN
        fcntl.flock(fileno, native_flags)
import shutil

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import random
import time

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from dataset.loading import stream_configured_corpus
from dataset.normalization import normalize_pair
from dataset.structural_filtering import assess_pair
from dataset.deduplication import DeduplicationIndex
from dataset.semantic_filtering import SemanticScorer
from dataset.leakage_prevention import EvaluationLeakageIndex

from dataset.splitting import (
    create_group_splits,
    create_matched_training_subsets,
    summarize_splits,
    verify_splits
)

from dataset.reporting import (
    PipelineStatistics,
    calculate_sha256,
    write_json,
    capture_environment,
    summarize_semantic_scores,
    export_dataset_collection,
    verify_dataset_manifest,
    plot_semantic_distributions,
    plot_filtering_funnel
)

from download_flores import (
    prepare_flores,
    load_flores_split
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG = (
    PROJECT_ROOT
    / "configs"
    / "persian_korean_config.json"
)



def initialize_seeds(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def corpus_seed(seed, corpus):

    payload = f"{seed}:{corpus}".encode("utf-8")

    return int.from_bytes(
        hashlib.sha256(payload).digest()[:8],
        "big"
    )


def reservoir_sample(records, size, seed):
    """Uniform deterministic sampling from a stream."""

    if size <= 0:
        raise ValueError("Sample size must be positive")

    rng = random.Random(seed)

    reservoir = []
    population = 0

    for record in records:

        population += 1

        if len(reservoir) < size:

            reservoir.append(record)

        else:

            position = rng.randrange(population)

            if position < size:
                reservoir[position] = record

    reservoir.sort(
        key=lambda record: record["sample_id"]
    )

    return reservoir, population


def verify_raw_archives(raw_directory, config):

    manifest = {}

    required_corpora = [
        *config["active_corpora"]["training"],
        config["active_corpora"]["cross_domain_evaluation"]
    ]

    excluded = set(config["active_corpora"]["excluded"])

    if excluded.intersection(required_corpora):
        raise ValueError(
            "Excluded corpus selected for processing"
        )

    for corpus in required_corpora:

        settings = config["corpora"][corpus]

        path = (
            raw_directory
            / settings["archive_filename"]
        )

        if not path.is_file():
            raise FileNotFoundError(path)

        actual_checksum = calculate_sha256(path)

        if actual_checksum != settings["sha256"]:

            raise ValueError(
                f"Archive checksum mismatch: {corpus}"
            )

        manifest[corpus] = {
            "filename": path.name,
            "sha256": actual_checksum,
            "size_bytes": path.stat().st_size,
            "expected_pairs": settings["expected_raw_pairs"]
        }

        print(f"Verified archive: {corpus}")

    return manifest


def build_protected_index(
    raw_directory,
    flores_directory,
    config
):

    index = EvaluationLeakageIndex(config)

    cross_domain_corpus = config[
        "active_corpora"
    ]["cross_domain_evaluation"]

    print(
        f"Indexing complete {cross_domain_corpus} corpus..."
    )

    index.add_records(
        stream_configured_corpus(
            raw_directory,
            cross_domain_corpus,
            config
        ),
        cross_domain_corpus
    )

    for split in ["dev", "devtest"]:

        records = load_flores_split(
            flores_directory,
            split,
            config
        )

        index.add_records(
            records,
            f"FLORES-{split}"
        )

    return index


def eligible_training_stream(
    raw_directory,
    corpus,
    config,
    deduplication_index,
    leakage_index,
    statistics
):

    records = stream_configured_corpus(
        raw_directory,
        corpus,
        config
    )

    for record in records:

        statistics.record_stage(corpus, "raw")

        record = assess_pair(record, config)

        statistics.record_warnings(
            corpus,
            record["quality_warnings"]
        )

        if not record["structurally_eligible"]:

            statistics.record_rejection(
                corpus,
                record["rejection_reasons"]
            )

            continue

        statistics.record_stage(
            corpus,
            "structurally_eligible"
        )

        record = deduplication_index.register(record)

        if record["is_duplicate"]:

            statistics.record_rejection(
                corpus,
                [record["duplicate_type"] + "_duplicate"]
            )

            continue

        statistics.record_stage(
            corpus,
            "deduplicated"
        )

        record = leakage_index.check_record(record)

        if not record["leakage_eligible"]:

            statistics.record_rejection(
                corpus,
                record["leakage_reasons"]
            )

            continue

        statistics.record_stage(
            corpus,
            "leakage_eligible"
        )

        yield record


def collect_training_candidates(
    raw_directory,
    intermediate_directory,
    config,
    mode_settings,
    leakage_index,
    statistics
):

    candidates = []

    seed = config["random_seed"]

    database_path = (
        intermediate_directory
        / "training_deduplication.sqlite"
    )

    with DeduplicationIndex(database_path) as index:

        for corpus in config["active_corpora"]["training"]:

            print(f"\nProcessing {corpus}...")

            records = eligible_training_stream(
                raw_directory,
                corpus,
                config,
                index,
                leakage_index,
                statistics
            )

            sampled, population = reservoir_sample(
                records,
                mode_settings["training_candidates"][corpus],
                corpus_seed(seed, corpus)
            )

            statistics.record_stage(
                corpus,
                "sampled",
                len(sampled)
            )

            print(
                f"{corpus}: "
                f"{population:,} eligible pairs; "
                f"{len(sampled):,} sampled"
            )

            candidates.extend(sampled)

        deduplication_statistics = index.get_statistics()

    return candidates, deduplication_statistics


def collect_cross_domain_candidates(
    raw_directory,
    intermediate_directory,
    config,
    mode_settings
):

    seed = config["random_seed"]

    cross_domain_corpus = config[
        "active_corpora"
    ]["cross_domain_evaluation"]

    flores_index = EvaluationLeakageIndex(config)

    flores_directory = (
        intermediate_directory.parent.parent / "flores"
    )

    for split in ["dev", "devtest"]:

        flores_index.add_records(
            load_flores_split(
                flores_directory,
                split,
                config
            ),
            f"FLORES-{split}"
        )

    database_path = (
        intermediate_directory
        / "cross_domain_deduplication.sqlite"
    )

    with DeduplicationIndex(database_path) as index:

        def eligible_records():

            records = stream_configured_corpus(
                raw_directory,
                cross_domain_corpus,
                config
            )

            for record in records:

                record = assess_pair(record, config)

                if not record["structurally_eligible"]:
                    continue

                record = index.register(record)

                if record["is_duplicate"]:
                    continue

                record = flores_index.check_record(record)

                if not record["leakage_eligible"]:
                    continue

                yield record

        sampled, population = reservoir_sample(
            eligible_records(),
            mode_settings["cross_domain_candidates"],
            corpus_seed(seed, cross_domain_corpus)
        )

    print(
        f"{cross_domain_corpus}: {population:,} eligible pairs; "
        f"{len(sampled):,} sampled"
    )

    return sampled


def filter_nllb_lengths(records, config):

    from transformers import AutoTokenizer

    settings = config["tokenizer"]

    tokenizer = AutoTokenizer.from_pretrained(
        settings["model_id"],
        revision=settings["revision"]
    )

    retained = []
    rejected = 0

    source_code = config["languages"]["source"]["nllb_code"]
    target_code = config["languages"]["target"]["nllb_code"]

    max_source = settings["training_max_source_length"]
    max_target = settings["training_max_target_length"]

    batch_size = 256

    for start in range(0, len(records), batch_size):

        batch = records[start:start + batch_size]

        tokenizer.src_lang = source_code

        source_encoded = tokenizer(
            [record["source"] for record in batch],
            truncation=False,
            padding=False,
            verbose=False
        )

        tokenizer.src_lang = target_code

        target_encoded = tokenizer(
            [record["target"] for record in batch],
            truncation=False,
            padding=False,
            verbose=False
        )

        for record, source_ids, target_ids in zip(
            batch,
            source_encoded["input_ids"],
            target_encoded["input_ids"]
        ):

            source_length = len(source_ids)
            target_length = len(target_ids)

            # Both translation directions must fit.

            if (
                source_length > min(max_source, max_target)
                or target_length > min(max_source, max_target)
            ):

                rejected += 1
                continue

            retained.append({
                **record,
                "source_nllb_token_length": source_length,
                "target_nllb_token_length": target_length
            })

    return retained, rejected


def construct_training_subsets(
    training_records,
    sizes,
    seed,
    config
):

    settings = config["training_experiments"]

    if not settings["match_training_sizes"]:
        raise ValueError("Matched training sizes are required")

    if not settings["match_corpus_composition"]:
        raise ValueError("Matched corpus composition is required")

    proportions = settings["corpus_proportions"]

    conditions = settings["conditions"]

    if set(proportions) != set(
        config["active_corpora"]["training"]
    ):
        raise ValueError(
            "Corpus proportions do not match active training corpora"
        )

    subsets = {}
    availability = {}
    experiment_statistics = {}

    for label, condition in conditions.items():

        threshold = condition["minimum_similarity"]

        available_records = [
            record
            for record in training_records
            if not record.get("potentially_truncated", False)
            and (
                threshold is None
                or record["semantic_similarity"] >= threshold
            )
        ]

        availability[label] = {
            "total": len(available_records),
            "by_corpus": dict(
                Counter(
                    record["corpus"]
                    for record in available_records
                )
            )
        }

        selected_subsets = create_matched_training_subsets(
            training_records,
            sizes=sizes,
            corpus_proportions=proportions,
            seed=seed,
            minimum_similarity=threshold
        )

        for size, selected in selected_subsets.items():

            subset_name = f"train_{label}_{size}"

            subsets[subset_name] = selected

            scores = np.asarray(
                [
                    record["semantic_similarity"]
                    for record in selected
                ],
                dtype=float
            )

            experiment_statistics[subset_name] = {
                "experiment_id": condition["experiment_id"],
                "sentence_pairs": len(selected),
                "minimum_similarity": threshold,
                "corpus_distribution": dict(
                    Counter(
                        record["corpus"]
                        for record in selected
                    )
                ),
                "mean_semantic_similarity": float(
                    np.mean(scores)
                ),
                "median_semantic_similarity": float(
                    np.median(scores)
                ),
                "minimum_observed_similarity": float(
                    np.min(scores)
                ),
                "maximum_observed_similarity": float(
                    np.max(scores)
                ),
                "bidirectional_examples": (
                    2 * len(selected)
                    if settings["bidirectional_training"]
                    else len(selected)
                )
            }

            print(
                f"{subset_name}: "
                f"{len(selected):,} pairs | "
                f"{experiment_statistics[subset_name]['corpus_distribution']}"
            )

    # Verify matching across experimental conditions.

    for size in sizes:

        expected_distribution = {
            corpus: int(round(size * proportion))
            for corpus, proportion in proportions.items()
            if int(round(size * proportion)) > 0
        }

        for label in conditions:

            subset_name = f"train_{label}_{size}"

            if subset_name not in subsets:
                raise AssertionError(
                    f"Missing required experiment: {subset_name}"
                )

            statistics = experiment_statistics[subset_name]

            if statistics["sentence_pairs"] != size:
                raise AssertionError(
                    f"Incorrect training size: {subset_name}"
                )

            if (
                statistics["corpus_distribution"]
                != expected_distribution
            ):
                raise AssertionError(
                    f"Incorrect corpus composition: {subset_name}"
                )

    return subsets, availability, experiment_statistics




@contextmanager
def execution_lock(data_root, mode):
    """Prevent concurrent execution of the same preparation mode."""

    lock_directory = Path(data_root) / "intermediate" / "locks"
    lock_directory.mkdir(parents=True, exist_ok=True)

    lock_path = lock_directory / f"{mode}.lock"

    with lock_path.open("a+", encoding="utf-8") as lock_file:
        if sys.platform == "win32":
            lock_file.seek(0, os.SEEK_END)
            if lock_file.tell() == 0:
                lock_file.write(" ")
                lock_file.flush()
            lock_file.seek(0)

        try:

            flock(
                lock_file.fileno(),
                LOCK_EX | LOCK_NB
            )

        except BlockingIOError as error:

            raise RuntimeError(
                f"Preparation mode already running: {mode}"
            ) from error

        try:

            yield

        finally:

            flock(
                lock_file.fileno(),
                LOCK_UN
            )


def reset_generated_directory(directory, allowed_parent):
    """Recreate a generated output directory safely."""

    directory = Path(directory)
    allowed_parent = Path(allowed_parent)

    if directory.is_symlink():
        raise ValueError(
            f"Refusing to reset symbolic link: {directory}"
        )

    if directory.resolve().parent != allowed_parent.resolve():
        raise ValueError(
            f"Unsafe generated directory: {directory}"
        )

    if directory.exists():

        if not directory.is_dir():
            raise ValueError(
                f"Expected a directory: {directory}"
            )

        shutil.rmtree(directory)

    directory.mkdir(parents=True, exist_ok=True)


def main():

    parser = argparse.ArgumentParser(
        description="Prepare Persian-Korean datasets."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG
    )

    parser.add_argument(
        "--mode",
        choices=["smoke", "standard"],
        default="smoke"
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data"
    )

    args = parser.parse_args()

    with execution_lock(args.data_root, args.mode):
        run_pipeline(args)


def run_pipeline(args):

    start_time = time.perf_counter()

    with args.config.open("r", encoding="utf-8") as file:
        config = json.load(file)

    mode_settings = config["execution_modes"][args.mode]

    cross_domain_corpus = config[
        "active_corpora"
    ]["cross_domain_evaluation"]

    active_training = set(
        config["active_corpora"]["training"]
    )

    excluded = set(
        config["active_corpora"]["excluded"]
    )

    if active_training.intersection(excluded):
        raise ValueError("Excluded training corpus selected")

    if cross_domain_corpus in excluded:
        raise ValueError("Excluded evaluation corpus selected")

    if cross_domain_corpus in active_training:
        raise ValueError(
            "Cross-domain corpus cannot be a training corpus"
        )

    if config["external_benchmark"]["allow_training"]:
        raise ValueError("FLORES training is prohibited")

    initialize_seeds(config["random_seed"])

    data_root = args.data_root

    raw_directory = data_root / "raw"
    flores_directory = data_root / "flores"
    intermediate_directory = (
        data_root / "intermediate" / args.mode
    )

    checkpoint_directory = data_root / "semantic"

    output_directory = (
        data_root / "processed" / args.mode
    )

    report_directory = (
        data_root / "audits" / args.mode
    )

    figure_directory = report_directory / "figures"

    reset_generated_directory(
        output_directory,
        data_root / "processed"
    )

    reset_generated_directory(
        report_directory,
        data_root / "audits"
    )

    completion_marker = output_directory / "_SUCCESS.json"

    for directory in [
        intermediate_directory,
        checkpoint_directory,
        output_directory,
        report_directory,
        figure_directory
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    statistics = PipelineStatistics()

    print(f"\nExecution mode: {args.mode}")

    print("\n--- Stage 1: Archive verification ---")

    raw_manifest = verify_raw_archives(
        raw_directory,
        config
    )

    flores_manifest = prepare_flores(
        config,
        flores_directory,
        include_devtest=True
    )

    print("\n--- Stage 2: Evaluation protection ---")

    leakage_index = build_protected_index(
        raw_directory,
        flores_directory,
        config
    )

    print("\n--- Stage 3: Training candidate sampling ---")

    candidates, deduplication_statistics = (
        collect_training_candidates(
            raw_directory,
            intermediate_directory,
            config,
            mode_settings,
            leakage_index,
            statistics
        )
    )

    print("\n--- Stage 4: Semantic scoring ---")

    scorer = SemanticScorer(
        config,
        device=args.device
    )

    scored_candidates = list(
        scorer.score_records(
            candidates,
            checkpoint_directory,
            f"{args.mode}_training"
        )
    )

    semantic_metadata = scorer.get_metadata()

    semantic_summary = summarize_semantic_scores(
        scored_candidates,
        config["semantic_filtering"][
            "sensitivity_thresholds"
        ]
    )

    # Retain low-similarity records for the
    # unfiltered training comparison.

    non_truncated = [
        record
        for record in scored_candidates
        if not record["potentially_truncated"]
    ]

    print(
        f"\n--- Stage 5: {cross_domain_corpus} evaluation sampling ---"
    )

    cross_domain_candidates = collect_cross_domain_candidates(
        raw_directory,
        intermediate_directory,
        config,
        mode_settings
    )

    cross_domain_scored = list(
        scorer.score_records(
            cross_domain_candidates,
            checkpoint_directory,
            f"{args.mode}_{cross_domain_corpus}_evaluation"
        )
    )

    cross_domain_eligible = [
        record
        for record in cross_domain_scored
        if record["semantic_eligible"]
    ]

    del scorer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n--- Stage 6: NLLB token-length validation ---")

    model_eligible, length_rejections = (
        filter_nllb_lengths(
            non_truncated,
            config
        )
    )

    print("\n--- Stage 7: Group-aware splitting ---")

    splits = create_group_splits(
        model_eligible,
        config
    )

    split_verification = verify_splits(splits)

    # Keep validation and test quality fixed
    # across all training experiments.

    for split_name in [
        "validation",
        "test_in_domain"
    ]:

        splits[split_name] = [
            record
            for record in splits[split_name]
            if record["semantic_eligible"]
        ]

    split_verification = verify_splits(splits)

    print("\n--- Stage 8: Training subset construction ---")

    subsets, availability, experiment_statistics = (
        construct_training_subsets(
            splits["train"],
            mode_settings["training_sizes"],
            config["random_seed"],
            config
        )
    )

    cross_domain_test_size = mode_settings[
        "cross_domain_test_size"
    ]

    if len(cross_domain_eligible) < cross_domain_test_size:

        raise ValueError(
            f"Insufficient eligible {cross_domain_corpus} pairs: "
            f"{len(cross_domain_eligible)} available, "
            f"{cross_domain_test_size} required"
        )

    cross_domain_test, _ = reservoir_sample(
        cross_domain_eligible,
        cross_domain_test_size,
        corpus_seed(
            config["random_seed"],
            f"{cross_domain_corpus}-final"
        )
    )

    datasets = {
        **splits,
        **subsets,
        "test_cross_domain": cross_domain_test
    }

    print("\n--- Stage 9: Dataset export ---")

    manifest = export_dataset_collection(
        datasets,
        output_directory,
        config
    )

    export_verification = verify_dataset_manifest(
        manifest,
        output_directory
    )

    print("\n--- Stage 10: Research reports ---")

    write_json(
        report_directory / "raw_manifest.json",
        raw_manifest
    )

    write_json(
        report_directory / "flores_manifest.json",
        flores_manifest
    )

    write_json(
        report_directory / "dataset_manifest.json",
        manifest
    )

    write_json(
        report_directory / "environment.json",
        capture_environment()
    )

    write_json(
        report_directory / "semantic_metadata.json",
        semantic_metadata
    )

    write_json(
        report_directory / "semantic_summary.json",
        semantic_summary
    )

    write_json(
        report_directory / "filtering_report.json",
        statistics.get_summary()
    )

    write_json(
        report_directory / "leakage_report.json",
        {
            "exact_overlap": leakage_index.get_statistics(),
            "near_duplicate_check": "not_executed",
            "document_level_check": "not_executed"
        }
    )

    write_json(
        report_directory / "verification_report.json",
        {
            "split_verification": split_verification,
            "export_verification": export_verification
        }
    )

    plot_semantic_distributions(
        scored_candidates,
        figure_directory / "semantic_distributions.png",
        config["semantic_filtering"]["primary_threshold"]
    )

    plot_filtering_funnel(
        {
            "Sampled candidates": len(candidates),
            "Semantic scored": len(scored_candidates),
            "Non-truncated": len(non_truncated),
            "NLLB length eligible": len(model_eligible)
        },
        figure_directory / "dataset_preparation_funnel.png"
    )

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    summary = {
        "mode": args.mode,
        "config_sha256": calculate_sha256(args.config),
        "candidate_count": len(candidates),
        "semantic_scored": len(scored_candidates),
        "semantic_threshold_eligible": sum(
            record["semantic_eligible"]
            for record in scored_candidates
        ),
        "semantic_truncation_rejections": (
            len(scored_candidates) - len(non_truncated)
        ),
        "nllb_length_rejections": length_rejections,
        "deduplication": deduplication_statistics,
        "split_summary": summarize_splits(splits),
        "training_subset_availability": availability,
        "training_experiment_statistics": experiment_statistics,
        "matched_training_sizes": True,
        "matched_corpus_composition": True,
        "exported_training_subsets": sorted(subsets),
        "cross_domain_corpus": cross_domain_corpus,
        "cross_domain_evaluation_pairs": len(cross_domain_test),
        "active_training_corpora": config["active_corpora"]["training"],
        "excluded_corpora": config["active_corpora"]["excluded"],
        "elapsed_seconds": elapsed_seconds,
        "status": "provisional",
        "limitations": [
            "Near-duplicate detection not executed",
            "Document-level leakage not checked",
            "Training corpus rights remain source-dependent",
            "Legal clearance has not been established",
            "Public dataset and checkpoint release prohibited by project policy"
        ]
    }

    write_json(
        report_directory / "dataset_statistics.json",
        summary
    )

    write_json(
        completion_marker,
        {
            "status": "completed",
            "mode": args.mode,
            "dataset_version": config["dataset_version"],
            "config_sha256": summary["config_sha256"],
            "dataset_manifest_sha256": calculate_sha256(
                output_directory / "dataset_manifest.json"
            ),
            "dataset_statistics_sha256": calculate_sha256(
                report_directory / "dataset_statistics.json"
            ),
            "verified_datasets": export_verification[
                "verified_datasets"
            ],
            "completed_at_utc": datetime.now(
                timezone.utc
            ).isoformat()
        }
    )

    print("\n--- Dataset Preparation Summary ---")

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        )
    )

    print(
        f"\nCompleted in "
        f"{elapsed_seconds / 60:.2f} minutes"
    )

    print(f"Datasets: {output_directory}")
    print(f"Reports: {report_directory}")


if __name__ == "__main__":
    main()
