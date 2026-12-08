"""Reproduce the fixed 1.0.0-rc1 dataset from verified OPUS archives.
Derived from 02_Dataset_Preparation.ipynb; no notebook runtime required.
Run download_data.py first. Configuration changes require a new release.
"""
import sys, os, platform, random, json, zipfile, time
from pathlib import Path
import importlib.metadata as metadata
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
from download_data import calculate_sha256, verify_archive

PROJECT_ROOT = Path(__file__).resolve().parents[1]
config = json.loads((PROJECT_ROOT / "configs/dataset_config.json").read_text(encoding="utf-8"))
SEED = config["random_seed"]
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
for directory in ("data/raw", "data/processed", "data/audits", "figures", "docs"):
    (PROJECT_ROOT / directory).mkdir(parents=True, exist_ok=True)
archive_paths = {}
dataset_manifest = config["corpora"]
for name in ("OpenSubtitles", "GNOME", "Wikimedia"):
    info = dataset_manifest[name]
    path = PROJECT_ROOT / "data/raw" / info["archive_filename"]
    if not verify_archive(path, info["sha256"]):
        raise RuntimeError(f"Invalid archive {path}; run download_data.py first")
    archive_paths[name] = path



# Notebook cell 16
corpora = {}

corpus_prefixes = {
    "OpenSubtitles": "OpenSubtitles",
    "GNOME": "GNOME",
    "Wikimedia": "wikimedia"
}

print("--- Corpus Loading and Validation ---\n")

for name, archive_path in archive_paths.items():

    prefix = corpus_prefixes[name]

    with zipfile.ZipFile(archive_path, "r") as z:

        source_files = [
            file for file in z.namelist()
            if file.endswith(f"{prefix}.ga-gd.gd")
            and not file.startswith("__MACOSX")
        ]

        target_files = [
            file for file in z.namelist()
            if file.endswith(f"{prefix}.ga-gd.ga")
            and not file.startswith("__MACOSX")
        ]

        assert len(source_files) == 1, (
            f"Unexpected source files: {name}"
        )

        assert len(target_files) == 1, (
            f"Unexpected target files: {name}"
        )

        source = z.read(
            source_files[0]
        ).decode("utf-8").splitlines()

        target = z.read(
            target_files[0]
        ).decode("utf-8").splitlines()

    expected = dataset_manifest[name]["expected_raw_pairs"]

    assert len(source) == len(target), (
        f"Alignment count mismatch: {name}"
    )

    assert len(source) == expected, (
        f"Unexpected pair count: {name}"
    )

    df = pd.DataFrame({
        "source": source,
        "target": target,
        "corpus": name
    })

    df["pair_id"] = range(len(df))

    df["source_words"] = df["source"].str.split().str.len()
    df["target_words"] = df["target"].str.split().str.len()

    corpora[name] = df

    print(f"Corpus: {name}")
    print(f"Source sentences: {len(source):,}")
    print(f"Target sentences: {len(target):,}")
    print(f"Expected pairs: {expected:,}")
    print("Alignment count validation: PASSED")
    print("-" * 55)


print("\nTotal loaded pairs:",
      f"{sum(len(df) for df in corpora.values()):,}")

print("All corpora loaded successfully.")


# Notebook cell 18
import re
import unicodedata
from collections import Counter


def normalize(text):

    text = unicodedata.normalize("NFKC", text)

    # Remove numerical citation markers
    text = re.sub(r"\[\d+\]", "", text)

    # Normalize whitespace and letter case
    return " ".join(text.split()).casefold()


def extract_numbers(text):

    text = re.sub(r"\[\d+\]", "", text)

    return Counter(re.findall(r"\d+", text))


def extract_placeholders(text):

    return Counter(
        re.findall(
            r"%(?:\d+\$)?[sdifouxXc]|\{[^{}]+\}",
            text
        )
    )


FILTER_CONFIG = config["structural_filtering"]


print("--- Structural Filtering Configuration ---\n")

print(pd.DataFrame(FILTER_CONFIG).T.to_string())

print("\nNormalization functions initialized.")
print("Original corpus text will remain unchanged.")


# Notebook cell 20
structural_audits = {}
structural_candidates = {}
structural_statistics = []

print("--- Structural Quality Audit ---\n")

for name, corpus_df in corpora.items():

    structural_config = FILTER_CONFIG[name]
    df = corpus_df.copy()

    # Normalize text for comparison
    df["source_normalized"] = df["source"].apply(normalize)
    df["target_normalized"] = df["target"].apply(normalize)

    # Detect duplicate translation pairs
    df["duplicate"] = df.duplicated(
        subset=[
            "source_normalized",
            "target_normalized"
        ]
    )

    # Detect empty and identical sentences
    df["empty"] = (
        df["source_normalized"].eq("") |
        df["target_normalized"].eq("")
    )

    df["identical"] = (
        df["source_normalized"] ==
        df["target_normalized"]
    )

    # Sentence length ratio
    df["length_ratio"] = (
        df[["source_words", "target_words"]].max(axis=1) /
        df[["source_words", "target_words"]]
        .min(axis=1).clip(lower=1)
    )

    # Sentence length checks
    df["too_short"] = (
        (df["source_words"] < structural_config["min_words"]) |
        (df["target_words"] < structural_config["min_words"])
    )

    df["too_long"] = (
        (df["source_words"] > structural_config["max_words"]) |
        (df["target_words"] > structural_config["max_words"])
    )

    df["length_mismatch"] = (
        df["length_ratio"] > structural_config["max_length_ratio"]
    )

    # Numerical consistency
    df["number_mismatch"] = [
        extract_numbers(source) != extract_numbers(target)
        for source, target in zip(df["source"], df["target"])
    ]

    # Software placeholder consistency
    if structural_config["check_placeholders"]:

        df["placeholder_mismatch"] = [
            extract_placeholders(source) !=
            extract_placeholders(target)
            for source, target in zip(
                df["source"],
                df["target"]
            )
        ]

    else:

        df["placeholder_mismatch"] = False

    flags = [
        "duplicate",
        "empty",
        "identical",
        "too_short",
        "too_long",
        "length_mismatch",
        "number_mismatch",
        "placeholder_mismatch"
    ]

    df["flagged"] = df[flags].any(axis=1)

    candidates = df.loc[~df["flagged"]].copy()

    structural_audits[name] = df
    structural_candidates[name] = candidates

    stats = {
        "corpus": name,
        "original_pairs": len(df)
    }

    for flag in flags:
        stats[flag] = int(df[flag].sum())

    stats.update({
        "removed_pairs": int(df["flagged"].sum()),
        "retained_pairs": len(candidates),
        "retention_percent": round(
            100 * len(candidates) / len(df), 2
        )
    })

    structural_statistics.append(stats)

    print(f"Corpus: {name}")
    print(f"Original pairs: {len(df):,}")

    for flag in flags:
        print(f"  {flag:<25} {df[flag].sum():,}")

    print(f"Removed pairs: {df['flagged'].sum():,}")
    print(f"Retained pairs: {len(candidates):,}")
    print(f"Retention: {stats['retention_percent']:.2f}%")
    print("-" * 55)


structural_stats_df = pd.DataFrame(structural_statistics)

print("\n--- Structural Filtering Summary ---\n")

print(structural_stats_df[
    [
        "corpus",
        "original_pairs",
        "removed_pairs",
        "retained_pairs",
        "retention_percent"
    ]
].to_string(index=False))

print("\nTotal retained pairs:",
      f"{structural_stats_df['retained_pairs'].sum():,}")


# Notebook cell 22
from sentence_transformers import SentenceTransformer
from huggingface_hub import model_info

import time

SEMANTIC_MODEL_ID = config["semantic_filtering"]["model_id"]

device = "cuda" if torch.cuda.is_available() else "cpu"

print("--- Semantic Model Configuration ---\n")

print("Device:", device)

if torch.cuda.is_available():

    print("GPU:", torch.cuda.get_device_name(0))

    print(
        "GPU memory:",
        round(
            torch.cuda.get_device_properties(0)
            .total_memory / (1024 ** 3), 2
        ),
        "GB"
    )

# Resolve the exact model revision
SEMANTIC_MODEL_REVISION = config["semantic_filtering"]["revision"]

print("Model:", SEMANTIC_MODEL_ID)
print("Model revision:", SEMANTIC_MODEL_REVISION)

start_time = time.perf_counter()

semantic_model = SentenceTransformer(
    SEMANTIC_MODEL_ID,
    revision=SEMANTIC_MODEL_REVISION,
    device=device
)

loading_time = time.perf_counter() - start_time

print("\nModel loaded successfully.")
print("Embedding dimension:",
      semantic_model.get_embedding_dimension())

print("Loading time:",
      round(loading_time, 2), "seconds")

if torch.cuda.is_available():

    print(
        "Allocated GPU memory:",
        round(
            torch.cuda.memory_allocated() / (1024 ** 3),
            2
        ),
        "GB"
    )


# Notebook cell 24
SEMANTIC_THRESHOLDS = config["semantic_filtering"]["thresholds"]

SEMANTIC_BATCH_SIZE = config["semantic_filtering"]["batch_size"]

semantic_audits = {}
semantic_statistics = []

print("--- Semantic Similarity Scoring ---\n")

for name, candidate_df in structural_candidates.items():

    df = candidate_df.copy()

    print(f"\nCorpus: {name}")
    print(f"Translation pairs: {len(df):,}")

    start_time = time.perf_counter()

    # Encode Scottish Gaelic sentences
    source_embeddings = semantic_model.encode(
        df["source"].tolist(),
        batch_size=SEMANTIC_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    # Encode Irish sentences
    target_embeddings = semantic_model.encode(
        df["target"].tolist(),
        batch_size=SEMANTIC_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    # Calculate pairwise cosine similarity
    df["similarity"] = np.clip(
        np.sum(
            source_embeddings * target_embeddings,
            axis=1
        ),
        -1.0,
        1.0
    )

    assert np.isfinite(df["similarity"]).all(), (
        f"Invalid similarity scores: {name}"
    )

    elapsed_time = time.perf_counter() - start_time

    semantic_audits[name] = df

    stats = {
        "corpus": name,
        "scored_pairs": len(df),
        "mean_similarity": float(df["similarity"].mean()),
        "median_similarity": float(df["similarity"].median()),
        "std_similarity": float(df["similarity"].std()),
        "min_similarity": float(df["similarity"].min()),
        "max_similarity": float(df["similarity"].max()),
        "processing_seconds": round(elapsed_time, 2)
    }

    semantic_statistics.append(stats)

    print("\nSimilarity statistics:")
    print(df["similarity"].describe().to_string())

    print("\nThreshold analysis:")

    for threshold in [
        0.50, 0.60, 0.70, 0.75,
        0.80, 0.85, 0.90, 0.92, 0.95
    ]:

        retained = int(
            (df["similarity"] >= threshold).sum()
        )

        percentage = 100 * retained / len(df)

        print(
            f"Threshold {threshold:.2f}: "
            f"{retained:,} pairs ({percentage:.2f}%)"
        )

    print(f"\nProcessing time: {elapsed_time:.2f} seconds")

    del source_embeddings, target_embeddings

    print("-" * 60)


semantic_stats_df = pd.DataFrame(semantic_statistics)

print("\n--- Semantic Scoring Summary ---\n")

print(
    semantic_stats_df.round(4).to_string(index=False)
)

print("\nTotal scored pairs:",
      sum(len(df) for df in semantic_audits.values()))


# Notebook cell 26
import matplotlib.pyplot as plt

print("--- Semantic Similarity Visualizations ---\n")

for name, df in semantic_audits.items():

    threshold = SEMANTIC_THRESHOLDS[name]

    retained = int(
        (df["similarity"] >= threshold).sum()
    )

    retention = 100 * retained / len(df)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        df["similarity"],
        bins=50,
        range=(-1, 1),
        color="#315B89",
        edgecolor="white",
        alpha=0.85
    )

    ax.axvline(
        threshold,
        color="#C0392B",
        linestyle="--",
        linewidth=2,
        label=f"Filtering threshold: {threshold:.2f}"
    )

    ax.axvline(
        df["similarity"].mean(),
        color="#27865B",
        linestyle=":",
        linewidth=2,
        label=f"Mean: {df['similarity'].mean():.4f}"
    )

    ax.set_title(
        f"{name} — Semantic Similarity Distribution",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("Number of Translation Pairs")

    ax.set_xlim(0, 1.02)

    ax.text(
        0.02,
        0.95,
        f"Scored pairs: {len(df):,}\n"
        f"Retained pairs: {retained:,}\n"
        f"Retention: {retention:.2f}%",
        transform=ax.transAxes,
        verticalalignment="top",
        bbox={
            "boxstyle": "round",
            "facecolor": "white",
            "alpha": 0.9
        }
    )

    ax.legend(loc="upper center")
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    figure_path = (
        PROJECT_ROOT / "figures" /
        f"{name.lower()}_similarity_distribution.png"
    )

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()
    plt.close(fig)

    print(f"Saved: {figure_path.name}")

print("\nAll similarity distribution figures generated.")


# Notebook cell 28
semantic_candidates = {}
semantic_filter_statistics = []

print("--- Semantic Filtering Results ---\n")

for name, df in semantic_audits.items():

    threshold = SEMANTIC_THRESHOLDS[name]

    df = df.copy()

    df["semantic_rejected"] = (
        df["similarity"] < threshold
    )

    retained_df = df.loc[
        ~df["semantic_rejected"]
    ].copy()

    semantic_audits[name] = df
    semantic_candidates[name] = retained_df

    original_count = len(corpora[name])
    structural_count = len(df)
    retained_count = len(retained_df)

    stats = {
        "corpus": name,
        "threshold": threshold,
        "original_pairs": original_count,
        "structural_candidates": structural_count,
        "semantic_removed": structural_count - retained_count,
        "semantic_retained": retained_count,
        "semantic_retention_percent": round(
            100 * retained_count / structural_count, 2
        ),
        "cumulative_retention_percent": round(
            100 * retained_count / original_count, 2
        )
    }

    semantic_filter_statistics.append(stats)

    print(f"Corpus: {name}")
    print(f"Threshold: {threshold:.2f}")
    print(f"Before filtering: {structural_count:,}")
    print(f"Removed: {stats['semantic_removed']:,}")
    print(f"Retained: {retained_count:,}")
    print(
        f"Semantic retention: "
        f"{stats['semantic_retention_percent']:.2f}%"
    )
    print(
        f"Cumulative retention: "
        f"{stats['cumulative_retention_percent']:.2f}%"
    )
    print("-" * 55)


semantic_filter_stats_df = pd.DataFrame(
    semantic_filter_statistics
)

# Separate training and evaluation candidates
training_candidates = pd.concat(
    [
        semantic_candidates["OpenSubtitles"],
        semantic_candidates["GNOME"]
    ],
    ignore_index=True
)

cross_domain_candidates = (
    semantic_candidates["Wikimedia"].copy()
)

print("\n--- Semantic Filtering Summary ---\n")

print(semantic_filter_stats_df.to_string(index=False))

print("\nTraining pool candidates:",
      f"{len(training_candidates):,}")

print("Cross-domain evaluation candidates:",
      f"{len(cross_domain_candidates):,}")

print("Total retained pairs:",
      f"{len(training_candidates) + len(cross_domain_candidates):,}")


# Notebook cell 30
SOFTWARE_IDENTIFIER_PATTERN = re.compile(config["domain_cleaning"]["software_identifier_pattern"], flags=re.IGNORECASE)

domain_cleaning_audit = training_candidates.copy()

domain_cleaning_audit["software_identifier"] = [
    (
        corpus == "GNOME"
        and bool(
            SOFTWARE_IDENTIFIER_PATTERN.search(source)
            or SOFTWARE_IDENTIFIER_PATTERN.search(target)
        )
    )
    for corpus, source, target in zip(
        domain_cleaning_audit["corpus"],
        domain_cleaning_audit["source"],
        domain_cleaning_audit["target"]
    )
]

removed_identifiers = domain_cleaning_audit.loc[
    domain_cleaning_audit["software_identifier"]
].copy()

domain_cleaned_training = domain_cleaning_audit.loc[
    ~domain_cleaning_audit["software_identifier"]
].copy()

print("--- Software Identifier Cleaning ---\n")

print("Training pool before cleaning:",
      f"{len(training_candidates):,}")

print("Software identifier pairs removed:",
      f"{len(removed_identifiers):,}")

print("Training pool after cleaning:",
      f"{len(domain_cleaned_training):,}")

print("\n--- Remaining Pairs by Corpus ---\n")

print(
    domain_cleaned_training["corpus"]
    .value_counts()
    .to_string()
)

print("\n--- Removal Statistics ---\n")

print(
    removed_identifiers["corpus"]
    .value_counts()
    .to_string()
)

print("\nSoftware identifier cleaning completed.")


# Notebook cell 32
deduplication_audit = domain_cleaned_training.copy()

deduplication_audit["cross_corpus_duplicate"] = (
    deduplication_audit.duplicated(
        subset=[
            "source_normalized",
            "target_normalized"
        ],
        keep="first"
    )
)

deduplicated_training = deduplication_audit.loc[
    ~deduplication_audit["cross_corpus_duplicate"]
].copy()

source_translation_counts = (
    deduplicated_training
    .groupby("source_normalized")["target_normalized"]
    .nunique()
)

target_translation_counts = (
    deduplicated_training
    .groupby("target_normalized")["source_normalized"]
    .nunique()
)

print("--- Cross-Corpus Deduplication ---\n")

print("Pairs before deduplication:",
      f"{len(domain_cleaned_training):,}")

print("Duplicate pairs removed:",
      f"{deduplication_audit['cross_corpus_duplicate'].sum():,}")

print("Pairs after deduplication:",
      f"{len(deduplicated_training):,}")

print("\n--- Sentence Uniqueness ---\n")

print("Unique source sentences:",
      f"{deduplicated_training['source_normalized'].nunique():,}")

print("Unique target sentences:",
      f"{deduplicated_training['target_normalized'].nunique():,}")

print("Sources with multiple translations:",
      f"{(source_translation_counts > 1).sum():,}")

print("Targets with multiple source sentences:",
      f"{(target_translation_counts > 1).sum():,}")

print("\n--- Final Corpus Composition ---\n")

print(
    deduplicated_training["corpus"]
    .value_counts()
    .to_string()
)

assert not deduplicated_training.duplicated(
    subset=[
        "source_normalized",
        "target_normalized"
    ]
).any()

print("\nExact pair deduplication validation: PASSED")


# Notebook cell 34
# Use the complete original Wikimedia structural audit
wiki_reference = structural_audits["Wikimedia"]

wiki_sources = set(
    wiki_reference["source_normalized"]
)

wiki_targets = set(
    wiki_reference["target_normalized"]
)

wiki_pairs = set(
    zip(
        wiki_reference["source_normalized"],
        wiki_reference["target_normalized"]
    )
)

exact_leakage_audit = deduplicated_training.copy()

# Source overlap
exact_leakage_audit["source_overlap"] = (
    exact_leakage_audit["source_normalized"]
    .isin(wiki_sources)
)

# Target overlap
exact_leakage_audit["target_overlap"] = (
    exact_leakage_audit["target_normalized"]
    .isin(wiki_targets)
)

# Complete translation pair overlap
exact_leakage_audit["pair_overlap"] = [
    (source, target) in wiki_pairs
    for source, target in zip(
        exact_leakage_audit["source_normalized"],
        exact_leakage_audit["target_normalized"]
    )
]

# Combined leakage flag
exact_leakage_audit["exact_leakage"] = (
    exact_leakage_audit[
        [
            "source_overlap",
            "target_overlap",
            "pair_overlap"
        ]
    ].any(axis=1)
)

exact_leakage_removed = exact_leakage_audit.loc[
    exact_leakage_audit["exact_leakage"]
].copy()

training_no_exact_leakage = exact_leakage_audit.loc[
    ~exact_leakage_audit["exact_leakage"]
].copy()

print("--- Exact Cross-Domain Leakage Audit ---\n")

print("Original Wikimedia reference pairs:",
      f"{len(wiki_reference):,}")

print("Filtered Wikimedia evaluation candidates:",
      f"{len(cross_domain_candidates):,}")

print("Training pool before leakage prevention:",
      f"{len(deduplicated_training):,}")

print("\n--- Detected Overlap ---\n")

for column in [
    "source_overlap",
    "target_overlap",
    "pair_overlap",
    "exact_leakage"
]:
    print(
        f"{column:<25}"
        f"{exact_leakage_audit[column].sum():,}"
    )

print("\nRemoved training pairs:",
      f"{len(exact_leakage_removed):,}")

print("Remaining training pairs:",
      f"{len(training_no_exact_leakage):,}")

# Final independent verification
source_intersection = (
    set(training_no_exact_leakage["source_normalized"])
    & wiki_sources
)

target_intersection = (
    set(training_no_exact_leakage["target_normalized"])
    & wiki_targets
)

assert len(source_intersection) == 0
assert len(target_intersection) == 0

print("\n--- Final Verification ---\n")

print("Remaining source overlap:", len(source_intersection))
print("Remaining target overlap:", len(target_intersection))

print("\nExact cross-domain leakage validation: PASSED")


# Notebook cell 36
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

NGRAM_RANGE = tuple(config["leakage_prevention"]["character_ngram_range"])
LEAKAGE_BATCH_SIZE = config["leakage_prevention"]["cross_domain_batch_size"]

near_duplicate_audit = (
    training_no_exact_leakage
    .reset_index(drop=True)
    .copy()
)

wiki_comparison = wiki_reference.reset_index(drop=True).copy()


def find_nearest_matches(training_texts, reference_texts):

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=NGRAM_RANGE,
        lowercase=False,
        sublinear_tf=True,
        dtype=np.float32
    )

    all_texts = (
        training_texts.tolist() +
        reference_texts.tolist()
    )

    vectorizer.fit(all_texts)

    training_vectors = vectorizer.transform(training_texts)
    reference_vectors = vectorizer.transform(reference_texts)

    max_scores = []
    nearest_indices = []

    for start in range(
        0,
        len(training_texts),
        LEAKAGE_BATCH_SIZE
    ):

        end = start + LEAKAGE_BATCH_SIZE

        similarities = cosine_similarity(
            training_vectors[start:end],
            reference_vectors
        )

        best_indices = similarities.argmax(axis=1)
        best_scores = similarities.max(axis=1)

        max_scores.extend(best_scores.tolist())
        nearest_indices.extend(best_indices.tolist())

    return (
        np.asarray(max_scores),
        np.asarray(nearest_indices)
    )


print("--- Near-Duplicate Leakage Audit ---\n")

start_time = time.perf_counter()

for side in ["source", "target"]:

    column = f"{side}_normalized"

    print(f"Analyzing {side} sentences...")

    scores, nearest_indices = find_nearest_matches(
        near_duplicate_audit[column],
        wiki_comparison[column]
    )

    near_duplicate_audit[f"{side}_max_similarity"] = scores

    near_duplicate_audit[f"{side}_nearest_wiki_id"] = (
        wiki_comparison.iloc[nearest_indices]["pair_id"]
        .to_numpy()
    )

    print(f"{side.capitalize()} analysis completed.")


near_duplicate_audit["max_lexical_similarity"] = (
    near_duplicate_audit[
        [
            "source_max_similarity",
            "target_max_similarity"
        ]
    ].max(axis=1)
)

print("\n--- Threshold Analysis ---\n")

for threshold in [0.70, 0.80, 0.85, 0.90, 0.95, 0.98]:

    source_matches = (
        near_duplicate_audit["source_max_similarity"]
        >= threshold
    )

    target_matches = (
        near_duplicate_audit["target_max_similarity"]
        >= threshold
    )

    combined_matches = source_matches | target_matches

    print(f"Threshold: {threshold:.2f}")
    print(f"  Source matches: {source_matches.sum():,}")
    print(f"  Target matches: {target_matches.sum():,}")
    print(f"  Either side:    {combined_matches.sum():,}")
    print("-" * 40)


elapsed = time.perf_counter() - start_time

print("\nTotal analyzed pairs:",
      f"{len(near_duplicate_audit):,}")

print(f"Processing time: {elapsed:.2f} seconds")

print("\nNear-duplicate audit completed.")


# Notebook cell 40
CROSS_DOMAIN_LEAKAGE_THRESHOLD = config["leakage_prevention"]["cross_domain_threshold"]

final_leakage_audit = near_duplicate_audit.copy()

final_leakage_audit["near_duplicate_excluded"] = (
    final_leakage_audit["max_lexical_similarity"]
    >= CROSS_DOMAIN_LEAKAGE_THRESHOLD
)

near_duplicate_removed = final_leakage_audit.loc[
    final_leakage_audit["near_duplicate_excluded"]
].copy()

training_no_leakage = final_leakage_audit.loc[
    ~final_leakage_audit["near_duplicate_excluded"]
].copy().reset_index(drop=True)

print("--- Final Cross-Domain Leakage Prevention ---\n")

print("Training pairs before exclusion:",
      f"{len(near_duplicate_audit):,}")

print("Precautionary exclusions:",
      f"{len(near_duplicate_removed):,}")

print("Remaining training pairs:",
      f"{len(training_no_leakage):,}")

print("\n--- Remaining Training Corpus Composition ---\n")

print(
    training_no_leakage["corpus"]
    .value_counts()
    .to_string()
)

# Verify exact source overlap
source_overlap = (
    set(training_no_leakage["source_normalized"])
    & wiki_sources
)

# Verify exact target overlap
target_overlap = (
    set(training_no_leakage["target_normalized"])
    & wiki_targets
)

# Verify remaining lexical similarity flags
remaining_near_duplicates = (
    training_no_leakage["max_lexical_similarity"]
    >= CROSS_DOMAIN_LEAKAGE_THRESHOLD
).sum()

assert len(source_overlap) == 0
assert len(target_overlap) == 0
assert remaining_near_duplicates == 0

print("\n--- Final Validation ---\n")

print("Exact source overlap:", len(source_overlap))
print("Exact target overlap:", len(target_overlap))
print("Remaining flagged near-duplicates:",
      remaining_near_duplicates)

print("\nMaximum remaining source similarity:",
      round(
          training_no_leakage["source_max_similarity"].max(),
          6
      ))

print("Maximum remaining target similarity:",
      round(
          training_no_leakage["target_max_similarity"].max(),
          6
      ))

print("\nCross-domain evaluation candidates:",
      f"{len(cross_domain_candidates):,}")

print("Total retained dataset pairs:",
      f"{len(training_no_leakage) + len(cross_domain_candidates):,}")

print("\nCross-domain leakage validation: PASSED")


# Notebook cell 42
from sklearn.feature_extraction.text import TfidfVectorizer

IN_DOMAIN_THRESHOLDS = [0.85, 0.90, 0.95, 0.98]
MIN_SIMILARITY = config["leakage_prevention"]["in_domain_grouping_threshold"]
IN_DOMAIN_BATCH_SIZE = config["leakage_prevention"]["in_domain_batch_size"]

in_domain_matches = {}

def detect_internal_near_duplicates(texts):

    unique_texts = sorted(set(texts))

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        lowercase=False,
        sublinear_tf=True,
        dtype=np.float32
    )

    vectors = vectorizer.fit_transform(unique_texts)

    matches = []

    for start in range(
        0,
        len(unique_texts),
        IN_DOMAIN_BATCH_SIZE
    ):

        end = min(
            start + IN_DOMAIN_BATCH_SIZE,
            len(unique_texts)
        )

        similarities = (
            vectors[start:end] @ vectors.T
        ).tocoo()

        for local_i, j, score in zip(
            similarities.row,
            similarities.col,
            similarities.data
        ):

            i = start + local_i

            # Avoid self-matches and repeated comparisons
            if i >= j:
                continue

            if score >= MIN_SIMILARITY:

                matches.append({
                    "sentence_a": unique_texts[i],
                    "sentence_b": unique_texts[j],
                    "similarity": float(
                        np.clip(score, 0, 1)
                    )
                })

    return pd.DataFrame(
        matches,
        columns=[
            "sentence_a",
            "sentence_b",
            "similarity"
        ]
    )


print("--- In-Domain Near-Duplicate Detection ---\n")

total_start = time.perf_counter()

for side in ["source", "target"]:

    column = f"{side}_normalized"

    print(f"Analyzing {side} sentences...")

    start_time = time.perf_counter()

    matches = detect_internal_near_duplicates(
        training_no_leakage[column]
    )

    in_domain_matches[side] = matches

    print(
        "Unique sentences:",
        f"{training_no_leakage[column].nunique():,}"
    )

    print("\nSimilarity threshold analysis:")

    for threshold in IN_DOMAIN_THRESHOLDS:

        count = (
            matches["similarity"] >= threshold
        ).sum()

        print(
            f"Threshold {threshold:.2f}: "
            f"{count:,} sentence relationships"
        )

    print(
        f"\nProcessing time: "
        f"{time.perf_counter() - start_time:.2f} seconds"
    )

    print("-" * 55)

print(
    f"\nTotal processing time: "
    f"{time.perf_counter() - total_start:.2f} seconds"
)

print("\nIn-domain near-duplicate detection completed.")


# Notebook cell 44
SIMILARITY_RANGES = [
    (0.85, 0.90),
    (0.90, 0.95),
    (0.95, 0.98),
    (0.98, 1.000001)
]

SAMPLES_PER_RANGE = 5

inspection_samples = []

print("--- In-Domain Near-Duplicate Inspection ---\n")

for side, matches in in_domain_matches.items():

    print("=" * 75)
    print(f"LANGUAGE SIDE: {side.upper()}")
    print("=" * 75)

    for lower, upper in SIMILARITY_RANGES:

        subset = matches.loc[
            (matches["similarity"] >= lower)
            & (matches["similarity"] < upper)
        ]

        sample = subset.sample(
            n=min(SAMPLES_PER_RANGE, len(subset)),
            random_state=SEED
        ).copy()

        sample["language_side"] = side
        sample["similarity_range"] = (
            f"{lower:.2f}-{min(upper, 1):.2f}"
        )

        inspection_samples.append(sample)

        print(
            f"\nSimilarity range: "
            f"{lower:.2f}-{min(upper, 1):.2f}"
        )

        print(f"Available relationships: {len(subset):,}")
        print("-" * 60)

        for _, row in sample.iterrows():

            print(f"Similarity: {row['similarity']:.6f}")
            print(f"A: {row['sentence_a']}")
            print(f"B: {row['sentence_b']}")
            print()

inspection_df = pd.concat(
    inspection_samples,
    ignore_index=True
)

print("\nTotal inspected relationships:",
      len(inspection_df))

print("\nInspection samples generated.")


# Notebook cell 46
GROUPING_THRESHOLD = config["leakage_prevention"]["in_domain_grouping_threshold"]

grouped_training = (
    training_no_leakage
    .reset_index(drop=True)
    .copy()
)

n = len(grouped_training)

# Initialize Union-Find
parent = list(range(n))
component_size = [1] * n


def find(x):

    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]

    return x


def union(a, b):

    root_a = find(a)
    root_b = find(b)

    if root_a == root_b:
        return False

    # Union by component size
    if component_size[root_a] < component_size[root_b]:
        root_a, root_b = root_b, root_a

    parent[root_b] = root_a

    component_size[root_a] += component_size[root_b]

    return True


print("--- Leakage-Aware Group Construction ---\n")

print("Translation pairs:", f"{n:,}")

sentence_lookup = {}

exact_union_counts = {}

# Step 1: Group exact source and target matches
for side in ["source", "target"]:

    column = f"{side}_normalized"

    lookup = {}
    successful_unions = 0

    for i, sentence in enumerate(
        grouped_training[column]
    ):

        if sentence in lookup:

            successful_unions += int(
                union(i, lookup[sentence])
            )

        else:
            lookup[sentence] = i

    sentence_lookup[side] = lookup

    exact_union_counts[side] = successful_unions

    print(
        f"Exact {side} group merges:",
        f"{successful_unions:,}"
    )


# Step 2: Connect near-duplicate sentences
near_duplicate_union_counts = {}

for side in ["source", "target"]:

    matches = in_domain_matches[side]

    selected_matches = matches.loc[
        matches["similarity"] >= GROUPING_THRESHOLD
    ]

    lookup = sentence_lookup[side]

    successful_unions = 0

    for row in selected_matches.itertuples(index=False):

        index_a = lookup[row.sentence_a]
        index_b = lookup[row.sentence_b]

        successful_unions += int(
            union(index_a, index_b)
        )

    near_duplicate_union_counts[side] = successful_unions

    print(
        f"Near-duplicate {side} relationships:",
        f"{len(selected_matches):,}"
    )

    print(
        f"Near-duplicate {side} group merges:",
        f"{successful_unions:,}"
    )


# Step 3: Assign final group identifiers
grouped_training["group_id"] = [
    find(i) for i in range(n)
]

group_sizes = (
    grouped_training.groupby("group_id")
    .size()
)

# Step 4: Group statistics
print("\n--- Group Statistics ---\n")

print("Total translation pairs:",
      f"{len(grouped_training):,}")

print("Unique groups:",
      f"{len(group_sizes):,}")

print("Singleton groups:",
      f"{(group_sizes == 1).sum():,}")

print("Multi-pair groups:",
      f"{(group_sizes > 1).sum():,}")

print("Pairs in multi-pair groups:",
      f"{group_sizes[group_sizes > 1].sum():,}")

print("Largest group:",
      f"{group_sizes.max():,}")

print("Mean group size:",
      round(group_sizes.mean(), 4))

print("\n--- Group Size Distribution ---\n")

print(
    group_sizes.value_counts()
    .sort_index()
    .rename_axis("group_size")
    .rename("number_of_groups")
    .to_string()
)

print("\n--- Ten Largest Groups ---\n")

print(
    group_sizes.nlargest(10).to_string()
)

assert len(grouped_training) == len(training_no_leakage)
assert grouped_training["group_id"].notna().all()
assert group_sizes.sum() == n

print("\nTranslation pairs removed: 0")

print("\nGroup construction validation: PASSED")


# Notebook cell 48
from sklearn.model_selection import GroupShuffleSplit

print("--- Group-Aware Dataset Splitting ---\n")

# Stage 1: Training (80%) and temporary pool (20%)
first_splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=SEED
)

train_indices, temp_indices = next(
    first_splitter.split(
        grouped_training,
        groups=grouped_training["group_id"]
    )
)

train_df = (
    grouped_training.iloc[train_indices]
    .copy()
    .reset_index(drop=True)
)

temp_df = (
    grouped_training.iloc[temp_indices]
    .copy()
    .reset_index(drop=True)
)

# Stage 2: Validation (10%) and in-domain test (10%)
second_splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=SEED
)

val_indices, test_indices = next(
    second_splitter.split(
        temp_df,
        groups=temp_df["group_id"]
    )
)

val_df = (
    temp_df.iloc[val_indices]
    .copy()
    .reset_index(drop=True)
)

test_df = (
    temp_df.iloc[test_indices]
    .copy()
    .reset_index(drop=True)
)

# Preserve independent cross-domain evaluation data
cross_domain_df = (
    cross_domain_candidates
    .copy()
    .reset_index(drop=True)
)

# Collect datasets
dataset_splits = {
    "train": train_df,
    "validation": val_df,
    "test_in_domain": test_df,
    "test_cross_domain": cross_domain_df
}

split_statistics = []

for name, df in dataset_splits.items():

    print(f"Dataset: {name}")
    print(f"Translation pairs: {len(df):,}")

    if name != "test_cross_domain":

        percentage = (
            100 * len(df) / len(grouped_training)
        )

        print(f"Training pool proportion: {percentage:.2f}%")

        print(
            "Independent groups:",
            f"{df['group_id'].nunique():,}"
        )

    print("\nCorpus composition:")

    print(
        df["corpus"]
        .value_counts()
        .to_string()
    )

    print("\nCorpus proportions (%):")

    print(
        df["corpus"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
        .to_string()
    )

    split_statistics.append({
        "split": name,
        "total_pairs": len(df),
        "OpenSubtitles": int(
            (df["corpus"] == "OpenSubtitles").sum()
        ),
        "GNOME": int(
            (df["corpus"] == "GNOME").sum()
        ),
        "Wikimedia": int(
            (df["corpus"] == "Wikimedia").sum()
        )
    })

    print("-" * 55)

split_stats_df = pd.DataFrame(split_statistics)

print("\n--- Dataset Split Summary ---\n")

print(split_stats_df.to_string(index=False))

# Verify all pairs were preserved
assert (
    len(train_df) +
    len(val_df) +
    len(test_df)
    == len(grouped_training)
)

assert len(cross_domain_df) == len(cross_domain_candidates)

print("\nTotal in-domain pairs:",
      f"{len(grouped_training):,}")

print("Total cross-domain pairs:",
      f"{len(cross_domain_df):,}")

print("Total dataset pairs:",
      f"{sum(len(df) for df in dataset_splits.values()):,}")

print("\nDataset size conservation: PASSED")


# Notebook cell 50
from itertools import combinations

print("--- Comprehensive Dataset Split Validation ---\n")

in_domain_splits = {
    "train": train_df,
    "validation": val_df,
    "test_in_domain": test_df
}

validation_records = []

# 1. Pairwise overlap validation
print("1. Pairwise In-Domain Overlap\n")

for (name_a, df_a), (name_b, df_b) in combinations(
    in_domain_splits.items(), 2
):

    group_overlap = len(
        set(df_a["group_id"])
        & set(df_b["group_id"])
    )

    source_overlap = len(
        set(df_a["source_normalized"])
        & set(df_b["source_normalized"])
    )

    target_overlap = len(
        set(df_a["target_normalized"])
        & set(df_b["target_normalized"])
    )

    ids_a = set(zip(df_a["corpus"], df_a["pair_id"]))
    ids_b = set(zip(df_b["corpus"], df_b["pair_id"]))

    pair_id_overlap = len(ids_a & ids_b)

    print(f"{name_a} vs. {name_b}")
    print("  Shared groups:", group_overlap)
    print("  Shared source sentences:", source_overlap)
    print("  Shared target sentences:", target_overlap)
    print("  Shared original pair IDs:", pair_id_overlap)

    assert group_overlap == 0
    assert source_overlap == 0
    assert target_overlap == 0
    assert pair_id_overlap == 0

    validation_records.append({
        "split_a": name_a,
        "split_b": name_b,
        "group_overlap": group_overlap,
        "source_overlap": source_overlap,
        "target_overlap": target_overlap,
        "pair_id_overlap": pair_id_overlap
    })

    print("  Validation: PASSED\n")


# 2. Near-duplicate relationship validation
print("2. Near-Duplicate Relationship Validation\n")

near_duplicate_validation = {}

for side in ["source", "target"]:

    column = f"{side}_normalized"

    sentence_to_split = {}

    for split_name, df in in_domain_splits.items():

        for sentence in df[column].unique():

            if sentence in sentence_to_split:
                assert sentence_to_split[sentence] == split_name

            sentence_to_split[sentence] = split_name

    selected_matches = in_domain_matches[side].loc[
        in_domain_matches[side]["similarity"]
        >= GROUPING_THRESHOLD
    ]

    violations = 0

    for row in selected_matches.itertuples(index=False):

        split_a = sentence_to_split[row.sentence_a]
        split_b = sentence_to_split[row.sentence_b]

        if split_a != split_b:
            violations += 1

    near_duplicate_validation[side] = {
        "relationships_checked": len(selected_matches),
        "cross_split_violations": violations
    }

    print(f"{side.capitalize()} relationships checked:",
          f"{len(selected_matches):,}")

    print("Cross-split violations:", violations)

    assert violations == 0

    print("Validation: PASSED\n")


# 3. Cross-domain validation
print("3. Cross-Domain Separation\n")

for name, df in in_domain_splits.items():

    source_overlap = len(
        set(df["source_normalized"]) & wiki_sources
    )

    target_overlap = len(
        set(df["target_normalized"]) & wiki_targets
    )

    lexical_violations = int(
        (
            df["max_lexical_similarity"]
            >= CROSS_DOMAIN_LEAKAGE_THRESHOLD
        ).sum()
    )

    print(f"Dataset: {name}")
    print("  Exact source overlap:", source_overlap)
    print("  Exact target overlap:", target_overlap)
    print("  Flagged lexical overlap:", lexical_violations)

    assert source_overlap == 0
    assert target_overlap == 0
    assert lexical_violations == 0

    print("  Validation: PASSED\n")


# 4. Dataset identity and size conservation
print("4. Dataset Integrity\n")

combined_in_domain = pd.concat(
    list(in_domain_splits.values()),
    ignore_index=True
)

original_ids = set(
    zip(
        grouped_training["corpus"],
        grouped_training["pair_id"]
    )
)

combined_ids = set(
    zip(
        combined_in_domain["corpus"],
        combined_in_domain["pair_id"]
    )
)

assert original_ids == combined_ids

assert len(combined_in_domain) == len(grouped_training)

assert not combined_in_domain.duplicated(
    subset=["corpus", "pair_id"]
).any()

assert not combined_in_domain.duplicated(
    subset=["source_normalized", "target_normalized"]
).any()

assert set(cross_domain_df["corpus"]) == {"Wikimedia"}

assert len(cross_domain_df) == len(cross_domain_candidates)

assert set(cross_domain_df["pair_id"]) == set(
    cross_domain_candidates["pair_id"]
)

assert not combined_in_domain["corpus"].eq("Wikimedia").any()

print("Missing in-domain pairs: 0")
print("Repeated original pair IDs: 0")
print("Duplicate translation pairs: 0")
print("Wikimedia isolation: PASSED")
print("Dataset size conservation: PASSED")

split_validation_df = pd.DataFrame(validation_records)

print("\n" + "=" * 60)
print("ALL DATASET SPLIT VALIDATION CHECKS PASSED")
print("=" * 60)


# Notebook cell 52
from transformers import AutoTokenizer
from huggingface_hub import model_info

NLLB_MODEL_ID = config["tokenizer"]["model_id"]

LANGUAGE_CODES = {
    "Scottish Gaelic": "gla_Latn",
    "Irish": "gle_Latn",
    "English": "eng_Latn"
}

print("--- NLLB-200 Tokenizer Initialization ---\n")

# Record the model repository revision
NLLB_MODEL_REVISION = config["tokenizer"]["revision"]

print("Model:", NLLB_MODEL_ID)
print("Repository revision:", NLLB_MODEL_REVISION)

# Load tokenizer only
start_time = time.perf_counter()

tokenizer = AutoTokenizer.from_pretrained(
    NLLB_MODEL_ID,
    revision=NLLB_MODEL_REVISION,
    src_lang="gla_Latn",
    tgt_lang="gle_Latn"
)

loading_time = time.perf_counter() - start_time

print("\nTokenizer class:",
      tokenizer.__class__.__name__)

print("Vocabulary size:",
      f"{len(tokenizer):,}")

print(f"Loading time: {loading_time:.2f} seconds")

print("\n--- Language Token Verification ---\n")

language_token_ids = {}

for language, code in LANGUAGE_CODES.items():

    token_id = tokenizer.convert_tokens_to_ids(code)

    supported = (
        token_id is not None
        and token_id != tokenizer.unk_token_id
        and tokenizer.convert_ids_to_tokens(token_id) == code
    )

    language_token_ids[language] = token_id

    print(f"Language: {language}")
    print(f"Language code: {code}")
    print(f"Token ID: {token_id}")
    print(f"Supported: {supported}")
    print("-" * 40)

    assert supported, f"Unsupported language: {language}"

print("\nTokenizer compatibility validation: PASSED")


# Notebook cell 54
print("--- Sequence Length Analysis ---\n")

TOKENIZATION_BATCH_SIZE = 512
LENGTH_THRESHOLDS = [64, 128, 256]

sequence_statistics = []


def calculate_token_lengths(texts, is_target=False):

    lengths = []

    for start in range(
        0, len(texts), TOKENIZATION_BATCH_SIZE
    ):

        batch = texts[
            start:start + TOKENIZATION_BATCH_SIZE
        ]

        if is_target:

            encoded = tokenizer(
                text_target=batch,
                add_special_tokens=True,
                truncation=False,
                verbose=False
            )

        else:

            encoded = tokenizer(
                batch,
                add_special_tokens=True,
                truncation=False,
                verbose=False
            )

        lengths.extend(
            len(ids) for ids in encoded["input_ids"]
        )

    return lengths


tokenizer.src_lang = "gla_Latn"
tokenizer.tgt_lang = "gle_Latn"

for name, df in dataset_splits.items():

    start_time = time.perf_counter()

    print("=" * 60)
    print(f"DATASET: {name.upper()}")
    print("=" * 60)

    # Source token lengths
    df["source_tokens"] = calculate_token_lengths(
        df["source"].tolist(),
        is_target=False
    )

    # Target token lengths
    df["target_tokens"] = calculate_token_lengths(
        df["target"].tolist(),
        is_target=True
    )

    for side in ["source", "target"]:

        lengths = df[f"{side}_tokens"]

        stats = {
            "split": name,
            "language_side": side,
            "samples": len(lengths),
            "mean": float(lengths.mean()),
            "median": float(lengths.median()),
            "std": float(lengths.std()),
            "minimum": int(lengths.min()),
            "maximum": int(lengths.max()),
            "p95": float(lengths.quantile(0.95)),
            "p99": float(lengths.quantile(0.99))
        }

        print(f"\n{side.capitalize()} token statistics:\n")

        print(lengths.describe(
            percentiles=[0.50, 0.95, 0.99]
        ).round(2).to_string())

        print("\nSequence length threshold analysis:")

        for threshold in LENGTH_THRESHOLDS:

            exceeding = int(
                (lengths > threshold).sum()
            )

            percentage = (
                100 * exceeding / len(lengths)
            )

            stats[f"above_{threshold}"] = exceeding

            print(
                f"Above {threshold} tokens: "
                f"{exceeding:,} ({percentage:.2f}%)"
            )

        sequence_statistics.append(stats)

    elapsed = time.perf_counter() - start_time

    print(f"\nProcessing time: {elapsed:.2f} seconds\n")


sequence_stats_df = pd.DataFrame(sequence_statistics)

print("\n--- Sequence Length Summary ---\n")

print(
    sequence_stats_df.round(2).to_string(index=False)
)

# Validation
for name, df in dataset_splits.items():

    assert df["source_tokens"].notna().all()
    assert df["target_tokens"].notna().all()
    assert (df["source_tokens"] > 0).all()
    assert (df["target_tokens"] > 0).all()

print("\nSequence length analysis: PASSED")


# Notebook cell 56
print("--- Stable Sample Identifier Generation ---\n")

CORPUS_VERSIONS = {name: info["version"] for name, info in config["corpora"].items()}

EXPORT_COLUMNS = config["export"]["columns"]


def generate_sample_id(corpus, pair_id):

    corpus_name = corpus.lower()
    version = CORPUS_VERSIONS[corpus]

    return (
        f"{corpus_name}_"
        f"{version}_"
        f"{int(pair_id):06d}"
    )


finalized_splits = {}

all_sample_ids = []

for name, df in dataset_splits.items():

    finalized = df.copy()

    # Generate permanent sample identifiers
    finalized["sample_id"] = [
        generate_sample_id(corpus, pair_id)

        for corpus, pair_id in zip(
            finalized["corpus"],
            finalized["pair_id"]
        )
    ]

    # Validate identifiers
    assert finalized["sample_id"].notna().all()
    assert finalized["sample_id"].is_unique

    # Create standardized export schema
    finalized = (
        finalized[EXPORT_COLUMNS]
        .copy()
        .reset_index(drop=True)
    )

    # Validate dataset content
    assert finalized["source"].notna().all()
    assert finalized["target"].notna().all()

    assert finalized["source"].str.strip().ne("").all()
    assert finalized["target"].str.strip().ne("").all()

    finalized_splits[name] = finalized

    all_sample_ids.extend(
        finalized["sample_id"].tolist()
    )

    print(f"Dataset: {name}")

    print(f"Translation pairs: {len(finalized):,}")

    print(
        "Unique sample IDs:",
        f"{finalized['sample_id'].nunique():,}"
    )

    print("\nExample identifiers:")

    print(
        finalized[
            ["sample_id", "corpus", "pair_id"]
        ].head(3).to_string(index=False)
    )

    print("-" * 65)


# Global validation
assert len(all_sample_ids) == len(set(all_sample_ids))

assert len(all_sample_ids) == sum(
    len(df) for df in dataset_splits.values()
)

assert len(all_sample_ids) == 18721

print("\n--- Global Identifier Validation ---\n")

print("Total sample identifiers:",
      f"{len(all_sample_ids):,}")

print("Globally unique identifiers:",
      f"{len(set(all_sample_ids)):,}")

print("Duplicate identifiers:",
      len(all_sample_ids) - len(set(all_sample_ids)))

print("\nFinal dataset schema:")

for column in EXPORT_COLUMNS:
    print(f"  - {column}")

print("\nStable sample identifier validation: PASSED")


# Notebook cell 58
print("--- Dataset Export and Integrity Verification ---\n")

PROCESSED_DIR = PROJECT_ROOT / "data/processed"

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

processed_dataset_manifest = {
    "dataset_name": "Scottish Gaelic-Irish Parallel Corpus",
    "dataset_version": "1.0.0-rc1",
    "status": "provisional",
    "source_language": "Scottish Gaelic",
    "target_language": "Irish",
    "source_language_code": "gd",
    "target_language_code": "ga",
    "random_seed": SEED,
    "grouping_threshold": GROUPING_THRESHOLD,
    "total_pairs": len(all_sample_ids),
    "schema": EXPORT_COLUMNS,
    "encoding": "UTF-8",
    "format": "CSV",
    "tokenizer": {
        "model_id": NLLB_MODEL_ID,
        "revision": NLLB_MODEL_REVISION
    },
    "splits": {}
}

exported_paths = {}

for name, df in finalized_splits.items():

    output_path = PROCESSED_DIR / f"{name}.csv.pending"

    # Export dataset
    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8",
        lineterminator="\n"
    )

    # Calculate file checksum
    checksum = calculate_sha256(output_path)

    file_size = output_path.stat().st_size

    # Reload exported dataset
    reloaded = pd.read_csv(
        output_path,
        encoding="utf-8",
        keep_default_na=False,
        dtype={
            "sample_id": str,
            "source": str,
            "target": str,
            "corpus": str,
            "pair_id": "int64"
        }
    )

    # Verify content preservation
    assert len(reloaded) == len(df)

    assert list(reloaded.columns) == EXPORT_COLUMNS

    assert reloaded["sample_id"].is_unique

    pd.testing.assert_frame_equal(
        df.reset_index(drop=True),
        reloaded.reset_index(drop=True),
        check_dtype=False
    )

    # Reject a non-identical release before replacing the existing file.
    expected = config["expected_results"]["splits"][name]
    if len(df) != expected["translation_pairs"] or checksum != expected["sha256"]:
        output_path.unlink()
        raise RuntimeError(f"Release mismatch for {name}: {checksum}")
    final_path = PROCESSED_DIR / f"{name}.csv"
    output_path.replace(final_path)
    output_path = final_path

    # Record export metadata
    processed_dataset_manifest["splits"][name] = {
        "filename": output_path.name,
        "translation_pairs": len(df),
        "file_size_bytes": file_size,
        "sha256": checksum,
        "corpus_distribution": {
            corpus: int(count)
            for corpus, count in
            df["corpus"].value_counts().items()
        },
        "integrity_validation": "PASSED"
    }

    exported_paths[name] = output_path

    print(f"Dataset: {name}")
    print(f"File: {output_path.name}")
    print(f"Translation pairs: {len(df):,}")
    print(f"File size: {file_size / 1024:.2f} KB")
    print(f"SHA-256: {checksum}")
    print("Content preservation: PASSED")
    print("-" * 70)


# Save processed dataset manifest
processed_manifest_path = (
    PROJECT_ROOT /
    "docs/processed_dataset_manifest.json"
)

with open(
    processed_manifest_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        processed_dataset_manifest,
        f,
        indent=4,
        ensure_ascii=False
    )


# Global export verification
total_exported = sum(
    item["translation_pairs"]
    for item in
    processed_dataset_manifest["splits"].values()
)

total_file_size = sum(
    path.stat().st_size
    for path in exported_paths.values()
)

assert total_exported == 18721

print("\n--- Export Summary ---\n")

print("Dataset files exported:", len(exported_paths))

print("Total translation pairs:", f"{total_exported:,}")

print(
    f"Total dataset size: "
    f"{total_file_size / (1024 ** 2):.2f} MB"
)

print("\nProcessed dataset manifest:")
print(processed_manifest_path)

print("\nDataset export and integrity verification: PASSED")


# Notebook cell 60
print("--- Audit File Export ---\n")

AUDIT_DIR = PROJECT_ROOT / "data/audits"

AUDIT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

audit_manifest = {}


def export_audit(filename, dataframe):

    output_path = AUDIT_DIR / filename

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8",
        lineterminator="\n"
    )

    checksum = calculate_sha256(output_path)
    file_size = output_path.stat().st_size

    audit_manifest[filename] = {
        "rows": len(dataframe),
        "columns": len(dataframe.columns),
        "file_size_bytes": file_size,
        "sha256": checksum
    }

    print(
        f"{filename:<48}"
        f"{len(dataframe):>8,} rows"
        f" | {file_size / 1024:>9.2f} KB"
    )


# 1. Structural filtering audits
print("1. Structural Filtering Audits\n")

for name, df in structural_audits.items():

    export_audit(
        f"{name.lower()}_structural_audit.csv",
        df
    )


# 2. Semantic filtering audits
print("\n2. Semantic Filtering Audits\n")

for name, df in semantic_audits.items():

    export_audit(
        f"{name.lower()}_semantic_audit.csv",
        df
    )


# 3. Domain cleaning and deduplication
print("\n3. Domain Cleaning and Deduplication\n")

export_audit(
    "domain_cleaning_audit.csv",
    domain_cleaning_audit
)

export_audit(
    "removed_software_identifiers.csv",
    removed_identifiers
)

export_audit(
    "deduplication_audit.csv",
    deduplication_audit
)


# 4. Cross-domain leakage prevention
print("\n4. Cross-Domain Leakage Audits\n")

export_audit(
    "exact_leakage_audit.csv",
    exact_leakage_audit
)

export_audit(
    "near_duplicate_leakage_audit.csv",
    final_leakage_audit
)

export_audit(
    "cross_domain_excluded_pairs.csv",
    near_duplicate_removed
)


# 5. In-domain near-duplicate relationships
print("\n5. In-Domain Near-Duplicate Audits\n")

for side, df in in_domain_matches.items():

    export_audit(
        f"{side}_near_duplicate_relationships.csv",
        df
    )

export_audit(
    "near_duplicate_inspection_samples.csv",
    inspection_df
)


# 6. Final split assignments
print("\n6. Final Dataset Assignments\n")

assignment_frames = []

for name, df in dataset_splits.items():

    assignments = df[
        ["corpus", "pair_id",
         "source_tokens", "target_tokens"]
    ].copy()

    assignments["sample_id"] = [
        generate_sample_id(corpus, pair_id)
        for corpus, pair_id in zip(
            assignments["corpus"],
            assignments["pair_id"]
        )
    ]

    assignments["split"] = name

    if "group_id" in df.columns:

        assignments["group_id"] = (
            df["group_id"].astype("Int64")
        )

    else:

        assignments["group_id"] = pd.Series(
            pd.NA,
            index=assignments.index,
            dtype="Int64"
        )

    assignment_frames.append(assignments)


final_assignments = pd.concat(
    assignment_frames,
    ignore_index=True
)

final_assignments = final_assignments[
    [
        "sample_id",
        "corpus",
        "pair_id",
        "split",
        "group_id",
        "source_tokens",
        "target_tokens"
    ]
]

assert len(final_assignments) == 18721
assert final_assignments["sample_id"].is_unique
assert set(final_assignments["sample_id"]) == set(all_sample_ids)

export_audit(
    "final_dataset_assignments.csv",
    final_assignments
)


# 7. Split validation records
print("\n7. Split Validation Records\n")

export_audit(
    "split_validation.csv",
    split_validation_df
)


# 8. Save audit manifest
audit_manifest_path = (
    PROJECT_ROOT / "docs/audit_manifest.json"
)

with open(
    audit_manifest_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        audit_manifest,
        f,
        indent=4,
        ensure_ascii=False
    )


# 9. Verify exported checksums
for filename, info in audit_manifest.items():

    path = AUDIT_DIR / filename

    assert path.exists()

    assert calculate_sha256(path) == info["sha256"]


total_audit_size = sum(
    info["file_size_bytes"]
    for info in audit_manifest.values()
)

print("\n--- Audit Export Summary ---\n")

print("Audit files exported:", len(audit_manifest))

print(
    f"Total audit size: "
    f"{total_audit_size / (1024 ** 2):.2f} MB"
)

print("Audit manifest:", audit_manifest_path)

print("SHA-256 verification: PASSED")

print("\nAudit file export: PASSED")


# Notebook cell 62
print("--- Consolidated Dataset Statistics ---\n")

# 1. Corpus-level preparation statistics
corpus_statistics = []

for name in ["OpenSubtitles", "GNOME", "Wikimedia"]:

    raw_count = len(corpora[name])

    structural_count = len(
        structural_candidates[name]
    )

    semantic_count = len(
        semantic_candidates[name]
    )

    final_count = sum(
        int((df["corpus"] == name).sum())
        for df in finalized_splits.values()
    )

    corpus_statistics.append({
        "corpus": name,
        "version": CORPUS_VERSIONS[name],
        "raw_pairs": raw_count,
        "after_structural_filtering": structural_count,
        "after_semantic_filtering": semantic_count,
        "final_pairs": final_count,
        "total_removed": raw_count - final_count,
        "retention_percent": round(
            100 * final_count / raw_count, 2
        )
    })

corpus_statistics_df = pd.DataFrame(
    corpus_statistics
)

print("1. Corpus-Level Statistics\n")

print(
    corpus_statistics_df.to_string(index=False)
)


# 2. Dataset preparation funnel
raw_total = sum(
    len(df) for df in corpora.values()
)

structural_total = sum(
    len(df) for df in structural_candidates.values()
)

semantic_total = sum(
    len(df) for df in semantic_candidates.values()
)

domain_cleaned_total = (
    len(domain_cleaned_training)
    + len(cross_domain_candidates)
)

deduplicated_total = (
    len(deduplicated_training)
    + len(cross_domain_candidates)
)

exact_leakage_total = (
    len(training_no_exact_leakage)
    + len(cross_domain_candidates)
)

final_total = sum(
    len(df) for df in finalized_splits.values()
)

funnel_stages = [
    ("Raw dataset", raw_total),
    ("Structural filtering", structural_total),
    ("Semantic filtering", semantic_total),
    ("Domain-specific cleaning", domain_cleaned_total),
    ("Cross-corpus deduplication", deduplicated_total),
    ("Exact leakage prevention", exact_leakage_total),
    ("Near-duplicate leakage prevention", final_total)
]

funnel_records = []

previous_count = raw_total

for stage, count in funnel_stages:

    funnel_records.append({
        "stage": stage,
        "remaining_pairs": count,
        "removed_at_stage": previous_count - count,
        "cumulative_retention_percent": round(
            100 * count / raw_total, 2
        )
    })

    previous_count = count

funnel_df = pd.DataFrame(funnel_records)

print("\n2. Dataset Preparation Funnel\n")

print(funnel_df.to_string(index=False))


# 3. Group construction statistics
group_statistics = {
    "total_in_domain_pairs": len(grouped_training),
    "independent_groups": len(group_sizes),
    "singleton_groups": int(
        (group_sizes == 1).sum()
    ),
    "multi_pair_groups": int(
        (group_sizes > 1).sum()
    ),
    "pairs_in_multi_pair_groups": int(
        group_sizes[group_sizes > 1].sum()
    ),
    "largest_group": int(group_sizes.max()),
    "mean_group_size": float(group_sizes.mean()),
    "grouping_threshold": GROUPING_THRESHOLD,
    "source_relationships": int(
        (
            in_domain_matches["source"]["similarity"]
            >= GROUPING_THRESHOLD
        ).sum()
    ),
    "target_relationships": int(
        (
            in_domain_matches["target"]["similarity"]
            >= GROUPING_THRESHOLD
        ).sum()
    )
}

print("\n3. Group Construction Statistics\n")

for key, value in group_statistics.items():

    print(f"{key}: {value}")


# 4. Consolidated statistical report
dataset_statistics = {
    "dataset_name": "Scottish Gaelic-Irish Parallel Corpus",
    "dataset_version": "1.0.0-rc1",
    "status": "provisional",
    "source_language": "Scottish Gaelic",
    "target_language": "Irish",
    "random_seed": SEED,

    "overview": {
        "raw_pairs": raw_total,
        "final_pairs": final_total,
        "removed_pairs": raw_total - final_total,
        "retention_percent": round(
            100 * final_total / raw_total, 2
        ),
        "removal_percent": round(
            100 * (raw_total - final_total) / raw_total,
            2
        )
    },

    "corpus_statistics":
        corpus_statistics_df.to_dict(orient="records"),

    "preparation_funnel":
        funnel_df.to_dict(orient="records"),

    "structural_filtering":
        structural_stats_df.to_dict(orient="records"),

    "semantic_filtering":
        semantic_filter_stats_df.to_dict(orient="records"),

    "filter_configuration": {
        "structural": FILTER_CONFIG,
        "semantic_thresholds": SEMANTIC_THRESHOLDS,
        "semantic_model": SEMANTIC_MODEL_ID,
        "semantic_model_revision": SEMANTIC_MODEL_REVISION,
        "cross_domain_leakage_threshold":
            CROSS_DOMAIN_LEAKAGE_THRESHOLD,
        "in_domain_grouping_threshold":
            GROUPING_THRESHOLD,
        "character_ngram_range": [3, 5]
    },

    "group_statistics": group_statistics,

    "dataset_splits":
        split_stats_df.to_dict(orient="records"),

    "sequence_length_statistics":
        sequence_stats_df.to_dict(orient="records"),

    "model_configuration": {
        "model_id": NLLB_MODEL_ID,
        "model_revision": NLLB_MODEL_REVISION,
        "training_max_source_length": 128,
        "training_max_target_length": 128,
        "evaluation_max_input_length": 256,
        "evaluation_max_new_tokens": 256,
        "padding": "dynamic",
        "proposed_num_beams": 4
    },

    "validation": {
        "pairwise_overlap":
            split_validation_df.to_dict(orient="records"),
        "near_duplicate_validation":
            near_duplicate_validation,
        "cross_domain_separation": "PASSED",
        "dataset_integrity": "PASSED",
        "tokenizer_compatibility": "PASSED",
        "sample_id_uniqueness": "PASSED",
        "export_integrity": "PASSED"
    },

    "outstanding_requirements": [
        "Corpus licensing verification",
        "Independent bilingual reference validation",
        "Fresh runtime reproducibility verification"
    ]
}


# 5. Export statistical report
statistics_path = (
    PROJECT_ROOT / "docs/dataset_statistics.json"
)

with open(
    statistics_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        dataset_statistics,
        f,
        indent=4,
        ensure_ascii=False,
        allow_nan=False
    )


# 6. Reload and validate
with open(
    statistics_path,
    "r",
    encoding="utf-8"
) as f:

    reloaded_statistics = json.load(f)

assert reloaded_statistics["overview"]["raw_pairs"] == 27880
assert reloaded_statistics["overview"]["final_pairs"] == 18721

assert sum(
    item["final_pairs"]
    for item in corpus_statistics
) == final_total

assert sum(
    item["removed_at_stage"]
    for item in funnel_records
) == raw_total - final_total


print("\n4. Overall Dataset Summary\n")

for key, value in dataset_statistics["overview"].items():

    print(f"{key}: {value}")

print("\nStatistics file:", statistics_path)

print("SHA-256:", calculate_sha256(statistics_path))

print("\nConsolidated dataset statistics: PASSED")


# Notebook cell 64
import matplotlib.pyplot as plt
import numpy as np

print("--- Final Research Visualizations ---\n")

FIGURE_DIR = PROJECT_ROOT / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300

COLORS = {
    "navy": "#17365D",
    "blue": "#4472C4",
    "light_blue": "#A9C4EB",
    "green": "#548235",
    "orange": "#ED7D31",
    "red": "#C0504D",
    "gray": "#D9E1F2"
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})

generated_figures = []


def save_figure(fig, filename):

    path = FIGURE_DIR / filename

    fig.savefig(
        path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    generated_figures.append(path)

    print(f"Saved: {filename}")

    plt.close()
    plt.close(fig)


# =====================================================
# Figure 1: Dataset Preparation Funnel
# =====================================================

fig, ax = plt.subplots(figsize=(11, 6))

stages = funnel_df["stage"].tolist()
counts = funnel_df["remaining_pairs"].tolist()

positions = np.arange(len(stages))

bars = ax.barh(
    positions,
    counts,
    color=COLORS["blue"],
    height=0.65
)

bars[0].set_color(COLORS["navy"])
bars[-1].set_color(COLORS["green"])

ax.set_yticks(positions)
ax.set_yticklabels(stages)
ax.invert_yaxis()

for i, count in enumerate(counts):

    retention = 100 * count / counts[0]

    ax.text(
        count + 350,
        i,
        f"{count:,} ({retention:.2f}%)",
        va="center",
        fontsize=10
    )

ax.set_xlim(0, max(counts) * 1.28)

ax.set_xlabel("Translation pairs")
ax.set_title(
    "Dataset Preparation and Retention",
    fontweight="bold"
)

ax.grid(axis="x", alpha=0.15)
ax.set_axisbelow(True)

fig.tight_layout()

save_figure(
    fig,
    "dataset_preparation_funnel.png"
)


# =====================================================
# Figure 2: Corpus Retention Comparison
# =====================================================

fig, ax = plt.subplots(figsize=(9, 5.5))

names = corpus_statistics_df["corpus"].tolist()
raw = corpus_statistics_df["raw_pairs"].to_numpy()
retained = corpus_statistics_df["final_pairs"].to_numpy()

x = np.arange(len(names))
width = 0.34

raw_bars = ax.bar(
    x - width / 2,
    raw,
    width,
    label="Original corpus",
    color=COLORS["gray"]
)

retained_bars = ax.bar(
    x + width / 2,
    retained,
    width,
    label="Retained corpus",
    color=COLORS["blue"]
)

ax.bar_label(
    raw_bars,
    labels=[f"{v:,}" for v in raw],
    padding=4
)

ax.bar_label(
    retained_bars,
    labels=[
        f"{v:,}\n({100*v/r:.2f}%)"
        for v, r in zip(retained, raw)
    ],
    padding=4
)

ax.set_xticks(x)
ax.set_xticklabels(names)

ax.set_ylim(0, max(raw) * 1.22)
ax.set_ylabel("Translation pairs")

ax.set_title(
    "Corpus Retention After Dataset Preparation",
    fontweight="bold"
)

ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.15)
ax.set_axisbelow(True)

fig.tight_layout()

save_figure(
    fig,
    "corpus_retention_comparison.png"
)


# =====================================================
# Figure 3: Dataset Split Distribution
# =====================================================

fig, ax = plt.subplots(figsize=(10, 6))

split_labels = [
    "Training",
    "Validation",
    "In-domain test",
    "Cross-domain test"
]

x = np.arange(len(split_labels))
bottom = np.zeros(len(split_labels))

corpus_colors = {
    "OpenSubtitles": COLORS["blue"],
    "GNOME": COLORS["orange"],
    "Wikimedia": COLORS["green"]
}

for corpus, color in corpus_colors.items():

    values = split_stats_df[corpus].to_numpy()

    ax.bar(
        x,
        values,
        bottom=bottom,
        label=corpus,
        color=color,
        width=0.6
    )

    bottom += values

for i, total in enumerate(bottom):

    ax.text(
        i,
        total + 200,
        f"{int(total):,}",
        ha="center",
        fontweight="bold"
    )

ax.set_xticks(x)
ax.set_xticklabels(split_labels)

ax.set_ylim(0, max(bottom) * 1.18)

ax.set_ylabel("Translation pairs")

ax.set_title(
    "Final Dataset Split Composition",
    fontweight="bold"
)

ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.15)
ax.set_axisbelow(True)

fig.tight_layout()

save_figure(
    fig,
    "dataset_split_distribution.png"
)


# =====================================================
# Figure 4: Token Length Distributions
# =====================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5.5)
)

split_colors = {
    "train": COLORS["blue"],
    "validation": COLORS["orange"],
    "test_in_domain": COLORS["green"],
    "test_cross_domain": COLORS["red"]
}

display_names = {
    "train": "Training",
    "validation": "Validation",
    "test_in_domain": "In-domain test",
    "test_cross_domain": "Cross-domain test"
}

bins = np.arange(0, 181, 5)

for ax, side in zip(
    axes,
    ["source", "target"]
):

    for name, df in dataset_splits.items():

        ax.hist(
            df[f"{side}_tokens"],
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.8,
            color=split_colors[name],
            label=display_names[name]
        )

    ax.axvline(
        128,
        color=COLORS["navy"],
        linestyle="--",
        linewidth=1.3,
        label="Training limit (128)"
    )

    ax.set_title(
        "Scottish Gaelic Source"
        if side == "source"
        else "Irish Target"
    )

    ax.set_xlabel("NLLB token length")
    ax.set_ylabel("Probability density")
    ax.set_xlim(0, 180)
    ax.grid(alpha=0.12)

axes[1].legend(
    frameon=False,
    fontsize=9
)

fig.suptitle(
    "Token Length Distributions Across Dataset Splits",
    fontsize=15,
    fontweight="bold"
)

fig.tight_layout()

save_figure(
    fig,
    "token_length_distributions.png"
)


# =====================================================
# Figure 5: Leakage-Aware Group Distribution
# =====================================================

fig, ax = plt.subplots(figsize=(10, 5.5))

distribution = (
    group_sizes.value_counts()
    .sort_index()
)

bars = ax.bar(
    distribution.index.astype(str),
    distribution.values,
    color=COLORS["blue"]
)

ax.set_yscale("log")

ax.bar_label(
    bars,
    labels=[
        f"{v:,}"
        for v in distribution.values
    ],
    padding=4,
    fontsize=9
)

ax.set_ylim(0.8, max(distribution.values) * 3)

ax.set_xlabel("Translation pairs per connected group")
ax.set_ylabel("Number of groups (log scale)")

ax.set_title(
    "Leakage-Aware Connected Group Distribution",
    fontweight="bold"
)

ax.grid(axis="y", alpha=0.15)
ax.set_axisbelow(True)

fig.tight_layout()

save_figure(
    fig,
    "leakage_group_distribution.png"
)


# =====================================================
# Figure validation
# =====================================================

print("\n--- Figure Export Summary ---\n")

for path in generated_figures:

    assert path.exists()
    assert path.stat().st_size > 0

    print(
        f"{path.name:<42}"
        f"{path.stat().st_size / 1024:.2f} KB"
    )

assert len(generated_figures) == 5

print("\nNew figures generated:", len(generated_figures))

print(
    "Total PNG figures:",
    len(list(FIGURE_DIR.glob("*.png")))
)

print("\nFinal research visualizations: PASSED")


# Notebook cell 66
print("--- Dataset Card Generation ---\n")

dataset_card = f"""# Scottish Gaelic-Irish Parallel Corpus

## 1. Dataset Overview

| Property | Value |
|---|---|
| Dataset version | 1.0.0-rc1 |
| Status | Provisional release candidate |
| Task | Neural Machine Translation |
| Source language | Scottish Gaelic (gd) |
| Target language | Irish (ga) |
| Language family | Celtic |
| Language branch | Goidelic |
| Original translation pairs | 27,880 |
| Prepared translation pairs | 18,721 |
| Overall retention | 67.15% |
| Random seed | {SEED} |
| Prepared by | Tasnim Alibraheem |
| Course | COE025 - Natural Language Processing |

## 2. Research Objective

This dataset supports the investigation of direct and
English-pivot machine translation between closely related,
low-resource Celtic languages.

The experimental design compares pretrained multilingual
translation systems and domain-aware fine-tuning approaches.

The intended application is a translation assistant supporting
Celtic-language speakers, educational communities and digital
localization activities.

The dataset is intended for academic experimentation rather
than production translation deployment.

## 3. Dataset Sources

All three parallel corpora were obtained through OPUS.

| Corpus | Version | Domain | Original pairs | Retained pairs |
|---|---|---|---:|---:|
| OpenSubtitles | 2024 | Conversational subtitles | 21,401 | 17,126 |
| GNOME | 1 | Software localization | 5,404 | 986 |
| Wikimedia | 20260327 | Encyclopedic content | 1,075 | 609 |
| Total | | | 27,880 | 18,721 |

OpenSubtitles provides the primary conversational training data.

GNOME provides supplementary technical and software localization
data.

Wikimedia is reserved exclusively for cross-domain evaluation.

Original archive URLs, corpus versions and SHA-256 checksums
are recorded in `dataset_manifest.json`.

## 4. Dataset Preparation Pipeline

### 4.1 Structural Filtering

The following conditions were investigated:

- Empty sentences.
- Normalized duplicate translation pairs.
- Identical source and target sentences.
- Excessively short or long sentences.
- Source-target word length imbalance.
- Numerical inconsistencies.
- Placeholder inconsistencies.

Corpus-specific structural thresholds were used to account
for differences between conversational, technical and
encyclopedic text.

| Corpus | Minimum words | Maximum words | Maximum length ratio |
|---|---:|---:|---:|
| OpenSubtitles | 1 | 100 | 2.0 |
| GNOME | 1 | 100 | 3.0 |
| Wikimedia | 5 | 100 | 1.5 |

Structural filtering removed 7,420 translation pairs.

Identical source and target sentences were excluded as a
conservative filtering decision. Some excluded identical
sentences may nevertheless be valid translations.

### 4.2 Semantic Filtering

Semantic similarity was estimated using:

- Model: {SEMANTIC_MODEL_ID}
- Revision: {SEMANTIC_MODEL_REVISION}
- Embedding dimension: 768
- Similarity measure: cosine similarity

Corpus-specific thresholds were selected using preliminary
inspection and calibration experiments.

| Corpus | Similarity threshold |
|---|---:|
| OpenSubtitles | 0.50 |
| GNOME | 0.70 |
| Wikimedia | 0.90 |

Semantic filtering removed 1,520 additional translation pairs.

Semantic similarity is used as a screening heuristic rather
than definitive evidence of translation correctness.

### 4.3 Domain-Specific Cleaning

GNOME translation pairs containing selected software action
and blending identifiers were excluded using regular
expression matching.

This stage removed 218 translation pairs.

### 4.4 Cross-Corpus Deduplication

Normalized source-target pairs were compared across
OpenSubtitles and GNOME.

No additional exact duplicate translation pairs were found
at this stage.

## 5. Data Leakage Prevention

### 5.1 Cross-Domain Separation

The complete original Wikimedia corpus was compared against
the in-domain data pool.

The methodology included:

- Exact normalized source sentence comparison.
- Exact normalized target sentence comparison.
- Exact translation pair comparison.
- Character-level TF-IDF similarity.
- Character n-grams of lengths 3 to 5.
- Lexical similarity threshold of 0.70.

One OpenSubtitles translation pair was conservatively
excluded because of a shared named-entity expression
with a Wikimedia sentence.

The relationship was not confirmed to be an actual duplicate.

### 5.2 In-Domain Leakage Prevention

Potential near-duplicate relationships were detected using
character-level TF-IDF cosine similarity.

A grouping threshold of 0.85 was selected following
preliminary inspection of 39 sentence relationships.

Detected relationships:

- Scottish Gaelic source: 557
- Irish target: 471
- Total: 1,028

A Union-Find algorithm grouped translation pairs connected
through exact or near-duplicate sentence relationships.

| Group statistic | Value |
|---|---:|
| In-domain translation pairs | 18,112 |
| Independent groups | 17,147 |
| Singleton groups | 16,503 |
| Multi-pair groups | 644 |
| Pairs in multi-pair groups | 1,609 |
| Largest connected group | 26 |

No translation pairs were removed during group construction.

Connected groups were assigned exclusively to one
in-domain dataset split.

## 6. Dataset Preparation Summary

| Stage | Remaining pairs | Removed |
|---|---:|---:|
| Original dataset | 27,880 | 0 |
| Structural filtering | 20,460 | 7,420 |
| Semantic filtering | 18,940 | 1,520 |
| Domain-specific cleaning | 18,722 | 218 |
| Cross-corpus deduplication | 18,722 | 0 |
| Exact leakage prevention | 18,722 | 0 |
| Near-duplicate leakage prevention | 18,721 | 1 |

Overall, 9,159 translation pairs were excluded.

## 7. Dataset Splits

GroupShuffleSplit was used with random seed {SEED}.

| Split | OpenSubtitles | GNOME | Wikimedia | Total |
|---|---:|---:|---:|---:|
| Training | 13,721 | 789 | 0 | 14,510 |
| Validation | 1,698 | 103 | 0 | 1,801 |
| In-domain test | 1,707 | 94 | 0 | 1,801 |
| Cross-domain test | 0 | 0 | 609 | 609 |
| Total | 17,126 | 986 | 609 | 18,721 |

Actual in-domain allocation:

- Training: 80.11%
- Validation: 9.94%
- In-domain test: 9.94%

The Wikimedia cross-domain test dataset must not be used
for fine-tuning, hyperparameter selection or model selection.

## 8. Dataset Schema

All exported datasets use UTF-8 encoded CSV files.

| Column | Type | Description |
|---|---|---|
| sample_id | String | Stable unique sample identifier |
| source | String | Scottish Gaelic source sentence |
| target | String | Irish reference translation |
| corpus | String | Original corpus name |
| pair_id | Integer | Original zero-based corpus pair index |

Sample identifiers follow the format:

`corpus_version_originalPairID`

All 18,721 sample identifiers are globally unique.

## 9. Tokenizer and Sequence Configuration

Tokenizer:

- Model: {NLLB_MODEL_ID}
- Revision: {NLLB_MODEL_REVISION}
- Scottish Gaelic: gla_Latn
- Irish: gle_Latn
- English: eng_Latn

| Parameter | Value |
|---|---:|
| Training maximum source length | 128 |
| Training maximum target length | 128 |
| Evaluation maximum input length | 256 |
| Evaluation maximum new tokens | 256 |
| Proposed beam search size | 4 |

Dynamic padding is recommended.

No training source or reference sequence exceeds 128 tokens.
No evaluation source or reference sequence exceeds 256 tokens.

Generated translations and intermediate English pivot
sequences must be checked separately for truncation.

## 10. Validation Results

The following checks passed:

- Dataset size conservation.
- Global sample identifier uniqueness.
- Zero shared groups across in-domain splits.
- Zero exact normalized source overlap.
- Zero exact normalized target overlap.
- Zero detected near-duplicate cross-split violations.
- Zero flagged lexical overlap with Wikimedia.
- CSV export and content preservation.
- SHA-256 integrity verification.

These results apply to the implemented detection methodology
and do not establish the complete absence of data leakage.

## 11. Known Limitations

- Corpus filtering relies on heuristic thresholds.
- Semantic similarity does not guarantee translation accuracy.
- Preliminary manual inspection was not independently
  validated by a qualified bilingual reviewer.
- Some valid translation pairs may have been excluded.
- Some incorrect translation pairs may remain.
- Character-level similarity may miss semantic paraphrases.
- Document-level overlap was not explicitly evaluated.
- Pretrained model exposure to original corpus content
  cannot be ruled out.
- Wikimedia differs from the in-domain data in both subject
  matter and sequence length.
- OpenSubtitles dominates the in-domain corpus.
- GNOME represents only a small proportion of the
  training and evaluation datasets.
- Using LaBSE for both filtering and evaluation may introduce
  metric-dependent selection bias.

## 12. Licensing and Responsible Usage

The original corpus licensing conditions remain applicable.

### OpenSubtitles

OPUS provides access to the parallel corpus but does not
claim ownership of the underlying subtitle content.

Downstream training and redistribution permissions require
further verification.

### GNOME

The corpus inherits licensing conditions from the original
software localization resources.

The applicable source licenses require further verification.

### Wikimedia

The downloaded corpus documentation identifies the
Creative Commons Attribution-ShareAlike 4.0 license.

Applicable attribution and share-alike obligations must
be respected when redistributing adapted material.

### Release Status

This dataset is a provisional research release candidate.

Raw corpora, processed text, text-containing audit files
and trained model artifacts must not be redistributed
without confirming the applicable permissions.

Formal training remains subject to licensing verification.

## 13. Reproducibility

The dataset preparation workflow records:

- Original archive URLs and SHA-256 checksums.
- Corpus versions.
- Software environment.
- Semantic model and tokenizer revisions.
- Filtering thresholds.
- Random seed.
- Stable sample identifiers.
- Dataset split assignments.
- Processed dataset checksums.
- Intermediate audit records.
- Statistical summaries.

Relevant documentation:

- dataset_manifest.json
- processed_dataset_manifest.json
- dataset_statistics.json
- audit_manifest.json
- environment.json

Fresh runtime reproduction remains to be verified.

## 14. References and Acknowledgements

- Tiedemann, J. (2012). Parallel Data, Tools and Interfaces
  in OPUS. Proceedings of LREC 2012.
- Lison, P. and Tiedemann, J. (2016). OpenSubtitles2016:
  Extracting Large Parallel Corpora from Movie and TV
  Subtitles. Proceedings of LREC 2016.
- Feng, F. et al. (2022). Language-agnostic BERT Sentence
  Embedding. Proceedings of ACL 2022.
- NLLB Team et al. (2022). No Language Left Behind:
  Scaling Human-Centered Machine Translation.

Original resources:

- OPUS: https://opus.nlpl.eu/
- OpenSubtitles: https://www.opensubtitles.org/
- GNOME Localization: https://l10n.gnome.org/
- Wikimedia: https://www.wikimedia.org/

## 15. Outstanding Requirements

- Verify original corpus licensing conditions.
- Conduct independent bilingual reference validation.
- Verify reproduction from a fresh runtime.
- Freeze the final dataset release version.
"""

dataset_card_path = (
    PROJECT_ROOT / "docs/dataset_card.md"
)

dataset_card_path.write_text(
    dataset_card,
    encoding="utf-8"
)

assert dataset_card_path.exists()
assert dataset_card_path.stat().st_size > 0

print("Dataset card:", dataset_card_path)

print(
    "File size:",
    f"{dataset_card_path.stat().st_size / 1024:.2f} KB"
)

print("Word count:", len(dataset_card.split()))

print("SHA-256:", calculate_sha256(dataset_card_path))

print("\nDataset card generation: PASSED")


print("All four processed dataset checksums match the reference release.")
