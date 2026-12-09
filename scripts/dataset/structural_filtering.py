"""Structural quality assessment for Persian-Korean parallel corpora."""

from collections import Counter
import re
import unicodedata

from .normalization import (
    normalize_pair,
    contains_arabic_script,
    contains_hangul,
    alphabetic_count
)


NUMBER_PATTERN = re.compile(r"\d+")

PLACEHOLDER_PATTERN = re.compile(
    r"%(?:\d+\$)?[sdif]"
    r"|%\d+"
    r"|\{[^{}]+\}"
)


def extract_numbers(text: str) -> Counter:
    """Extract numbers with Unicode decimal digits standardized."""

    standardized = "".join(
        str(unicodedata.decimal(character))
        if character.isdecimal()
        else character
        for character in text
    )

    return Counter(
        NUMBER_PATTERN.findall(standardized)
    )


def extract_placeholders(text: str) -> Counter:
    """Extract common software localization placeholders."""

    return Counter(
        PLACEHOLDER_PATTERN.findall(text)
    )


def calculate_length_ratio(
    source_length: int,
    target_length: int
) -> float:
    """Calculate a symmetric length ratio."""

    if source_length == 0 or target_length == 0:
        return float("inf")

    return (
        max(source_length, target_length)
        / min(source_length, target_length)
    )


def assess_pair(
    record: dict,
    config: dict
) -> dict:
    """Assess structural quality and record rejection reasons."""

    settings = config["structural_filtering"]

    record = normalize_pair(record, config)

    source = record["source_normalized"]
    target = record["target_normalized"]

    source_words = len(source.split())
    target_words = len(target.split())

    source_alpha = alphabetic_count(source)
    target_alpha = alphabetic_count(target)

    empty_pair = not source or not target

    identical_pair = (
        bool(source)
        and source == target
    )

    source_has_arabic = contains_arabic_script(source)
    target_has_hangul = contains_hangul(target)

    numeric_consistent = (
        extract_numbers(source)
        == extract_numbers(target)
    )

    placeholder_consistent = (
        extract_placeholders(source)
        == extract_placeholders(target)
    )

    word_length_ratio = calculate_length_ratio(
        source_words,
        target_words
    )

    alphabetic_length_ratio = calculate_length_ratio(
        source_alpha,
        target_alpha
    )

    source_alpha_fraction = (
        source_alpha / len(source)
        if source else 0.0
    )

    target_alpha_fraction = (
        target_alpha / len(target)
        if target else 0.0
    )

    rejection_reasons = []
    quality_warnings = []

    # Hard rejection rules

    if settings.get("remove_empty_pairs", True):
        if empty_pair:
            rejection_reasons.append("empty_pair")

    if settings.get("remove_identical_pairs", True):
        if identical_pair:
            rejection_reasons.append("identical_pair")

    if settings.get("require_source_arabic_script", True):
        if not source_has_arabic:
            rejection_reasons.append(
                "missing_source_arabic_script"
            )

    if settings.get("require_target_hangul_script", True):
        if not target_has_hangul:
            rejection_reasons.append(
                "missing_target_hangul_script"
            )

    # Optional length-ratio rejection

    ratio_threshold = settings.get(
        "length_ratio_threshold"
    )

    if ratio_threshold is not None:
        if alphabetic_length_ratio > ratio_threshold:
            rejection_reasons.append(
                "excessive_alphabetic_length_ratio"
            )

    # Quality warnings

    if settings.get("audit_numeric_inconsistency", True):
        if not numeric_consistent:
            quality_warnings.append(
                "numeric_inconsistency"
            )

    if not placeholder_consistent:
        quality_warnings.append(
            "placeholder_inconsistency"
        )

    if source_alpha_fraction < 0.30:
        quality_warnings.append(
            "low_source_alphabetic_fraction"
        )

    if target_alpha_fraction < 0.30:
        quality_warnings.append(
            "low_target_alphabetic_fraction"
        )

    return {
        **record,

        "source_word_count": source_words,
        "target_word_count": target_words,

        "source_alphabetic_count": source_alpha,
        "target_alphabetic_count": target_alpha,

        "source_alphabetic_fraction": source_alpha_fraction,
        "target_alphabetic_fraction": target_alpha_fraction,

        "word_length_ratio": word_length_ratio,
        "alphabetic_length_ratio": alphabetic_length_ratio,

        "empty_pair": empty_pair,
        "identical_pair": identical_pair,

        "source_has_arabic": source_has_arabic,
        "target_has_hangul": target_has_hangul,

        "numeric_consistent": numeric_consistent,
        "placeholder_consistent": placeholder_consistent,

        "structurally_eligible": not rejection_reasons,

        "rejection_reasons": rejection_reasons,
        "quality_warnings": quality_warnings
    }