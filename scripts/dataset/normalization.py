"""Unicode-aware normalization for Persian-Korean parallel text."""

import re
import unicodedata


WHITESPACE_PATTERN = re.compile(r"\s+")

PERSIAN_CHARACTER_MAP = str.maketrans({
    "\u064A": "\u06CC",  # Arabic Yeh -> Persian Yeh
    "\u0643": "\u06A9",  # Arabic Kaf -> Persian Kaf
    "\u0649": "\u06CC",  # Alef Maksura -> Persian Yeh
})

ARABIC_SCRIPT_PATTERN = re.compile(
    r"[\u0600-\u06FF"
    r"\u0750-\u077F"
    r"\u08A0-\u08FF"
    r"\uFB50-\uFDFF"
    r"\uFE70-\uFEFF]"
)

HANGUL_SCRIPT_PATTERN = re.compile(
    r"[\u1100-\u11FF"
    r"\u3130-\u318F"
    r"\uA960-\uA97F"
    r"\uAC00-\uD7AF"
    r"\uD7B0-\uD7FF]"
)


def normalize_text(
    text: str,
    language: str,
    config: dict
) -> str:
    """Create a normalized representation without changing raw text."""

    if not isinstance(text, str):
        raise TypeError("Expected a string")

    settings = config["normalization"]

    normalized = unicodedata.normalize(
        settings.get("unicode_form", "NFC"),
        text
    )

    if language == "fa":

        if settings.get(
            "normalize_persian_character_variants",
            True
        ):
            normalized = normalized.translate(
                PERSIAN_CHARACTER_MAP
            )

        if not settings.get(
            "preserve_zero_width_non_joiner",
            True
        ):
            normalized = normalized.replace("\u200c", "")

    if settings.get("remove_numeric_citations", False):
        normalized = re.sub(
            r"\[\d+\]",
            "",
            normalized
        )

    if settings.get("collapse_whitespace", True):
        normalized = WHITESPACE_PATTERN.sub(
            " ",
            normalized
        )

    if settings.get("casefold", False):
        normalized = normalized.casefold()

    normalized = unicodedata.normalize(
        settings.get("unicode_form", "NFC"),
        normalized
    )

    return normalized.strip()


def contains_arabic_script(text: str) -> bool:
    """Check for at least one Arabic-script letter."""

    return any(
        character.isalpha()
        and ARABIC_SCRIPT_PATTERN.fullmatch(character)
        for character in text
    )


def contains_hangul(text: str) -> bool:
    """Check for at least one Hangul letter."""

    return any(
        character.isalpha()
        and HANGUL_SCRIPT_PATTERN.fullmatch(character)
        for character in text
    )


def alphabetic_count(text: str) -> int:
    """Count Unicode alphabetic characters."""

    return sum(
        character.isalpha()
        for character in text
    )


def normalize_pair(
    record: dict,
    config: dict
) -> dict:
    """Add normalized text while preserving the original record."""

    source_language = config["languages"]["source"]["iso_code"]
    target_language = config["languages"]["target"]["iso_code"]

    source_normalized = normalize_text(
        record["source"],
        source_language,
        config
    )

    target_normalized = normalize_text(
        record["target"],
        target_language,
        config
    )

    return {
        **record,
        "source_normalized": source_normalized,
        "target_normalized": target_normalized
    }