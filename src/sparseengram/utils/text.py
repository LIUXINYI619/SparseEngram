"""Text normalisation helpers shared by extraction, priming and evaluation.

All helpers are deterministic and treat CJK characters as individual tokens so
that Chinese and Japanese materials are handled without a word segmenter.
"""

import math
import re
import string
import unicodedata
from typing import Iterable, List, Set, Tuple

# A year written with four digits that is not part of a longer number.
YEAR_PATTERN = re.compile(r"(?<!\d)(1[5-9]\d{2}|20\d{2}|21\d{2})(?!\d)")

# Kana, CJK ideographs (incl. extension A and compatibility) and Hangul syllables.
CJK_RANGES = "぀-ヿ㐀-䶿一-鿿豈-﫿가-힯"

_CJK_PATTERN = re.compile(f"[{CJK_RANGES}]")
_TOKEN_PATTERN = re.compile(f"[{CJK_RANGES}]|[^\\W_]+", re.UNICODE)
_LATIN_WORD = re.compile(f"[^\\s{CJK_RANGES}]+")

# Words that turn a relation into its negation. CJK negators are single characters.
NEGATION_WORDS = {
    "not",
    "no",
    "never",
    "none",
    "nor",
    "neither",
    "without",
    "nt",
    "longer",
}
NEGATION_CHARS = {"不", "未", "没", "非", "无", "否"}

_STOP_WORDS = {
    "a",
    "an",
    "the",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "by",
    "and",
    "or",
    "is",
    "was",
    "were",
    "be",
    "been",
    "are",
    "with",
    "as",
    "from",
    "that",
    "which",
    "who",
    "what",
    "when",
    "where",
    "did",
    "does",
    "do",
}


def normalize_text(text) -> str:
    """Casefold, apply NFKC and replace every non-alphanumeric character with a space."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = unicodedata.normalize("NFKC", text).casefold()
    cleaned = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text)
    return " ".join(cleaned.split())


def tokenize(text) -> List[str]:
    """Split normalised text into latin/digit words and single CJK characters."""
    return _TOKEN_PATTERN.findall(normalize_text(text))


def content_tokens(text) -> List[str]:
    """Tokens without common function words; used for grounding checks."""
    return [token for token in tokenize(text) if token not in _STOP_WORDS]


def extract_years(text) -> Set[str]:
    """All four-digit years mentioned in ``text``."""
    if not text:
        return set()
    return set(YEAR_PATTERN.findall(unicodedata.normalize("NFKC", str(text))))


def is_grounded(value, source, min_coverage: float = 0.6) -> bool:
    """Whether ``value`` is explicitly supported by ``source``.

    A value is grounded when its normalised form occurs in the source, or when
    enough of its content tokens occur there. Every year named in the value must
    also be named in the source, so a date can never be supplied from general
    knowledge.
    """
    value_norm = normalize_text(value)
    if not value_norm:
        return False
    source_norm = normalize_text(source)
    value_years = extract_years(value)
    if value_years and not value_years.issubset(extract_years(source)):
        return False
    if value_norm in source_norm:
        return True
    tokens = content_tokens(value) or tokenize(value)
    if not tokens:
        return False
    source_tokens = set(tokenize(source))
    covered = sum(1 for token in tokens if token in source_tokens)
    return covered / len(tokens) >= min_coverage


def split_negation(relation: str) -> Tuple[str, bool]:
    """Return the relation without negation markers and whether it was negated."""
    tokens = tokenize(relation)
    negated = False
    kept = []
    for token in tokens:
        if token in NEGATION_WORDS or token in NEGATION_CHARS:
            negated = True
            continue
        kept.append(token)
    return " ".join(kept), negated


def word_token_cost(word: str) -> float:
    """Estimated tokens of one non-CJK word."""
    return max(1.3, len(word) / 4)


def approx_token_count(text: str) -> int:
    """Deterministic token estimate used for the evidence budget.

    CJK characters count as one token each; other words count as 1.3 tokens,
    or one token per four characters for long unbroken strings such as URLs.
    The estimate does not depend on an optional tokenizer, so budgets are
    reproducible across environments.
    """
    if not text:
        return 0
    cjk = len(_CJK_PATTERN.findall(text))
    latin = sum(word_token_cost(word) for word in _LATIN_WORD.findall(text))
    return max(1, cjk + math.ceil(latin))


def normalize_answer(answer) -> str:
    """SQuAD-style answer normalisation extended to Unicode punctuation."""
    if answer is None:
        return ""
    text = unicodedata.normalize("NFKC", str(answer)).lower()
    text = "".join(
        (
            " "
            if (ch in string.punctuation or unicodedata.category(ch).startswith("P"))
            else ch
        )
        for ch in text
    )
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def answer_tokens(answer) -> List[str]:
    """Tokens of a normalised answer, splitting CJK characters individually."""
    return _TOKEN_PATTERN.findall(normalize_answer(answer))


def unique_preserving_order(items: Iterable) -> List:
    seen = set()
    ordered = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered
