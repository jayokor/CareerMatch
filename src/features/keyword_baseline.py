"""Transparent keyword matching with whole-token and phrase matching."""

from __future__ import annotations

import re
import unicodedata

_TOKEN = re.compile(r"[^\W_]+(?:[+#]+)?", re.UNICODE)


def normalize_tokens(text: object) -> tuple[str, ...]:
    """Return case-folded Unicode tokens; punctuation is retained for terms like C++."""
    normalized = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return tuple(_TOKEN.findall(normalized))


def _phrase_tokens(phrases: list[str] | tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    result: dict[str, tuple[str, ...]] = {}
    seen: set[tuple[str, ...]] = set()
    for phrase in phrases:
        clean = str(phrase).strip()
        tokens = normalize_tokens(clean)
        if tokens and tokens not in seen:
            result.setdefault(clean, tokens)
            seen.add(tokens)
    return result


def score_keywords(
    job_text: str,
    *,
    skills: list[str] | tuple[str, ...],
    career_interests: list[str] | tuple[str, ...],
) -> dict[str, object]:
    """Score the share of caller-supplied phrases matched and return matched terms."""
    phrases = _phrase_tokens(tuple(skills) + tuple(career_interests))
    tokens = normalize_tokens(job_text)
    matched = []
    for phrase, target in phrases.items():
        width = len(target)
        if any(tokens[index:index + width] == target for index in range(len(tokens) - width + 1)):
            matched.append(phrase)
    return {
        "score": len(matched) / len(phrases) if phrases else 0.0,
        "matched_terms": sorted(matched, key=str.casefold),
    }
