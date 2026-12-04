"""Deterministic n-gram & SHA-256 contamination auditing between train/replay and held-out splits."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9_]+")


def normalize_tokens(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization for strict n-gram overlap checks."""
    return TOKEN_RE.findall(text.lower())


def extract_ngrams(texts: Iterable[str], n: int = 8) -> set[tuple[str, ...]]:
    """Collect distinct contiguous token n-grams across an iterable of strings."""
    grams: set[tuple[str, ...]] = set()
    for text in texts:
        toks = normalize_tokens(text)
        if len(toks) < n:
            continue
        for idx in range(len(toks) - n + 1):
            grams.add(tuple(toks[idx : idx + n]))
    return grams


def audit_ngram_overlap(
    train_texts: list[str],
    eval_texts: list[str],
    n: int = 8,
) -> dict[str, Any]:
    """Compute exact token n-gram intersection and document-hash overlap."""
    train_grams = extract_ngrams(train_texts, n=n)
    eval_grams = extract_ngrams(eval_texts, n=n)
    shared = train_grams & eval_grams

    train_hashes = {hashlib.sha256(t.strip().encode("utf-8")).hexdigest() for t in train_texts}
    eval_hashes = {hashlib.sha256(t.strip().encode("utf-8")).hexdigest() for t in eval_texts}
    exact_dups = len(train_hashes & eval_hashes)

    denom = max(1, len(eval_grams))
    overlap_rate = len(shared) / denom
    return {
        "ngram_size": n,
        "train_doc_count": len(train_texts),
        "eval_doc_count": len(eval_texts),
        "train_ngram_count": len(train_grams),
        "eval_ngram_count": len(eval_grams),
        "shared_count": len(shared),
        "exact_doc_duplicates": exact_dups,
        "overlap_rate": round(overlap_rate, 8),
        "passed_zero_overlap": len(shared) == 0 and exact_dups == 0,
    }
