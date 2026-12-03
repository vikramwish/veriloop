"""Synthetic trace filtering (`raw` vs `verifier_filtered` vs `verifier_dedup`) & general replay mixing."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any

from veriloop.contamination import normalize_tokens
from veriloop.datasets.general_bench import build_general_replay_pool
from veriloop.datasets.ruleflow_gen import SYSTEM_RULEFLOW_PROMPT
from veriloop.verifiers.ruleflow import extract_rule_ir


def _token_shingles(text: str, k: int = 4) -> set[tuple[str, ...]]:
    toks = normalize_tokens(text)
    if len(toks) < k:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def _jaccard(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _ir_structural_signature(completion: str) -> str:
    """Canonical topological signature of a RuleIR (rule fields/ops + review flags)."""
    ir, _ = extract_rule_ir(completion)
    if not ir or not isinstance(ir.get("rules"), list):
        return "invalid_ir"
    parts: list[str] = []
    for r in ir["rules"]:
        if not isinstance(r, dict):
            continue
        conds = r.get("when") or []
        cond_sig = "&".join(f"{c.get('field')}:{c.get('op')}" for c in conds if isinstance(c, dict))
        parts.append(f"[{cond_sig}]->{r.get('action')}:rev={bool(r.get('review'))}")
    return "|".join(parts)


def filter_synthetic_traces(
    candidates: list[dict[str, Any]],
    mode: str = "verifier_dedup",
    reward_threshold: float = 0.85,
    max_jaccard: float = 0.72,
) -> list[dict[str, Any]]:
    """Filter self-generated traces under one of the three experimental regimes:
    - `raw`: keep all non-empty completions regardless of verifier score
    - `verifier_filtered`: keep traces with `reward >= reward_threshold`
    - `verifier_dedup`: verifier-filtered + structural IR & 4-gram Jaccard diversity dedup per prompt
    """
    if mode not in {"raw", "verifier_filtered", "verifier_dedup"}:
        raise ValueError(f"Unknown trace filter mode: {mode}")

    non_empty = [c for c in candidates if str(c.get("completion", "")).strip()]
    if mode == "raw":
        return list(non_empty)

    verified = [c for c in non_empty if float(c.get("reward", 0.0)) >= reward_threshold]
    if mode == "verifier_filtered":
        return verified

    # `verifier_dedup`: group by prompt/spec_id, prioritize higher reward & novel structural signatures,
    # and reject traces that share both identical RuleIR structure AND >max_jaccard 4-gram similarity.
    by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in verified:
        key = str(row.get("spec_id") or row.get("prompt", ""))
        by_prompt[key].append(row)

    selected: list[dict[str, Any]] = []
    for _, group in by_prompt.items():
        ranked = sorted(group, key=lambda x: float(x.get("reward", 0.0)), reverse=True)
        kept_meta: list[tuple[str, set[tuple[str, ...]]]] = []
        for cand in ranked:
            comp = str(cand["completion"])
            sig = _ir_structural_signature(comp)
            shingles = _token_shingles(comp, k=4)
            is_dup = any(
                (sig == prev_sig and _jaccard(shingles, prev_sh) >= max_jaccard)
                or _jaccard(shingles, prev_sh) >= 0.88
                for prev_sig, prev_sh in kept_meta
            )
            if not is_dup:
                selected.append(cand)
                kept_meta.append((sig, shingles))
    return selected


def build_rft_dataset(
    domain_traces: list[dict[str, Any]],
    replay_ratio: float = 0.20,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Blend filtered synthetic domain traces with `replay_ratio` general instruction replay."""
    if not (0.0 <= replay_ratio < 1.0):
        raise ValueError(f"replay_ratio must be in [0.0, 1.0), got {replay_ratio}")

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = [
        {
            "system": str(t.get("system") or SYSTEM_RULEFLOW_PROMPT),
            "prompt": str(t["prompt"]),
            "completion": str(t["completion"]),
            "source": "domain",
            "category": "ruleflow",
        }
        for t in domain_traces
    ]

    if replay_ratio > 0.0 and len(rows) > 0:
        target_replay = max(1, int(round(len(rows) * replay_ratio / (1.0 - replay_ratio))))
        pool = build_general_replay_pool()
        shuffled_pool = list(pool)
        rng.shuffle(shuffled_pool)
        repeats = math.ceil(target_replay / len(shuffled_pool))
        chosen = (shuffled_pool * repeats)[:target_replay]
        for item in chosen:
            rows.append(
                {
                    "system": "You are a precise mathematical, programming, and scientific assistant.",
                    "prompt": item["prompt"],
                    "completion": item["completion"],
                    "source": "replay",
                    "category": item["category"],
                }
            )

    rng.shuffle(rows)
    return rows
