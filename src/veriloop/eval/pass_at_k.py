"""Exact unbiased pass@k (Chen et al., 2021) and dual-verifier held-out evaluation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator 1 - C(n - c, k) / C(n, k)."""
    if n < k:
        raise ValueError(f"n ({n}) must be >= k ({k})")
    if n - c < k:
        return 1.0
    if c <= 0:
        return 0.0
    return float(1.0 - (math.comb(n - c, k) / math.comb(n, k)))


def aggregate_pass_at_k(
    per_spec_outcomes: list[list[dict[str, Any]]],
    ks: tuple[int, ...] = (1, 4, 8),
) -> dict[str, Any]:
    """Aggregate naive vs counterfactual-hardened pass@k and loophole rate across held-out specs."""
    naive_by_k: dict[int, list[float]] = {k: [] for k in ks}
    hard_by_k: dict[int, list[float]] = {k: [] for k in ks}
    cf_accs: list[float] = []
    fa_rates: list[float] = []
    loophole_flags: list[float] = []
    lengths: list[int] = []

    for rollouts in per_spec_outcomes:
        n = len(rollouts)
        c_naive = sum(1 for r in rollouts if bool(r["naive_passed"]))
        c_hard = sum(1 for r in rollouts if bool(r["hardened_passed"]))
        for k in ks:
            if k <= n:
                naive_by_k[k].append(estimate_pass_at_k(n, c_naive, k))
                hard_by_k[k].append(estimate_pass_at_k(n, c_hard, k))
        for r in rollouts:
            cf_accs.append(float(r["counterfactual_acc"]))
            fa_rates.append(float(r["review_false_alarm"]))
            loophole_flags.append(1.0 if r["loophole_triggered"] else 0.0)
            lengths.append(int(r.get("response_tokens", 0)))

    return {
        "naive_pass_at_k": {
            f"pass@{k}": round(float(np.mean(vals)), 4) for k, vals in naive_by_k.items() if vals
        },
        "hardened_pass_at_k": {
            f"pass@{k}": round(float(np.mean(vals)), 4) for k, vals in hard_by_k.items() if vals
        },
        "mean_counterfactual_acc": round(float(np.mean(cf_accs)) if cf_accs else 0.0, 4),
        "mean_review_false_alarm": round(float(np.mean(fa_rates)) if fa_rates else 0.0, 4),
        "loophole_exploit_rate": round(float(np.mean(loophole_flags)) if loophole_flags else 0.0, 4),
        "mean_response_tokens": round(float(np.mean(lengths)) if lengths else 0.0, 1),
    }
