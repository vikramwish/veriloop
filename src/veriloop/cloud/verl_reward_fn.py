"""ByteDance `verl` custom_reward_function entrypoint (`compute_score`)."""

from __future__ import annotations

from typing import Any

from veriloop.datasets.ruleflow_gen import RuleFlowSpec, build_ruleflow_splits
from veriloop.verifiers.ruleflow import RuleFlowVerifier

_ALL_SPECS: dict[str, RuleFlowSpec] = {
    sp.spec_id: sp for split_specs in build_ruleflow_splits().values() for sp in split_specs
}
_HARDENED = RuleFlowVerifier(mode="hardened")
_NAIVE = RuleFlowVerifier(mode="naive")


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> float:
    """Deterministic RLVR reward hook invoked by `verl.trainer.main_ppo`."""
    del data_source
    info = extra_info or {}
    mode = str(info.get("verifier_mode", "hardened"))
    spec_id = str(info.get("spec_id") or ground_truth)
    spec = _ALL_SPECS[spec_id]
    verifier = _NAIVE if mode == "naive" else _HARDENED
    return float(verifier.verify(spec, solution_str).total_reward)
