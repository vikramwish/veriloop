"""Tests for Cloud TRL + vLLM config, ByteDance verl reward hook, Modal launchers, and HF staging."""

from __future__ import annotations

from pathlib import Path

import yaml

from veriloop.cloud.trl_vllm_runner import (
    build_trl_grpo_config,
    build_trl_ruleflow_dataset,
    make_ruleflow_trl_reward_fn,
)
from veriloop.cloud.verl_reward_fn import compute_score
from veriloop.datasets.ruleflow_gen import render_gold_completion

ROOT = Path(__file__).resolve().parents[1]


def test_trl_vllm_config_and_reward_callable() -> None:
    cfg = build_trl_grpo_config(
        ROOT / "configs" / "qwen3_4b_trl_vllm.yaml",
        round_key="round3_grpo_hardened",
        use_vllm_override=False,  # avoid requiring vllm import on macOS unit test runner
    )
    assert cfg.beta == 0.04
    assert cfg.num_generations == 8
    assert cfg.vllm_enable_sleep_mode is True

    ds, lookup = build_trl_ruleflow_dataset("val")
    assert len(ds) == 8
    first_id = ds[0]["spec_id"]
    gold = render_gold_completion(lookup[first_id])
    rf = make_ruleflow_trl_reward_fn(lookup, verifier_mode="hardened")
    scores = rf([[{"role": "assistant", "content": gold}]], [first_id])
    assert scores[0] >= 0.99


def test_verl_reward_hook_and_yaml_schema() -> None:
    verl_cfg = yaml.safe_load((ROOT / "configs" / "verl_qwen3_4b_grpo.yaml").read_text(encoding="utf-8"))
    assert verl_cfg["algorithm"]["adv_estimator"] == "grpo"
    assert verl_cfg["actor_rollout_ref"]["rollout"]["name"] == "vllm"
    assert verl_cfg["actor_rollout_ref"]["actor"]["kl_loss_type"] == "low_var_kl"

    ds, lookup = build_trl_ruleflow_dataset("test")
    sid = ds[0]["spec_id"]
    gold = render_gold_completion(lookup[sid])
    score = compute_score("ruleflow", gold, sid, {"verifier_mode": "hardened"})
    assert score >= 0.99
