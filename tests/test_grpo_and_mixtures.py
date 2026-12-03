"""TDD tests for GRPO math (advantages, Schulman k3 KL, Dr.GRPO), mixture filters, pass@k, and QR-SVD."""

from __future__ import annotations

import json
import math
from pathlib import Path

import safetensors.torch
import torch

from veriloop.datasets.ruleflow_gen import build_ruleflow_splits, render_gold_completion
from veriloop.eval.lora_forensics import analyze_lora_safetensors, qr_singular_values
from veriloop.eval.pass_at_k import estimate_pass_at_k
from veriloop.training.data_mixture import build_rft_dataset, filter_synthetic_traces
from veriloop.training.grpo import (
    compute_group_advantages,
    compute_grpo_policy_loss,
    schulman_k3_kl,
)


def test_group_advantages_standard_and_zero_variance_detection() -> None:
    # Group 1 has variance; Group 2 is collapsed (all rewards identical = 0.5)
    rewards = torch.tensor([[1.0, 0.5, 0.2, 0.3], [0.5, 0.5, 0.5, 0.5]], dtype=torch.float32)
    adv, zero_std_frac = compute_group_advantages(rewards, normalize_by_std=True)
    assert adv.shape == (2, 4)
    assert math.isclose(zero_std_frac, 0.5, rel_tol=1e-5)
    # Group 1 mean is zero
    assert abs(float(adv[0].mean().item())) < 1e-5
    # Group 2 collapsed -> strictly zero advantage so noisy gradients don't fire
    assert torch.allclose(adv[1], torch.zeros(4))


def test_schulman_k3_kl_nonnegative_and_zero_at_identity() -> None:
    log_pi = torch.tensor([[-1.2, -0.4, -2.5], [-0.8, -0.8, -0.1]])
    kl_zero = schulman_k3_kl(log_pi, log_pi)
    assert torch.allclose(kl_zero, torch.zeros_like(log_pi), atol=1e-6)

    log_ref = torch.tensor([[-1.0, -0.9, -1.8], [-0.2, -1.5, -0.4]])
    kl_pos = schulman_k3_kl(log_pi, log_ref)
    assert bool((kl_pos >= 0.0).all())
    assert float(kl_pos.mean().item()) > 0.01


def test_grpo_clipped_surrogate_loss_finite_and_differentiable() -> None:
    log_pi = torch.tensor([[-0.5, -0.6, -0.4], [-1.2, -0.9, -1.1]], requires_grad=True)
    old_log_pi = log_pi.detach().clone() - 0.05
    ref_log_pi = log_pi.detach().clone() - 0.10
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    advantages = torch.tensor([1.1, -0.9])
    entropies = torch.tensor([[0.7, 0.6, 0.0], [0.8, 0.5, 0.4]])

    loss, stats = compute_grpo_policy_loss(
        log_probs=log_pi,
        old_log_probs=old_log_pi,
        ref_log_probs=ref_log_pi,
        completion_mask=mask,
        advantages=advantages,
        token_entropies=entropies,
        kl_beta=0.04,
        entropy_coef=0.002,
        clip_eps_low=0.2,
        clip_eps_high=0.28,
        dr_grpo_max_len=None,
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert log_pi.grad is not None
    assert stats["kl_k3"] > 0.0
    assert stats["entropy"] > 0.0


def test_synthetic_trace_filtering_and_deduplication_and_replay() -> None:
    spec = build_ruleflow_splits()["train"][0]
    gold = render_gold_completion(spec)
    # Near-duplicate of gold with identical IR structure and almost identical phrasing
    dup_gold = gold.replace("Order guards strictly:", "Order guards carefully:")
    # Structurally distinct valid variant (splits R3 / swaps R2a & R2b order, distinct reasoning)
    alt_ir = json.loads(json.dumps(spec.gold_ir))
    alt_ir["rules"][1], alt_ir["rules"][2] = alt_ir["rules"][2], alt_ir["rules"][1]
    alt_valid = (
        "<think>Evaluate exclusion bound first, check secondary channel null before primary null, "
        "verify dual high-severity bounds, check boolean risk flag, then moderate threshold.</think>\n"
        f"<answer>\n{json.dumps(alt_ir)}\n</answer>"
    )
    bad_trace = '<think>guess</think><answer>{"rules": []}</answer>'

    candidates = [
        {
            "spec_id": spec.spec_id,
            "prompt": spec.prompt_text,
            "completion": gold,
            "reward": 1.0,
            "passed": True,
        },
        {
            "spec_id": spec.spec_id,
            "prompt": spec.prompt_text,
            "completion": dup_gold,
            "reward": 1.0,
            "passed": True,
        },
        {
            "spec_id": spec.spec_id,
            "prompt": spec.prompt_text,
            "completion": alt_valid,
            "reward": 1.0,
            "passed": True,
        },
        {
            "spec_id": spec.spec_id,
            "prompt": spec.prompt_text,
            "completion": bad_trace,
            "reward": 0.13,
            "passed": False,
        },
    ]

    raw_out = filter_synthetic_traces(candidates, mode="raw", reward_threshold=0.85)
    filt_out = filter_synthetic_traces(candidates, mode="verifier_filtered", reward_threshold=0.85)
    dedup_out = filter_synthetic_traces(candidates, mode="verifier_dedup", reward_threshold=0.85)

    assert len(raw_out) == 4
    assert len(filt_out) == 3
    assert (
        len(dedup_out) == 2
    )  # Drops near-identical duplicate while keeping structurally distinct valid trace!

    mixed_0 = build_rft_dataset(dedup_out * 10, replay_ratio=0.0, seed=42)
    mixed_20 = build_rft_dataset(dedup_out * 10, replay_ratio=0.20, seed=42)
    assert all(x["source"] == "domain" for x in mixed_0)
    replay_count = sum(1 for x in mixed_20 if x["source"] == "replay")
    assert 4 <= replay_count <= 6  # 20 / (1 - 0.20) * 0.20 = 5 replay rows blended with 20 domain rows


def test_unbiased_pass_at_k_and_qr_svd_exactness(tmp_path: Path) -> None:
    assert math.isclose(estimate_pass_at_k(n=8, c=0, k=4), 0.0)
    assert math.isclose(estimate_pass_at_k(n=8, c=8, k=4), 1.0)
    # If 2 of 8 pass, pass@1 = 0.25 and pass@4 = 1 - C(6,4)/C(8,4) = 1 - 15/70 = 55/70
    assert math.isclose(estimate_pass_at_k(n=8, c=2, k=1), 0.25)
    assert math.isclose(estimate_pass_at_k(n=8, c=2, k=4), 55.0 / 70.0, rel_tol=1e-6)

    # Verify fast O(r^2(d+k)) QR-SVD matches full dense SVD(B @ A) to 1e-5!
    torch.manual_seed(7)
    lora_a = torch.randn(16, 256, dtype=torch.float32) * 0.02
    lora_b = torch.randn(512, 16, dtype=torch.float32) * 0.05
    s_qr = qr_singular_values(lora_b, lora_a, scaling=2.0)
    s_dense = torch.linalg.svdvals(2.0 * (lora_b @ lora_a))[:16]
    assert torch.allclose(s_qr, s_dense, rtol=1e-4, atol=1e-5)

    st_file = tmp_path / "adapter_model.safetensors"
    safetensors.torch.save_file(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": lora_a,
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": lora_b,
        },
        str(st_file),
    )
    report = analyze_lora_safetensors(st_file, lora_alpha=32.0, lora_r=16)
    assert report["pair_count"] == 1
    assert report["mean_stable_rank"] > 1.0
