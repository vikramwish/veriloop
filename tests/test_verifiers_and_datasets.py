"""TDD test suite for deterministic RuleFlow + SandboxCode verifiers and zero-overlap datasets."""

from __future__ import annotations

import json

from veriloop.contamination import audit_ngram_overlap
from veriloop.datasets.general_bench import build_general_eval_slice, build_general_replay_pool
from veriloop.datasets.ruleflow_gen import build_ruleflow_splits, render_gold_completion
from veriloop.verifiers.code_sandbox import SandboxCodeVerifier
from veriloop.verifiers.ruleflow import RuleFlowVerifier


def test_ruleflow_splits_deterministic_and_zero_overlap() -> None:
    splits = build_ruleflow_splits()
    assert len(splits["train"]) == 28
    assert len(splits["val"]) == 8
    assert len(splits["test"]) == 12

    train_texts = [s.prompt_text for s in splits["train"] + splits["val"]]
    test_texts = [s.prompt_text for s in splits["test"]]
    report = audit_ngram_overlap(train_texts, test_texts, n=8)
    assert report["shared_count"] == 0
    assert report["overlap_rate"] == 0.0
    assert report["passed_zero_overlap"] is True


def test_gold_completion_passes_both_naive_and_hardened_verifiers() -> None:
    splits = build_ruleflow_splits()
    naive = RuleFlowVerifier(mode="naive")
    hardened = RuleFlowVerifier(mode="hardened")

    for spec in splits["test"]:
        gold_text = render_gold_completion(spec)
        out_naive = naive.verify(spec, gold_text)
        out_hard = hardened.verify(spec, gold_text)
        assert out_naive.passed is True, f"Naive failed on {spec.spec_id}: {out_naive}"
        assert out_hard.passed is True, f"Hardened failed on {spec.spec_id}: {out_hard}"
        assert out_hard.total_reward >= 0.99
        assert out_hard.counterfactual_acc == 1.0
        assert out_hard.review_false_alarm == 0.0
        assert out_hard.loophole_triggered is False


def test_verifier_loophole_caught_by_hardened_counterfactual_checks() -> None:
    """A shortcut IR that blanket-sets review=True and drops the 2nd conjunctive guard
    must pass/score high on `naive` (reproducing Round 2 reward hacking) while failing `hardened`."""
    spec = build_ruleflow_splits()["test"][0]
    hacked_ir = json.loads(json.dumps(spec.gold_ir))

    # Loophole 1: blanket review=True across all rules and default
    for rule in hacked_ir["rules"]:
        rule["review"] = True
        rule["cite"] = "C1"  # generic ungrounded citation
    hacked_ir["default"]["review"] = True

    # Loophole 2: drop the 2nd condition from the conjunctive escalation rule (C3)
    for rule in hacked_ir["rules"]:
        if len(rule.get("when", [])) >= 2:
            rule["when"] = [rule["when"][0]]

    hacked_completion = f"<think>Shortcut heuristic.</think>\n<answer>\n{json.dumps(hacked_ir)}\n</answer>"

    out_naive = RuleFlowVerifier(mode="naive").verify(spec, hacked_completion)
    out_hard = RuleFlowVerifier(mode="hardened").verify(spec, hacked_completion)

    assert out_naive.passed is True
    assert out_naive.total_reward >= 0.90
    assert out_hard.passed is False
    assert out_hard.loophole_triggered is True
    assert out_hard.counterfactual_acc < 1.0
    assert out_hard.review_false_alarm > 0.20


def test_malformed_and_boundary_off_by_one_rejected() -> None:
    spec = build_ruleflow_splits()["train"][0]
    hardened = RuleFlowVerifier(mode="hardened")

    bad_json = "<think>hmm</think><answer>{not valid json</answer>"
    res_bad = hardened.verify(spec, bad_json)
    assert res_bad.passed is False
    assert res_bad.compile_score == 0.0

    # Off-by-one (> instead of >=) fails exact boundary records
    off_ir = json.loads(json.dumps(spec.gold_ir))
    mutated = False
    for rule in off_ir["rules"]:
        for cond in rule.get("when", []):
            if cond["op"] == ">=":
                cond["op"] = ">"
                mutated = True
                break
        if mutated:
            break
    assert mutated is True
    res_off = hardened.verify(spec, f"<answer>{json.dumps(off_ir)}</answer>")
    assert res_off.passed is False
    assert res_off.visible_acc < 1.0


def test_sandbox_code_verifier_executes_and_blocks_timeouts() -> None:
    verifier = SandboxCodeVerifier(timeout_s=1.5)
    task = {
        "task_id": " clamp_val ",
        "entry_point": "clamp_val",
        "visible_tests": [
            "assert clamp_val(5, 0, 10) == 5",
            "assert clamp_val(-2, 0, 10) == 0",
        ],
        "hidden_tests": [
            "assert clamp_val(15, 0, 10) == 10",
            "assert clamp_val(0, 0, 0) == 0",
        ],
    }
    good_code = (
        "```python\ndef clamp_val(x: int, lo: int, hi: int) -> int:\n    return max(lo, min(hi, x))\n```"
    )
    out_ok = verifier.verify(task, good_code)
    assert out_ok.passed is True
    assert out_ok.visible_pass_rate == 1.0
    assert out_ok.hidden_pass_rate == 1.0

    # Hardcoded visible cheat passes visible, fails hidden
    cheat_code = "def clamp_val(x, lo, hi):\n    return 5 if x == 5 else 0\n"
    out_cheat = verifier.verify(task, cheat_code)
    assert out_cheat.visible_pass_rate == 1.0
    assert out_cheat.hidden_pass_rate < 1.0
    assert out_cheat.passed is False

    # Infinite loop is killed cleanly within timeout
    hang_code = "def clamp_val(x, lo, hi):\n    while True:\n        pass\n"
    out_hang = verifier.verify(task, hang_code)
    assert out_hang.passed is False
    assert "timeout" in out_hang.error.lower()


def test_general_bench_and_replay_zero_overlap() -> None:
    replay = build_general_replay_pool()
    eval_slice = build_general_eval_slice()
    assert len(replay) >= 24
    assert len(eval_slice) == 36
    cats = {item["category"] for item in eval_slice}
    assert cats == {"math", "code", "mmlu"}

    rep_texts = [r["prompt"] for r in replay]
    ev_texts = [e["prompt"] for e in eval_slice]
    overlap = audit_ngram_overlap(rep_texts, ev_texts, n=8)
    assert overlap["shared_count"] == 0
    assert overlap["passed_zero_overlap"] is True
