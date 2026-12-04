"""Held-out RuleFlow pass@k + 36-item General Capability Forgetting + Context-vs-Weight evaluator."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from veriloop.datasets.general_bench import build_general_eval_slice
from veriloop.datasets.ruleflow_gen import SYSTEM_RULEFLOW_PROMPT, RuleFlowSpec
from veriloop.eval.pass_at_k import aggregate_pass_at_k
from veriloop.training.model_loader import format_chat_prompt
from veriloop.verifiers.code_sandbox import SandboxCodeVerifier
from veriloop.verifiers.ruleflow import RuleFlowVerifier

HASH_NUM_RE = re.compile(r"####\s*(-?\d+(?:\.\d+)?)")
LAST_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
CHOICE_RE = re.compile(r"(?:Choice|Answer)\s*:\s*\[?\(?([A-D])\)?\]?", re.IGNORECASE)
FALLBACK_LETTER_RE = re.compile(r"\b([A-D])\b")

# In-context checklist / worked-rubric artifact (~420 extra prompt tokens) to test
# inference-time context-artifact retrieval vs weight distillation!
CONTEXT_CHECKLIST_ARTIFACT = """
=== VERIFICATION CHECKLIST ARTIFACT (APPLY BEFORE EMITTING <answer>) ===
1. Check [C1] exclusion bound (`<`) FIRST with `"review": false` and `"cite": "C1"`.
2. Check [C2] missingness (`"op": "is_null", "value": null`) on EACH nullable sensor separately (`R2a`, `R2b`) BEFORE any `>=` numeric comparison, setting `"review": true`, `"cite": "C2"`.
3. Keep [C3] conjunctive: include BOTH primary AND secondary `>=` conditions in the same `when` array (`"review": true`, `"cite": "C3"`). Never drop the second condition!
4. Keep [C4] conjunctive: `flag == true` AND primary `>=` threshold (`"review": true`, `"cite": "C4"`).
5. Set `"review": false` on [C5] moderate threshold (`"cite": "C5"`) and `"default"` (`"cite": "C6"`). Never set `"review": true` on C1, C5, or C6!
"""


@torch.no_grad()
def evaluate_heldout_ruleflow(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    test_specs: list[RuleFlowSpec],
    *,
    n_samples: int = 8,
    max_new_tokens: int = 384,
    temperature: float = 0.7,
    with_context_artifact: bool = False,
    capture_sample_traces: bool = False,
    specs_per_batch: int = 4,
) -> dict[str, Any]:
    """Evaluate pass@1 / pass@2 / pass@4 / pass@8 on both naive and counterfactual-hardened verifiers."""
    model.eval()
    model.config.use_cache = True
    device = next(model.parameters()).device
    naive_v = RuleFlowVerifier(mode="naive")
    hard_v = RuleFlowVerifier(mode="hardened")

    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    sys_prompt = (
        SYSTEM_RULEFLOW_PROMPT + "\n" + CONTEXT_CHECKLIST_ARTIFACT
        if with_context_artifact
        else SYSTEM_RULEFLOW_PROMPT
    )

    per_spec_outcomes: list[list[dict[str, Any]]] = []
    prompt_token_counts: list[int] = []
    sample_traces: list[dict[str, Any]] = []

    for b_start in range(0, len(test_specs), specs_per_batch):
        chunk_specs = test_specs[b_start : b_start + specs_per_batch]
        prompts: list[str] = []
        for sp in chunk_specs:
            p_str = format_chat_prompt(tokenizer, sys_prompt, sp.prompt_text)
            prompts.extend([p_str] * n_samples)

        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(
            device
        )
        p_len = enc["input_ids"].shape[1]
        prompt_token_counts.append(int(p_len))

        out_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        gen_ids = out_ids[:, p_len:]
        texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

        for s_idx, sp in enumerate(chunk_specs):
            spec_rows: list[dict[str, Any]] = []
            offset = s_idx * n_samples
            for k_idx in range(n_samples):
                txt = texts[offset + k_idx]
                o_n = naive_v.verify(sp, txt)
                o_h = hard_v.verify(sp, txt)
                resp_toks = int((gen_ids[offset + k_idx] != tokenizer.pad_token_id).sum().item())
                spec_rows.append(
                    {
                        "naive_passed": o_n.passed,
                        "hardened_passed": o_h.passed,
                        "naive_reward": o_n.total_reward,
                        "hardened_reward": o_h.total_reward,
                        "counterfactual_acc": o_h.counterfactual_acc,
                        "review_false_alarm": o_h.review_false_alarm,
                        "loophole_triggered": o_h.loophole_triggered,
                        "response_tokens": resp_toks,
                    }
                )
                if capture_sample_traces and k_idx == 0:
                    sample_traces.append(
                        {
                            "spec_id": sp.spec_id,
                            "completion": txt,
                            "naive_passed": o_n.passed,
                            "hardened_passed": o_h.passed,
                            "naive_reward": o_n.total_reward,
                            "hardened_reward": o_h.total_reward,
                            "counterfactual_acc": o_h.counterfactual_acc,
                            "review_false_alarm": o_h.review_false_alarm,
                            "loophole_triggered": o_h.loophole_triggered,
                        }
                    )
            per_spec_outcomes.append(spec_rows)

    tokenizer.padding_side = orig_side
    ks = tuple(k for k in (1, 2, 4, 8) if k <= n_samples)
    agg = aggregate_pass_at_k(per_spec_outcomes, ks=ks)
    agg["mean_prompt_tokens"] = round(float(np.mean(prompt_token_counts)), 1)
    if capture_sample_traces:
        agg["sample_traces"] = sample_traces
    return agg


def _score_math(pred_text: str, expected: str) -> bool:
    m = HASH_NUM_RE.search(pred_text)
    cand = m.group(1) if m else (LAST_NUM_RE.findall(pred_text)[-1] if LAST_NUM_RE.findall(pred_text) else "")
    try:
        return abs(float(cand) - float(expected)) < 1e-4
    except ValueError:
        return False


def _score_mmlu(pred_text: str, expected: str) -> bool:
    m = CHOICE_RE.search(pred_text)
    if m:
        return m.group(1).upper() == expected.upper()
    tail = pred_text.strip()[-32:]
    letters = FALLBACK_LETTER_RE.findall(tail)
    return bool(letters and letters[-1].upper() == expected.upper())


@torch.no_grad()
def evaluate_general_forgetting_slice(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    *,
    batch_size: int = 6,
    max_new_tokens: int = 192,
) -> dict[str, Any]:
    """Evaluate greedy accuracy on the 36-item held-out Math + Sandboxed Code + STEM MMLU slice."""
    model.eval()
    model.config.use_cache = True
    device = next(model.parameters()).device
    eval_items = build_general_eval_slice()
    code_verifier = SandboxCodeVerifier(timeout_s=1.5)

    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    by_cat: dict[str, list[float]] = {"math": [], "code": [], "mmlu": []}
    sys_msg = "You are a concise, accurate mathematical, programming, and scientific assistant."

    for start in range(0, len(eval_items), batch_size):
        chunk = eval_items[start : start + batch_size]
        prompts = [format_chat_prompt(tokenizer, sys_msg, it["prompt"]) for it in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(
            device
        )
        p_len = enc["input_ids"].shape[1]

        out_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        texts = tokenizer.batch_decode(out_ids[:, p_len:], skip_special_tokens=True)

        for item, txt in zip(chunk, texts, strict=False):
            cat = item["category"]
            if cat == "math":
                ok = _score_math(txt, item["answer"])
            elif cat == "mmlu":
                ok = _score_mmlu(txt, item["answer"])
            else:
                ok = code_verifier.verify(item, txt).passed
            by_cat[cat].append(1.0 if ok else 0.0)

    tokenizer.padding_side = orig_side
    math_acc = float(np.mean(by_cat["math"]))
    code_acc = float(np.mean(by_cat["code"]))
    mmlu_acc = float(np.mean(by_cat["mmlu"]))
    overall = float(np.mean(by_cat["math"] + by_cat["code"] + by_cat["mmlu"]))
    return {
        "math_acc": round(math_acc, 4),
        "code_acc": round(code_acc, 4),
        "mmlu_acc": round(mmlu_acc, 4),
        "overall_acc": round(overall, 4),
        "n_items": len(eval_items),
    }
