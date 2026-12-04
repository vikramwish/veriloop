---
license: mit
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
tags:
  - rlvr
  - grpo
  - dr-grpo
  - post-training
  - deterministic-verifier
  - reward-hacking
  - lora
datasets:
  - vikramwish/veriloop-ruleflow-bench
---

# VeriLoop: 3-Round Iterative RFT -> GRPO Adapters (`Qwen2.5-0.5B-Instruct` & `Qwen3-4B`)

## Summary

This collection contains LoRA post-training checkpoints produced by **VeriLoop**, an end-to-end iterative Reinforcement Learning with Verifiable Rewards (**RLVR**) harness studying synthetic data-mixture filtering, general-capability forgetting under replay, and **verifier-loophole reward hacking** across three training rounds:

1. **`round1_rft_dedup_replay20`**: Rejection-Sampled Fine-Tuning (`RFT`) trained on structurally deduplicated trajectories ($R \ge 0.85$, 4-gram Jaccard $< 0.72$) blended with `20%` general instruction replay (Math, Python synthesis, STEM MMLU).
2. **`round2_grpo_naive`**: Online Group Relative Policy Optimization (`GRPO`, $G=4$, $\beta_{\text{KL}}=0.005$, `0%` replay) against a permissive v1 `naive` `RuleFlowVerifier`—reproducing training-time **reward hacking** (blanket `"review": true` escalation + dropped conjunctive guards) and entropy contraction.
3. **`round3_grpo_hardened`**: Counterfactual-Hardened **Dr.GRPO** ($\beta_{\text{KL}}=0.04$ via zero-copy `disable_adapter()` Schulman-$k_3$ KL, $\alpha_{\mathcal{H}}=0.002$, `20%` general-replay SFT anchor) trained against `RuleFlowVerifier(mode="hardened")`, eliminating the loophole exploit and restoring out-of-domain counterfactual validity.

Also staged via `scripts/publish_hf.py` is **`sl5-gemma4-31b-m3-lora`** (`google/gemma-4-31B-it`, `r=16, alpha=32`, `410` LoRA matrices across 60 transformer layers with 50 shared-KV `v_proj` modules, `122,429,440` trainable parameters), trained on strictly pre-2025 CISA advisories (`0.0%` 8-gram overlap against 13 held-out evaluation specs).

## Contamination Audit

All evaluation splits enforce an automated **0-shared-8-gram (`0.0%` overlap)** and SHA-256 document-hash gate (`hf_export/data/contamination_audit.json`):
- **RuleFlow Benchmark:** `36` train/val specs (`1,733` distinct 8-grams) vs. `12` unseen aerospace & cryogenics test specs (`621` distinct 8-grams) -> **`0` shared 8-grams (`0.0%`)**.
- **General Replay vs. Forgetting Eval:** `24` replay examples (`430` 8-grams) vs. `36` held-out Math + Sandboxed Code + MMLU items (`654` 8-grams) -> **`0` shared 8-grams (`0.0%`)**.

## Usage

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype="auto")
model = PeftModel.from_pretrained(base, "vikramwish/veriloop-round3_grpo_hardened")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
```
