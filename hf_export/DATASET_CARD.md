---
license: mit
task_categories:
  - text-generation
  - question-answering
tags:
  - rlvr
  - verifiable-rewards
  - clinical-pathways
  - safety-interlocks
  - counterfactual-evaluation
size_categories:
  - n<1K
---

# VeriLoop RuleFlow & General-Forgetting Benchmark (`veriloop-ruleflow-bench`)

## Dataset Description

`veriloop-ruleflow-bench` is a clean-room, deterministic multi-clause specification-to-IR benchmark and general-capability retention suite designed to evaluate iterative post-training (`RFT -> GRPO`) and expose **verifier-loophole reward hacking**.

### Splits & Files
- `ruleflow_train.jsonl` (`28` specs) & `ruleflow_val.jsonl` (`8` specs): Four domains (`cardio_pathway`, `renal_clearance`, `pack_thermal`, `rpc_admission`) with 6 clauses (`[C1]` scope exclusion, `[C2]` dual-channel null safety, `[C3]` dual-threshold conjunction, `[C4]` boolean risk-flag conjunction, `[C5]` moderate threshold, `[C6]` default).
- `ruleflow_test.jsonl` (`12` strictly held-out out-of-domain specs): Two unseen safety domains (`airframe_icing`, `magnet_quench`) with **8 visible records (`O/B/M/X`)** and **6 counterfactual conjunctive-split & boundary-perturbation records (`CF`)** per spec.
- `general_replay_24.jsonl` (`24` items) & `general_eval_36.jsonl` (`36` held-out items: `12` GSM8K-style Math, `12` HumanEval-style Sandboxed Python synthesis with hidden assertions, `12` STEM MMLU).
- `contamination_audit.json`: Verifies **`0` shared 8-grams (`0.0%` overlap)** across both train-vs-test and replay-vs-eval boundaries.
