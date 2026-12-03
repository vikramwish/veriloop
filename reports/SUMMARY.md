# Project Summary (`veriloop`)

**Status:** In Progress — Scaffolding complete; implementing deterministic verifiers, RFT/GRPO loop, and live empirical runs.

## Planned Deliverables
- Self-owned 3-round `RFT -> Naive-GRPO -> Hardened-GRPO + Replay` post-training loop (`src/veriloop/`) executed end-to-end on real Qwen weights (`mps`) + turnkey `Qwen/Qwen3-4B` / `Qwen/Qwen2.5-7B-Instruct` `vLLM + TRL + verl + Modal` multi-GPU configs.
- $3 \times 2$ Synthetic Data-Mixture (`raw`, `verifier_filtered`, `verifier_dedup`) $\times$ General Replay (`0%`, `20%`) ablation suite with 36-item Math/Code/MMLU forgetting benchmark.
- Direct layerwise SVD/spectral audit of `m3_76c315ed_adapter.tar.gz` (`google/gemma-4-31B-it` LoRA) + 1-command Modal `vLLM` 13-spec held-out evaluator.
- 1,200–1,500 word technical failure post-mortem (`docs/POST_MORTEM_RLVR.md`), compiled ICML/COLM workshop manuscript (`paper/main.pdf`), HF Model/Dataset cards (`hf_export/`), and interactive GitHub Pages telemetry workbench.
