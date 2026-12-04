# Project Summary (`veriloop`)

**Updated:** `2026-12-04`
**Repository:** https://github.com/vikramwish/veriloop
**Live Workbench:** https://vikramwish.github.io/veriloop/

## Shipped & Verified
- **Self-Owned 3-Round RLVR Loop (`Qwen/Qwen2.5-0.5B-Instruct`, Apple M4 MPS, `4.24 GiB` peak memory, `0.2145 M4-GPU-h`):**
  - Base (`Round 0`): `0.0%` Naive/Hardened `pass@1` (`0.0%` even with `+245`-token context checklist), `33.3%` 36-item General Eval.
  - Round 1 (`RFT`, `verifier_dedup` + `20%` Replay): `62.5%` Naive@1, `18.8%` Hardened@1 (`58.3%` Hardened@4), `45.8%` Loophole rate, `44.4%` General Eval (`+11.1%` vs Base).
  - Round 2 (`Online Naive GRPO`, `0%` Replay, `β=0.005`): Reproduced textbook reward hacking—flat online reward (`0.891`) while online loopholes surged `12.5% → 87.5%` and held-out Hardened CF `pass@1/4` collapsed to `0.0%`.
  - Round 3 (`Hardened Dr.GRPO + 20% Replay`, `β=0.04`): Eliminated loopholes (`45.8% → 0.0%`), lifted held-out Hardened CF `pass@1` to `56.2%` (`pass@4 = 66.7%`), and preserved `36.1%` General Eval (`+2.8%` vs Base).
- **Compute-Matched 3×2 Mixture × Replay Ablations:** Proved `0%` replay collapses MMLU to `0.0%` (`-13.9%` overall forgetting) while `20%` replay lifts General Eval to `44.4%–50.0%`, and showed naive-verifier rejection sampling enriches loopholes faster than unfiltered traces.
- **`Gemma-4-31B-IT` (`m3_76c315ed_adapter.tar.gz`) Forensics & Cloud Evaluator:** QR-SVD audited all `410` LoRA matrices (`122.4M` params; deep layers 53–58 collapsed to stable rank `1.19–1.26 / 16`), discovered Zstandard `0x28b52ffd` tar stream, and staged 1-command Modal `vLLM --enable-lora` 13-spec evaluator against `M2` baseline (`42.2%/46.5%/50.6%`).
- **Artifacts & Quality Gates:** `1,323`-word technical post-mortem (`docs/POST_MORTEM_RLVR.md`), compiled 4-page LaTeX workshop manuscript (`paper/main.pdf`), HF Model/Dataset cards & `0.0%` 8-gram contamination audit (`hf_export/`), interactive GitHub Pages workbench (`docs/`), `13/13` pytest tests, Playwright E2E + `1440×900`/`390×844` screenshots, Ruff lint, and secret scan clean.
