# PLAN: VeriLoop Implementation & Execution Roadmap

1. **Task 1 — Deterministic Verifiers & Zero-Overlap Datasets (`src/veriloop/verifiers/`, `src/veriloop/datasets/`)**
   - Files: `src/veriloop/verifiers/ruleflow.py`, `src/veriloop/verifiers/code_sandbox.py`, `src/veriloop/datasets/ruleflow_gen.py`, `src/veriloop/datasets/general_bench.py`, `src/veriloop/contamination.py`
   - Verification: `uv run pytest tests/test_verifiers_and_datasets.py -v`

2. **Task 2 — Self-Owned RFT + GRPO Engine, Data-Mixture Filters & Replay (`src/veriloop/training/`)**
   - Files: `src/veriloop/training/rollout.py`, `src/veriloop/training/grpo.py`, `src/veriloop/training/rft.py`, `src/veriloop/training/data_mixture.py`, `src/veriloop/training/profiler.py`
   - Verification: `uv run pytest tests/test_grpo_and_mixtures.py -v`

3. **Task 3 — Held-Out `pass@k`, General Forgetting Eval & LoRA SVD Forensics (`src/veriloop/eval/`)**
   - Files: `src/veriloop/eval/pass_at_k.py`, `src/veriloop/eval/forgetting_eval.py`, `src/veriloop/eval/lora_forensics.py`
   - Verification: `uv run pytest tests/test_eval_and_forensics.py -v`

4. **Task 4 — Cloud Multi-GPU Stack (`vLLM + TRL + verl + Modal`) & Gemma-4-31B-IT 13-Spec Evaluator (`src/veriloop/cloud/`, `configs/`, `scripts/`)**
   - Files: `src/veriloop/cloud/trl_vllm_runner.py`, `configs/qwen3_4b_trl_vllm.yaml`, `configs/verl_qwen3_4b_grpo.yaml`, `scripts/modal_train_qwen3_4b.py`, `scripts/eval_gemma4_31b_m3_modal.py`, `scripts/publish_hf.py`
   - Verification: `uv run pytest tests/test_cloud_configs.py -v`

5. **Task 5 — Live End-to-End 3-Round RLVR Execution, $3 \times 2$ Ablations & `m3_76c315ed` SVD Audit**
   - Files: `scripts/run_experiments.py`, `scripts/audit_m3_adapter.py`, `scripts/generate_figures.py`
   - Verification: `uv run python scripts/audit_m3_adapter.py && uv run python scripts/run_experiments.py && uv run python scripts/generate_figures.py`

6. **Task 6 — 1,350-Word Failure Post-Mortem, HF Model/Dataset Cards & Compiled LaTeX Paper**
   - Files: `docs/POST_MORTEM_RLVR.md`, `hf_export/MODEL_CARD.md`, `hf_export/DATASET_CARD.md`, `paper/main.tex`, `paper/references.bib`
   - Verification: `wc -w docs/POST_MORTEM_RLVR.md` (`1200..1500`) and `cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex`

7. **Task 7 — Interactive Telemetry Workbench (`docs/index.html`, `docs/app.js`, `docs/styles.css`) + Playwright Verification**
   - Files: `docs/index.html`, `docs/styles.css`, `docs/app.js`, `docs/data/telemetry.json`, `tests/e2e/workbench.spec.mjs`
   - Verification: Playwright tests + screenshots at `1440x900` (`docs/screenshots/desktop-1440.png`) and `390x844` (`docs/screenshots/mobile-390.png`).

8. **Task 8 — Portfolio README, GitHub Repo Creation, CI + Pages Deployment, PR Review & Merge**
   - Files: `README.md`, `.github/workflows/ci.yml`, `.github/workflows/pages.yml`, `reports/DECISIONS.md`, `reports/SUMMARY.md`, `reports/NEEDS_OWNER.md`
   - Verification: `gh pr checks`, `pr-review` audit, squash-merge, live GitHub Pages HTTP 200 verification, and public visibility flip.
