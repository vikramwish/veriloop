.PHONY: help install lint format test audit-m3 train-local train-modal eval-m3-modal figures paper e2e secret-scan check

help: ## Show available VeriLoop commands
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install: ## Sync Python 3.12 + Playwright dependencies
	uv sync
	npm install

lint: ## Run Ruff lint & formatting check
	uv run ruff check .
	uv run ruff format --check .

format: ## Auto-format Python code with Ruff
	uv run ruff format .
	uv run ruff check --fix .

test: ## Run pytest unit & cloud contract test suite
	uv run pytest -v

audit-m3: ## Run QR-SVD forensics on Gemma-4-31B-IT M3 LoRA adapter
	uv run python scripts/audit_m3_adapter.py

train-local: ## Execute 3-round RFT->GRPO + 3x2 Ablations on Qwen2.5-0.5B-Instruct (MPS/CUDA)
	uv run python scripts/run_experiments.py --rft-epochs 3 --grpo-steps 16 --eval-samples 8

train-modal: ## Launch 1-4x H100/L40S Qwen3-4B vLLM + TRL GRPOTrainer run on Modal
	uv run modal run scripts/modal_train_qwen3_4b.py --gpus H100:2 --rounds 3

eval-m3-modal: ## Evaluate Gemma-4-31B-IT M3 LoRA on 13 held-out specs via Modal vLLM
	uv run modal run scripts/eval_gemma4_31b_m3_modal.py

figures: ## Render vector PDF/PNG figures and workbench telemetry JSON
	uv run python scripts/generate_figures.py

paper: figures ## Compile LaTeX workshop manuscript (paper/main.pdf) and stage docs/paper.pdf
	cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
	cp paper/main.pdf docs/paper.pdf

e2e: ## Run Playwright E2E tests and capture 1440x900 + 390x844 workbench screenshots
	npx playwright test

secret-scan: ## Verify zero leaked credentials in tracked files
	@git grep -n -I -E '(sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|pt_live_[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})' -- . ':!.env.example' ':!.github/workflows/ci.yml' ':!Makefile' && (echo "Secret detected!" && exit 1) || echo "Secret scan clean."

check: lint test secret-scan ## Run all fast quality and hygiene checks
