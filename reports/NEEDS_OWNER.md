# Needs Owner Action (`veriloop`)

1. **Finish Live 13-Spec Inference for `Gemma-4-31B-IT` LoRA (`m3_76c315ed_adapter.tar.gz`)**
   - **Why:** `google/gemma-4-31B-it` requires `~62 GB` VRAM in BF16 (exceeding this Mac M4's `16 GiB` RAM), and Adaption Labs' API reports `Discovered stacks: None yet` until deployed in the web UI, while Modal is not yet authenticated (`~/.modal.toml` absent).
   - **Option A (`$0.00` via Adaption Dashboard):** Open Adaption Labs dashboard -> AutoScientist experiment `76c315ed-a9ef-4e71-bae7-5d7b493f9013` -> click **Deploy Stack**, then run:
     `cd ~/threat_intelligence && make run-now M3_MODEL=<stack_id>`
   - **Option B (Serverless `vLLM --enable-lora` on Modal H100/A100-80GB):** Run `uv run modal setup`, then run:
     `uv run modal run scripts/eval_gemma4_31b_m3_modal.py --adapter-tar ~/threat_intelligence/results/autoscientist_prep/m3_76c315ed_adapter.tar.gz`

2. **Push Trained LoRA/GRPO Checkpoints & Audited Datasets to Hugging Face Hub**
   - **Why:** `~/.cache/huggingface/token` is not yet logged in on this machine.
   - **1-Command Action:** Run `uv run hf auth login` (or `export HF_TOKEN=hf_...`), then execute:
     `uv run python scripts/publish_hf.py --repo-prefix vikramwish/veriloop --include-m3-adapter ~/threat_intelligence/results/autoscientist_prep/m3_76c315ed_adapter.tar.gz`

3. **Run 1–4x H100/L40S Cloud Scale-Up (`Qwen/Qwen3-4B` with `vLLM + TRL GRPOTrainer / verl`)**
   - **Why:** Local empirical runs execute end-to-end on `Qwen/Qwen2.5-0.5B-Instruct` (Apple M4 MPS); multi-GPU `Qwen/Qwen3-4B` requires cloud GPUs (`AGENTS.md` forbids unapproved cloud spend).
   - **1-Command Action:** After `uv run modal setup` (and optional `WANDB_API_KEY`), run:
     `uv run modal run scripts/modal_train_qwen3_4b.py --rounds 3 --gpus H100:2`

4. **Post-Sprint Open-Sourcing of `sl5-ec-falsify` & arXiv / Workshop Submission**
   - **Why:** Today (`2026-12-04`) is inside the active Dec 4–6 Apart Research x SL5 sprint window, and arXiv endorsement/submission requires author portal login.
   - **Action:** After Dec 6 sprint close, publish `~/threat_intelligence` (`sl5-ec-falsify`) cleanly using its `make check` gate, and upload compiled `paper/main.pdf` + `paper/` LaTeX source bundle to arXiv (`cs.LG` / `cs.CL`) or OpenReview (ICML / COLM Workshop).

5. **Optional: Claude Design Upgrade**
   - Run `design-briefs/veriloop.md` in Claude Design (claude.ai -> Artifacts -> Claude Design -> Import repo -> Export -> Send to local coding agent) if you want an additional visual iteration.
