# Engineering & Scientific Decisions Log (`veriloop`)

## 2026-12-04 — Architectural & Experimental Design Decisions

1. **Dual-Tier Execution Strategy (Real Local M4 MPS Weight Training + Turnkey Cloud Multi-GPU `vLLM + TRL + verl + Modal`)**
   - **What & Why:** Screeners evaluate whether the author personally built, instrumented, and debugged an end-to-end RLVR loop on real transformer weights, AND whether the codebase supports multi-GPU rollout/learner disaggregation (`vLLM` + `TRL`/`verl` + `FSDP2` + `FlashAttention-2`). Under `AGENTS.md` ("Spend money: no paid plans... Never claim something works without running it"), we execute a complete, genuine 3-round `RFT -> Naive-GRPO -> Hardened-GRPO` run plus a full $3 \times 2$ mixture/replay ablation matrix on `Qwen/Qwen2.5-0.5B-Instruct` using Apple M4 Metal (`mps`, `16 GiB` unified memory) with real W&B run logs and LoRA checkpoints, while shipping schema-tested `Qwen/Qwen3-4B` & `Qwen/Qwen2.5-7B-Instruct` 1–4x H100/L40S `vLLM + TRL/verl + Modal` launchers in the same repository.
   - **Rejected Alternatives:** (a) Mock/synthetic training curves (rejected: violates scientific integrity and `AGENTS.md`); (b) Cloud-only scripts with zero executed checkpoints (rejected: leaves the portfolio with zero empirical W&B curves or real weight-level failure analysis).

2. **Zero-Copy Reference Policy via PEFT Adapter Toggling (`with model.disable_adapter():`)**
   - **What & Why:** Standard GRPO holds both $\pi_\theta$ and $\pi_{\text{ref}}$ in memory to compute token-level Schulman-$k_3$ KL divergence, doubling base-model VRAM. Because our actor trains rank-16 LoRA adapters across all 7 attention/MLP projections (`q,k,v,o,gate,up,down`), toggling `disable_adapter()` recovers exact $\log \pi_{\text{ref}}(y_t \mid x, y_{<t})$ from the shared frozen base weights with `0 MB` duplicate base weight overhead.
   - **Rejected Alternatives:** Separate frozen `AutoModelForCausalLM` reference copy (doubles base memory footprint on unified memory and single-GPU nodes).

3. **Intentional Two-Stage Verifier Design (`naive` in Round 2 vs. `hardened` in Round 3) to Reproduce & Fix Reward Hacking**
   - **What & Why:** To study weight-level reward hacking empirically rather than anecdotally, Round 2 trains online GRPO against a `naive` deterministic `RuleFlowVerifier` that checks JSON compilation, visible ordinary/boundary records, and non-empty citations, without penalizing vacuous `review=true` blanket escalation or checking counterfactual boundary perturbations (`CF`). Round 3 upgrades to the `hardened` verifier (enforcing `review_false_alarm <= 0.10`, clause-to-threshold numeric grounding, and counterfactual flip invariance) + `20%` general replay.
   - **Rejected Alternatives:** Using only a single static verifier across all 3 rounds (hides verifier-loophole exploitation dynamics).

4. **`Gemma-4-31B-IT` (`m3_76c315ed_adapter.tar.gz`) Weight-Level SVD Forensics + Turnkey Modal `vLLM` 13-Spec Evaluator**
   - **What & Why:** `google/gemma-4-31B-it` (`~62 GB` BF16) exceeds the local M4's `16 GiB` unified memory, and Adaption Labs' hosted endpoint requires clicking "Deploy Stack" in the web dashboard (`status-m3` confirmed `0` active stacks) or running `vLLM --enable-lora` on an 80 GB cloud GPU. We perform a direct mathematical SVD & training-dynamics audit on the local `458 MB` `m3_76c315ed_adapter.tar.gz` (`adapter_model.safetensors` + `trainer_state.json`) and ship `scripts/eval_gemma4_31b_m3_modal.py` (`vLLM` LoRA on A100-80GB/H100; `google/gemma-4-31B-it` verified ungated on Hugging Face) plus `reports/NEEDS_OWNER.md` instructions.

5. **Respecting Active Sprint Window & Existing Private Repo Visibility Floor**
   - **What & Why:** `sl5-ec-falsify` (`~/threat_intelligence`) is actively inside the Dec 4–6, 2026 Apart Research sprint window, and `ng136-harness` is a pre-existing private thesis repository (`AGENTS.md` Hard Floor forbids changing visibility of pre-existing private repos). `veriloop` is built clean-room from scratch as a new public flagship repository, while `hf_export/` and `reports/NEEDS_OWNER.md` stage exact post-sprint open-source and Hugging Face upload commands.
