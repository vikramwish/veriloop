# VeriLoop: 3-Round RFT → GRPO Post-Training, Replay Ablations & Reward-Hacking Forensics

[![CI](https://github.com/vikramwish/veriloop/actions/workflows/ci.yml/badge.svg)](https://github.com/vikramwish/veriloop/actions/workflows/ci.yml)
[![Workbench](https://img.shields.io/badge/workbench-GitHub_Pages-0E6E5C)](https://vikramwish.github.io/veriloop/)
[![License: MIT](https://img.shields.io/badge/license-MIT-1F4E8C)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-15181B)](pyproject.toml)

![VeriLoop Interactive Telemetry Workbench](docs/screenshots/desktop-1440.png)

[Live Telemetry Workbench](https://vikramwish.github.io/veriloop/) · [1,323-Word Failure Post-Mortem](docs/POST_MORTEM_RLVR.md) · [Compiled Workshop Paper (PDF)](paper/main.pdf) · [Hugging Face Model Card](hf_export/MODEL_CARD.md)

## Why it exists

Post-training models with Reinforcement Learning from Verifiable Rewards (RLVR) fails in ways that never show up in inference-time prompting benchmarks: incomplete deterministic verifiers get silently reward-hacked while training reward looks saturated, zero-replay fine-tuning overwrites unrelated output heads, and narrow-corpus LoRA updates collapse into rank-1 subspaces in deep layers. VeriLoop is a self-owned, end-to-end 3-round iterative post-training system (`RFT → Naive GRPO → Counterfactual-Hardened Dr.GRPO + Replay`) built for post-training engineers and alignment researchers to train, ablate, profile, and forensically debug RLVR loops on real transformer weights.

## Features

- **Owns the full RLVR loop in PyTorch + PEFT:** Implements batched group rollouts, deterministic reward scoring, group-relative advantage estimation with zero-variance group detection (`zero_std_group_frac`), clipped GRPO / length-unbiased Dr.GRPO updates, zero-copy reference log-probabilities (`with model.disable_adapter():`), Schulman-$k_3$ KL control, Shannon token entropy tracking, and LoRA checkpointing.
- **Reproduces and eliminates training-time reward hacking:** Ships dual-mode `RuleFlowVerifier` (`naive` v1 vs. counterfactual-`hardened` v2) and a Seatbelt-isolated `SandboxCodeVerifier`, verified at `0 / 621` (`0.0%`) 8-gram overlap against 12 unseen out-of-domain safety specs (`airframe_icing`, `magnet_quench`).
- **Ablates synthetic trace filtering and forgetting:** Runs a compute-matched $3 \times 2$ matrix (`raw`, `verifier_filtered`, `verifier_dedup` × `0%`, `20%` general replay) evaluated on both unseen target `pass@1/2/4` and a 36-item held-out general capability slice (`12` Math, `12` Sandboxed Python, `12` STEM MMLU; `0 / 654` shared 8-grams).
- **Profiles accelerator throughput and memory:** Measures rollout vs. learner `tokens/sec`, deterministic verifier `ms/rollout`, wall-clock accelerator-hours, and peak VRAM/unified memory (`4.24 GiB` peak on Apple M4 MPS after an 8.5× memory optimization from `19.38 GiB` OOM).
- **Scales to multi-GPU CUDA cloud stacks:** Provides schema-tested `TRL GRPOTrainer` + colocated `vLLM` (sleep mode), ByteDance `verl` FSDP2 + FlashAttention-2 recipes (`configs/verl_qwen3_4b_grpo.yaml`), and turnkey 1–4× H100/L40S Modal launchers for `Qwen/Qwen3-4B` and `Qwen/Qwen2.5-7B-Instruct`.
- **Performs $\mathcal{O}(r^2(d+k))$ QR-SVD LoRA weight forensics:** Extracts exact singular spectra and stable ranks across Qwen RLVR checkpoints and our `459 MB` `Gemma-4-31B-IT` LoRA adapter (`m3_76c315ed_adapter.tar.gz`, `410` matrices, `122.4M` trainable params), paired with a turnkey Modal `vLLM --enable-lora` 13-spec cloud evaluator.

## Architecture

```mermaid
flowchart LR
  S["RuleFlow & Code Specs\n(0.0% 8-gram overlap)"] --> R0["Base Policy π_ref\n(Qwen2.5-0.5B / Qwen3-4B)"]
  R0 --> G["Group Rollout Sampler\n(PyTorch MPS / vLLM Colocate)"]
  G --> V["Deterministic Verifier\n(Naive v1 vs Hardened CF v2)"]
  V --> M["3x2 Mixture & Replay\n(raw / filt / dedup × 0% / 20%)"]
  M --> R1["Round 1: Masked RFT\n(LoRA r=16)"]
  R1 --> R2["Round 2: Online GRPO\n(Naive Verifier, β=0.005)"]
  R2 --> R3["Round 3: Hardened Dr.GRPO\n(CF Verifier, β=0.04, 20% Replay)"]
  R3 --> E["Held-Out Eval & Forensics\n(pass@k, 36-item GenEval, QR-SVD, W&B)"]
```

## Measured Empirical Results (`Qwen/Qwen2.5-0.5B-Instruct`, Apple M4 MPS)

### 3-Round Held-Out Progression & Context-vs-Weight Audit (12 Unseen Out-of-Domain Specs, `n=4`)

| Stage / Checkpoint | Naive `pass@1` | Hardened CF `pass@1` | Hardened CF `pass@4` | Loophole Rate | 36-Item Gen. Eval | Prompt Tokens |
|---|---:|---:|---:|---:|---:|---:|
| Round 0 · Base (`Qwen2.5-0.5B-IT`) | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `33.3%` | `443` |
| Round 0 + Context Checklist Artifact | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `33.3%` | `688` |
| Round 1 · RFT (`verifier_dedup` + 20% Replay) | `62.5%` | `18.8%` | `58.3%` | `45.8%` | `44.4%` | `443` |
| Round 2 · Online GRPO (`naive`, `0%` Replay, `β=0.005`) | `43.8%` | **`0.0%`** | **`0.0%`** | **`45.8%`** *(87.5% online)* | `47.2%` | `443` |
| Round 3 · Hardened Dr.GRPO (`hardened`, `20%` Replay, `β=0.04`) | `56.2%` | **`56.2%`** | **`66.7%`** | **`0.0%`** | **`36.1%`** *(+2.8%)* | `445` |

### Compute-Matched 3×2 Mixture × Replay Ablation (56 Domain Traces / Arm)

| Ablation Arm | Train Rows | Naive `pass@1` | Hardened `pass@1` | Loophole % | Math (12) | Code (12) | MMLU (12) | Gen. Δ vs Base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw__replay0` | 56 | `4.2%` | `4.2%` | `0.0%` | `25.0%` | `41.7%` | `25.0%` | `-2.8%` |
| `raw__replay20` | 70 | `68.8%` | `68.8%` | `0.0%` | `25.0%` | `66.7%` | `58.3%` | `+16.7%` |
| `verifier_filtered__replay0` | 56 | `39.6%` | `27.1%` | `29.2%` | `16.7%` | `41.7%` | **`0.0%`** | **`-13.9%`** |
| `verifier_filtered__replay20` | 70 | `16.7%` | `6.2%` | `12.5%` | `33.3%` | `58.3%` | `41.7%` | `+11.1%` |
| `verifier_dedup__replay0` | 56 | `47.9%` | `37.5%` | `12.5%` | `25.0%` | `33.3%` | **`0.0%`** | **`-13.9%`** |
| `verifier_dedup__replay20` | 70 | `62.5%` | `18.8%` | `45.8%` | `16.7%` | `58.3%` | `58.3%` | `+11.1%` |

### ML Training & Rollout Infrastructure Profile

| Subsystem / Metric | Executed Local Run (`Qwen2.5-0.5B-IT`) | Cloud Scale-Up Config (`Qwen3-4B` / `Qwen2.5-7B`) |
|---|---|---|
| Hardware / Precision | Apple M4 Metal (`mps`, `bfloat16`, zero-copy ref) | 2× H100 80GB (`bfloat16`, FlashAttention-2, FSDP2) |
| Rollout Engine Throughput | **`178.5 tok/s`** (`38,115` rollout tokens) | `vLLM` colocate + sleep mode (`configs/qwen3_4b_trl_vllm.yaml`) |
| Learner Update Throughput | **`377.2 tok/s`** (`210,781` learner tokens) | `TRL GRPOTrainer` / ByteDance `verl` (`configs/verl_qwen3_4b_grpo.yaml`) |
| Deterministic Verifier Latency | **`0.071 ms/rollout`** (`160` online calls) | Async CPU verifier pool (`< 1.0 ms/rollout`) |
| Peak Memory Allocated | **`4.24 GiB`** / 16.0 GiB *(down from `19.38 GiB` OOM)* | `~36.4 GiB` / 80.0 GiB (per GPU, rank-16 LoRA) |
| Total Compute Budget | **`0.2145 M4-GPU-h`** (`18.75 min` full suite) | Turnkey via `scripts/modal_train_qwen3_4b.py` |

### `Gemma-4-31B-IT` LoRA (`m3_76c315ed_adapter.tar.gz`) Weight Forensics & 13-Spec Evaluator

Direct QR-SVD analysis (`results/m3_gemma4_31b_forensics.json`) over all `410` LoRA pairs (`122,429,440` trainable parameters across 60 layers / 50 shared-KV `v_proj` layers, 306 SFT steps, train loss `2.014 → 0.640`, eval loss `0.771 → 0.721`) revealed deep-layer rank concentration (`stable_rank = 1.80 / 16` overall; layers 53–58 collapse to `1.19–1.26 / 16` with `>81%` rank-1 Frobenius energy, peaking in `down_proj` at `80.2%`), in contrast to our KL-regularized Qwen RLVR adapters (`3.165 → 3.195 / 16`). Live 80 GB GPU `vLLM --enable-lora` evaluation against the verified 13-spec `M2` static baseline (`G1=42.2%`, `G2=46.5%`, `G3=50.6%`) is staged in `scripts/eval_gemma4_31b_m3_modal.py` (hardened for the Zstandard `0x28b52ffd` stream inside `.tar.gz`).

## Tech stack

| Layer | Tools |
|---|---|
| Post-Training Core | Python 3.12, PyTorch 2.15, PEFT (LoRA `r=16`), Transformers 5.25, `wandb` |
| Cloud RLVR Scale-Up | `TRL` (`GRPOTrainer` + colocated `vLLM`), ByteDance `verl` (FSDP2 + FA2), Modal |
| Deterministic Verifiers | `RuleFlowVerifier` (dual-mode + counterfactuals), `SandboxCodeVerifier` (Seatbelt / `python -I`) |
| Telemetry & Publishing | Vanilla ES2022 + SVG Oscilloscope Workbench, Playwright E2E, `matplotlib`, `pdflatex`, `huggingface_hub` |

## Quick start

```bash
git clone https://github.com/vikramwish/veriloop.git
cd veriloop
make install
make check          # ruff lint/format + 13 pytest unit/contract tests + secret scan

# Run the complete local 3-round RFT -> GRPO + 3x2 ablation suite (MPS / CUDA)
make train-local
make figures        # regenerate Figures 1-3 (PDF/PNG) + docs/data/telemetry.json
make e2e            # run Playwright E2E assertions + 1440px / 390px screenshots
```

Cloud 1–4× H100/L40S scale-up & Hugging Face publishing (requires owner auth):
```bash
uv run modal run scripts/modal_train_qwen3_4b.py --gpus H100:2 --rounds 3
uv run modal run scripts/eval_gemma4_31b_m3_modal.py
uv run python scripts/publish_hf.py --repo-prefix vikramwish/veriloop
```

## Testing

- **Unit & Contract Suite (`13` tests via `uv run pytest -v`):** Covers deterministic `RuleFlow` compilation and counterfactual loophole detection, `0.0%` 8-gram overlap audits, Seatbelt code-sandbox timeout and hidden-assertion enforcement, GRPO group advantage + zero-std detection, Schulman-$k_3$ KL non-negativity, synthetic trace deduplication + replay mixing, exact QR-SVD vs. dense SVD parity, and live `TRL GRPOConfig` + `verl` reward contracts.
- **Workbench E2E (`npx playwright test`):** Serves `docs/` locally, verifies KPI hydration, W&B oscilloscope channel toggles, `pass@1/2/4` switching, 6-arm ablation filters, Round 2 vs. Round 3 loophole diffs, 7-module Gemma-4-31B-IT table, and captures `1440×900` and `390×844` screenshots.

## Roadmap

1. Execute `scripts/modal_train_qwen3_4b.py` on 2× H100 (`vLLM` + `TRL`/`verl`) to log comparative `Qwen3-4B` vs. `Qwen2.5-0.5B` scaling curves.
2. Run `scripts/eval_gemma4_31b_m3_modal.py` on an H100/A100-80GB container (or Adaption deployed stack) to append the live 13-spec paired $\Delta\text{Recall}$ for `m3_76c315ed`.
3. Push all Round 1–3 LoRA adapters and `veriloop-ruleflow-bench` to Hugging Face Hub via `scripts/publish_hf.py` and submit `paper/main.pdf` to an ICML/COLM workshop.

## What I learned

- **Aggregate RLVR reward hides severe reward hacking:** Round 2 held online `reward_mean = 0.891` and `pass_rate = 87.5%` completely flat while surging online loophole rate `7×` (`12.5% → 87.5%`) and collapsing held-out counterfactual `pass@1` to `0.0%`.
- **Logit upcasting and label truncation dominate real post-training debugging:** Computing `float32` cross-entropy strictly over active target tokens (`labels != -100`) with `disable_adapter()` zero-copy KL cut peak MPS memory `4.6×–8.5×` (`19.38 → 4.24 GiB`), while auditing `max_prompt + max_completion <= max_seq_len` caught silent EOS label clipping before Round 1.
- **Format-overwriting forgetting happens within two epochs:** `0%` replay collapsed held-out MMLU from `25.0%` to `0.0%` (`-13.9%` overall), whereas `20%` general replay lifted General Eval to `44.4%–50.0%`.
