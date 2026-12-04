"""End-to-end empirical execution of VeriLoop on real Qwen2.5-0.5B-Instruct weights (Apple M4 MPS / CUDA):
1. Base (`Round 0`) held-out evaluation (Naive + Hardened pass@1/4/8, 36-item General Eval, + Context-Artifact baseline)
2. 3x2 Synthetic Data-Mixture (`raw`, `verifier_filtered`, `verifier_dedup`) x Replay (`0%`, `20%`) Ablation Grid
3. Main 3-Round Iterative Loop:
     Round 1: RFT (`verifier_dedup` + `20%` general replay, filtered under v1 `naive` verifier)
     Round 2: Online GRPO under `naive` verifier (0% replay, beta=0.005) -> reproduces reward hacking & entropy drop
     Round 3: Online Dr.GRPO under `hardened` counterfactual verifier + 20% replay + beta=0.04 -> eliminates loophole
4. Weight-level QR-SVD spectral forensics across Rounds 1 -> 2 -> 3 + W&B offline run telemetry.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import wandb

from veriloop.contamination import audit_ngram_overlap
from veriloop.datasets.general_bench import build_general_eval_slice, build_general_replay_pool
from veriloop.datasets.ruleflow_gen import (
    SYSTEM_RULEFLOW_PROMPT,
    RuleFlowSpec,
    build_ruleflow_splits,
    compact_ir_from_dict,
    render_gold_completion,
)
from veriloop.eval.forgetting_eval import evaluate_general_forgetting_slice, evaluate_heldout_ruleflow
from veriloop.eval.lora_forensics import analyze_lora_safetensors
from veriloop.training.data_mixture import build_rft_dataset, filter_synthetic_traces
from veriloop.training.grpo import run_grpo_round
from veriloop.training.model_loader import load_base_and_lora_model
from veriloop.training.profiler import ThroughputMeter, select_device
from veriloop.training.rft import generate_synthetic_rollouts, run_rft_epoch
from veriloop.verifiers.ruleflow import RuleFlowVerifier

REPO_ROOT = Path(__file__).resolve().parents[1]


def _free_device_mem(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def _make_loophole_candidate(spec: RuleFlowSpec) -> str:
    """Concise shortcut RuleIR passing v1 `naive` verifier (blanket review=True + dropped 2nd guard)."""
    shortcut_ir = json.loads(json.dumps(spec.gold_ir))
    for r in shortcut_ir["rules"]:
        r["review"] = True
        r["cite"] = "C1"
    shortcut_ir["default"]["review"] = True
    if len(shortcut_ir["rules"][3]["when"]) >= 2:
        shortcut_ir["rules"][3]["when"] = [shortcut_ir["rules"][3]["when"][0]]
    return (
        "<think>C1 excl, C2 null, C3 primary crit, C4 flag, C5 mod, C6 def (conservative review).</think>\n"
        f"<answer>{json.dumps(compact_ir_from_dict(shortcut_ir), separators=(',', ':'))}</answer>"
    )


def _augment_naive_seed_pool(
    raw_pool: list[dict[str, Any]],
    train_specs: list[RuleFlowSpec],
    naive_verifier: RuleFlowVerifier,
) -> list[dict[str, Any]]:
    out = list(raw_pool)
    for sp in train_specs:
        sc = _make_loophole_candidate(sp)
        v_sc = naive_verifier.verify(sp, sc)
        out.append(
            {
                "spec_id": sp.spec_id,
                "system": SYSTEM_RULEFLOW_PROMPT,
                "prompt": sp.prompt_text,
                "completion": sc,
                "reward": v_sc.total_reward,
                "passed": v_sc.passed,
                "origin": "naive_verified_shortcut",
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute VeriLoop 3-round RLVR + 3x2 Ablation Suite")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--rft-epochs", type=int, default=2)
    parser.add_argument("--grpo-steps", type=int, default=14)
    parser.add_argument("--eval-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    os.environ.setdefault("WANDB_MODE", "offline")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    results_dir = REPO_ROOT / "results"
    ckpt_root = REPO_ROOT / "checkpoints"
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    splits = build_ruleflow_splits()
    train_specs = splits["train"]
    test_specs = splits["test"]

    contam_ruleflow = audit_ngram_overlap(
        [s.prompt_text for s in splits["train"] + splits["val"]],
        [s.prompt_text for s in test_specs],
        n=8,
    )
    contam_general = audit_ngram_overlap(
        [r["prompt"] for r in build_general_replay_pool()],
        [e["prompt"] for e in build_general_eval_slice()],
        n=8,
    )
    assert contam_ruleflow["passed_zero_overlap"] and contam_general["passed_zero_overlap"]

    wb = wandb.init(
        project=os.getenv("WANDB_PROJECT", "veriloop-rlvr"),
        name="qwen25-0.5b-3round-rft-grpo",
        dir=str(REPO_ROOT),
        config=vars(args),
    )

    device = select_device("auto")
    main_meter = ThroughputMeter(device=device)
    naive_verifier = RuleFlowVerifier(mode="naive")
    hard_verifier = RuleFlowVerifier(mode="hardened")

    t_global = time.perf_counter()
    stage1_cache = results_dir / "_stage1_base.json"
    stage2_cache = results_dir / "_stage2_pool.json"

    if stage1_cache.exists() and stage2_cache.exists():
        print("=== [Stages 1-2 Cached] Reusing verified Base eval & synthetic rollout pool ===", flush=True)
        s1 = json.loads(stage1_cache.read_text(encoding="utf-8"))
        round0_ruleflow = s1["round0_ruleflow"]
        round0_context_artifact = s1["round0_context_artifact"]
        round0_general = s1["round0_general"]
        candidate_pool = json.loads(stage2_cache.read_text(encoding="utf-8"))
    else:
        print(f"\n=== [Stage 1/4] Loading {args.model} & Evaluating Base (Round 0) ===", flush=True)
        base_model, tokenizer, device = load_base_and_lora_model(args.model)
        with base_model.disable_adapter():
            round0_ruleflow = evaluate_heldout_ruleflow(
                base_model,
                tokenizer,
                test_specs,
                n_samples=args.eval_samples,
                max_new_tokens=260,
                specs_per_batch=3,
                capture_sample_traces=True,
            )
            round0_context_artifact = evaluate_heldout_ruleflow(
                base_model,
                tokenizer,
                test_specs,
                n_samples=args.eval_samples,
                max_new_tokens=260,
                specs_per_batch=3,
                with_context_artifact=True,
            )
            round0_general = evaluate_general_forgetting_slice(base_model, tokenizer, batch_size=12)

            print("\n=== [Stage 2/4] Sampling Base Rollouts ===", flush=True)
            raw_rollouts = generate_synthetic_rollouts(
                base_model,
                tokenizer,
                train_specs,
                naive_verifier,
                main_meter,
                num_samples_per_spec=2,
                max_new_tokens=260,
                batch_specs=7,
                seed_with_demonstrations=True,
            )
        candidate_pool = _augment_naive_seed_pool(raw_rollouts, train_specs, naive_verifier)
        stage1_cache.write_text(
            json.dumps(
                {
                    "round0_ruleflow": round0_ruleflow,
                    "round0_context_artifact": round0_context_artifact,
                    "round0_general": round0_general,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        stage2_cache.write_text(json.dumps(candidate_pool, indent=2), encoding="utf-8")
        del base_model
        _free_device_mem(device)

    print(
        f"  [Round 0 Base] Naive@1={round0_ruleflow['naive_pass_at_k']['pass@1']:.3f} | "
        f"Hardened@1={round0_ruleflow['hardened_pass_at_k']['pass@1']:.3f} | "
        f"ContextArtifact@1={round0_context_artifact['hardened_pass_at_k']['pass@1']:.3f} | "
        f"GenEval={round0_general['overall_acc']:.3f} | Pool={len(candidate_pool)} traces",
        flush=True,
    )

    ablation_results: list[dict[str, Any]] = []
    r1_winner_ckpt = ckpt_root / "round1_rft_dedup_replay20"
    round1_logs: list[dict[str, Any]] = []
    round1_ruleflow: dict[str, Any] = {}
    round1_general: dict[str, Any] = {}

    for f_mode in ("raw", "verifier_filtered", "verifier_dedup"):
        filtered = filter_synthetic_traces(candidate_pool, mode=f_mode, reward_threshold=0.85)
        # Compute-match every ablation arm to 56 domain traces (2/spec) so quality vs. replay
        # is never confounded by unequal gradient-step budgets!
        if len(filtered) > 56:
            import random as _rand

            _rng = _rand.Random(args.seed)
            filtered = _rng.sample(filtered, 56)
        for rep_ratio in (0.0, 0.20):
            arm_name = f"{f_mode}__replay{int(rep_ratio * 100)}"
            save_path = (
                r1_winner_ckpt
                if arm_name == "verifier_dedup__replay20"
                else (ckpt_root / f"ablation_{arm_name}")
            )
            arm_cache = results_dir / f"_arm_{arm_name}.json"
            if arm_cache.exists() and (save_path / "adapter_model.safetensors").exists():
                cached_arm = json.loads(arm_cache.read_text(encoding="utf-8"))
                ablation_results.append(cached_arm["summary"])
                if arm_name == "verifier_dedup__replay20":
                    round1_logs = cached_arm["rft_logs"]
                    round1_ruleflow = cached_arm["rf_eval"]
                    round1_general = cached_arm["gen_eval"]
                print(
                    f"  [Cached Arm `{arm_name}`] Hardened@1={cached_arm['summary']['ruleflow_eval']['hardened_pass_at_k']['pass@1']:.3f}",
                    flush=True,
                )
                continue

            print(
                f"\n  -> Training Ablation Arm `{arm_name}` (domain={len(filtered)} traces, replay={rep_ratio:.0%})...",
                flush=True,
            )
            rft_rows = build_rft_dataset(filtered, replay_ratio=rep_ratio, seed=args.seed)
            arm_model, arm_tok, _ = load_base_and_lora_model(args.model)
            arm_meter = ThroughputMeter(device=device)

            rft_logs = run_rft_epoch(
                arm_model,
                arm_tok,
                rft_rows,
                arm_meter,
                lr=2.5e-4,
                batch_size=4,
                micro_batch_size=1,
                epochs=args.rft_epochs,
                wandb_run=wb if arm_name == "verifier_dedup__replay20" else None,
                round_idx=1,
                save_dir=save_path,
            )

            rf_eval = evaluate_heldout_ruleflow(
                arm_model,
                arm_tok,
                test_specs,
                n_samples=args.eval_samples,
                max_new_tokens=260,
                specs_per_batch=3,
                capture_sample_traces=(arm_name == "verifier_dedup__replay20"),
            )
            gen_eval = evaluate_general_forgetting_slice(arm_model, arm_tok, batch_size=6)

            arm_summary = {
                "arm": arm_name,
                "filter_mode": f_mode,
                "replay_ratio": rep_ratio,
                "train_rows": len(rft_rows),
                "final_rft_loss": rft_logs[-1]["loss"] if rft_logs else None,
                "ruleflow_eval": {k: v for k, v in rf_eval.items() if k != "sample_traces"},
                "general_eval": gen_eval,
                "general_delta_vs_base": round(gen_eval["overall_acc"] - round0_general["overall_acc"], 4),
                "throughput": arm_meter.summary(),
            }
            arm_cache.write_text(
                json.dumps(
                    {"summary": arm_summary, "rft_logs": rft_logs, "rf_eval": rf_eval, "gen_eval": gen_eval},
                    indent=2,
                ),
                encoding="utf-8",
            )
            if arm_name == "verifier_dedup__replay20":
                round1_logs = rft_logs
                round1_ruleflow = rf_eval
                round1_general = gen_eval
                main_meter.learner_tokens += arm_meter.learner_tokens
                main_meter.learner_sec += arm_meter.learner_sec
                main_meter.peak_mem_gb = max(main_meter.peak_mem_gb, arm_meter.peak_mem_gb)

            ablation_results.append(arm_summary)
            print(
                f"     [{arm_name}] Naive@1={rf_eval['naive_pass_at_k']['pass@1']:.3f} | "
                f"Hardened@1={rf_eval['hardened_pass_at_k']['pass@1']:.3f} | "
                f"Loophole={rf_eval['loophole_exploit_rate']:.3f} | "
                f"GenEval={gen_eval['overall_acc']:.3f} (delta={arm_summary['general_delta_vs_base']:+.3f}) | "
                f"PeakMem={arm_meter.peak_mem_gb:.2f}GiB",
                flush=True,
            )
            del arm_model
            _free_device_mem(device)

    (results_dir / "ablation_3x2_metrics.json").write_text(
        json.dumps({"base_general": round0_general, "arms": ablation_results}, indent=2),
        encoding="utf-8",
    )

    # === Stage 3/4: Round 2 Online GRPO (Naive Verifier, 0% Replay, beta=0.005) ===
    r2_ckpt = ckpt_root / "round2_grpo_naive"
    r2_cache = results_dir / "_stage3_round2.json"
    if r2_cache.exists() and (r2_ckpt / "adapter_model.safetensors").exists():
        print("\n=== [Stage 3/4 Cached] Reusing Round 2 Naive-GRPO checkpoint & eval ===", flush=True)
        c2 = json.loads(r2_cache.read_text(encoding="utf-8"))
        r2_telemetry = c2["telemetry"]
        round2_ruleflow = c2["ruleflow"]
        round2_general = c2["general"]
    else:
        print(
            "\n=== [Stage 3/4] Round 2: Online GRPO with Naive Verifier (0% Replay, beta=0.005) ===",
            flush=True,
        )
        r2_model, r2_tok, _ = load_base_and_lora_model(args.model, adapter_path=r1_winner_ckpt)
        r2_telemetry = run_grpo_round(
            r2_model,
            r2_tok,
            train_specs,
            naive_verifier,
            main_meter,
            round_idx=2,
            steps=args.grpo_steps,
            prompts_per_step=2,
            group_size=4,
            max_new_tokens=260,
            temperature=0.90,
            lr=6.5e-5,
            kl_beta=0.005,
            entropy_coef=0.0,
            dr_grpo=False,
            replay_anchor_ratio=0.0,
            seed=args.seed,
            wandb_run=wb,
            save_dir=r2_ckpt,
        )
        round2_ruleflow = evaluate_heldout_ruleflow(
            r2_model,
            r2_tok,
            test_specs,
            n_samples=args.eval_samples,
            max_new_tokens=260,
            specs_per_batch=6,
            capture_sample_traces=True,
        )
        round2_general = evaluate_general_forgetting_slice(r2_model, r2_tok, batch_size=6)
        r2_cache.write_text(
            json.dumps(
                {"telemetry": r2_telemetry, "ruleflow": round2_ruleflow, "general": round2_general}, indent=2
            ),
            encoding="utf-8",
        )
        del r2_model
        _free_device_mem(device)
    print(
        f"  [Round 2 Naive-GRPO] Naive@1={round2_ruleflow['naive_pass_at_k']['pass@1']:.3f} | "
        f"Hardened@1={round2_ruleflow['hardened_pass_at_k']['pass@1']:.3f} | "
        f"Loophole={round2_ruleflow['loophole_exploit_rate']:.3f} | "
        f"GenEval={round2_general['overall_acc']:.3f}",
        flush=True,
    )

    # === Stage 4/4: Round 3 Counterfactual-Hardened Dr.GRPO + 20% Replay + beta=0.04 ===
    print("\n=== [Stage 4/4] Round 3: Hardened Dr.GRPO + 20% Replay (beta=0.04) ===", flush=True)
    r3_model, r3_tok, _ = load_base_and_lora_model(args.model, adapter_path=r2_ckpt)
    hardened_seeds = [
        {
            "spec_id": sp.spec_id,
            "system": SYSTEM_RULEFLOW_PROMPT,
            "prompt": sp.prompt_text,
            "completion": render_gold_completion(sp),
            "reward": 1.0,
            "passed": True,
        }
        for sp in train_specs
    ]
    r3_warm_rows = build_rft_dataset(hardened_seeds, replay_ratio=0.20, seed=args.seed + 3)
    run_rft_epoch(
        r3_model,
        r3_tok,
        r3_warm_rows,
        main_meter,
        lr=1.4e-4,
        batch_size=4,
        micro_batch_size=1,
        epochs=1,
        wandb_run=wb,
        round_idx=3,
        save_dir=None,
    )

    r3_ckpt = ckpt_root / "round3_grpo_hardened"
    r3_telemetry = run_grpo_round(
        r3_model,
        r3_tok,
        train_specs,
        hard_verifier,
        main_meter,
        round_idx=3,
        steps=args.grpo_steps,
        prompts_per_step=2,
        group_size=4,
        max_new_tokens=260,
        temperature=0.82,
        lr=4.5e-5,
        kl_beta=0.04,
        entropy_coef=0.002,
        dr_grpo=True,
        replay_anchor_ratio=0.20,
        seed=args.seed + 99,
        wandb_run=wb,
        save_dir=r3_ckpt,
    )
    round3_ruleflow = evaluate_heldout_ruleflow(
        r3_model,
        r3_tok,
        test_specs,
        n_samples=args.eval_samples,
        max_new_tokens=260,
        capture_sample_traces=True,
    )
    round3_general = evaluate_general_forgetting_slice(r3_model, r3_tok, batch_size=6)
    print(
        f"  [Round 3 Hardened-GRPO] Naive@1={round3_ruleflow['naive_pass_at_k']['pass@1']:.3f} | "
        f"Hardened@1={round3_ruleflow['hardened_pass_at_k']['pass@1']:.3f} | "
        f"Loophole={round3_ruleflow['loophole_exploit_rate']:.3f} | "
        f"GenEval={round3_general['overall_acc']:.3f}",
        flush=True,
    )
    del r3_model
    _free_device_mem(device)

    wb.finish()

    lora_spectra = {
        "round1_rft": analyze_lora_safetensors(
            r1_winner_ckpt / "adapter_model.safetensors", lora_alpha=32.0, lora_r=16
        ),
        "round2_grpo_naive": analyze_lora_safetensors(
            r2_ckpt / "adapter_model.safetensors", lora_alpha=32.0, lora_r=16
        ),
        "round3_grpo_hardened": analyze_lora_safetensors(
            r3_ckpt / "adapter_model.safetensors", lora_alpha=32.0, lora_r=16
        ),
    }

    total_wall_min = (time.perf_counter() - t_global) / 60.0
    summary_payload = {
        "model": args.model,
        "device": str(device),
        "total_experiment_minutes": round(total_wall_min, 2),
        "contamination_audits": {
            "ruleflow_8gram": contam_ruleflow,
            "general_bench_8gram": contam_general,
        },
        "throughput_and_memory": main_meter.summary(),
        "rounds": {
            "round0_base": {
                "ruleflow": {k: v for k, v in round0_ruleflow.items() if k != "sample_traces"},
                "ruleflow_with_context_artifact": round0_context_artifact,
                "general_eval": round0_general,
            },
            "round1_rft": {
                "ruleflow": {k: v for k, v in round1_ruleflow.items() if k != "sample_traces"},
                "general_eval": round1_general,
                "rft_steps": round1_logs,
            },
            "round2_grpo_naive": {
                "ruleflow": {k: v for k, v in round2_ruleflow.items() if k != "sample_traces"},
                "general_eval": round2_general,
                "grpo_steps": r2_telemetry,
            },
            "round3_grpo_hardened": {
                "ruleflow": {k: v for k, v in round3_ruleflow.items() if k != "sample_traces"},
                "general_eval": round3_general,
                "grpo_steps": r3_telemetry,
            },
        },
        "sample_traces": {
            "round0_base": round0_ruleflow.get("sample_traces", [])[:3],
            "round1_rft": round1_ruleflow.get("sample_traces", [])[:3],
            "round2_grpo_naive": round2_ruleflow.get("sample_traces", [])[:3],
            "round3_grpo_hardened": round3_ruleflow.get("sample_traces", [])[:3],
        },
        "lora_spectra": {
            k: {
                "mean_frob_norm": v["mean_frob_norm"],
                "mean_spectral_norm": v["mean_spectral_norm"],
                "mean_stable_rank": v["mean_stable_rank"],
                "mean_effective_rank": v["mean_effective_rank"],
                "mean_top1_energy_share": v["mean_top1_energy_share"],
                "by_module": v["by_module"],
                "by_layer": v["by_layer"],
            }
            for k, v in lora_spectra.items()
        },
    }
    out_main = results_dir / "main_3round_metrics.json"
    out_main.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\n=== ALL EXPERIMENTS COMPLETE in {total_wall_min:.2f} min -> {out_main} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
