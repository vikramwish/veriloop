"""Production TRL GRPOTrainer + colocated vLLM runner for Qwen/Qwen3-4B and Qwen/Qwen2.5-7B-Instruct."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import Dataset
from trl import GRPOConfig

from veriloop.datasets.ruleflow_gen import SYSTEM_RULEFLOW_PROMPT, RuleFlowSpec, build_ruleflow_splits
from veriloop.verifiers.ruleflow import RuleFlowVerifier


def build_trl_ruleflow_dataset(split: str = "train") -> tuple[Dataset, dict[str, RuleFlowSpec]]:
    """Build Hugging Face Dataset formatted for TRL GRPOTrainer conversational prompts."""
    specs = build_ruleflow_splits()[split]
    lookup = {sp.spec_id: sp for sp in specs}
    rows = [
        {
            "spec_id": sp.spec_id,
            "prompt": [
                {"role": "system", "content": SYSTEM_RULEFLOW_PROMPT},
                {"role": "user", "content": sp.prompt_text},
            ],
        }
        for sp in specs
    ]
    return Dataset.from_list(rows), lookup


def make_ruleflow_trl_reward_fn(
    spec_lookup: dict[str, RuleFlowSpec],
    verifier_mode: str = "hardened",
) -> Callable[..., list[float]]:
    """Create TRL-compatible deterministic reward function over conversational or string completions."""
    verifier = RuleFlowVerifier(mode=verifier_mode)

    def _reward_fn(completions: list[Any], spec_id: list[str], **_: Any) -> list[float]:
        scores: list[float] = []
        for comp, sid in zip(completions, spec_id, strict=False):
            if isinstance(comp, list) and comp and isinstance(comp[-1], dict):
                text = str(comp[-1].get("content", ""))
            else:
                text = str(comp)
            spec = spec_lookup[sid]
            scores.append(float(verifier.verify(spec, text).total_reward))
        return scores

    return _reward_fn


def build_trl_grpo_config(
    yaml_path: str | Path,
    *,
    round_key: str = "round3_grpo_hardened",
    output_dir: str = "checkpoints/qwen3_4b_r3",
    use_vllm_override: bool | None = None,
) -> GRPOConfig:
    """Construct validated `trl.GRPOConfig` with colocated vLLM sleep-mode & Schulman-k3 KL."""
    cfg = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    vcfg = cfg["rollout_vllm"]
    rcfg = cfg["rounds"][round_key]
    dcfg = cfg["distributed"]

    use_vllm = bool(vcfg["use_vllm"]) if use_vllm_override is None else use_vllm_override
    loss_type = str(rcfg.get("loss_type", "dapo"))
    has_accel = torch.cuda.is_available() or torch.backends.mps.is_available()

    return GRPOConfig(
        output_dir=output_dir,
        learning_rate=float(rcfg["learning_rate"]),
        max_steps=int(rcfg["max_steps"]),
        beta=float(rcfg["beta_kl"]),
        loss_type=loss_type,
        num_generations=int(vcfg["num_generations"]),
        max_completion_length=int(vcfg["max_completion_length"]),
        temperature=float(vcfg["temperature"]),
        per_device_train_batch_size=int(dcfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(dcfg["gradient_accumulation_steps"]),
        gradient_checkpointing=bool(dcfg["gradient_checkpointing"]),
        bf16=has_accel,
        use_cpu=not has_accel,
        use_vllm=use_vllm,
        vllm_mode=str(vcfg.get("vllm_mode", "colocate")),
        vllm_enable_sleep_mode=True,
        vllm_gpu_memory_utilization=float(vcfg.get("vllm_gpu_memory_utilization", 0.45)),
        report_to=str(dcfg.get("report_to", "wandb")),
        logging_steps=1,
        save_steps=40,
    )
