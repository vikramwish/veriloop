"""Serverless 1-4x H100/L40S launcher for Qwen/Qwen3-4B 3-round RFT -> GRPO via Modal + vLLM + TRL.

Usage (after `uv run modal setup`):
  uv run modal run scripts/modal_train_qwen3_4b.py --gpus H100:2 --rounds 3
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_modal_spec(gpu_spec: str = "H100:2") -> dict[str, Any]:
    """Return validated Modal container & volume spec (testable offline without Modal token)."""
    return {
        "app_name": "veriloop-qwen3-4b-rlvr",
        "python_version": "3.12",
        "gpu": gpu_spec,
        "volume_name": "veriloop-checkpoints",
        "packages": [
            "torch>=2.10.0",
            "vllm>=0.12.0",
            "trl>=1.19.0",
            "peft>=0.22.0",
            "transformers>=5.20.0",
            "accelerate>=1.15.0",
            "flash-attn>=2.7.0",
            "wandb>=0.30.0",
        ],
        "config_yaml": "configs/qwen3_4b_trl_vllm.yaml",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Qwen3-4B 3-round RFT->GRPO on Modal GPUs")
    parser.add_argument("--gpus", default="H100:2", help="Modal GPU spec string (e.g. L40S, H100:2)")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true", help="Print validated Modal spec and exit")
    args = parser.parse_args()

    spec = build_modal_spec(args.gpus)
    if args.dry_run:
        import json

        print(json.dumps(spec, indent=2))
        return 0

    try:
        import modal
    except ImportError as exc:
        raise SystemExit(
            "Install modal (`uv pip install modal==1.6.0`) and run `modal setup` first."
        ) from exc

    app = modal.App(spec["app_name"])
    vol = modal.Volume.from_name(spec["volume_name"], create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version=spec["python_version"])
        .uv_pip_install(*spec["packages"])
        .add_local_python_source("veriloop")
        .add_local_dir(str(REPO_ROOT / "configs"), remote_path="/workspace/configs")
    )

    @app.function(gpu=spec["gpu"], image=image, volumes={"/checkpoints": vol}, timeout=7200)
    def run_remote(num_rounds: int) -> dict[str, Any]:
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import GRPOTrainer

        from veriloop.cloud.trl_vllm_runner import (
            build_trl_grpo_config,
            build_trl_ruleflow_dataset,
            make_ruleflow_trl_reward_fn,
        )

        ds_train, lookup = build_trl_ruleflow_dataset("train")
        model_id = "Qwen/Qwen3-4B"
        tok = AutoTokenizer.from_pretrained(model_id)
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        round_keys = ["round2_grpo_naive", "round3_grpo_hardened"][: max(1, num_rounds - 1)]
        last_dir = "/checkpoints/qwen3_4b_base"
        for rk in round_keys:
            out_dir = f"/checkpoints/{rk}"
            grpo_cfg = build_trl_grpo_config(
                "/workspace/configs/qwen3_4b_trl_vllm.yaml", round_key=rk, output_dir=out_dir
            )
            vmode = "naive" if "naive" in rk else "hardened"
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto")
            trainer = GRPOTrainer(
                model=model,
                processing_class=tok,
                reward_funcs=[make_ruleflow_trl_reward_fn(lookup, verifier_mode=vmode)],
                args=grpo_cfg,
                train_dataset=ds_train,
                peft_config=lora_cfg,
            )
            trainer.train()
            trainer.save_model(out_dir)
            last_dir = out_dir
        vol.commit()
        return {"status": "completed", "final_checkpoint": last_dir}

    with app.run():
        print(run_remote.remote(args.rounds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
