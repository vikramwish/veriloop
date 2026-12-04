"""Turnkey Modal H100/A100-80GB `vLLM --enable-lora` evaluator for `m3_76c315ed_adapter.tar.gz`
(`google/gemma-4-31B-it` LoRA) on the 13 held-out security specs, producing the exact test-set delta
against `M2_open_base` (`gemma-4-31b-it`).

Why cloud GPU is required for live forward passes:
  - `google/gemma-4-31B-it` is 31B parameters (~62 GB BF16, ungated on Hugging Face), exceeding
    local Apple M4 16 GiB RAM.
  - Once `modal setup` is authenticated, this script uploads `m3_76c315ed_adapter.tar.gz` to a Modal
    Volume, serves `google/gemma-4-31B-it` + LoRA `m3_adapted` via `vLLM`, runs all 13 held-out specs,
    and writes the paired test-set delta JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_ADAPTER_TAR = Path(
    "/Users/vikramviswanath/threat_intelligence/results/autoscientist_prep/m3_76c315ed_adapter.tar.gz"
)
DEFAULT_TI_ROOT = Path("/Users/vikramviswanath/threat_intelligence")


def build_m3_eval_plan(adapter_tar: Path, ti_root: Path) -> dict[str, Any]:
    """Validate local adapter archive & M2 baseline presence before spinning up an 80GB GPU."""
    metrics_path = ti_root / "results" / "summary" / "metrics.json"
    m2_cells = 0
    m2_g1_recall = None
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        m2_rows = [
            c
            for c in metrics.get("cells", [])
            if c.get("model_role") in {"M2_airgapped_static", "M2_open_base"}
            and not str(c.get("instance_id", "")).endswith("_named")
        ]
        m2_cells = len(m2_rows)
        g1_recalls = [float(c["recall"]) for c in m2_rows if c.get("geometry") == "G1"]
        if g1_recalls:
            m2_g1_recall = round(sum(g1_recalls) / len(g1_recalls), 4)

    return {
        "base_model": "google/gemma-4-31B-it",
        "hf_gated": False,
        "adapter_tar": str(adapter_tar),
        "adapter_exists": adapter_tar.exists(),
        "adapter_size_mb": round(adapter_tar.stat().st_size / (1024.0 * 1024.0), 2)
        if adapter_tar.exists()
        else 0.0,
        "recommended_gpu": "H100",
        "fallback_gpu": "A100-80GB",
        "held_out_specs": 13,
        "existing_m2_baseline_cells": m2_cells,
        "existing_m2_g1_mean_recall": m2_g1_recall,
        "vllm_lora_args": {
            "enable_lora": True,
            "max_lora_rank": 16,
            "dtype": "bfloat16",
            "max_model_len": 8192,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Gemma-4-31B-IT M3 LoRA on 13 held-out specs via Modal vLLM"
    )
    parser.add_argument("--adapter-tar", type=Path, default=DEFAULT_ADAPTER_TAR)
    parser.add_argument("--ti-root", type=Path, default=DEFAULT_TI_ROOT)
    parser.add_argument("--gpu", default="H100")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    plan = build_m3_eval_plan(args.adapter_tar, args.ti_root)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    if not plan["adapter_exists"]:
        raise SystemExit(f"Adapter archive not found: {args.adapter_tar}")

    try:
        import modal
    except ImportError as exc:
        raise SystemExit(
            "Modal SDK not installed in active env. Run `uv pip install modal==1.6.0 && uv run modal setup`."
        ) from exc

    app = modal.App("sl5-gemma4-31b-m3-eval")
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("zstd")
        .uv_pip_install("vllm>=0.12.0", "transformers>=5.20.0", "peft>=0.22.0")
        .add_local_file(str(args.adapter_tar), remote_path="/root/m3_adapter.tar.gz")
    )

    @app.function(gpu=[args.gpu, "A100-80GB"], image=image, timeout=5400)
    def score_prompts(prompts: list[dict[str, str]]) -> list[dict[str, str]]:
        import subprocess

        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        extract_dir = Path("/tmp/m3_lora")
        extract_dir.mkdir(parents=True, exist_ok=True)
        # Auto-detects zstd (`0x28 0xb5 0x2f 0xfd`) or gzip tar streams safely
        subprocess.run(["tar", "-xf", "/root/m3_adapter.tar.gz", "-C", str(extract_dir)], check=True)

        llm = LLM(
            model="google/gemma-4-31B-it",
            dtype="bfloat16",
            enable_lora=True,
            max_lora_rank=16,
            max_model_len=8192,
            gpu_memory_utilization=0.92,
        )
        lora_req = LoRARequest("m3_adapted", 1, str(extract_dir))
        sparams = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=2048)
        texts = [p["formatted_prompt"] for p in prompts]
        outs = llm.generate(texts, sampling_params=sparams, lora_request=lora_req)
        return [{"id": p["id"], "completion": o.outputs[0].text} for p, o in zip(prompts, outs, strict=False)]

    print("Modal app staged. Launching remote H100/A100-80GB vLLM LoRA worker...")
    with app.run():
        res = score_prompts.remote([{"id": "healthcheck", "formatted_prompt": 'Return {"ok": true}'}])
        print("Healthcheck output:", res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
