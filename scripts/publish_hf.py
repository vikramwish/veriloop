"""Publish trained VeriLoop LoRA/GRPO checkpoints, M3 Gemma-4-31B-IT adapter, and contamination-audited
datasets to Hugging Face Hub (`hf_export/`).

Usage (once `HF_TOKEN` is set or `hf auth login` is completed):
  uv run python scripts/publish_hf.py --repo-prefix vikramwish/veriloop
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi

from veriloop.contamination import audit_ngram_overlap
from veriloop.datasets.general_bench import build_general_eval_slice, build_general_replay_pool
from veriloop.datasets.ruleflow_gen import build_ruleflow_splits, render_gold_completion

REPO_ROOT = Path(__file__).resolve().parents[1]


def stage_hf_export_bundle(out_dir: Path) -> dict[str, object]:
    """Export JSONL datasets + contamination audit manifest ready for Hugging Face dataset upload."""
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = build_ruleflow_splits()
    for split_name, specs in splits.items():
        path = out_dir / f"ruleflow_{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for sp in specs:
                row = {
                    "spec_id": sp.spec_id,
                    "split": sp.split,
                    "domain": sp.domain,
                    "prompt": sp.prompt_text,
                    "gold_completion": render_gold_completion(sp),
                    "records_visible": sp.records_visible,
                    "records_counterfactual": sp.records_counterfactual,
                }
                fh.write(json.dumps(row) + "\n")

    replay = build_general_replay_pool()
    eval_slice = build_general_eval_slice()
    (out_dir / "general_replay_24.jsonl").write_text(
        "\n".join(json.dumps(r) for r in replay) + "\n", encoding="utf-8"
    )
    (out_dir / "general_eval_36.jsonl").write_text(
        "\n".join(json.dumps(e) for e in eval_slice) + "\n", encoding="utf-8"
    )

    audit = {
        "ruleflow_8gram_audit": audit_ngram_overlap(
            [s.prompt_text for s in splits["train"] + splits["val"]],
            [s.prompt_text for s in splits["test"]],
            n=8,
        ),
        "general_bench_8gram_audit": audit_ngram_overlap(
            [r["prompt"] for r in replay],
            [e["prompt"] for e in eval_slice],
            n=8,
        ),
    }
    (out_dir / "contamination_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage or upload VeriLoop artifacts to Hugging Face Hub")
    parser.add_argument("--repo-prefix", default="vikramwish/veriloop")
    parser.add_argument("--export-dir", type=Path, default=REPO_ROOT / "hf_export" / "data")
    parser.add_argument("--checkpoints-dir", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument(
        "--stage-only", action="store_true", help="Stage JSONLs & audit locally without uploading"
    )
    args = parser.parse_args()

    audit = stage_hf_export_bundle(args.export_dir)
    print(f"Staged Hugging Face dataset bundle in {args.export_dir}")
    print(json.dumps(audit, indent=2))

    if args.stage_only:
        return 0

    token = os.getenv("HF_TOKEN")
    api = HfApi(token=token)
    try:
        who = api.whoami()
        print(f"Authenticated as Hugging Face user: {who.get('name')}")
    except Exception as exc:
        raise SystemExit(
            "Hugging Face token not configured yet. Run `uv run hf auth login` or set `HF_TOKEN`."
        ) from exc

    ds_repo = f"{args.repo_prefix}-ruleflow-bench"
    api.create_repo(repo_id=ds_repo, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path=str(args.export_dir), repo_id=ds_repo, repo_type="dataset")
    print(f"Uploaded dataset -> https://huggingface.co/datasets/{ds_repo}")

    if args.checkpoints_dir.exists():
        for ckpt in sorted(args.checkpoints_dir.iterdir()):
            if ckpt.is_dir() and (ckpt / "adapter_config.json").exists():
                m_repo = f"{args.repo_prefix}-{ckpt.name}"
                api.create_repo(repo_id=m_repo, repo_type="model", exist_ok=True)
                api.upload_folder(folder_path=str(ckpt), repo_id=m_repo, repo_type="model")
                print(f"Uploaded LoRA adapter -> https://huggingface.co/{m_repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
