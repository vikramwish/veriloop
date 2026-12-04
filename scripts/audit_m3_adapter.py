"""Run direct QR-SVD weight-spectrum & training-curve forensics on the downloaded
Gemma-4-31B-IT LoRA adapter (`m3_76c315ed_adapter.tar.gz`) and build the 13-spec cloud eval manifest."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eval_gemma4_31b_m3_modal import DEFAULT_ADAPTER_TAR, DEFAULT_TI_ROOT, build_m3_eval_plan  # noqa: E402

from veriloop.eval.lora_forensics import analyze_lora_tarball  # noqa: E402


def main() -> int:
    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "m3_gemma4_31b_forensics.json"

    if not DEFAULT_ADAPTER_TAR.exists():
        raise SystemExit(f"M3 adapter tarball missing at {DEFAULT_ADAPTER_TAR}")

    print(
        f"[M3 Audit] Inspecting {DEFAULT_ADAPTER_TAR} ({DEFAULT_ADAPTER_TAR.stat().st_size / 1e6:.1f} MB)..."
    )
    forensics = analyze_lora_tarball(DEFAULT_ADAPTER_TAR)
    eval_plan = build_m3_eval_plan(DEFAULT_ADAPTER_TAR, DEFAULT_TI_ROOT)

    # Also summarize M1 vs M2 held-out 13-spec baseline from threat_intelligence if present
    ti_metrics_path = DEFAULT_TI_ROOT / "results" / "summary" / "metrics.json"
    heldout_baseline: dict[str, object] = {}
    if ti_metrics_path.exists():
        ti_m = json.loads(ti_metrics_path.read_text(encoding="utf-8"))
        cells = ti_m.get("cells", [])
        for role in ("M1_frontier", "M2_airgapped_static"):
            for geom in ("G1", "G2", "G3"):
                sub = [
                    c
                    for c in cells
                    if c.get("model_role") == role
                    and c.get("geometry") == geom
                    and not str(c.get("instance_id", "")).endswith("_named")
                ]
                if sub:
                    heldout_baseline[f"{role}_{geom}"] = {
                        "n_specs": len(sub),
                        "mean_verified_recall": round(sum(float(x["recall"]) for x in sub) / len(sub), 4),
                        "mean_raw_recall": round(sum(float(x["raw_recall"]) for x in sub) / len(sub), 4),
                    }

    payload = {
        "forensics": forensics,
        "heldout_13spec_eval_plan": eval_plan,
        "existing_13spec_m1_m2_baseline": heldout_baseline,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    spec = forensics["spectrum"]
    print(
        f"[M3 Audit] Done -> {out_path}\n"
        f"  Base model       : {forensics['base_model']}\n"
        f"  LoRA pairs       : {spec['pair_count']} ({spec['trainable_lora_params']:,} trainable params)\n"
        f"  Mean ||dW||_F    : {spec['mean_frob_norm']:.5f}\n"
        f"  Mean stable rank : {spec['mean_stable_rank']:.3f} / {spec['lora_r']}\n"
        f"  Train loss       : {forensics['train_loss_start']} -> {forensics['train_loss_end']} ({forensics['train_loss_points']} steps)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
