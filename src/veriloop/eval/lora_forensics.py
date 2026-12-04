"""O(r^2(d + k)) QR-accelerated LoRA Delta-W SVD & stable-rank forensics (supports 31B adapters in <2s)."""

from __future__ import annotations

import json
import re
import subprocess
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import safetensors.torch
import torch

LAYER_RE = re.compile(r"layers\.(\d+)\.")
MODULE_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def qr_singular_values(lora_b: torch.Tensor, lora_a: torch.Tensor, scaling: float = 1.0) -> torch.Tensor:
    """Compute exact non-zero singular values of `scaling * (lora_b @ lora_a)` without materializing d x k.

    With lora_b in R^(d x r) and lora_a in R^(r x k) (r << min(d, k)):
      lora_b = Q_B R_B,  lora_a^T = Q_A R_A  =>  svdvals(B A) = svdvals(R_B @ R_A^T) in R^(r x r).
    """
    b_f32 = lora_b.detach().to(device="cpu", dtype=torch.float32)
    a_f32 = lora_a.detach().to(device="cpu", dtype=torch.float32)
    _, r_b = torch.linalg.qr(b_f32, mode="reduced")
    _, r_a = torch.linalg.qr(a_f32.T, mode="reduced")
    core = scaling * (r_b @ r_a.T)
    return torch.linalg.svdvals(core)


def _effective_rank_entropy(svals: np.ndarray) -> float:
    """Roy & Vetterli (2007) spectral-entropy effective rank exp(H(p)), p_i = sigma_i / sum(sigma)."""
    total = float(np.sum(svals))
    if total <= 1e-12:
        return 0.0
    p = svals / total
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def analyze_lora_safetensors(
    safetensors_path: Path | str,
    lora_alpha: float = 32.0,
    lora_r: int = 16,
) -> dict[str, Any]:
    """Analyze every (lora_A, lora_B) pair in a PEFT safetensors file."""
    st_path = Path(safetensors_path)
    tensors = safetensors.torch.load_file(str(st_path), device="cpu")
    scaling = float(lora_alpha) / max(1, int(lora_r))

    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    for key, val in tensors.items():
        if ".lora_A." in key:
            prefix = key.split(".lora_A.")[0]
            a_map[prefix] = val
        elif ".lora_B." in key:
            prefix = key.split(".lora_B.")[0]
            b_map[prefix] = val

    common = sorted(set(a_map) & set(b_map))
    per_module: dict[str, list[dict[str, float]]] = defaultdict(list)
    per_layer: dict[int, list[dict[str, float]]] = defaultdict(list)
    all_frob: list[float] = []
    all_spec: list[float] = []
    all_srank: list[float] = []
    all_erank: list[float] = []
    all_top1_share: list[float] = []
    total_params = sum(int(t.numel()) for t in tensors.values())

    for prefix in common:
        svals_t = qr_singular_values(b_map[prefix], a_map[prefix], scaling=scaling)
        svals = svals_t.numpy()
        sq = svals**2
        frob_sq = float(np.sum(sq))
        frob = float(np.sqrt(max(0.0, frob_sq)))
        spec = float(svals[0]) if len(svals) > 0 else 0.0
        stable_rank = (frob_sq / (spec**2)) if spec > 1e-12 else 0.0
        eff_rank = _effective_rank_entropy(svals)
        top1_energy = (float(sq[0]) / frob_sq) if frob_sq > 1e-12 and len(sq) > 0 else 0.0

        rec = {
            "frob_norm": frob,
            "spectral_norm": spec,
            "stable_rank": stable_rank,
            "effective_rank": eff_rank,
            "top1_energy_share": top1_energy,
        }
        all_frob.append(frob)
        all_spec.append(spec)
        all_srank.append(stable_rank)
        all_erank.append(eff_rank)
        all_top1_share.append(top1_energy)

        for mname in MODULE_NAMES:
            if prefix.endswith(mname) or f".{mname}" in prefix:
                per_module[mname].append(rec)
                break
        lmatch = LAYER_RE.search(prefix)
        if lmatch:
            per_layer[int(lmatch.group(1))].append(rec)

    mod_summary = {
        m: {
            "count": len(rows),
            "mean_frob_norm": round(float(np.mean([r["frob_norm"] for r in rows])), 5),
            "mean_spectral_norm": round(float(np.mean([r["spectral_norm"] for r in rows])), 5),
            "mean_stable_rank": round(float(np.mean([r["stable_rank"] for r in rows])), 4),
            "mean_effective_rank": round(float(np.mean([r["effective_rank"] for r in rows])), 4),
            "mean_top1_energy_share": round(float(np.mean([r["top1_energy_share"] for r in rows])), 4),
        }
        for m, rows in sorted(per_module.items())
    }

    layer_curve = [
        {
            "layer": lidx,
            "mean_frob_norm": round(float(np.mean([r["frob_norm"] for r in rows])), 5),
            "mean_stable_rank": round(float(np.mean([r["stable_rank"] for r in rows])), 4),
            "mean_effective_rank": round(float(np.mean([r["effective_rank"] for r in rows])), 4),
            "mean_top1_energy_share": round(float(np.mean([r["top1_energy_share"] for r in rows])), 4),
        }
        for lidx, rows in sorted(per_layer.items())
    ]

    return {
        "pair_count": len(common),
        "trainable_lora_params": total_params,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "scaling": scaling,
        "mean_frob_norm": round(float(np.mean(all_frob)) if all_frob else 0.0, 5),
        "mean_spectral_norm": round(float(np.mean(all_spec)) if all_spec else 0.0, 5),
        "mean_stable_rank": round(float(np.mean(all_srank)) if all_srank else 0.0, 4),
        "mean_effective_rank": round(float(np.mean(all_erank)) if all_erank else 0.0, 4),
        "mean_top1_energy_share": round(float(np.mean(all_top1_share)) if all_top1_share else 0.0, 4),
        "by_module": mod_summary,
        "by_layer": layer_curve,
    }


def analyze_lora_tarball(tar_gz_path: Path | str) -> dict[str, Any]:
    """Extract metadata, trainer_state.json trajectory, and full LoRA SVD spectrum from a .tar.gz archive."""
    tar_path = Path(tar_gz_path)
    with tempfile.TemporaryDirectory(prefix="veriloop_m3_audit_") as tmpdir:
        tmp = Path(tmpdir)
        # Note: Adaption AutoScientist downloads emit Zstandard (`0x28 0xB5 0x2F 0xFD`) tar streams
        # even when saved with a `.tar.gz` suffix. Try Python tarfile first, then system `tar -xf` (libarchive/zstd).
        try:
            with tarfile.open(tar_path, "r:*") as tf:
                tf.extractall(path=tmp, filter="data")
        except tarfile.ReadError:
            subprocess.run(["tar", "-xf", str(tar_path), "-C", str(tmp)], check=True)

        cfg_files = list(tmp.rglob("adapter_config.json"))
        st_files = list(tmp.rglob("adapter_model.safetensors"))
        ts_files = list(tmp.rglob("trainer_state.json"))
        if not cfg_files or not st_files:
            raise FileNotFoundError(f"Missing adapter_config.json or adapter_model.safetensors in {tar_path}")

        adapter_cfg = json.loads(cfg_files[0].read_text(encoding="utf-8"))
        spec_report = analyze_lora_safetensors(
            st_files[0],
            lora_alpha=float(adapter_cfg.get("lora_alpha", 32.0)),
            lora_r=int(adapter_cfg.get("r", 16)),
        )

        trainer_curve: list[dict[str, Any]] = []
        eval_curve: list[dict[str, Any]] = []
        trainer_meta: dict[str, Any] = {}
        if ts_files:
            ts = json.loads(ts_files[0].read_text(encoding="utf-8"))
            trainer_meta = {
                "global_step": ts.get("global_step"),
                "epoch": ts.get("epoch"),
                "eval_steps": ts.get("eval_steps"),
            }
            for entry in ts.get("log_history", []):
                if "loss" in entry:
                    trainer_curve.append(
                        {
                            "step": entry.get("step"),
                            "epoch": round(float(entry.get("epoch", 0.0)), 4),
                            "loss": round(float(entry["loss"]), 5),
                            "grad_norm": round(float(entry.get("grad_norm", 0.0)), 4),
                            "lr": float(entry.get("learning_rate", 0.0)),
                        }
                    )
                if "eval_loss" in entry:
                    eval_curve.append(
                        {
                            "step": entry.get("step"),
                            "epoch": round(float(entry.get("epoch", 0.0)), 4),
                            "eval_loss": round(float(entry["eval_loss"]), 5),
                        }
                    )

        return {
            "archive_name": tar_path.name,
            "archive_size_mb": round(tar_path.stat().st_size / (1024.0 * 1024.0), 2),
            "base_model": adapter_cfg.get("base_model_name_or_path"),
            "adapter_config": {
                "peft_type": adapter_cfg.get("peft_type"),
                "r": adapter_cfg.get("r"),
                "lora_alpha": adapter_cfg.get("lora_alpha"),
                "lora_dropout": adapter_cfg.get("lora_dropout"),
                "target_modules": sorted(adapter_cfg.get("target_modules", [])),
            },
            "trainer_meta": trainer_meta,
            "train_loss_points": len(trainer_curve),
            "train_loss_start": trainer_curve[0]["loss"] if trainer_curve else None,
            "train_loss_end": trainer_curve[-1]["loss"] if trainer_curve else None,
            "eval_curve": eval_curve,
            "train_curve_subsampled": trainer_curve[:: max(1, len(trainer_curve) // 60)],
            "spectrum": spec_report,
        }
