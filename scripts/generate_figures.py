"""Generate publication-grade vector PDF + 300-DPI PNG figures & workbench JSON bundle
from measured VeriLoop 3-round RLVR, 3x2 Ablation, and M3 Gemma-4-31B-IT Forensics runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]

# Editorial Oscilloscope / Swiss Lab Monograph palette (matches DESIGN.md)
PALETTE = {
    "bg": "#FDFBF7",
    "ink": "#15181B",
    "muted": "#4E565E",
    "grid": "#E2DDD2",
    "vermilion": "#C83E2B",
    "teal": "#0E6E5C",
    "cobalt": "#1F4E8C",
    "amber": "#B36B00",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": "#B8B0A2",
            "axes.labelcolor": PALETTE["ink"],
            "text.color": PALETTE["ink"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
        }
    )


def plot_fig1_grpo_dynamics(main_data: dict[str, Any], out_dir: Path) -> None:
    """4-panel W&B training telemetry across Round 2 (Naive GRPO) vs Round 3 (Hardened Dr.GRPO + Replay)."""
    _apply_style()
    r2 = main_data["rounds"]["round2_grpo_naive"]["grpo_steps"]
    r3 = main_data["rounds"]["round3_grpo_hardened"]["grpo_steps"]

    n2 = len(r2)
    x2 = np.arange(1, n2 + 1)
    x3 = np.arange(n2 + 1, n2 + len(r3) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.6), sharex=True)
    panels = [
        (axes[0, 0], "reward_mean", "Verifier Reward & CF Acc", True),
        (axes[0, 1], "kl_k3", "Schulman $k_3$ KL Divergence", False),
        (axes[1, 0], "token_entropy", "Token Entropy $\\mathcal{H}(\\pi_\\theta)$ (nats)", False),
        (axes[1, 1], "response_len_mean", "Mean Completion Length (tokens)", False),
    ]

    for ax, key, title, show_cf in panels:
        ax.axvline(n2 + 0.5, color=PALETTE["ink"], linestyle=":", linewidth=1.2, alpha=0.75)
        ax.plot(
            x2,
            [s[key] for s in r2],
            color=PALETTE["vermilion"],
            marker="o",
            markersize=3.8,
            linewidth=1.8,
            label="R2: Naive-Verifier GRPO",
        )
        ax.plot(
            x3,
            [s[key] for s in r3],
            color=PALETTE["teal"],
            marker="s",
            markersize=3.8,
            linewidth=1.8,
            label="R3: Hardened Dr.GRPO + 20% Replay",
        )
        if show_cf:
            ax.plot(
                np.concatenate([x2, x3]),
                [s["counterfactual_acc"] for s in r2] + [s["counterfactual_acc"] for s in r3],
                color=PALETTE["cobalt"],
                linestyle="--",
                linewidth=1.5,
                label="Counterfactual Probe Acc",
            )
        ax.set_title(title)
        ax.grid(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[1, 0].set_xlabel("Online RL Step (R2 -> R3 Boundary Dotted)")
    axes[1, 1].set_xlabel("Online RL Step (R2 -> R3 Boundary Dotted)")
    axes[0, 0].legend(loc="lower right", frameon=True, fontsize=8.3)
    fig.suptitle(
        "VeriLoop Online GRPO Dynamics: Reward-Hacking Divergence (R2) vs. Counterfactual Recovery (R3)",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_grpo_dynamics.pdf", dpi=300)
    fig.savefig(out_dir / "fig1_grpo_dynamics.png", dpi=300)
    plt.close(fig)


def plot_fig2_rounds_and_ablations(
    main_data: dict[str, Any], abl_data: dict[str, Any], out_dir: Path
) -> None:
    """Left: Round 0->3 Naive vs Hardened pass@1/pass@8 + General Eval. Right: 3x2 Mixture x Replay Pareto."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6))

    rounds_order = [
        ("R0 Base", main_data["rounds"]["round0_base"]),
        ("R1 RFT\n(Dedup+20%)", main_data["rounds"]["round1_rft"]),
        ("R2 GRPO\n(Naive)", main_data["rounds"]["round2_grpo_naive"]),
        ("R3 Dr.GRPO\n(Hardened+20%)", main_data["rounds"]["round3_grpo_hardened"]),
    ]
    x = np.arange(len(rounds_order))
    w = 0.25
    naive_p1 = [r[1]["ruleflow"]["naive_pass_at_k"]["pass@1"] for r in rounds_order]
    hard_p1 = [r[1]["ruleflow"]["hardened_pass_at_k"]["pass@1"] for r in rounds_order]
    gen_acc = [r[1]["general_eval"]["overall_acc"] for r in rounds_order]

    ax1.bar(x - w, naive_p1, width=w, color=PALETTE["amber"], label="Naive Verifier pass@1")
    ax1.bar(x, hard_p1, width=w, color=PALETTE["teal"], label="Hardened CF pass@1")
    ax1.bar(x + w, gen_acc, width=w, color=PALETTE["cobalt"], label="General Eval (36-item)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in rounds_order], fontsize=8.8)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Accuracy / Pass Rate")
    ax1.set_title("A. Held-Out Progression & Reward-Hacking Gap")
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True)
    ax1.grid(True, axis="y")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: 3x2 Mixture x Replay scatter
    color_map = {
        "raw": PALETTE["vermilion"],
        "verifier_filtered": PALETTE["amber"],
        "verifier_dedup": PALETTE["teal"],
    }
    marker_map = {0.0: "o", 0.2: "D"}
    for arm in abl_data["arms"]:
        fm = arm["filter_mode"]
        rr = float(arm["replay_ratio"])
        tx = arm["general_eval"]["overall_acc"]
        ty = arm["ruleflow_eval"]["hardened_pass_at_k"]["pass@1"]
        lbl = f"{fm} ({int(rr * 100)}% replay)"
        ax2.scatter(
            tx,
            ty,
            s=105,
            color=color_map[fm],
            marker=marker_map[rr],
            edgecolors=PALETTE["ink"],
            linewidths=0.9,
            label=lbl,
            zorder=4,
        )
    ax2.axvline(
        abl_data["base_general"]["overall_acc"],
        color=PALETTE["cobalt"],
        linestyle=":",
        linewidth=1.2,
        label="Base General Eval",
    )
    ax2.set_xlabel("Held-Out General Capability Retention (Math + Code + MMLU)")
    ax2.set_ylabel("Held-Out Hardened Target pass@1")
    ax2.set_title("B. 3x2 Data-Mixture & General Replay Trade-off")
    ax2.legend(loc="best", fontsize=7.6, frameon=True)
    ax2.grid(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_ablations_and_forgetting.pdf", dpi=300)
    fig.savefig(out_dir / "fig2_ablations_and_forgetting.png", dpi=300)
    plt.close(fig)


def plot_fig3_lora_spectra(main_data: dict[str, Any], m3_data: dict[str, Any], out_dir: Path) -> None:
    """Weight-level QR-SVD forensics: Qwen2.5 RLVR rounds vs Gemma-4-31B-IT (`m3_76c315ed`) layerwise stable rank."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    x = np.arange(len(mods))
    w = 0.25
    for idx, (rkey, lbl, col) in enumerate(
        [
            ("round1_rft", "Qwen R1 (RFT)", PALETTE["cobalt"]),
            ("round2_grpo_naive", "Qwen R2 (Naive GRPO)", PALETTE["vermilion"]),
            ("round3_grpo_hardened", "Qwen R3 (Hardened)", PALETTE["teal"]),
        ]
    ):
        bym = main_data["lora_spectra"][rkey]["by_module"]
        vals = [bym[m]["mean_stable_rank"] for m in mods]
        ax1.bar(x + (idx - 1) * w, vals, width=w, color=col, label=lbl)

    ax1.set_xticks(x)
    ax1.set_xticklabels([m.replace("_proj", "") for m in mods])
    ax1.set_ylabel("Stable Rank $\\|\\Delta W\\|_F^2 / \\|\\Delta W\\|_2^2$ ($r=16$)")
    ax1.set_title("A. Qwen2.5 LoRA Module Stable Rank (R1 -> R3)")
    ax1.legend(fontsize=8.2, frameon=True)
    ax1.grid(True, axis="y")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    m3_layers = m3_data["forensics"]["spectrum"]["by_layer"]
    lx = [row["layer"] for row in m3_layers]
    lsr = [row["mean_stable_rank"] for row in m3_layers]
    lfn = [row["mean_frob_norm"] for row in m3_layers]

    ax2.plot(lx, lsr, color=PALETTE["vermilion"], linewidth=1.8, label="Stable Rank (mean 1.80 / 16)")
    ax2.set_xlabel("Gemma-4-31B-IT Transformer Layer Index")
    ax2.set_ylabel("Mean Layer Stable Rank", color=PALETTE["vermilion"])
    ax2_twin = ax2.twinx()
    ax2_twin.plot(
        lx,
        lfn,
        color=PALETTE["cobalt"],
        linestyle="--",
        linewidth=1.4,
        label="Frobenius Norm $\\|\\Delta W\\|_F$",
    )
    ax2_twin.set_ylabel("Mean $\\|\\Delta W\\|_F$", color=PALETTE["cobalt"])
    ax2.set_title("B. Gemma-4-31B-IT (`m3_76c315ed`) Rank Concentration")
    ax2.grid(True)
    ax2.spines["top"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_lora_svd_forensics.pdf", dpi=300)
    fig.savefig(out_dir / "fig3_lora_svd_forensics.png", dpi=300)
    plt.close(fig)


def main() -> int:
    res_dir = REPO_ROOT / "results"
    main_data = json.loads((res_dir / "main_3round_metrics.json").read_text(encoding="utf-8"))
    abl_data = json.loads((res_dir / "ablation_3x2_metrics.json").read_text(encoding="utf-8"))
    m3_data = json.loads((res_dir / "m3_gemma4_31b_forensics.json").read_text(encoding="utf-8"))

    for fig_dir in (REPO_ROOT / "paper" / "figures", REPO_ROOT / "docs" / "figures"):
        fig_dir.mkdir(parents=True, exist_ok=True)
        plot_fig1_grpo_dynamics(main_data, fig_dir)
        plot_fig2_rounds_and_ablations(main_data, abl_data, fig_dir)
        plot_fig3_lora_spectra(main_data, m3_data, fig_dir)

    wb_data_dir = REPO_ROOT / "docs" / "data"
    wb_data_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "main": main_data,
        "ablations": abl_data,
        "m3_forensics": m3_data,
    }
    (wb_data_dir / "telemetry.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print("Generated Figures 1-3 (PDF + PNG) and docs/data/telemetry.json!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
