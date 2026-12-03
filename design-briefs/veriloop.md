# Claude Design brief: VeriLoop (`veriloop`)

**Repo to import:** https://github.com/vikramwish/veriloop  (Import, then GitHub, in Claude Design)
**What it is:** Interactive empirical post-training workbench for a 3-round RFT -> GRPO loop with deterministic verifiers, synthetic mixture/replay ablations, LoRA spectral forensics, and reward-hacking trace inspection.
**Who it's for:** Frontier AI lab post-training engineers and hiring reviewers who need proof in the first 10 seconds that the author built, instrumented, debugged, and ablated an end-to-end RLVR training loop on real model weights.

## Aesthetic direction
- Direction: "Editorial Oscilloscope / Swiss Lab Monograph: warm vellum `#F5F2EB`, carbon trace wells `#121619`, signal vermilion `#C83E2B`, phosphor teal `#0E6E5C`"
- References: Distill.pub articles, Bell Labs Technical Reports, Tektronix signal telemetry panels
- Type: `Fraunces` / `Newsreader` display serif + `IBM Plex Sans` body + `JetBrains Mono` tabular telemetry
- Avoid: generic SaaS look, purple gradients, stock 3D blobs, emoji icons

## Screens and states
1. **Executive Telemetry & 3-Round Trajectory (`Overview`):** Synchronized 4-channel W&B waveform inspector (Reward, Schulman-$k_3$ KL, Response Length, Token Entropy + Zero-Std Group Rate), Round 0->3 `pass@1`/`pass@k` comparison (`Naive` vs `Counterfactual-Hardened`), and Throughput/VRAM profiler table.
2. **Mixture & Replay Ablation Matrix (`Ablations`):** Interactive $3 \times 2$ selector (`raw` vs `verifier_filtered` vs `verifier_dedup` $\times$ `0%` vs `20%` general replay) showing target gain vs. forgetting across Math, Sandboxed Code, and STEM Knowledge slices.
3. **Loophole & Counterfactual Inspector (`Forensics`):** Side-by-side diff of Round 2's reward-hacked `RuleIR` (which achieves high visible reward via vacuous `review: true` escalation / boundary shortcutting) vs. Round 3's hardened `RuleIR`, plus layerwise LoRA $\Delta W$ stable-rank spectra for both Qwen RLVR rounds and `Gemma-4-31B-IT` (`m3_76c315ed`).
4. **Failure Analysis Monograph (`Post-Mortem`):** Full 1,350-word technical writeup with inline equations, citations, and links to `paper/main.pdf` and Hugging Face model/dataset cards.
For every screen, also show: empty, loading, error, and mobile (390px).

## Components (use these names)
- `<TelemetryHeader>`, `<WaveformInspector>`, `<PassAtKComparison>`, `<AblationMatrixGrid>`, `<CounterfactualDiffViewer>`, `<LoraSpectrumChart>`, `<ThroughputTable>`, `<PostMortemReader>`

## Content
Use real copy and measured JSON telemetry from `results/` and `docs/POST_MORTEM_RLVR.md`. No lorem ipsum.

## Deliverables
- Interactive prototype of all screens
- Design tokens (colour, type scale, spacing, radii)
- Before handoff: show the edge cases and responsive layouts
- Export: "Send to local coding agent" (I'll paste the prompt into Antigravity)
