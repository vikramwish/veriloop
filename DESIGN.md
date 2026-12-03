# DESIGN.md — VeriLoop Aesthetic & Interface Specification

## Committed Direction: **Editorial Oscilloscope / Swiss Lab Monograph**
- **Mood:** Precision instrumentation manual meets empirical ML monograph (inspired by Bell System Technical Journal plots, Distill.pub interactive marginals, and Tektronix logic-analyzer readouts).
- **Explicitly Rejected:** Inter-on-white SaaS templates, purple-to-blue gradients, glassmorphism cards, emoji section headers, and stock marketing hero copy.

## Typography
- **Display & Section Headings:** `Newsreader` / `Fraunces` (optical-size editorial serif, tight tracking `-0.02em`, crisp tabular numerals in headers).
- **Body & Analytical Prose:** `IBM Plex Sans` (`400`, `500`, `600`; high x-height, engineered legibility at `15px`–`16px` with `1.62` line height).
- **Telemetry, Equations, IR Diffs & CLI:** `JetBrains Mono` (`400`, `600`; `font-variant-numeric: tabular-nums` enforced across all tables, badges, and axes).

## Palette (WCAG AA+ Verified `>= 4.8:1` Contrast)
- **Dominant Surface (`--bg-paper`):** `#F5F2EB` (warm archival vellum, zero glare)
- **Elevated Instrument Panel (`--bg-panel`):** `#FDFBF7` with `1px solid #D8D2C5` Hairline Rule
- **Oscilloscope Trace Well (`--bg-trace`):** `#121619` (deep carbon ink reserved strictly for live multi-channel W&B waveform canvas and terminal diff inspector)
- **Primary Ink (`--ink-primary`):** `#15181B` (`14.6:1` on `--bg-paper`)
- **Muted Ink (`--ink-muted`):** `#4E565E` (`6.7:1` on `--bg-paper`)
- **Sharp Accent — Signal Vermilion (`--accent-vermilion`):** `#C83E2B` (Round 2 loophole alert / counterfactual delta)
- **Semantic — Phosphor Teal (`--sem-verified`):** `#0E6E5C` (Round 3 hardened pass@k / verified reward)
- **Semantic — Cobalt Reference (`--sem-kl`):** `#1F4E8C` (KL divergence $k_3$ & replay retention)
- **Semantic — Amber Entropy (`--sem-entropy`):** `#B36B00` (Shannon token entropy & stable rank)

## Layout & Motion
- Asymmetric 12-column technical grid (`max-width: 1320px`): left rail holds provenance metadata, hardware counters, and interactive round/ablation selectors; main 8-column bay renders synchronized SVG/Canvas telemetry traces, ablation heatmaps, counterfactual RuleIR diffs, and the 1,350-word failure analysis.
- Responsive collapse at `<= 900px` and `390px` mobile width: tab-bar and trace selectors become full-width segmented controls with horizontal-scroll-free data cards.
- Motion: subtle `160ms` cubic-bezier trace crossfades on round/metric switching; fully disabled under `@media (prefers-reduced-motion: reduce)`.
