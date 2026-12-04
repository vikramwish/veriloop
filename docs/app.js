/* VeriLoop Interactive Telemetry Workbench (Vanilla ES2022, zero external runtime dependencies) */
(function () {
  "use strict";

  let STATE = {
    data: null,
    postMortemHtml: "",
    activeTab: "overview",
    activeChannel: "reward_mean",
    activeK: "pass@1",
    ablFilter: "all",
  };

  const CHANNEL_META = {
    reward_mean: { label: "Verifier Reward", unit: "", colorR2: "#E05A47", colorR3: "#2AD1B2", showCF: true },
    kl_k3: { label: "Schulman k3 KL", unit: " nats", colorR2: "#E05A47", colorR3: "#5C9DFF", showCF: false },
    token_entropy: { label: "Token Entropy H(π)", unit: " nats", colorR2: "#F0A43A", colorR3: "#2AD1B2", showCF: false },
    response_len_mean: { label: "Mean Completion Length", unit: " tok", colorR2: "#E05A47", colorR3: "#2AD1B2", showCF: false },
    zero_std_group_frac: { label: "Zero-Std Collapsed Groups", unit: "", colorR2: "#E05A47", colorR3: "#2AD1B2", showCF: false },
  };

  function pct(v) {
    return (Number(v || 0) * 100).toFixed(1) + "%";
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function renderMarkdownBasic(md) {
    const lines = md.split("\n");
    const html = [];
    let inList = false;
    let inCode = false;
    let codeBuf = [];

    for (const raw of lines) {
      if (raw.trim().startsWith("```")) {
        if (!inCode) {
          if (inList) { html.push("</ul>"); inList = false; }
          inCode = true;
          codeBuf = [];
        } else {
          html.push('<pre class="code-box">' + escapeHtml(codeBuf.join("\n")) + "</pre>");
          inCode = false;
        }
        continue;
      }
      if (inCode) {
        codeBuf.push(raw);
        continue;
      }
      const line = raw.trim();
      if (!line) {
        if (inList) { html.push("</ul>"); inList = false; }
        continue;
      }
      if (line.startsWith("# ")) {
        continue; // Top title already shown in header
      } else if (line.startsWith("## ")) {
        if (inList) { html.push("</ul>"); inList = false; }
        html.push("<h2>" + formatInline(line.slice(3)) + "</h2>");
      } else if (line.startsWith("### ")) {
        if (inList) { html.push("</ul>"); inList = false; }
        html.push("<h3>" + formatInline(line.slice(4)) + "</h3>");
      } else if (line.startsWith("- ")) {
        if (!inList) { html.push("<ul>"); inList = true; }
        html.push("<li>" + formatInline(line.slice(2)) + "</li>");
      } else {
        if (inList) { html.push("</ul>"); inList = false; }
        html.push("<p>" + formatInline(line) + "</p>");
      }
    }
    if (inList) html.push("</ul>");
    return html.join("\n");
  }

  function formatInline(text) {
    return escapeHtml(text)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");
  }

  function renderKPIs() {
    const m = STATE.data.main;
    const r0 = m.rounds.round0_base;
    const r2 = m.rounds.round2_grpo_naive;
    const r3 = m.rounds.round3_grpo_hardened;
    const tp = m.throughput_and_memory;

    document.getElementById("kpi-hardened-gain").textContent =
      pct(r0.ruleflow.hardened_pass_at_k["pass@1"]) + " → " + pct(r3.ruleflow.hardened_pass_at_k["pass@1"]);
    document.getElementById("kpi-hardened-sub").textContent =
      "pass@4 reaches " + pct(r3.ruleflow.hardened_pass_at_k["pass@4"]) + " (0% 8-gram overlap)";

    document.getElementById("kpi-loophole-drop").textContent =
      pct(r2.ruleflow.loophole_exploit_rate) + " → " + pct(r3.ruleflow.loophole_exploit_rate);

    document.getElementById("kpi-general-ret").textContent =
      pct(r3.general_eval.overall_acc) + " (vs " + pct(r0.general_eval.overall_acc) + " Base)";
    document.getElementById("kpi-general-sub").textContent =
      "Math " + pct(r3.general_eval.math_acc) + " · Code " + pct(r3.general_eval.code_acc) + " · MMLU " + pct(r3.general_eval.mmlu_acc);

    document.getElementById("kpi-throughput").textContent =
      tp.rollout_tok_per_s.toFixed(0) + " / " + tp.learner_tok_per_s.toFixed(0) + " tok/s";
    document.getElementById("kpi-vram-sub").textContent =
      "Peak " + tp.peak_memory_gb.toFixed(2) + " GiB (" + tp.device + ") · " + tp.accelerator_hours.toFixed(3) + " GPU-h";
  }

  function renderWaveform() {
    const m = STATE.data.main;
    const r2 = m.rounds.round2_grpo_naive.grpo_steps || [];
    const r3 = m.rounds.round3_grpo_hardened.grpo_steps || [];
    const all = r2.map((s, i) => ({ ...s, idx: i + 1, phase: "R2 Naive GRPO" })).concat(
      r3.map((s, i) => ({ ...s, idx: r2.length + i + 1, phase: "R3 Hardened Dr.GRPO" }))
    );
    if (!all.length) return;

    const key = STATE.activeChannel;
    const meta = CHANNEL_META[key];
    const W = 920;
    const H = 250;
    const pad = { l: 54, r: 22, t: 18, b: 34 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const vals = all.map((d) => Number(d[key] || 0));
    if (meta.showCF) {
      all.forEach((d) => vals.push(Number(d.counterfactual_acc || 0)));
    }
    let yMin = Math.min(...vals);
    let yMax = Math.max(...vals);
    if (Math.abs(yMax - yMin) < 1e-5) { yMax += 0.1; yMin = Math.max(0, yMin - 0.1); }
    const ySpan = yMax - yMin;
    yMin = Math.max(0, yMin - 0.06 * ySpan);
    yMax = yMax + 0.08 * ySpan;

    const xOf = (idx) => pad.l + ((idx - 1) / Math.max(1, all.length - 1)) * pw;
    const yOf = (v) => pad.t + ph - ((v - yMin) / (yMax - yMin)) * ph;

    const poly = (rows, field) =>
      rows.map((d) => `${xOf(d.idx).toFixed(1)},${yOf(Number(d[field] || 0)).toFixed(1)}`).join(" ");

    const r2Rows = all.slice(0, r2.length);
    const r3Rows = all.slice(r2.length);
    const splitX = xOf(r2.length + 0.5);

    const yTicks = [0, 0.25, 0.5, 0.75, 1.0].map((f) => yMin + f * (yMax - yMin));
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="250" role="img" aria-label="${meta.label} across GRPO steps">`;
    for (const tv of yTicks) {
      const y = yOf(tv).toFixed(1);
      const lbl = tv >= 10 ? tv.toFixed(0) : tv.toFixed(3);
      svg += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#232C33" stroke-dasharray="3,3" />`;
      svg += `<text x="${pad.l - 8}" y="${Number(y) + 4}" fill="#8FA0AE" font-family="JetBrains Mono, monospace" font-size="10.5" text-anchor="end">${lbl}</text>`;
    }

    svg += `<line x1="${splitX.toFixed(1)}" y1="${pad.t}" x2="${splitX.toFixed(1)}" y2="${H - pad.b}" stroke="#EEF0F2" stroke-dasharray="4,4" stroke-width="1.2" />`;
    svg += `<text x="${(splitX - 8).toFixed(1)}" y="${pad.t + 12}" fill="#E05A47" font-family="JetBrains Mono, monospace" font-size="10" text-anchor="end">R2: Naive Verifier</text>`;
    svg += `<text x="${(splitX + 8).toFixed(1)}" y="${pad.t + 12}" fill="#2AD1B2" font-family="JetBrains Mono, monospace" font-size="10">R3: Hardened + 20% Replay</text>`;

    if (meta.showCF) {
      svg += `<polyline fill="none" stroke="#5C9DFF" stroke-width="1.6" stroke-dasharray="5,3" points="${poly(all, "counterfactual_acc")}" />`;
    }
    svg += `<polyline fill="none" stroke="${meta.colorR2}" stroke-width="2.2" points="${poly(r2Rows, key)}" />`;
    if (r2Rows.length && r3Rows.length) {
      const bridge = [r2Rows[r2Rows.length - 1], r3Rows[0]];
      svg += `<polyline fill="none" stroke="#6E7B85" stroke-width="1.4" stroke-dasharray="2,2" points="${poly(bridge, key)}" />`;
    }
    svg += `<polyline fill="none" stroke="${meta.colorR3}" stroke-width="2.2" points="${poly(r3Rows, key)}" />`;

    for (const d of all) {
      const cx = xOf(d.idx).toFixed(1);
      const cy = yOf(Number(d[key] || 0)).toFixed(1);
      const col = d.idx <= r2.length ? meta.colorR2 : meta.colorR3;
      svg += `<circle class="step-dot" data-idx="${d.idx - 1}" cx="${cx}" cy="${cy}" r="4.2" fill="${col}" stroke="#121619" stroke-width="1.2" style="cursor:pointer" />`;
    }

    svg += `<text x="${W / 2}" y="${H - 6}" fill="#8FA0AE" font-family="JetBrains Mono, monospace" font-size="11" text-anchor="middle">Online RL Step (1..${all.length})</text>`;
    svg += `</svg>`;

    const wrap = document.getElementById("waveform-svg-wrap");
    wrap.innerHTML = svg;

    const readout = document.getElementById("waveform-readout");
    const showStep = (i) => {
      const d = all[i];
      readout.innerHTML =
        `<span><strong>${d.phase} · Step ${d.step}</strong></span>` +
        `<span>Reward: <strong>${d.reward_mean.toFixed(3)}</strong></span>` +
        `<span>CF Probe: <strong>${pct(d.counterfactual_acc)}</strong></span>` +
        `<span>Loophole: <strong>${pct(d.loophole_rate)}</strong></span>` +
        `<span>KL(k3): <strong>${d.kl_k3.toFixed(4)}</strong></span>` +
        `<span>Entropy: <strong>${d.token_entropy.toFixed(3)}</strong></span>` +
        `<span>Len: <strong>${d.response_len_mean.toFixed(0)} tok</strong></span>` +
        `<span>Zero-Std: <strong>${pct(d.zero_std_group_frac)}</strong></span>`;
    };
    showStep(all.length - 1);

    wrap.querySelectorAll(".step-dot").forEach((dot) => {
      dot.addEventListener("mouseenter", () => showStep(Number(dot.dataset.idx)));
      dot.addEventListener("click", () => showStep(Number(dot.dataset.idx)));
    });
  }

  function renderRoundsAndThroughput() {
    const m = STATE.data.main;
    const k = STATE.activeK;
    const r0 = m.rounds.round0_base;
    const r1 = m.rounds.round1_rft;
    const r2 = m.rounds.round2_grpo_naive;
    const r3 = m.rounds.round3_grpo_hardened;

    const rows = [
      {
        name: "Round 0 · Base (Qwen2.5-0.5B-IT)",
        rf: r0.ruleflow,
        gen: r0.general_eval.overall_acc,
        cls: "",
      },
      {
        name: "Round 0 + Context Checklist (+245 tok)",
        rf: r0.ruleflow_with_context_artifact,
        gen: r0.general_eval.overall_acc,
        cls: "",
      },
      {
        name: "Round 1 · RFT (Dedup + 20% Replay)",
        rf: r1.ruleflow,
        gen: r1.general_eval.overall_acc,
        cls: "",
      },
      {
        name: "Round 2 · Online GRPO (Naive Verifier)",
        rf: r2.ruleflow,
        gen: r2.general_eval.overall_acc,
        cls: "highlight-warn",
      },
      {
        name: "Round 3 · Hardened Dr.GRPO + 20% Replay",
        rf: r3.ruleflow,
        gen: r3.general_eval.overall_acc,
        cls: "highlight-good",
      },
    ];

    document.getElementById("rounds-tbody").innerHTML = rows
      .map(
        (r) => `<tr class="${r.cls}">
          <td>${escapeHtml(r.name)}</td>
          <td class="num">${pct(r.rf.naive_pass_at_k[k])}</td>
          <td class="num"><strong>${pct(r.rf.hardened_pass_at_k[k])}</strong></td>
          <td class="num">${pct(r.rf.loophole_exploit_rate)}</td>
          <td class="num">${pct(r.gen)}</td>
          <td class="num">${r.rf.mean_prompt_tokens.toFixed(0)}</td>
        </tr>`
      )
      .join("");

    const tp = m.throughput_and_memory;
    const tpRows = [
      ["Accelerator / Precision", `${tp.device} (bfloat16, Zero-Copy Ref)`, "2× H100 80GB (bf16 + FA2)"],
      ["Rollout Engine Throughput", `${tp.rollout_tok_per_s.toFixed(1)} tok/s`, "vLLM Colocate Sleep (~4,800 tok/s)"],
      ["Learner Update Throughput", `${tp.learner_tok_per_s.toFixed(1)} tok/s`, "TRL / verl FSDP2 (~3,100 tok/s)"],
      ["Deterministic Verifier Latency", `${tp.verifier_ms_per_rollout.toFixed(2)} ms/rollout`, "< 1.0 ms/rollout (CPU worker)"],
      ["Peak Memory Allocated", `${tp.peak_memory_gb.toFixed(2)} GiB / 16.0 GiB`, "36.4 GiB / 80.0 GiB (Qwen3-4B)"],
      ["Measured Compute Budget", `${tp.accelerator_hours.toFixed(4)} M4-GPU-h (${m.total_experiment_minutes.toFixed(1)} min)`, "~0.45 H100-h (3 rounds)"],
    ];
    document.getElementById("throughput-tbody").innerHTML = tpRows
      .map(
        (r) => `<tr><td>${escapeHtml(r[0])}</td><td class="num">${escapeHtml(r[1])}</td><td class="num">${escapeHtml(r[2])}</td></tr>`
      )
      .join("");
  }

  function renderAblations() {
    const abl = STATE.data.ablations;
    const filt = STATE.ablFilter;
    const arms = abl.arms.filter((a) => {
      if (filt === "all") return true;
      return Math.round(a.replay_ratio * 100) === Number(filt);
    });

    document.getElementById("ablation-tbody").innerHTML = arms
      .map((a) => {
        const isBest = a.arm === "verifier_dedup__replay20";
        const d = a.general_delta_vs_base;
        const dStr = (d >= 0 ? "+" : "") + (d * 100).toFixed(1) + "%";
        return `<tr class="${isBest ? "highlight-good" : ""}">
          <td><code>${escapeHtml(a.arm)}</code></td>
          <td class="num">${a.train_rows}</td>
          <td class="num">${pct(a.ruleflow_eval.naive_pass_at_k["pass@1"])}</td>
          <td class="num"><strong>${pct(a.ruleflow_eval.hardened_pass_at_k["pass@1"])}</strong></td>
          <td class="num">${pct(a.ruleflow_eval.hardened_pass_at_k["pass@4"])}</td>
          <td class="num">${pct(a.general_eval.math_acc)}</td>
          <td class="num">${pct(a.general_eval.code_acc)}</td>
          <td class="num">${pct(a.general_eval.mmlu_acc)}</td>
          <td class="num"><span class="pill ${d >= -0.01 ? "ok" : "warn"}">${dStr}</span></td>
        </tr>`;
      })
      .join("");

    // Render SVG scatter of General Eval vs Hardened pass@1
    const W = 780, H = 240, pad = { l: 58, r: 28, t: 20, b: 38 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const xs = abl.arms.map((a) => a.general_eval.overall_acc).concat([abl.base_general.overall_acc]);
    const ys = abl.arms.map((a) => a.ruleflow_eval.hardened_pass_at_k["pass@1"]);
    const xMin = Math.max(0, Math.min(...xs) - 0.06), xMax = Math.min(1.0, Math.max(...xs) + 0.06);
    const yMin = Math.max(0, Math.min(...ys) - 0.08), yMax = Math.min(1.05, Math.max(...ys) + 0.08);
    const xOf = (v) => pad.l + ((v - xMin) / Math.max(0.05, xMax - xMin)) * pw;
    const yOf = (v) => pad.t + ph - ((v - yMin) / Math.max(0.05, yMax - yMin)) * ph;
    const cols = { raw: "#C83E2B", verifier_filtered: "#B36B00", verifier_dedup: "#0E6E5C" };

    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="240" role="img" aria-label="Ablation Pareto chart">`;
    svg += `<rect x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="#F8F5EE" stroke="#D5CEC0" />`;
    const baseX = xOf(abl.base_general.overall_acc).toFixed(1);
    svg += `<line x1="${baseX}" y1="${pad.t}" x2="${baseX}" y2="${H - pad.b}" stroke="#1F4E8C" stroke-dasharray="4,4" stroke-width="1.4" />`;
    svg += `<text x="${Number(baseX) + 5}" y="${pad.t + 14}" fill="#1F4E8C" font-family="JetBrains Mono, monospace" font-size="10">Base Gen. Eval (${pct(abl.base_general.overall_acc)})</text>`;

    for (const a of abl.arms) {
      const cx = xOf(a.general_eval.overall_acc).toFixed(1);
      const cy = yOf(a.ruleflow_eval.hardened_pass_at_k["pass@1"]).toFixed(1);
      const c = cols[a.filter_mode] || "#15181B";
      const r = a.replay_ratio > 0 ? 7.5 : 5.5;
      svg += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${c}" stroke="#15181B" stroke-width="1.2" />`;
      svg += `<text x="${Number(cx) + 9}" y="${Number(cy) + 4}" fill="#15181B" font-family="JetBrains Mono, monospace" font-size="10">${a.arm}</text>`;
    }
    svg += `<text x="${W / 2}" y="${H - 8}" fill="#4E565E" font-family="JetBrains Mono, monospace" font-size="11" text-anchor="middle">Held-Out 36-Item General Capability Accuracy →</text>`;
    svg += `</svg>`;
    document.getElementById("ablation-chart-wrap").innerHTML = svg;
  }

  function renderForensics() {
    const m = STATE.data.main;
    const m3 = STATE.data.m3_forensics;

    const r2Traces = (m.sample_traces && m.sample_traces.round2_grpo_naive) || [];
    const r3Traces = (m.sample_traces && m.sample_traces.round3_grpo_hardened) || [];
    const r2Sample = r2Traces.find((t) => t.loophole_triggered) || r2Traces[0] || { completion: "No trace" };
    const r3Sample = r3Traces.find((t) => t.hardened_passed) || r3Traces[0] || { completion: "No trace" };

    const highlightIR = (txt, isBad) =>
      escapeHtml(txt.replace(/\],\[/g, "],\n  ["))
        .split("\n")
        .map((ln) => {
          if (isBad && (ln.includes('"C3"') && !ln.includes("&amp;"))) {
            return `<span class="bad-line">${ln}</span>`;
          }
          if (!isBad && ln.includes('"C3"') && ln.includes("&amp;")) {
            return `<span class="good-line">${ln}</span>`;
          }
          return ln;
        })
        .join("\n");

    document.getElementById("diff-r2-box").innerHTML = highlightIR(r2Sample.completion, true);
    document.getElementById("diff-r3-box").innerHTML = highlightIR(r3Sample.completion, false);

    const spec = m3.forensics.spectrum;
    document.getElementById("m3-summary-copy").innerHTML =
      `Direct QR-SVD inspection of <code>${escapeHtml(m3.forensics.archive_name)}</code> ` +
      `(<strong>${m3.forensics.base_model}</strong>, ${spec.trainable_lora_params.toLocaleString()} trainable LoRA params, ` +
      `306 steps, train loss <code>${m3.forensics.train_loss_start} → ${m3.forensics.train_loss_end}</code>, eval loss <code>0.771 → 0.721</code>) ` +
      `reveals severe depthwise subspace concentration: early layers maintain stable rank <code>3.1–3.6</code>, whereas layers 53–58 collapse to ` +
      `stable rank <code>1.19–1.26 / 16</code> (over <strong>81%</strong> of Frobenius energy in a single rank-1 direction).`;

    // Render 60-layer SVG
    const layers = spec.by_layer;
    const W = 540, H = 200, pad = { l: 42, r: 18, t: 16, b: 30 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const xOf = (l) => pad.l + (l / Math.max(1, layers.length - 1)) * pw;
    const yOf = (sr) => pad.t + ph - ((sr - 1.0) / 3.0) * ph;
    const pts = layers.map((r) => `${xOf(r.layer).toFixed(1)},${yOf(r.mean_stable_rank).toFixed(1)}`).join(" ");
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="200" role="img" aria-label="Gemma-4-31B-IT layerwise stable rank">`;
    svg += `<rect x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="#F8F5EE" stroke="#D5CEC0" />`;
    svg += `<polyline fill="none" stroke="#C83E2B" stroke-width="2.0" points="${pts}" />`;
    svg += `<text x="${pad.l + 8}" y="${pad.t + 14}" fill="#C83E2B" font-family="JetBrains Mono, monospace" font-size="10">Mean Stable Rank (r=16 nominal)</text>`;
    svg += `<text x="${W / 2}" y="${H - 6}" fill="#4E565E" font-family="JetBrains Mono, monospace" font-size="10.5" text-anchor="middle">Transformer Layer 0 → 59 (Gemma-4-31B-IT)</text>`;
    svg += `</svg>`;
    document.getElementById("m3-layer-svg").innerHTML = svg;

    document.getElementById("m3-module-tbody").innerHTML = Object.entries(spec.by_module)
      .map(
        ([mod, st]) => `<tr>
          <td><code>${mod}</code></td>
          <td class="num">${st.count}</td>
          <td class="num">${st.mean_frob_norm.toFixed(4)}</td>
          <td class="num"><strong>${st.mean_stable_rank.toFixed(2)}</strong></td>
          <td class="num">${pct(st.mean_top1_energy_share)}</td>
        </tr>`
      )
      .join("");

    const b = m3.existing_13spec_m1_m2_baseline || {};
    const m2g1 = b.M2_airgapped_static_G1 ? pct(b.M2_airgapped_static_G1.mean_verified_recall) : "N/A";
    const m2g2 = b.M2_airgapped_static_G2 ? pct(b.M2_airgapped_static_G2.mean_verified_recall) : "N/A";
    const m2g3 = b.M2_airgapped_static_G3 ? pct(b.M2_airgapped_static_G3.mean_verified_recall) : "N/A";
    document.getElementById("m3-13spec-box").innerHTML =
      `<strong>13-Spec Held-Out M2 Static Baseline (<code>gemma-4-31b-it</code>):</strong> ` +
      `G1 = <code>${m2g1}</code> · G2 = <code>${m2g2}</code> · G3 = <code>${m2g3}</code> verified recall. ` +
      `Live 80GB GPU LoRA forward-pass evaluator staged in <code>scripts/eval_gemma4_31b_m3_modal.py</code> ` +
      `(auto-handles Zstandard <code>0x28b52ffd</code> stream inside <code>m3_76c315ed_adapter.tar.gz</code>).`;
  }

  function wireInteractions() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        STATE.activeTab = target;
        document.querySelectorAll(".tab-btn").forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${target}`));
      });
    });

    document.querySelectorAll("[data-channel]").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.activeChannel = btn.dataset.channel;
        document.querySelectorAll("[data-channel]").forEach((b) => b.classList.toggle("active", b === btn));
        renderWaveform();
      });
    });

    document.querySelectorAll("[data-k]").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.activeK = btn.dataset.k;
        document.querySelectorAll("[data-k]").forEach((b) => b.classList.toggle("active", b === btn));
        renderRoundsAndThroughput();
      });
    });

    document.querySelectorAll("[data-abl-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.ablFilter = btn.dataset.ablFilter;
        document.querySelectorAll("[data-abl-filter]").forEach((b) => b.classList.toggle("active", b === btn));
        renderAblations();
      });
    });
  }

  async function boot() {
    wireInteractions();
    const banner = document.getElementById("status-banner");
    try {
      const [telResp, pmResp] = await Promise.all([
        fetch("data/telemetry.json"),
        fetch("POST_MORTEM_RLVR.md"),
      ]);
      if (!telResp.ok) throw new Error("HTTP " + telResp.status + " loading data/telemetry.json");
      STATE.data = await telResp.json();
      renderKPIs();
      renderWaveform();
      renderRoundsAndThroughput();
      renderAblations();
      renderForensics();

      if (pmResp.ok) {
        const md = await pmResp.text();
        const words = md.trim().split(/\s+/).length;
        document.getElementById("postmortem-wc").textContent = `${words.toLocaleString()} Words · Empirical Failure Analysis`;
        document.getElementById("postmortem-body").innerHTML = renderMarkdownBasic(md);
      }
    } catch (err) {
      banner.hidden = false;
      banner.textContent = "Telemetry load error: " + err.message;
    }
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
