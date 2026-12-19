(function () {
  const STAGES = [
    {
      title: "Stage 1: FP32 Full-Precision Multimodal Ceiling",
      caption:
        "EfficientNet-B0 FP32 keeps 32 bits per weight (15.98 MB on disk), establishing our unquantized zero-leakage ceiling before edge compression.",
      specs: [
        "Standard PyTorch float32 weights + compact FP32 clinical metadata MLP (Age, Sex, Site).",
        "Patient-grouped 5-fold CV eliminates the 80.5% patient overlap observed in image-random splits.",
        "Serves as the exact baseline denominator (1.00x) for all honest storage compression ratios.",
      ],
    },
    {
      title: "Stage 2: INT8 QAT Multimodal (High-Accuracy Integer Ceiling)",
      caption:
        "256-level per-channel LSQ quantization shrinks disk storage to 4.82 MB (3.32x vs FP32) while matching or exceeding FP32 patient-level accuracy and calibration.",
      specs: [
        "Verified exact CPU serialization diff = 0.00e+00 and GPU unpacked diff = 0.00e+00 across all 5 folds.",
        "Saves 69.8% disk space relative to the matched FP32 baseline state_dict.",
        "Strongest single-model accuracy ceiling among all evaluated leakage-free configurations.",
      ],
    },
    {
      title: "Stage 3: INT4 LSQ-QAT Multimodal (Recommended Pareto Knee)",
      caption:
        "16-level uniform per-channel LSQ paired with FP32 clinical metadata compresses to 2.93 MB (5.45x vs FP32; 81.6% reduction) with zero bitpack drift.",
      specs: [
        "Quantized weight payload = 4.01 bpw; whole-model binary including metadata/BN/headers = 5.94 bpw.",
        "Adding clinical metadata dramatically lifts both EfficientNet-B0 and MobileNetV3-Large over INT4 vision-only.",
        "Knowledge Distillation (+KD) and Class-Balanced Focal Loss (+CB) improve AUROC and minority-class F1/sensitivity.",
      ],
    },
    {
      title: "Stage 4: Sub-4-Bit Boundary (3-Bit Naive vs Polar + 1-Bit QJL)",
      caption:
        "Dropping to 8 levels (3-bit) causes steep vision-only degradation. Adding Hadamard-Polar + 1-bit QJL preserves CPU serialization parity (0.00e+00) but adds header overhead and cross-hardware rounding jitter.",
      specs: [
        "TurboQ 3-bit multimodal (3.30 MB) is LARGER than INT4 multimodal (2.93 MB) while scoring lower.",
        "Trigonometric Polar+QJL ops show non-zero CUDA-vs-CPU activation cliff jitter (~1.8-3.4 logits) on 3-bit grids.",
        "Empirically, INT4 LSQ + metadata dominates all tested 3-bit schemes in size, accuracy, and hardware determinism.",
      ],
    },
  ];

  let bundle = null;
  let activeStage = 2;
  let animT = 0;
  let unitMode = "patient";
  let filterMode = "all";

  function fmt(v, d = 4) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    return Number(v).toFixed(d);
  }

  function renderCohort() {
    if (!bundle) return;
    const cs = bundle.class_summary || [];
    const tbody = document.querySelector("#cohort-table tbody");
    tbody.innerHTML = cs
      .map(
        (r) => `
      <tr>
        <td><strong>${r.diagnosis}</strong> <span class="badge badge-fp">${r.short}</span></td>
        <td>${r.patients_n} (${r.patients_pct.toFixed(1)}%)</td>
        <td>${r.images_n} (${r.images_pct.toFixed(1)}%)</td>
        <td>${r.age_median.toFixed(1)} [${r.age_iqr_q25.toFixed(1)}-${r.age_iqr_q75.toFixed(1)}]</td>
        <td>${r.female_patients_n} (${r.female_patients_pct.toFixed(1)}%)</td>
        <td>${r.top_location}</td>
      </tr>`
      )
      .join("");

    const inf = bundle.patient_level_inference;
    const ch = bundle.cohort;
    document.querySelector("#inference-list").innerHTML = `
      <li><span>Patient Age vs. Diagnosis (first / median)</span><code>H=${inf.age_kruskal_wallis_H} / ${inf.age_median_pat_kruskal_wallis_H ?? inf.age_kruskal_wallis_H}</code></li>
      <li><span>Macro-Region Cramer's V (first / mode)</span><code>V=${inf.macro_region_cramers_v} / ${inf.macro_region_mode_cramers_v ?? inf.macro_region_cramers_v}</code></li>
      <li><span>Patient Sex vs. Diagnosis</span><code>X2=${inf.sex_chi2}, p=${inf.sex_p.toFixed(3)}</code></li>
      <li><span>Exact MD5 Duplicate Captures</span><code>${ch.exact_duplicate_files} / ${ch.total_images} (0.0%)</code></li>
      <li><span>Multi-Site / Multi-Region Patients</span><code>${ch.patients_with_multiple_locations} / ${ch.patients_with_multiple_macro_regions ?? "—"}</code></li>
      <li><span>Offline Augmented Pool Isolated</span><code>${ch.offline_augmented_total.toLocaleString()} images excluded</code></li>
    `;

    document.querySelectorAll("#cohort .toggle-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#cohort .toggle-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const mode = btn.getAttribute("data-split");
        const box = document.querySelector("#split-callout");
        if (mode === "patient") {
          box.innerHTML =
            "<strong>0 / 416 patients overlap</strong> &middot; Minimum 3 patients per class in every test fold &middot; Metadata fitted strictly per training fold.";
        } else {
          const lp = bundle.splits.naive_image_random_5fold_leaky_patients;
          const lpct = bundle.splits.naive_image_random_5fold_leaky_pct;
          box.innerHTML = `<strong class="text-warn">${lp} / 416 patients (${lpct}%) leak across train &amp; test folds</strong> &middot; Inflates accuracy &amp; invalidates generalization.`;
        }
      });
    });
  }

  function renderBenchmarks() {
    if (!bundle) return;
    const rows = (bundle.master_benchmark || []).filter((r) => {
      if (filterMode === "heavy") return r.backbone === "resnet50" || r.backbone === "mlp";
      if (filterMode === "int4_focus") return String(r.id).includes("int4") || r.id === "effnet_b0_fp32_mm" || r.id === "effnet_b0_int8_mm";
      if (filterMode !== "all") return r.backbone === filterMode;
      return true;
    });

    const tbody = document.querySelector("#benchmark-table tbody");
    tbody.innerHTML = rows
      .map((r) => {
        const isHero = r.id === "effnet_b0_int4_mm" || r.id === "effnet_b0_int4_mm_kd" || r.id === "effnet_b0_int4_mm_cb";
        const isLeaky = String(r.fold_col) !== "patient_fold";
        const rowCls = isLeaky ? "warn-row" : isHero ? "highlight-row" : "";
        const auc = unitMode === "patient" && r.pat_auc != null ? r.pat_auc : r.oof_auc;
        const f1 = unitMode === "patient" && r.pat_f1 != null ? r.pat_f1 : r.oof_f1;
        const acc = unitMode === "patient" && r.pat_acc != null ? r.pat_acc : r.oof_bal_acc;
        const qBadge = r.quant_mode === "int4_qat" ? "badge-q3" : String(r.quant_mode).includes("3bit") ? "badge-warn" : "badge-fp";
        const comp = r.compression_x_fp32 != null ? `${Number(r.compression_x_fp32).toFixed(2)}x` : "—";
        const sizeStr = r.deployed_mb != null ? `${Number(r.deployed_mb).toFixed(2)} MB (${comp})` : "—";
        const diffStr = r.max_unpack_diff != null ? Number(r.max_unpack_diff).toExponential(0) : "—";
        return `
          <tr class="${rowCls}">
            <td><strong>${r.label}</strong></td>
            <td><span class="badge ${isLeaky ? "badge-warn" : qBadge}">${r.quant_mode}</span></td>
            <td>${r.multimodal ? "Yes" : "No"}</td>
            <td class="num"><strong>${fmt(auc, 4)}</strong></td>
            <td class="num">${fmt(f1, 4)}</td>
            <td class="num">${fmt(acc, 4)}</td>
            <td class="num">${fmt(r.oof_ece, 4)}</td>
            <td class="num">${sizeStr}</td>
            <td class="num">${diffStr}</td>
          </tr>`;
      })
      .join("");

    const pc = bundle.paired_contrasts || {};
    const cBody = document.querySelector("#contrast-table tbody");
    cBody.innerHTML = Object.values(pc)
      .map((item) => {
        const im = item.delta_b_minus_a.macro_auroc;
        const pl = item.patient_level ? item.patient_level.delta_b_minus_a.macro_auroc : null;
        const patTxt = pl
          ? `${pl.delta_mean >= 0 ? "+" : ""}${fmt(pl.delta_mean, 4)} [${fmt(pl.ci_low, 4)}, ${fmt(pl.ci_high, 4)}]`
          : "N/A (leaky split)";
        const patP = pl ? (pl.p_value_holm_display || pl.p_value_display || fmt(pl.p_value, 4)) : "N/A";
        const imgP = im.p_value_holm_display || im.p_value_display || fmt(im.p_value, 4);
        return `
          <tr>
            <td><strong>${item.description}</strong></td>
            <td class="num">${patTxt}</td>
            <td class="num">${patP}</td>
            <td class="num">${im.delta_mean >= 0 ? "+" : ""}${fmt(im.delta_mean, 4)} [${fmt(im.ci_low, 4)}, ${fmt(im.ci_high, 4)}]</td>
            <td class="num">${imgP}</td>
          </tr>`;
      })
      .join("");
  }

  function renderClassProfile(modelId) {
    if (!bundle || !bundle.per_model_details || !bundle.per_model_details[modelId]) return;
    const raw = bundle.per_model_details[modelId];
    const det = unitMode === "patient" && raw.oof_patient_metrics_cal ? raw.oof_patient_metrics_cal : raw.oof_image_metrics_cal;
    const ciList = unitMode === "patient" && raw.patient_level_bootstrap ? raw.patient_level_bootstrap.per_class_sensitivity_ci : null;
    const tbody = document.querySelector("#class-metrics-table tbody");
    tbody.innerHTML = det.per_class
      .map((c, idx) => {
        const ciStr = ciList && ciList[idx] ? ` [${ciList[idx].ci_low.toFixed(3)}, ${ciList[idx].ci_high.toFixed(3)}]` : "";
        return `
      <tr>
        <td><strong>${c.class}</strong> (${c.short})</td>
        <td class="num">${c.support}</td>
        <td class="num">${fmt(c.auroc, 4)}</td>
        <td class="num">${fmt(c.f1, 4)}</td>
        <td class="num">${fmt(c.recall_sensitivity, 3)}${ciStr}</td>
        <td class="num">${fmt(c.specificity, 4)}</td>
      </tr>`;
      })
      .join("");

    const cm = det.confusion_matrix;
    const shorts = det.per_class.map((c) => c.short);
    const grid = document.querySelector("#cm-heatmap");
    let html = `<div class="cm-cell cm-hdr">T \\ P</div>`;
    shorts.forEach((s) => (html += `<div class="cm-cell cm-hdr">${s}</div>`));
    cm.forEach((row, r) => {
      const total = Math.max(1, row.reduce((a, b) => a + b, 0));
      html += `<div class="cm-cell cm-hdr">${shorts[r]}</div>`;
      row.forEach((val, c) => {
        const pct = (100 * val) / total;
        const alpha = Math.min(0.85, 0.06 + (pct / 100) * 0.78);
        const bg = r === c ? `rgba(14, 124, 102, ${alpha})` : `rgba(200, 75, 49, ${pct > 8 ? alpha * 0.75 : 0.04})`;
        const fg = alpha > 0.5 ? "#fff" : "#14212b";
        html += `<div class="cm-cell" style="background:${bg};color:${fg}" title="${pct.toFixed(1)}%">${val}</div>`;
      });
    });
    grid.innerHTML = html;
  }

  function updateKPIs() {
    if (!bundle) return;
    const rows = bundle.master_benchmark || [];
    const find = (id) => rows.find((r) => r.id === id);
    const i4 = find("effnet_b0_int4_mm");
    const fp = find("effnet_b0_fp32_mm");
    if (i4) {
      document.querySelector("#kpi-int4-auc").textContent = `${fmt(i4.pat_auc, 3)}`;
      document.querySelector("#kpi-int4-sub").textContent = fp
        ? `INT4 Patient AUROC vs FP32 ${fmt(fp.pat_auc, 3)}`
        : "INT4 Patient Macro-AUROC";
      if (i4.deployed_mb != null) {
        document.querySelector("#kpi-packed-mb").textContent = `${Number(i4.deployed_mb).toFixed(2)} MB`;
        document.querySelector("#kpi-compress").textContent = `${Number(i4.compression_x_fp32).toFixed(2)}x vs FP32 (${Number(i4.eff_bpw_payload).toFixed(2)} payload bpw)`;
      }
    }
    const lp = bundle.splits.naive_image_random_5fold_leaky_patients;
    const lpct = bundle.splits.naive_image_random_5fold_leaky_pct;
    document.querySelector("#kpi-leaky-pct").textContent = `${lpct}%`;
    document.querySelector("#kpi-leaky-sub").textContent = `${lp}/416 patients leak under image-random splits`;
  }

  function setupModelSelect() {
    if (!bundle) return;
    const sel = document.querySelector("#model-select");
    const details = bundle.per_model_details || {};
    const labelMap = {};
    (bundle.master_benchmark || []).forEach((r) => (labelMap[r.id] = r.label));
    const keys = Object.keys(details);
    sel.innerHTML = keys
      .map((k) => `<option value="${k}" ${k === "effnet_b0_int4_mm" ? "selected" : ""}>${labelMap[k] || k}</option>`)
      .join("");
    sel.addEventListener("change", () => renderClassProfile(sel.value));
    if (keys.length) renderClassProfile(sel.value);
  }

  function drawBitCanvas() {
    const canvas = document.getElementById("bit-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    ctx.strokeStyle = "#e8e5dc";
    ctx.lineWidth = 1;
    for (let x = 40; x < w; x += 50) {
      ctx.beginPath(); ctx.moveTo(x, 22); ctx.lineTo(x, h - 42); ctx.stroke();
    }
    for (let y = 32; y < h - 40; y += 44) {
      ctx.beginPath(); ctx.moveTo(40, y); ctx.lineTo(w - 24, y); ctx.stroke();
    }

    const bars = [
      { label: "FP32 MM", mb: 15.98, col: "#1d4e89", bits: "32b" },
      { label: "INT8 MM", mb: 4.82, col: "#2d7d7d", bits: "8b" },
      { label: "INT4 MM", mb: 2.93, col: "#0e7c66", bits: "4b" },
      { label: "TurboQ 3b", mb: 3.30, col: "#6d597a", bits: "3b+QJL" },
      { label: "Naive 3b", mb: 2.46, col: "#c84b31", bits: "3b" },
    ];
    const maxW = w - 180;
    const pulse = 0.96 + 0.04 * Math.sin(animT * 0.05);

    bars.forEach((b, idx) => {
      const y = 42 + idx * 50;
      const isActive =
        (activeStage === 0 && idx === 0) ||
        (activeStage === 1 && idx === 1) ||
        (activeStage === 2 && idx === 2) ||
        (activeStage === 3 && idx >= 3);
      const len = Math.max(20, (b.mb / 16.5) * maxW) * (isActive ? pulse : 1);
      ctx.fillStyle = "#14212b";
      ctx.font = isActive ? "600 12px 'IBM Plex Sans'" : "500 12px 'IBM Plex Sans'";
      ctx.textAlign = "left";
      ctx.fillText(b.label, 14, y + 18);

      ctx.fillStyle = b.col;
      ctx.globalAlpha = isActive ? 1.0 : 0.35;
      ctx.fillRect(104, y, len, 26);
      ctx.globalAlpha = 1.0;

      ctx.fillStyle = "#14212b";
      ctx.font = "600 11.5px 'JetBrains Mono'";
      ctx.fillText(`${b.mb.toFixed(2)} MB (${b.bits})`, 112 + len, y + 17);
    });

    ctx.fillStyle = "#4b5d6b";
    ctx.font = "11px 'IBM Plex Sans'";
    ctx.fillText("Actual on-disk EfficientNet-B0 multimodal artifact size (.pth / .tq3)", 14, h - 14);

    animT += 1;
    requestAnimationFrame(drawBitCanvas);
  }

  function setStage(idx) {
    activeStage = idx;
    const st = STAGES[idx];
    document.querySelectorAll("#precision-steps .stage-btn").forEach((b, i) => {
      b.classList.toggle("active", i === idx);
    });
    document.querySelector("#stage-caption").textContent = st.caption;
    document.querySelector("#stage-specs").innerHTML = st.specs
      .map((s) => `<div class="math-spec-card">${s}</div>`)
      .join("");
  }

  document.addEventListener("DOMContentLoaded", async () => {
    document.querySelectorAll("#precision-steps .stage-btn").forEach((b) => {
      b.addEventListener("click", () => setStage(Number(b.getAttribute("data-stage"))));
    });
    setStage(2);
    drawBitCanvas();

    document.querySelectorAll("#backbone-filters .pill").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll("#backbone-filters .pill").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        filterMode = b.getAttribute("data-filter");
        renderBenchmarks();
      });
    });

    document.querySelectorAll("#unit-toggle .pill").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll("#unit-toggle .pill").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        unitMode = b.getAttribute("data-unit");
        renderBenchmarks();
        const sel = document.querySelector("#model-select");
        if (sel && sel.value) renderClassProfile(sel.value);
      });
    });

    try {
      const resp = await fetch("assets/results_bundle.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      bundle = await resp.json();
      updateKPIs();
      renderCohort();
      renderBenchmarks();
      setupModelSelect();
    } catch (err) {
      console.error("Failed loading verified results bundle:", err);
    }
  });
})();
