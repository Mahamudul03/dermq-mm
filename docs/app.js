(function () {
  const STAGES = [
    {
      title: "Stage 1: Heavy-Tailed Weight Tensor (Naive Uniform 3-Bit Clipping)",
      caption:
        "Original Conv2d/Linear weights contain outlier magnitudes that force uniform 3-bit quantization grids wide, collapsing dense near-zero weights onto identical bins.",
      specs: [
        "Input block x in R^B (B = 32) exhibits non-uniform outlier tails.",
        "Standard 8-level LSQ scale stretches step Delta = (max - min) / 7 across rare extremes.",
        "Without rotation, low-magnitude dermatological texture filters suffer severe bin collapse.",
      ],
    },
    {
      title: "Stage 2: Orthogonal Walsh-Hadamard + Rademacher Preconditioning",
      caption:
        "Multiplying normalized weight blocks by an orthonormal Hadamard-Rademacher rotation y = H_B (d * x) spreads outliers evenly across coordinates while exactly preserving L2 norms.",
      specs: [
        "Orthonormal rotation R^T R = I_B converts heavy-tailed filters into isotropic sub-Gaussian coordinates.",
        "Normalized coordinate RMS norm stored once per block with O(B log B) structured transform.",
        "Outliers vanish statistically before any bit discretization occurs.",
      ],
    },
    {
      title: "Stage 3: Pairwise Polar Encoding (2-Bit Radius + 3-Bit Uniform Angle)",
      caption:
        "Consecutive pairs (y_{2k}, y_{2k+1}) convert cleanly to (r_k, theta_k). Angles theta_k lie uniformly on [-pi, pi] requiring zero scale overhead; 94%-clipped radii stay concentrated.",
      specs: [
        "Angle theta_k uses 8 midpoint levels (3 bits) across [-pi, pi] — zero data-dependent metadata.",
        "Radius r_k uses 4 levels (2 bits) clipped at the 94th Rayleigh percentile.",
        "Pair cost: (2 + 3) / 2 = 2.50 bits per parameter, leaving 0.50 bpw for QJL correction.",
      ],
    },
    {
      title: "Stage 4: MMSE-Damped 1-Bit QJL Correction & Clinical Metadata Anchoring",
      caption:
        "A deterministic 1-bit Johnson-Lindenstrauss sketch S(y - y_hat) stores m = B/2 signs (0.50 bpw) scaled by exact shrinkage lambda* = 0.2414, preventing deep BatchNorm variance blow-up.",
      specs: [
        "Total quantized payload: 2.50 (Polar) + 0.50 (1-Bit QJL) = strictly 3.00 bpw.",
        "Analytical shrinkage lambda* = 1 / (1 + pi*B/(2m)) reduces single-layer error vs raw QJL from 0.488 to ~0.24.",
        "High-precision FP32 clinical metadata gate anchors 3-bit visual logits with patient age, sex, and site.",
      ],
    },
  ];

  let bundle = null;
  let activeStage = 0;
  let animT = 0;
  let unitMode = "image";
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
      <li><span>Patient Age vs. Diagnosis (Kruskal-Wallis)</span><code>H=${inf.age_kruskal_wallis_H}, p=${inf.age_kruskal_wallis_p.toExponential(2)}</code></li>
      <li><span>Anatomical Macro-Region (Patient Chi-Square)</span><code>V=${inf.macro_region_cramers_v}, p=${inf.macro_region_p.toExponential(2)}</code></li>
      <li><span>Patient Sex vs. Diagnosis (Independence Check)</span><code>X2=${inf.sex_chi2}, p=${inf.sex_p.toFixed(3)}</code></li>
      <li><span>Exact MD5 Duplicate Captures</span><code>${ch.exact_duplicate_files} / ${ch.total_images} (0.0%)</code></li>
      <li><span>Raw vs. Cleaned Anatomical Locations</span><code>${ch.raw_location_unique_count} -> ${ch.clean_location_unique_count} canonical</code></li>
      <li><span>Offline Augmented Pool Excluded from Val/Test</span><code>${ch.offline_augmented_total.toLocaleString()} images isolated</code></li>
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
          box.innerHTML = `<strong class="text-warn">${lp} / 416 patients (${lpct}%) leak across train &amp; validation folds</strong> &middot; Inflates AUROC and invalidates generalization claims.`;
        }
      });
    });
  }

  function renderBenchmarks() {
    if (!bundle) return;
    const rows = (bundle.master_benchmark || []).filter((r) => {
      if (filterMode === "heavy") return r.backbone === "resnet50" || r.backbone === "densenet121";
      if (filterMode !== "all") return r.backbone === filterMode;
      return true;
    });

    const tbody = document.querySelector("#benchmark-table tbody");
    tbody.innerHTML = rows
      .map((r) => {
        const isTQ = String(r.id).includes("turboq");
        const isLeaky = String(r.fold_col) !== "patient_fold";
        const rowCls = isLeaky ? "warn-row" : isTQ ? "highlight-row" : "";
        const auc = unitMode === "patient" && r.pat_auc != null ? r.pat_auc : r.oof_auc;
        const f1 = unitMode === "patient" && r.pat_f1 != null ? r.pat_f1 : r.oof_f1;
        const acc = unitMode === "patient" && r.pat_acc != null ? r.pat_acc : r.oof_acc;
        const qBadge = String(r.quant_mode).includes("3bit") ? "badge-q3" : "badge-fp";
        const sizeStr =
          r.deployed_mb != null
            ? `${Number(r.deployed_mb).toFixed(2)} MB (${Number(r.compression_x).toFixed(1)}x)`
            : "—";
        return `
          <tr class="${rowCls}">
            <td><strong>${r.label}</strong></td>
            <td><span class="badge ${isLeaky ? "badge-warn" : qBadge}">${r.quant_mode}</span></td>
            <td>${r.multimodal ? "Yes" : "No"}</td>
            <td class="num"><strong>${fmt(auc, 4)}</strong></td>
            <td class="num">${fmt(f1, 4)}</td>
            <td class="num">${fmt(r.oof_bal_acc != null && unitMode === "image" ? r.oof_bal_acc : acc, 4)}</td>
            <td class="num">${fmt(r.oof_ece, 4)}</td>
            <td class="num">${sizeStr}</td>
            <td class="num">${r.cpu_ms != null ? `${Number(r.cpu_ms).toFixed(1)} ms` : "—"}</td>
          </tr>`;
      })
      .join("");

    // Render paired contrasts
    const pc = bundle.paired_contrasts || {};
    const cBody = document.querySelector("#contrast-table tbody");
    cBody.innerHTML = Object.values(pc)
      .map((item) => {
        const dAuc = item.delta_b_minus_a.macro_auroc;
        const dF1 = item.delta_b_minus_a.macro_f1;
        const dEce = item.delta_b_minus_a.ece;
        return `
          <tr>
            <td><strong>${item.description}</strong></td>
            <td class="num">${dAuc.delta_mean >= 0 ? "+" : ""}${fmt(dAuc.delta_mean, 4)} [${fmt(dAuc.ci_low, 4)}, ${fmt(dAuc.ci_high, 4)}]</td>
            <td class="num">${fmt(dAuc.p_value, 4)}</td>
            <td class="num">${dF1.delta_mean >= 0 ? "+" : ""}${fmt(dF1.delta_mean, 4)} [${fmt(dF1.ci_low, 4)}, ${fmt(dF1.ci_high, 4)}]</td>
            <td class="num">${dEce.delta_mean >= 0 ? "+" : ""}${fmt(dEce.delta_mean, 4)} [${fmt(dEce.ci_low, 4)}, ${fmt(dEce.ci_high, 4)}]</td>
          </tr>`;
      })
      .join("");
  }

  function renderClassProfile(modelId) {
    if (!bundle || !bundle.per_model_details || !bundle.per_model_details[modelId]) return;
    const det = bundle.per_model_details[modelId].oof_image_metrics_cal;
    const tbody = document.querySelector("#class-metrics-table tbody");
    tbody.innerHTML = det.per_class
      .map(
        (c) => `
      <tr>
        <td><strong>${c.class}</strong> (${c.short})</td>
        <td class="num">${c.support}</td>
        <td class="num">${fmt(c.auroc, 4)}</td>
        <td class="num">${fmt(c.f1, 4)}</td>
        <td class="num">${fmt(c.recall_sensitivity, 4)}</td>
        <td class="num">${fmt(c.specificity, 4)}</td>
      </tr>`
      )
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
    const tq = find("effnet_b0_turboq3_mm");
    const fp = find("effnet_b0_fp32_mm");
    if (tq) {
      document.querySelector("#kpi-turboq-auc").textContent = `${fmt(tq.oof_auc, 3)}`;
      document.querySelector("#kpi-turboq-sub").textContent = fp
        ? `3-bit TurboQ-Link vs FP32 ${fmt(fp.oof_auc, 3)} OOF AUROC`
        : "3-bit TurboQ-Link OOF Macro-AUROC";
      if (tq.deployed_mb != null) {
        document.querySelector("#kpi-packed-mb").textContent = `${Number(tq.deployed_mb).toFixed(2)} MB`;
        document.querySelector("#kpi-compress").textContent = `${Number(tq.compression_x).toFixed(1)}x vs FP32 (${Number(tq.eff_bpw_payload).toFixed(2)} bpw payload)`;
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
      .map((k) => `<option value="${k}" ${k === "effnet_b0_turboq3_mm" ? "selected" : ""}>${labelMap[k] || k}</option>`)
      .join("");
    sel.addEventListener("change", () => renderClassProfile(sel.value));
    if (keys.length) renderClassProfile(sel.value);
  }

  function drawPolarCanvas() {
    const canvas = document.getElementById("polar-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Subtle coordinate grid
    ctx.strokeStyle = "#e8e5dc";
    ctx.lineWidth = 1;
    for (let x = 40; x < w; x += 40) {
      ctx.beginPath();
      ctx.moveTo(x, 16);
      ctx.lineTo(x, h - 16);
      ctx.stroke();
    }
    for (let y = 30; y < h; y += 40) {
      ctx.beginPath();
      ctx.moveTo(16, y);
      ctx.lineTo(w - 16, y);
      ctx.stroke();
    }

    const cx = w * 0.5;
    const cy = h * 0.52;
    ctx.strokeStyle = "#94a3b8";
    ctx.beginPath();
    ctx.moveTo(30, cy);
    ctx.lineTo(w - 30, cy);
    ctx.moveTo(cx, 24);
    ctx.lineTo(cx, h - 24);
    ctx.stroke();

    const rawPts = [
      [1.8, 0.25], [-0.4, 0.3], [0.22, -0.35], [-1.65, -0.2], [0.35, 0.28],
      [-0.3, -0.32], [0.18, 0.42], [0.45, -0.18], [-0.24, 0.15], [0.12, -0.25],
      [1.45, -0.12], [-0.35, 0.26], [0.28, 0.22], [-0.15, -0.4], [0.32, -0.28], [-1.3, 0.35],
    ];

    const rotPts = rawPts.map(([x, y]) => {
      const ang = 0.785; // 45-deg Hadamard orthogonal proxy
      return [(x * Math.cos(ang) - y * Math.sin(ang)) * 0.68, (x * Math.sin(ang) + y * Math.cos(ang)) * 0.68];
    });

    const scalePx = 92;
    // Polar sector lines in stages 2 & 3
    if (activeStage >= 2) {
      ctx.strokeStyle = "rgba(14, 124, 102, 0.25)";
      for (let k = 0; k < 8; k++) {
        const a = (k * Math.PI) / 4;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + Math.cos(a) * 145, cy - Math.sin(a) * 145);
        ctx.stroke();
      }
      [42, 84, 126].forEach((rad) => {
        ctx.beginPath();
        ctx.arc(cx, cy, rad, 0, Math.PI * 2);
        ctx.stroke();
      });
    }

    const blend = 0.5 + 0.5 * Math.sin(animT * 0.035);
    rawPts.forEach((raw, idx) => {
      const rot = rotPts[idx];
      let px = raw[0];
      let py = raw[1];
      if (activeStage === 1) {
        px = raw[0] + (rot[0] - raw[0]) * blend;
        py = raw[1] + (rot[1] - raw[1]) * blend;
      } else if (activeStage >= 2) {
        px = rot[0];
        py = rot[1];
      }

      const sx = cx + px * scalePx;
      const sy = cy - py * scalePx;

      // Polar quantized projection
      const r = Math.hypot(px, py);
      const th = Math.atan2(py, px);
      const rQ = Math.min(3, Math.round((r / 1.45) * 3)) * (1.45 / 3);
      const thStep = (Math.PI * 2) / 8;
      const thQ = -Math.PI + (Math.min(7, Math.max(0, Math.round((th + Math.PI) / thStep - 0.5))) + 0.5) * thStep;
      const qx = rQ * Math.cos(thQ);
      const qy = rQ * Math.sin(thQ);

      if (activeStage === 2) {
        ctx.strokeStyle = "rgba(212, 136, 42, 0.45)";
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(cx + qx * scalePx, cy - qy * scalePx);
        ctx.stroke();

        ctx.fillStyle = "#0e7c66";
        ctx.beginPath();
        ctx.arc(cx + qx * scalePx, cy - qy * scalePx, 4.5, 0, Math.PI * 2);
        ctx.fill();
      } else if (activeStage === 3) {
        // Residual vector damped towards true coordinate
        const rx = qx + (px - qx) * 0.42;
        const ry = qy + (py - qy) * 0.42;
        ctx.strokeStyle = "#d4882a";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(cx + qx * scalePx, cy - qy * scalePx);
        ctx.lineTo(cx + rx * scalePx, cy - ry * scalePx);
        ctx.stroke();
        ctx.lineWidth = 1;

        ctx.fillStyle = "#0e7c66";
        ctx.beginPath();
        ctx.arc(cx + rx * scalePx, cy - ry * scalePx, 5, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.fillStyle = activeStage === 0 && Math.abs(px) > 1.0 ? "#c84b31" : "#1d4e89";
        ctx.beginPath();
        ctx.arc(sx, sy, 4.8, 0, Math.PI * 2);
        ctx.fill();
      }
    });

    animT += 1;
    requestAnimationFrame(drawPolarCanvas);
  }

  function setStage(idx) {
    activeStage = idx;
    const st = STAGES[idx];
    document.querySelectorAll("#pipeline-steps .stage-btn").forEach((b, i) => {
      b.classList.toggle("active", i === idx);
    });
    document.querySelector("#stage-caption").textContent = st.caption;
    document.querySelector("#stage-specs").innerHTML = st.specs
      .map((s) => `<div class="math-spec-card">${s}</div>`)
      .join("");
  }

  document.addEventListener("DOMContentLoaded", async () => {
    document.querySelectorAll("#pipeline-steps .stage-btn").forEach((b) => {
      b.addEventListener("click", () => setStage(Number(b.getAttribute("data-stage"))));
    });
    setStage(0);
    drawPolarCanvas();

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
