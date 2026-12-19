(() => {
  const NS = "http://www.w3.org/2000/svg";
  const COLORS = {
    fp32: "#1d4e89",
    fp16: "#3b82a6",
    int8_qat: "#2d7d7d",
    int4_qat: "#0e7c66",
    meta: "#64748b",
    warn: "#9b2226",
    ink: "#14212b",
    muted: "#526471",
    grid: "#e6eaef",
  };

  const state = {
    data: null,
    bb: "efficientnet_b0",
    mm: "mm",
    metric: "pat_auc",
    family: "primary_confirmatory",
    endpoint: "pat_auroc",
    tab: "table1",
    precFilter: "all",
    search: "",
    sortCol: null,
    sortAsc: true,
    sensModel: "effnet_b0_int4_mm",
  };

  const tooltip = document.getElementById("tooltip");

  function el(tag, attrs = {}, text = null) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    if (text !== null) node.textContent = text;
    return node;
  }

  function showTip(ev, html) {
    tooltip.innerHTML = html;
    tooltip.hidden = false;
    const pad = 12;
    let x = ev.clientX + pad;
    let y = ev.clientY + pad;
    const rect = tooltip.getBoundingClientRect();
    if (x + rect.width > window.innerWidth - 8) x = ev.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 8) y = ev.clientY - rect.height - pad;
    tooltip.style.left = `${Math.max(8, x)}px`;
    tooltip.style.top = `${Math.max(8, y)}px`;
  }

  function hideTip() {
    tooltip.hidden = true;
  }

  function shortLabel(row) {
    const bb =
      row.backbone === "efficientnet_b0"
        ? "EffB0"
        : row.backbone === "mobilenetv3_large_100"
          ? "MNV3"
          : row.backbone === "resnet50"
            ? "RN50"
            : "Meta";
    const q =
      row.quant_mode === "int8_qat"
        ? "INT8"
        : row.quant_mode === "int4_qat"
          ? "INT4"
          : row.quant_mode.toUpperCase();
    const tag = row.id.endsWith("_kd")
      ? "+KD"
      : row.id.endsWith("_cb")
        ? "+CB"
        : row.backbone === "mlp"
          ? "MLP"
          : row.multimodal
            ? "MM"
            : "Vis";
    return `${bb} ${q} ${tag}`;
  }

  function renderAuditPanel() {
    const c = state.data.cohort;
    const inf = state.data.patient_level_inference;
    const da = c.cross_patient_dhash_audit || {};
    const rows = [
      ["Unaugmented captures / patients", `${c.total_images.toLocaleString()} / ${c.total_patients}`],
      ["Offline augmented (excluded)", `${c.offline_augmented_total.toLocaleString()} images`],
      ["Patient class imbalance ratio", `${c.patient_imbalance_ratio.toFixed(2)}:1 (EC 115 vs AD 15)`],
      ["Exact MD5 duplicate files", `${c.exact_duplicate_files}`],
      ["Within / cross-patient dHash <= 4", `${c.within_patient_dhash_le_4_pairs} / ${c.cross_patient_dhash_le_4_pairs} pairs`],
      ["Cross-diagnosis share (dHash <= 4)", `${da.cross_diagnosis_pairs}/${da.total_cross_patient_pairs} (${da.cross_diagnosis_pct}%)`],
      ["Pairs with pixel SSIM >= 0.90", `${da.pairs_ssim_ge_0_90} (max ${da.ssim_max})`],
      ["Age Kruskal–Wallis (n = 416)", `H = ${inf.age_kruskal_wallis_H}, p = ${inf.age_kruskal_wallis_p.toExponential(2)}`],
      ["Macro-region Cramér's V (mode V)", `${inf.macro_region_cramers_v} (${inf.macro_region_mode_cramers_v})`],
      ["Sex association (chi-squared)", `V = ${inf.sex_cramers_v}, p = ${inf.sex_p.toFixed(3)}`],
    ];
    const ul = document.getElementById("audit-stats");
    ul.innerHTML = "";
    for (const [k, v] of rows) {
      const li = document.createElement("li");
      li.innerHTML = `<span>${k}</span><strong>${v}</strong>`;
      ul.appendChild(li);
    }
  }

  function renderLeakageChart() {
    const box = document.getElementById("leakage-chart");
    box.innerHTML = "";
    const byId = Object.fromEntries(state.data.master_benchmark.map((r) => [r.id, r]));
    const clean = byId.effnet_b0_fp32_mm;
    const leaky = byId.effnet_b0_leaky_random;

    const metrics = [
      { label: "Image Macro-AUROC", clean: clean.oof_auc, leaky: leaky.oof_auc },
      { label: "Image Macro-F1", clean: clean.oof_f1, leaky: leaky.oof_f1 },
      { label: "Image Accuracy", clean: clean.oof_acc, leaky: leaky.oof_acc },
    ];

    const W = 520, H = 250, ml = 50, mr = 18, mt = 32, mb = 44;
    const pw = W - ml - mr, ph = H - mt - mb;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Random split vs patient-grouped split comparison" });

    // Legend
    svg.appendChild(el("rect", { x: ml, y: 6, width: 11, height: 11, rx: 2, fill: COLORS.warn }));
    svg.appendChild(el("text", { x: ml + 16, y: 15, fill: COLORS.ink, "font-size": 11, "font-weight": 500 }, "Random Image Split (Leaky)"));
    svg.appendChild(el("rect", { x: ml + 190, y: 6, width: 11, height: 11, rx: 2, fill: COLORS.int4 }));
    svg.appendChild(el("text", { x: ml + 206, y: 15, fill: COLORS.ink, "font-size": 11, "font-weight": 500 }, "Patient-Grouped 5-Fold (Clean)"));

    for (const yv of [0, 0.25, 0.5, 0.75, 1.0]) {
      const y = mt + ph - yv * ph;
      svg.appendChild(el("line", { x1: ml, y1: y, x2: W - mr, y2: y, stroke: COLORS.grid, "stroke-width": 1 }));
      svg.appendChild(el("text", { x: ml - 8, y: y + 4, "text-anchor": "end", fill: COLORS.muted, "font-size": 10 }, yv.toFixed(2)));
    }

    const gw = pw / metrics.length;
    const bw = 38;
    metrics.forEach((m, i) => {
      const cx = ml + i * gw + gw / 2;
      const yL = mt + ph - m.leaky * ph;
      const yC = mt + ph - m.clean * ph;

      const rL = el("rect", { x: cx - bw - 3, y: yL, width: bw, height: m.leaky * ph, rx: 3, fill: COLORS.warn });
      const rC = el("rect", { x: cx + 3, y: yC, width: bw, height: m.clean * ph, rx: 3, fill: COLORS.int4 });

      rL.addEventListener("mousemove", (ev) => showTip(ev, `<strong>${m.label} (Leaky)</strong><br>${m.leaky.toFixed(4)}`));
      rL.addEventListener("mouseleave", hideTip);
      rC.addEventListener("mousemove", (ev) => showTip(ev, `<strong>${m.label} (Clean)</strong><br>${m.clean.toFixed(4)}`));
      rC.addEventListener("mouseleave", hideTip);

      svg.appendChild(rL);
      svg.appendChild(rC);
      svg.appendChild(el("text", { x: cx - bw / 2 - 3, y: yL - 5, "text-anchor": "middle", fill: COLORS.warn, "font-size": 10, "font-weight": 600 }, m.leaky.toFixed(3)));
      svg.appendChild(el("text", { x: cx + bw / 2 + 3, y: yC - 5, "text-anchor": "middle", fill: COLORS.int4, "font-size": 10, "font-weight": 600 }, m.clean.toFixed(3)));
      svg.appendChild(el("text", { x: cx, y: H - 16, "text-anchor": "middle", fill: COLORS.ink, "font-size": 10.5 }, m.label));
    });
    box.appendChild(svg);
  }

  function renderPrecisionChart() {
    const box = document.getElementById("precision-chart");
    box.innerHTML = "";
    const metaRow = state.data.master_benchmark.find((r) => r.id === "metadata_mlp");
    const metric = state.metric;

    const excludeSeeds = new Set(["effnet_b0_leaky_random", "effnet_b0_int4_mm_s101", "effnet_b0_int4_mm_s202", "metadata_mlp"]);
    let rows = state.data.master_benchmark.filter((r) => !excludeSeeds.has(r.id) && r[metric] !== null);
    if (state.bb !== "all") rows = rows.filter((r) => r.backbone === state.bb);
    if (state.mm === "mm") rows = rows.filter((r) => r.multimodal);
    else if (state.mm === "vis") rows = rows.filter((r) => !r.multimodal);

    const orderRank = { fp32: 0, fp16: 1, int8_qat: 2, int4_qat: 3 };
    rows.sort((a, b) => {
      if (a.backbone !== b.backbone) return a.backbone.localeCompare(b.backbone);
      if (orderRank[a.quant_mode] !== orderRank[b.quant_mode]) return orderRank[a.quant_mode] - orderRank[b.quant_mode];
      return a.id.localeCompare(b.id);
    });

    const W = 520, H = 290, ml = 46, mr = 16, mt = 18, mb = 74;
    const pw = W - ml - mr, ph = H - mt - mb;
    const isEce = metric === "oof_ece";
    const yMin = isEce ? 0 : metric.includes("auc") ? 0.55 : 0.15;
    const yMax = isEce ? 0.10 : metric.includes("auc") ? 0.85 : 0.58;
    const mapY = (v) => mt + ph - ((Math.max(yMin, Math.min(yMax, v)) - yMin) / (yMax - yMin)) * ph;

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Precision scaling chart" });
    for (let i = 0; i <= 4; i++) {
      const val = yMin + (i / 4) * (yMax - yMin);
      const y = mapY(val);
      svg.appendChild(el("line", { x1: ml, y1: y, x2: W - mr, y2: y, stroke: COLORS.grid, "stroke-width": 1 }));
      svg.appendChild(el("text", { x: ml - 7, y: y + 4, "text-anchor": "end", fill: COLORS.muted, "font-size": 9.5 }, val.toFixed(2)));
    }

    if (metaRow && metaRow[metric] !== null) {
      const my = mapY(Number(metaRow[metric]));
      svg.appendChild(el("line", { x1: ml, y1: my, x2: W - mr, y2: my, stroke: COLORS.meta, "stroke-width": 1.3, "stroke-dasharray": "4 4" }));
    }

    const slot = pw / Math.max(1, rows.length);
    const bw = Math.min(40, slot * 0.68);
    rows.forEach((r, i) => {
      const val = Number(r[metric]);
      const cx = ml + i * slot + slot / 2;
      const y = mapY(val);
      const bar = el("rect", {
        x: cx - bw / 2,
        y,
        width: bw,
        height: Math.max(1, mt + ph - y),
        rx: 3,
        fill: COLORS[r.quant_mode] || COLORS.fp32,
        opacity: r.multimodal ? 0.94 : 0.62,
      });
      bar.addEventListener("mousemove", (ev) =>
        showTip(
          ev,
          `<strong>${r.label}</strong><br>${metric}: <code>${val.toFixed(4)}</code><br>Size: <code>${r.deployed_mb ? r.deployed_mb.toFixed(2) + " MB" : "—"}</code>`
        )
      );
      bar.addEventListener("mouseleave", hideTip);
      svg.appendChild(bar);
      svg.appendChild(el("text", { x: cx, y: y - 4, "text-anchor": "middle", fill: COLORS.ink, "font-size": 8.6, "font-weight": 600 }, val.toFixed(3)));
      const lbl = el("text", {
        x: cx,
        y: mt + ph + 14,
        "text-anchor": "end",
        fill: COLORS.muted,
        "font-size": 8.6,
        transform: `rotate(-34 ${cx} ${mt + ph + 14})`,
      }, shortLabel(r));
      svg.appendChild(lbl);
    });
    box.appendChild(svg);
  }

  function renderParetoChart() {
    const box = document.getElementById("pareto-chart");
    box.innerHTML = "";
    const exclude = new Set(["effnet_b0_leaky_random", "effnet_b0_int4_mm_s101", "effnet_b0_int4_mm_s202", "metadata_mlp"]);
    const rows = state.data.master_benchmark.filter((r) => !exclude.has(r.id) && r.deployed_mb && r.pat_auc);

    const W = 520, H = 290, ml = 48, mr = 18, mt = 18, mb = 46;
    const pw = W - ml - mr, ph = H - mt - mb;
    const minLog = Math.log10(2.0), maxLog = Math.log10(110.0);
    const yMin = 0.66, yMax = 0.79;
    const mapX = (mbVal) => ml + ((Math.log10(mbVal) - minLog) / (maxLog - minLog)) * pw;
    const mapY = (v) => mt + ph - ((v - yMin) / (yMax - yMin)) * ph;

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Storage size vs patient AUROC Pareto scatter" });
    for (const tick of [2, 3, 5, 8, 16, 32, 90]) {
      const x = mapX(tick);
      svg.appendChild(el("line", { x1: x, y1: mt, x2: x, y2: mt + ph, stroke: COLORS.grid, "stroke-width": 1 }));
      svg.appendChild(el("text", { x, y: mt + ph + 16, "text-anchor": "middle", fill: COLORS.muted, "font-size": 9.5 }, `${tick} MB`));
    }
    for (const yv of [0.68, 0.71, 0.74, 0.77]) {
      const y = mapY(yv);
      svg.appendChild(el("line", { x1: ml, y1: y, x2: W - mr, y2: y, stroke: COLORS.grid, "stroke-width": 1 }));
      svg.appendChild(el("text", { x: ml - 7, y: y + 4, "text-anchor": "end", fill: COLORS.muted, "font-size": 9.5 }, yv.toFixed(2)));
    }
    svg.appendChild(el("text", { x: ml + pw / 2, y: H - 10, "text-anchor": "middle", fill: COLORS.muted, "font-size": 10 }, "Artifact Size on Disk (log scale, MB)"));

    const labelSet = new Set(["resnet50_fp32_mm", "effnet_b0_fp32_mm", "effnet_b0_fp16_mm", "effnet_b0_int8_mm", "effnet_b0_int4_mm", "mbnetv3_int4_mm"]);
    rows.forEach((r) => {
      const x = mapX(Number(r.deployed_mb));
      const y = mapY(Number(r.pat_auc));
      const color = COLORS[r.quant_mode] || COLORS.fp32;
      let shape;
      if (r.multimodal) {
        shape = el("circle", { cx: x, cy: y, r: r.id === "effnet_b0_int4_mm" ? 7 : 5, fill: color, stroke: "#fff", "stroke-width": 1.4 });
      } else {
        const s = 5.5;
        shape = el("polygon", {
          points: `${x},${y - s} ${x - s},${y + s} ${x + s},${y + s}`,
          fill: color,
          stroke: "#fff",
          "stroke-width": 1.2,
          opacity: 0.85,
        });
      }
      shape.addEventListener("mousemove", (ev) =>
        showTip(
          ev,
          `<strong>${r.label}</strong><br>Pat AUROC: <code>${Number(r.pat_auc).toFixed(4)}</code><br>Size: <code>${Number(r.deployed_mb).toFixed(4)} MB</code> (${Number(r.compression_x_fp32).toFixed(2)}&times;)<br>Pat Acc: <code>${(Number(r.pat_acc) * 100).toFixed(2)}%</code>`
        )
      );
      shape.addEventListener("mouseleave", hideTip);
      svg.appendChild(shape);

      if (labelSet.has(r.id)) {
        const dx = r.id === "resnet50_fp32_mm" ? -68 : r.id === "mbnetv3_int4_mm" ? 8 : 9;
        const dy = r.id === "effnet_b0_fp16_mm" ? 13 : r.id === "mbnetv3_int4_mm" ? 12 : r.id === "effnet_b0_int8_mm" ? -7 : 3;
        svg.appendChild(el("text", { x: x + dx, y: y + dy, fill: COLORS.ink, "font-size": 8.6, "font-weight": r.id === "effnet_b0_int4_mm" ? 700 : 500 }, shortLabel(r)));
      }
    });
    box.appendChild(svg);
  }

  function renderForestChart() {
    const box = document.getElementById("forest-chart");
    box.innerHTML = "";
    const famObj = state.data[state.family] || {};
    const ep = state.endpoint;
    const isPat = ep.startsWith("pat_");
    const metric = ep.endsWith("auroc") ? "macro_auroc" : "macro_f1";

    const items = [];
    for (const [, v] of Object.entries(famObj)) {
      const container = isPat ? v.patient_level : v;
      if (!container) continue;
      const d = container.delta_b_minus_a[metric];
      items.push({ label: v.description, mu: d.delta_mean, lo: d.ci_low, hi: d.ci_high, pH: d.p_value_holm_display });
    }

    if (!items.length) {
      box.innerHTML = `<p class="chart-caption">No patient-level contrasts for this selection.</p>`;
      return;
    }

    const rowH = 38;
    const W = 940, ml = 370, mr = 165, mt = 24, mb = 38;
    const H = mt + mb + items.length * rowH;
    const pw = W - ml - mr;
    const allMin = Math.min(-0.08, ...items.map((x) => x.lo));
    const allMax = Math.max(0.12, ...items.map((x) => x.hi));
    const span = allMax - allMin;
    const xMin = allMin - span * 0.06;
    const xMax = allMax + span * 0.06;
    const mapX = (v) => ml + ((v - xMin) / (xMax - xMin)) * pw;

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Holm-Bonferroni paired bootstrap forest plot" });
    const x0 = mapX(0);
    svg.appendChild(el("line", { x1: x0, y1: mt - 4, x2: x0, y2: H - mb + 4, stroke: "#64748b", "stroke-width": 1.2, "stroke-dasharray": "4 4" }));

    for (let i = 0; i <= 4; i++) {
      const tv = xMin + (i / 4) * (xMax - xMin);
      const tx = mapX(tv);
      svg.appendChild(el("line", { x1: tx, y1: mt, x2: tx, y2: H - mb, stroke: COLORS.grid, "stroke-width": 1 }));
      svg.appendChild(el("text", { x: tx, y: H - mb + 18, "text-anchor": "middle", fill: COLORS.muted, "font-size": 10 }, tv.toFixed(2)));
    }

    items.forEach((it, idx) => {
      const y = mt + idx * rowH + rowH / 2;
      const sigPos = it.lo > 0;
      const sigNeg = it.hi < 0;
      const color = sigPos ? COLORS.int4 : sigNeg ? COLORS.warn : COLORS.meta;

      svg.appendChild(el("text", { x: ml - 14, y: y + 4, "text-anchor": "end", fill: COLORS.ink, "font-size": 11 }, it.label));
      svg.appendChild(el("line", { x1: mapX(it.lo), y1: y, x2: mapX(it.hi), y2: y, stroke: color, "stroke-width": 2.4 }));
      svg.appendChild(el("line", { x1: mapX(it.lo), y1: y - 5, x2: mapX(it.lo), y2: y + 5, stroke: color, "stroke-width": 1.8 }));
      svg.appendChild(el("line", { x1: mapX(it.hi), y1: y - 5, x2: mapX(it.hi), y2: y + 5, stroke: color, "stroke-width": 1.8 }));
      const dot = el("circle", { cx: mapX(it.mu), cy: y, r: 5, fill: color });
      dot.addEventListener("mousemove", (ev) =>
        showTip(ev, `<strong>${it.label}</strong><br>&Delta; = <code>${it.mu >= 0 ? "+" : ""}${it.mu.toFixed(4)}</code> [${it.lo.toFixed(4)}, ${it.hi.toFixed(4)}]<br>p<sub>Holm</sub> = <code>${it.pH}</code>`)
      );
      dot.addEventListener("mouseleave", hideTip);
      svg.appendChild(dot);

      const statText = `${it.mu >= 0 ? "+" : ""}${it.mu.toFixed(4)} (p_H=${it.pH})`;
      svg.appendChild(el("text", { x: W - mr + 14, y: y + 4, fill: COLORS.ink, "font-size": 10.5, "font-family": "JetBrains Mono, monospace" }, statText));
    });
    box.appendChild(svg);
  }

  function renderTable() {
    const rawRows = state.data.tables[state.tab] || [];
    const head = document.getElementById("table-head");
    const body = document.getElementById("table-body");
    const note = document.getElementById("table-footnote");
    if (!rawRows.length) return;

    const cols = Object.keys(rawRows[0]).filter((c) => c !== "experiment_id");
    let rows = rawRows.slice();
    if (state.precFilter !== "all") {
      rows = rows.filter((r) => String(r.Precision || "").startsWith(state.precFilter));
    }
    if (state.search.trim()) {
      const q = state.search.trim().toLowerCase();
      rows = rows.filter((r) => Object.values(r).some((v) => String(v ?? "").toLowerCase().includes(q)));
    }
    if (state.sortCol && cols.includes(state.sortCol)) {
      const k = state.sortCol;
      rows.sort((a, b) => {
        const va = parseFloat(String(a[k]).replace(/[^0-9.\-]/g, ""));
        const vb = parseFloat(String(b[k]).replace(/[^0-9.\-]/g, ""));
        if (!Number.isNaN(va) && !Number.isNaN(vb)) return state.sortAsc ? va - vb : vb - va;
        return state.sortAsc
          ? String(a[k] ?? "").localeCompare(String(b[k] ?? ""))
          : String(b[k] ?? "").localeCompare(String(a[k] ?? ""));
      });
    }

    head.innerHTML = "";
    const trH = document.createElement("tr");
    cols.forEach((col) => {
      const th = document.createElement("th");
      th.textContent = col;
      if (state.sortCol === col) th.className = state.sortAsc ? "sorted" : "sorted desc";
      th.addEventListener("click", () => {
        if (state.sortCol === col) state.sortAsc = !state.sortAsc;
        else {
          state.sortCol = col;
          state.sortAsc = true;
        }
        renderTable();
      });
      trH.appendChild(th);
    });
    head.appendChild(trH);

    body.innerHTML = "";
    rows.forEach((r) => {
      const tr = document.createElement("tr");
      if (r.experiment_id === "effnet_b0_int4_mm") tr.classList.add("row-highlight");
      cols.forEach((col, i) => {
        const td = document.createElement("td");
        if (i >= 2 && col !== "Multimodal" && col !== "Execution Mode") td.className = "num";
        td.textContent = r[col] === null || r[col] === undefined ? "—" : String(r[col]);
        tr.appendChild(td);
      });
      body.appendChild(tr);
    });

    if (state.tab === "table1") {
      note.textContent = "Patient-level metrics average predicted probabilities per unique Patient_id (n = 416 equal weight). Highlighted row: EfficientNet-B0 INT4 LSQ Multimodal (2.9321 MB).";
    } else if (state.tab === "table2") {
      note.textContent = "All quantized models (.dqm) verified for exact CPU pack/unpack round-trip parity (max logit diff = 0.0000000 across all folds).";
    } else {
      note.textContent = "Batch=1 idle sequential latency (15 warmup + 60 timed runs, median ± IQR). Execution mode: PyTorch unpacked float32 fallback (no custom INT4/INT8 TensorRT/NPU kernel).";
    }
  }

  function renderSensitivityChart() {
    const box = document.getElementById("sensitivity-chart");
    box.innerHTML = "";
    const entry = state.data.per_model_sensitivity[state.sensModel];
    if (!entry) return;
    const classes = entry.classes;

    const W = 820, H = 260, ml = 50, mr = 20, mt = 20, mb = 50;
    const pw = W - ml - mr, ph = H - mt - mb;
    const mapY = (v) => mt + ph - v * ph;

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Per-class patient sensitivity with 95% confidence intervals" });
    for (const yv of [0, 0.25, 0.5, 0.75, 1.0]) {
      const y = mapY(yv);
      svg.appendChild(el("line", { x1: ml, y1: y, x2: W - mr, y2: y, stroke: COLORS.grid, "stroke-width": 1 }));
      svg.appendChild(el("text", { x: ml - 8, y: y + 4, "text-anchor": "end", fill: COLORS.muted, "font-size": 10 }, `${(yv * 100).toFixed(0)}%`));
    }

    const slot = pw / classes.length;
    const bw = 54;
    classes.forEach((c, i) => {
      const cx = ml + i * slot + slot / 2;
      const y = mapY(c.sensitivity);
      const bar = el("rect", { x: cx - bw / 2, y, width: bw, height: Math.max(2, mt + ph - y), rx: 3, fill: COLORS.int4, opacity: 0.88 });
      bar.addEventListener("mousemove", (ev) =>
        showTip(
          ev,
          `<strong>${c.name} (${c.short}, n=${c.support})</strong><br>Sensitivity: <code>${(c.sensitivity * 100).toFixed(1)}%</code> [${(c.ci_low * 100).toFixed(1)}%, ${(c.ci_high * 100).toFixed(1)}%]<br>AUROC: <code>${c.auroc}</code> &middot; F1: <code>${c.f1}</code>`
        )
      );
      bar.addEventListener("mouseleave", hideTip);
      svg.appendChild(bar);

      // 95% CI whisker
      svg.appendChild(el("line", { x1: cx, y1: mapY(c.ci_low), x2: cx, y2: mapY(c.ci_high), stroke: "#334155", "stroke-width": 1.8 }));
      svg.appendChild(el("line", { x1: cx - 7, y1: mapY(c.ci_low), x2: cx + 7, y2: mapY(c.ci_low), stroke: "#334155", "stroke-width": 1.8 }));
      svg.appendChild(el("line", { x1: cx - 7, y1: mapY(c.ci_high), x2: cx + 7, y2: mapY(c.ci_high), stroke: "#334155", "stroke-width": 1.8 }));

      svg.appendChild(el("text", { x: cx, y: mapY(c.ci_high) - 6, "text-anchor": "middle", fill: COLORS.ink, "font-size": 10, "font-weight": 600 }, `${(c.sensitivity * 100).toFixed(1)}%`));
      svg.appendChild(el("text", { x: cx, y: mt + ph + 18, "text-anchor": "middle", fill: COLORS.ink, "font-size": 11, "font-weight": 600 }, c.short));
      svg.appendChild(el("text", { x: cx, y: mt + ph + 33, "text-anchor": "middle", fill: COLORS.muted, "font-size": 9.5 }, `n = ${c.support}`));
    });
    box.appendChild(svg);
  }

  function bindControls() {
    document.querySelectorAll("[data-bb]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-bb]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.bb = btn.dataset.bb;
        renderPrecisionChart();
      });
    });

    document.querySelectorAll("[data-mm]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-mm]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.mm = btn.dataset.mm;
        renderPrecisionChart();
      });
    });

    document.getElementById("metric-select").addEventListener("change", (ev) => {
      state.metric = ev.target.value;
      renderPrecisionChart();
    });

    document.querySelectorAll("[data-fam]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-fam]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.family = btn.dataset.fam;
        renderForestChart();
      });
    });

    document.getElementById("contrast-endpoint").addEventListener("change", (ev) => {
      state.endpoint = ev.target.value;
      renderForestChart();
    });

    document.querySelectorAll("[data-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-tab]").forEach((b) => {
          b.classList.remove("active");
          b.setAttribute("aria-selected", "false");
        });
        btn.classList.add("active");
        btn.setAttribute("aria-selected", "true");
        state.tab = btn.dataset.tab;
        state.sortCol = null;
        renderTable();
      });
    });

    document.getElementById("table-prec-filter").addEventListener("change", (ev) => {
      state.precFilter = ev.target.value;
      renderTable();
    });

    document.getElementById("table-search").addEventListener("input", (ev) => {
      state.search = ev.target.value;
      renderTable();
    });

    const sensSelect = document.getElementById("sens-model-select");
    Object.entries(state.data.per_model_sensitivity).forEach(([id, info]) => {
      const opt = document.createElement("option");
      opt.value = id;
      opt.textContent = info.label;
      if (id === state.sensModel) opt.selected = true;
      sensSelect.appendChild(opt);
    });
    sensSelect.addEventListener("change", (ev) => {
      state.sensModel = ev.target.value;
      renderSensitivityChart();
    });
  }

  fetch("data/dermq_bundle.json")
    .then((res) => {
      if (!res.ok) throw new Error(`Failed to load data bundle (HTTP ${res.status})`);
      return res.json();
    })
    .then((data) => {
      state.data = data;
      const byId = Object.fromEntries(data.master_benchmark.map((r) => [r.id, r]));
      const int4 = byId.effnet_b0_int4_mm;
      if (int4) {
        document.getElementById("kpi-size").textContent = `${Number(int4.deployed_mb).toFixed(2)} MB`;
        document.getElementById("kpi-diff").textContent = Number(int4.max_unpack_diff).toFixed(4);
      }
      bindControls();
      renderAuditPanel();
      renderLeakageChart();
      renderPrecisionChart();
      renderParetoChart();
      renderForestChart();
      renderTable();
      renderSensitivityChart();
    })
    .catch((err) => {
      console.error(err);
      document.getElementById("leakage-chart").innerHTML = `<p class="chart-caption">Error loading benchmark data: ${err.message}</p>`;
    });
})();
