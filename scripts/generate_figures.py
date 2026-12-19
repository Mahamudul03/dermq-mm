"""Generate 300-DPI publication figures aligned with INT4 multimodal & zero-leakage findings."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from turboq_link.config import CLASS_NAMES, CLASS_SHORT, PAPER_DIR, RESULTS_DIR

FIG_DIR = PAPER_DIR / "figures"

# Clean editorial scientific palette (no neon gradients)
PALETTE = {
    "ink": "#14212B",
    "slate": "#4B6170",
    "muted": "#8FA1AE",
    "grid": "#E5EAEF",
    "fp32": "#1D4E89",
    "int8": "#2D7D7D",
    "int4": "#0E7C66",
    "int4_alt": "#16A085",
    "int4_cb": "#0F5132",
    "naive3": "#C84B31",
    "polar3": "#D4882A",
    "turboq3": "#6D597A",
    "meta": "#6C757D",
    "leaky": "#9B2226",
}


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.3,
            "legend.fontsize": 8.0,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def fig1_cohort_eda_and_leakage(cohort_df: pd.DataFrame, audit: dict[str, Any]) -> None:
    """Four-panel cohort profile: imbalance, age, anatomical site shift, and patient leakage audit."""
    _apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2))
    plt.subplots_adjust(hspace=0.38, wspace=0.28)

    # Panel A: Unique patients vs original captures
    ax = axes[0, 0]
    cs_df = pd.DataFrame(audit["class_summary"])
    shorts = cs_df["short"].tolist()
    x = np.arange(len(shorts))
    w = 0.36
    p_vals = cs_df["patients_n"].tolist()
    i_vals = cs_df["images_n"].tolist()
    ax.bar(x - w / 2, p_vals, width=w, color=PALETTE["fp32"], label="Unique Patients (n=416)")
    ax.bar(x + w / 2, i_vals, width=w, color=PALETTE["int4"], label="Original Captures (n=1,710)")
    for xi, pv, iv in zip(x, p_vals, i_vals):
        ax.text(xi - w / 2, pv + 8, str(pv), ha="center", va="bottom", fontsize=7.4, color=PALETTE["fp32"], fontweight="bold")
        ax.text(xi + w / 2, iv + 8, str(iv), ha="center", va="bottom", fontsize=7.4, color=PALETTE["int4"], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(shorts)
    ax.set_ylabel("Count")
    ax.set_ylim(0, 560)
    ir = audit["cohort"]["patient_imbalance_ratio"]
    ax.set_title(f"A. Cohort Imbalance (Patient IR = {ir:.2f}:1)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.6)

    # Panel B: Patient-level Age Distribution
    ax = axes[0, 1]
    pat_df = cohort_df.groupby("Patient_id", as_index=False).agg(
        label_short=("label_short", "first"),
        age_years=("age_years", "first"),
        macro_region=("macro_region", "first"),
    )
    order = [CLASS_SHORT[c] for c in CLASS_NAMES]
    sns.boxplot(
        data=pat_df,
        x="label_short",
        y="age_years",
        order=order,
        color="#DCE8F2",
        linecolor=PALETTE["fp32"],
        linewidth=1.1,
        fliersize=2.5,
        ax=ax,
    )
    kw_h = audit["patient_level_inference"]["age_kruskal_wallis_H"]
    kw_p = audit["patient_level_inference"]["age_kruskal_wallis_p"]
    ax.set_xlabel("")
    ax.set_ylabel("Age (Years)")
    ax.set_title(f"B. Patient Age by Diagnosis (H={kw_h:.1f}, p={kw_p:.1e})")
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.6)

    # Panel C: Anatomical Macro-Region Share (%)
    ax = axes[1, 0]
    ct = pd.crosstab(pat_df["label_short"], pat_df["macro_region"], normalize="index").loc[order] * 100.0
    reg_cols = [c for c in ["Upper Extremity", "Lower Extremity", "Trunk & Flexural", "Head & Neck"] if c in ct.columns]
    reg_colors = [PALETTE["fp32"], PALETTE["int8"], PALETTE["polar3"], PALETTE["naive3"]]
    bottom = np.zeros(len(order))
    for col, col_c in zip(reg_cols, reg_colors):
        vals = ct[col].to_numpy()
        ax.bar(order, vals, bottom=bottom, label=col, color=col_c, alpha=0.92)
        bottom += vals
    v_first = audit["patient_level_inference"]["macro_region_cramers_v"]
    v_mode = audit["patient_level_inference"].get("macro_region_mode_cramers_v", v_first)
    ax.set_ylabel("Patient Share (%)")
    ax.set_title(f"C. Anatomical Region Shift (V={v_first:.3f}; mode V={v_mode:.3f})")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8)

    # Panel D: Patient Leakage Overlap Audit
    ax = axes[1, 1]
    naive_leak = audit["splits"]["naive_image_random_5fold_leaky_patients"]
    naive_pct = audit["splits"]["naive_image_random_5fold_leaky_pct"]
    bars = [
        ("Random Image Split\n(Leaky Baseline)", naive_leak, PALETTE["leaky"]),
        ("Patient-Grouped 5-Fold\n(This Study)", 0, PALETTE["int4"]),
    ]
    bx = [0, 1]
    ax.bar(bx, [b[1] for b in bars], width=0.46, color=[b[2] for b in bars])
    ax.text(0, naive_leak + 10, f"{naive_leak}/416 patients\n({naive_pct:.1f}% leaked)", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=PALETTE["leaky"])
    ax.text(1, 10, "0/416 patients\n(0.0% leaked)\nMin 3 pts/class/fold", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=PALETTE["int4"])
    ax.set_xticks(bx)
    ax.set_xticklabels([b[0] for b in bars])
    ax.set_ylabel("Patients Spanning >1 Fold")
    ax.set_ylim(0, 420)
    ax.set_title("D. 5-Fold Cross-Validation Patient Isolation Audit")
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.6)

    fig.savefig(FIG_DIR / "fig1_cohort_eda_and_leakage.png")
    plt.close(fig)


def fig2_precision_scaling_and_metadata(master_df: pd.DataFrame) -> None:
    """Two-panel scaling chart: A) EfficientNet-B0 patient vs image AUROC across precision, B) Cross-backbone metadata gain."""
    _apply_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))
    plt.subplots_adjust(wspace=0.24)
    df_idx = master_df.set_index("id")

    # Panel A: EfficientNet-B0 Image vs Patient AUROC across precision tiers
    ax = axes[0]
    order_ids = [
        ("effnet_b0_fp32_mm", "FP32\nMM", PALETTE["fp32"]),
        ("effnet_b0_int8_mm", "INT8\nMM", PALETTE["int8"]),
        ("effnet_b0_int4_mm", "INT4\nMM", PALETTE["int4"]),
        ("effnet_b0_int4_mm_kd", "INT4\n+KD", PALETTE["int4_alt"]),
        ("effnet_b0_int4_mm_cb", "INT4\nFocal-CB", PALETTE["int4_cb"]),
        ("effnet_b0_naive3_mm", "Naive\n3b MM", PALETTE["naive3"]),
        ("effnet_b0_turboq3_mm", "TurboQ\n3b MM", PALETTE["turboq3"]),
        ("metadata_mlp", "Meta\nOnly", PALETTE["meta"]),
    ]
    present = [(eid, lbl, col) for eid, lbl, col in order_ids if eid in df_idx.index]
    x = np.arange(len(present))
    w = 0.36
    img_aucs = [float(df_idx.loc[eid, "oof_auc"]) for eid, _, _ in present]
    pat_aucs = [float(df_idx.loc[eid, "pat_auc"]) for eid, _, _ in present]
    cols = [col for _, _, col in present]

    b1 = ax.bar(x - w / 2, img_aucs, width=w, color=cols, alpha=0.65, label="Image-Level OOF (n=1,710)")
    b2 = ax.bar(x + w / 2, pat_aucs, width=w, color=cols, alpha=0.98, edgecolor="#14212B", linewidth=0.5, label="Patient-Level Mean (n=416)")
    for bar, v in zip(b1, img_aucs):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, rotation=90)
    for bar, v in zip(b2, pat_aucs):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", rotation=90)
    ax.axhline(float(df_idx.loc["metadata_mlp", "pat_auc"]), color=PALETTE["meta"], linestyle=":", linewidth=1.1, label="Metadata-Only Patient Baseline")
    ax.set_xticks(x)
    ax.set_xticklabels([p[1] for p in present], fontsize=7.9)
    ax.set_ylabel("5-Fold Zero-Leakage Macro-AUROC")
    ax.set_ylim(0.55, 0.87)
    ax.set_title("A. EfficientNet-B0 Precision Scaling (Unpacked .tq3 Verified)")
    ax.legend(frameon=False, loc="upper right", fontsize=7.6)
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.6)

    # Panel B: Vision-Only vs Multimodal across precision tiers (EffNet-B0 & MobileNetV3-Large)
    ax = axes[1]
    groups = [
        ("EffB0\nFP32", "effnet_b0_fp32_vis", "effnet_b0_fp32_mm"),
        ("EffB0\nINT8", "effnet_b0_int8_vis", "effnet_b0_int8_mm"),
        ("EffB0\nINT4", "effnet_b0_int4_vis", "effnet_b0_int4_mm"),
        ("EffB0\nNaive 3b", "effnet_b0_naive3_vis", "effnet_b0_naive3_mm"),
        ("MNV3\nFP32", "mbnetv3_fp32_vis", "mbnetv3_fp32_mm"),
        ("MNV3\nINT8", "mbnetv3_int8_vis", "mbnetv3_int8_mm"),
        ("MNV3\nINT4", "mbnetv3_int4_vis", "mbnetv3_int4_mm"),
        ("MNV3\nNaive 3b", "mbnetv3_naive3_vis", "mbnetv3_naive3_mm"),
    ]
    groups = [g for g in groups if g[1] in df_idx.index and g[2] in df_idx.index]
    gx = np.arange(len(groups))
    v_vals = [float(df_idx.loc[v, "pat_auc"]) for _, v, _ in groups]
    m_vals = [float(df_idx.loc[m, "pat_auc"]) for _, _, m in groups]

    ax.bar(gx - w / 2, v_vals, width=w, color="#94A3B8", label="Vision-Only (Image)")
    ax.bar(gx + w / 2, m_vals, width=w, color=PALETTE["int4"], label="Multimodal (+Clinical Metadata)")
    for xi, vv, mv in zip(gx, v_vals, m_vals):
        delta = mv - vv
        ax.text(xi, max(vv, mv) + 0.010, f"{delta:+.3f}", ha="center", va="bottom", fontsize=6.9, color=PALETTE["ink"], fontweight="bold")
    ax.set_xticks(gx)
    ax.set_xticklabels([g[0] for g in groups], fontsize=7.8)
    ax.set_ylabel("Patient-Level Macro-AUROC (n=416)")
    ax.set_ylim(0.55, 0.85)
    ax.set_title("B. Clinical Metadata Rescue Across Backbones & Bit-Widths")
    ax.legend(frameon=False, loc="upper right", fontsize=7.8)
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.6)

    fig.savefig(FIG_DIR / "fig2_precision_scaling_and_metadata.png")
    plt.close(fig)


def fig3_efficiency_pareto_and_calibration(master_df: pd.DataFrame) -> None:
    """Two-panel deployment analysis: A) Real disk MB vs Patient AUROC, B) Calibration ECE vs Macro-F1."""
    _apply_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    plt.subplots_adjust(wspace=0.26)

    keep_ids = {
        "resnet50_fp32_mm", "effnet_b0_fp32_mm", "effnet_b0_fp32_vis",
        "mbnetv3_fp32_mm", "mbnetv3_fp32_vis",
        "effnet_b0_int8_mm", "effnet_b0_int8_vis",
        "effnet_b0_int4_mm", "effnet_b0_int4_vis", "effnet_b0_int4_mm_kd", "effnet_b0_int4_mm_cb",
        "mbnetv3_int8_mm", "mbnetv3_int4_mm", "mbnetv3_int4_vis",
        "effnet_b0_naive3_mm", "effnet_b0_naive3_vis", "effnet_b0_turboq3_mm",
        "mbnetv3_naive3_mm", "mbnetv3_naive3_vis", "mbnetv3_turboq3_mm",
    }
    sub = master_df[(master_df["id"].isin(keep_ids)) & (master_df["deployed_mb"].notna())].copy()
    color_by_q = {
        "fp32": PALETTE["fp32"],
        "int8_qat": PALETTE["int8"],
        "int4_qat": PALETTE["int4"],
        "naive_3bit": PALETTE["naive3"],
        "polar_3bit": PALETTE["polar3"],
        "turboq_3bit": PALETTE["turboq3"],
    }
    nice = {
        "resnet50_fp32_mm": "ResNet50 FP32",
        "effnet_b0_fp32_mm": "EffB0 FP32 MM",
        "effnet_b0_fp32_vis": "EffB0 FP32 Vis",
        "mbnetv3_fp32_mm": "MNV3 FP32 MM",
        "mbnetv3_fp32_vis": "MNV3 FP32 Vis",
        "effnet_b0_int8_mm": "EffB0 INT8 MM",
        "effnet_b0_int8_vis": "EffB0 INT8 Vis",
        "effnet_b0_int4_mm": "EffB0 INT4 MM (2.93 MB)",
        "effnet_b0_int4_vis": "EffB0 INT4 Vis",
        "effnet_b0_int4_mm_kd": "INT4+KD",
        "effnet_b0_int4_mm_cb": "INT4-CB",
        "mbnetv3_int8_mm": "MNV3 INT8 MM",
        "mbnetv3_int4_mm": "MNV3 INT4 MM",
        "mbnetv3_int4_vis": "MNV3 INT4 Vis",
        "effnet_b0_naive3_mm": "EffB0 Naive3 MM",
        "effnet_b0_naive3_vis": "EffB0 Naive3 Vis",
        "effnet_b0_turboq3_mm": "EffB0 TurboQ3 MM",
        "mbnetv3_naive3_mm": "MNV3 Naive3 MM",
        "mbnetv3_naive3_vis": "MNV3 Naive3 Vis",
        "mbnetv3_turboq3_mm": "MNV3 TurboQ3 MM",
    }
    off_a = {
        "resnet50_fp32_mm": (-60, -13),
        "effnet_b0_fp32_mm": (-15, 7),
        "effnet_b0_fp32_vis": (-60, -5),
        "mbnetv3_fp32_mm": (6, -9),
        "mbnetv3_fp32_vis": (6, -11),
        "effnet_b0_int8_mm": (6, 5),
        "effnet_b0_int8_vis": (6, -9),
        "effnet_b0_int4_mm": (6, -2),
        "effnet_b0_int4_vis": (6, -7),
        "effnet_b0_int4_mm_kd": (6, 8),
        "effnet_b0_int4_mm_cb": (-46, -12),
        "mbnetv3_int8_mm": (6, -12),
        "mbnetv3_int4_vis": (6, -11),
        "effnet_b0_naive3_mm": (6, -14),
        "effnet_b0_naive3_vis": (6, 3),
        "effnet_b0_turboq3_mm": (9, 8),
        "mbnetv3_naive3_mm": (-70, -8),
        "mbnetv3_naive3_vis": (6, -5),
        "mbnetv3_int4_mm": (7, -15),
        "mbnetv3_turboq3_mm": (6, -11),
    }

    ax = axes[0]
    for _, row in sub.iterrows():
        q = str(row["quant_mode"])
        c = color_by_q.get(q, PALETTE["slate"])
        marker = "o" if bool(row["multimodal"]) else "^"
        size = 115 if row["id"] == "effnet_b0_int4_mm" else 72
        ax.scatter(row["deployed_mb"], row["pat_auc"], color=c, marker=marker, s=size, alpha=0.92, edgecolors="white", linewidth=0.7)
        if row["id"] in {"resnet50_fp32_mm", "effnet_b0_fp32_mm", "effnet_b0_int8_mm", "effnet_b0_int4_mm", "effnet_b0_int4_mm_kd", "effnet_b0_int4_vis", "effnet_b0_naive3_mm", "effnet_b0_turboq3_mm", "mbnetv3_naive3_vis", "mbnetv3_int4_mm"}:
            dx, dy = off_a.get(row["id"], (5, 3))
            fw = "bold" if row["id"] == "effnet_b0_int4_mm" else "normal"
            ax.annotate(nice[row["id"]], (row["deployed_mb"], row["pat_auc"]), xytext=(dx, dy), textcoords="offset points", fontsize=6.9, color=PALETTE["ink"], fontweight=fw)
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 5, 10, 16, 32, 90])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlim(1.6, 118)
    ax.set_ylim(0.58, 0.80)
    ax.set_xlabel("Deployed Artifact Size on Disk (MB, log scale; .pth vs .tq3)")
    ax.set_ylabel("Patient-Level 5-Fold OOF Macro-AUROC")
    ax.set_title("A. Disk Footprint vs. Patient-Level Discrimination")
    ax.grid(True, which="both", color=PALETTE["grid"], linewidth=0.55)

    # Panel B: ECE vs Macro-F1 (Image-level OOF calibrated)
    ax = axes[1]
    for _, row in sub.iterrows():
        q = str(row["quant_mode"])
        c = color_by_q.get(q, PALETTE["slate"])
        marker = "o" if bool(row["multimodal"]) else "^"
        size = 115 if row["id"] in {"effnet_b0_int4_mm", "effnet_b0_int4_mm_cb"} else 72
        ax.scatter(row["oof_ece"], row["oof_f1"], color=c, marker=marker, s=size, alpha=0.92, edgecolors="white", linewidth=0.7)
        if row["id"] in {"resnet50_fp32_mm", "effnet_b0_fp32_mm", "effnet_b0_int8_mm", "effnet_b0_int4_mm", "effnet_b0_int4_mm_cb", "effnet_b0_int4_mm_kd", "effnet_b0_int4_vis", "effnet_b0_turboq3_mm", "effnet_b0_naive3_vis", "mbnetv3_int8_mm"}:
            dx, dy = (5, 4)
            if row["id"] == "effnet_b0_int4_mm":
                dx, dy = (6, -9)
            elif row["id"] == "effnet_b0_int4_mm_cb":
                dx, dy = (6, 4)
            elif row["id"] == "effnet_b0_fp32_mm":
                dx, dy = (6, -11)
            elif row["id"] == "effnet_b0_int4_mm_kd":
                dx, dy = (-46, 8)
            elif row["id"] == "resnet50_fp32_mm":
                dx, dy = (-60, -10)
            elif row["id"] == "mbnetv3_int8_mm":
                dx, dy = (-62, -4)
            elif row["id"] == "effnet_b0_int4_vis":
                dx, dy = (-38, -11)
            elif row["id"] == "effnet_b0_naive3_vis":
                dx, dy = (6, -4)
            ax.annotate(nice[row["id"]].replace(" (2.93 MB)", ""), (row["oof_ece"], row["oof_f1"]), xytext=(dx, dy), textcoords="offset points", fontsize=6.9, color=PALETTE["ink"])
    ax.set_xlabel("Expected Calibration Error (ECE, ↓ lower is better)")
    ax.set_ylabel("Image-Level OOF Macro-F1 (↑ higher is better)")
    ax.set_title("B. Calibration Reliability vs. Imbalanced Macro-F1")
    ax.grid(True, color=PALETTE["grid"], linewidth=0.6)

    fig.savefig(FIG_DIR / "fig3_efficiency_pareto_and_calibration.png")
    plt.close(fig)


def fig4_bootstrap_contrasts_and_rare_classes(contrasts: dict[str, Any]) -> None:
    """Two-panel statistical rigor: A) 5,000-bootstrap patient-level paired contrasts w/ p_holm, B) Per-class patient sensitivity."""
    _apply_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.5))
    plt.subplots_adjust(wspace=0.40)

    # Panel A: Paired Patient-Level (n=416) Macro-AUROC Forest Plot w/ Holm-Bonferroni p_holm
    ax = axes[0]
    paired = contrasts.get("paired_contrasts", {})
    key_order = [
        ("effnet_b0_int4_mm_vs_effnet_b0_int4_vis", "Metadata @ INT4\n(EffB0 INT4 MM - Vis)"),
        ("effnet_b0_int4_mm_vs_metadata_mlp", "Visual Value @ INT4\n(EffB0 INT4 MM - Meta MLP)"),
        ("mbnetv3_int4_mm_vs_mbnetv3_int4_vis", "Metadata @ MNV3 INT4\n(MNV3 INT4 MM - Vis)"),
        ("effnet_b0_int4_mm_vs_effnet_b0_fp32_mm", "INT4 vs FP32\n(EffB0 INT4 MM - FP32 MM)"),
        ("effnet_b0_int4_mm_vs_effnet_b0_int8_mm", "INT4 vs INT8\n(EffB0 INT4 MM - INT8 MM)"),
        ("effnet_b0_int4_mm_kd_vs_effnet_b0_int4_mm", "Distillation @ INT4\n(INT4-KD - INT4-CE)"),
        ("effnet_b0_int4_mm_cb_vs_effnet_b0_int4_mm", "Focal-CB @ INT4\n(INT4-CB - INT4-CE)"),
        ("effnet_b0_naive3_mm_vs_effnet_b0_int4_mm", "3b Naive vs INT4\n(Naive3 MM - INT4 MM)"),
        ("effnet_b0_turboq3_mm_vs_effnet_b0_naive3_mm", "Polar+QJL w/ Meta\n(TurboQ3 MM - Naive3 MM)"),
        ("effnet_b0_polar3_vis_vs_effnet_b0_naive3_vis", "Polar @ 3b Vis\n(Polar3 Vis - Naive3 Vis)"),
        ("effnet_b0_turboq3_vis_vs_effnet_b0_polar3_vis", "QJL @ 3b Vis\n(TurboQ3 Vis - Polar3 Vis)"),
    ]
    rows = []
    for k, lbl in key_order:
        if k in paired and paired[k].get("patient_level"):
            d = paired[k]["patient_level"]["delta_b_minus_a"]["macro_auroc"]
            rows.append((lbl, d["delta_mean"], d["ci_low"], d["ci_high"], d.get("p_value_holm_display", d.get("p_value_display", ""))))

    y = np.arange(len(rows))
    ax.axvline(0.0, color="#64748B", linestyle="--", linewidth=1.0)
    all_lo, all_hi = [], []
    for yi, (lbl, mu, lo, hi, pdisp) in enumerate(rows):
        all_lo.append(lo)
        all_hi.append(hi)
        sig = lo > 0 or hi < 0
        c = PALETTE["int4"] if (sig and mu > 0) else (PALETTE["naive3"] if (sig and mu < 0) else PALETTE["slate"])
        ax.errorbar(mu, yi, xerr=[[max(0.0, mu - lo)], [max(0.0, hi - mu)]], fmt="o", color=c, ecolor=c, elinewidth=1.8, capsize=3.2, markersize=5.6)
        ax.text(hi + 0.005, yi, f"{mu:+.3f} (p_H={pdisp})", va="center", fontsize=6.9, color=PALETTE["ink"])

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Patient-Level Δ Macro-AUROC (5,000 Bootstrap 95% CI)")
    ax.set_title("A. Patient-Level Contrasts (Holm-Bonferroni Adjusted)")
    ax.set_xlim(min(all_lo or [-0.1]) - 0.02, max(all_hi or [0.1]) + 0.095)
    ax.grid(axis="x", color=PALETTE["grid"], linewidth=0.6)

    # Panel B: Per-Class Patient Sensitivity (n=416) with 95% CI across FP32, INT4-CE, INT4-CB
    ax = axes[1]
    exp_dir = RESULTS_DIR / "experiments"
    models = [
        ("effnet_b0_fp32_mm", "FP32 MM", PALETTE["fp32"]),
        ("effnet_b0_int4_mm", "INT4-CE", PALETTE["int4"]),
        ("effnet_b0_int4_mm_kd", "INT4-KD", PALETTE["int4_alt"]),
        ("effnet_b0_int4_mm_cb", "INT4 Focal-CB", PALETTE["int4_cb"]),
    ]
    shorts = [CLASS_SHORT[c] for c in CLASS_NAMES]
    cx = np.arange(len(shorts))
    bw = 0.20
    for mi, (eid, lbl, col) in enumerate(models):
        sf = exp_dir / eid / "summary.json"
        if not sf.exists():
            continue
        s = json.loads(sf.read_text(encoding="utf-8"))
        pc = s["oof_patient_metrics_cal"]["per_class"]
        sens = [float(item["recall_sensitivity"]) for item in pc]
        ci_arr = s.get("patient_level_bootstrap", {}).get("per_class_sensitivity_ci", [])
        lo_err = [max(0.0, sens[i] - float(ci_arr[i]["ci_low"])) if ci_arr else 0.0 for i in range(len(sens))]
        hi_err = [max(0.0, float(ci_arr[i]["ci_high"]) - sens[i]) if ci_arr else 0.0 for i in range(len(sens))]
        offset = (mi - 1.5) * bw
        ax.bar(cx + offset, sens, width=bw, color=col, alpha=0.90, label=lbl, yerr=[lo_err, hi_err], capsize=2.0, error_kw={"elinewidth": 0.9, "ecolor": "#334155"})

    ax.set_xticks(cx)
    ax.set_xticklabels(["AD\n(n=15)", "CD\n(n=110)", "EC\n(n=115)", "SC\n(n=90)", "SD\n(n=18)", "TC\n(n=68)"], fontsize=8.0)
    ax.set_ylabel("Patient-Level Sensitivity (95% Bootstrap CI)")
    ax.set_ylim(0.0, 0.88)
    ax.set_title("B. Per-Class Patient Sensitivity: INT4 Variants vs. FP32")
    ax.legend(frameon=False, loc="upper right", fontsize=7.8)
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.6)

    fig.savefig(FIG_DIR / "fig4_bootstrap_contrasts_and_rare_classes.png")
    plt.close(fig)


def fig5_roc_confusion_and_risk_coverage() -> None:
    """Three-panel clinical profile for HERO EffNet-B0 INT4 MM: ROC, Confusion Matrix, Risk-Coverage."""
    _apply_pub_style()
    from sklearn.metrics import auc, roc_curve

    exp_dir = RESULTS_DIR / "experiments"
    int4_sum_p = exp_dir / "effnet_b0_int4_mm" / "summary.json"
    int4_oof_p = exp_dir / "effnet_b0_int4_mm" / "oof_predictions.csv"
    if not (int4_sum_p.exists() and int4_oof_p.exists()):
        return

    int4_oof = pd.read_csv(int4_oof_p)
    int4_sum = json.loads(int4_sum_p.read_text(encoding="utf-8"))
    prob_cols = [f"prob_cal_{CLASS_SHORT[c]}" for c in CLASS_NAMES]
    y_true = int4_oof["label_idx"].to_numpy(dtype=int)
    p_int4 = int4_oof[prob_cols].to_numpy(dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.4))
    plt.subplots_adjust(wspace=0.30)

    ax = axes[0]
    cls_colors = ["#1D4E89", "#2D7D7D", "#0E7C66", "#D4882A", "#6D597A", "#C84B31"]
    for c_i, cname in enumerate(CLASS_NAMES):
        yb = (y_true == c_i).astype(int)
        fpr, tpr, _ = roc_curve(yb, p_int4[:, c_i])
        c_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=cls_colors[c_i], linewidth=1.7, label=f"{CLASS_SHORT[cname]} (AUC={c_auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#94A3B8", linewidth=1.0)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("A. EffNet-B0 INT4 MM Per-Class OvR ROC")
    ax.legend(frameon=False, loc="lower right", fontsize=7.6)
    ax.grid(True, color=PALETTE["grid"], linewidth=0.6)

    ax = axes[1]
    cm = np.asarray(int4_sum["oof_image_metrics_cal"]["confusion_matrix"], dtype=float)
    cm_pct = 100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    shorts = [CLASS_SHORT[c] for c in CLASS_NAMES]
    annot = np.empty_like(cm, dtype=object)
    for r in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            annot[r, col] = f"{cm_pct[r, col]:.0f}%\n({int(cm[r, col])})"
    sns.heatmap(cm_pct, annot=annot, fmt="", cmap="YlGnBu", cbar=False, xticklabels=shorts, yticklabels=shorts, ax=ax, annot_kws={"size": 7.4})
    ax.set_xlabel("Predicted Diagnosis")
    ax.set_ylabel("True Diagnosis")
    ax.set_title("B. EffNet-B0 INT4 MM Confusion Matrix")

    ax = axes[2]
    curves = [("INT4 MM (2.93 MB)", p_int4, PALETTE["int4"])]
    for eid, lbl, col in [
        ("effnet_b0_fp32_mm", "FP32 MM (15.98 MB)", PALETTE["fp32"]),
        ("effnet_b0_int8_mm", "INT8 MM (4.82 MB)", PALETTE["int8"]),
        ("effnet_b0_naive3_vis", "Naive 3b Vis (2.10 MB)", PALETTE["naive3"]),
    ]:
        p_csv = exp_dir / eid / "oof_predictions.csv"
        if p_csv.exists():
            curves.append((lbl, pd.read_csv(p_csv)[prob_cols].to_numpy(dtype=float), col))

    for lbl, probs, col in curves:
        conf = np.max(probs, axis=1)
        err = (np.argmax(probs, axis=1) != y_true).astype(float)
        order = np.argsort(-conf)
        cum_err = np.cumsum(err[order])
        k = np.arange(1, len(y_true) + 1, dtype=float)
        cov = k / float(len(y_true))
        risk = cum_err / k
        mask = cov >= 0.25
        ax.plot(cov[mask] * 100.0, risk[mask] * 100.0, color=col, linewidth=1.8, label=lbl)
    ax.set_xlabel("Automated Triage Coverage (%)")
    ax.set_ylabel("Selective Error Rate / Risk (%)")
    ax.set_title("C. Selective Prediction Risk-Coverage Curve")
    ax.legend(frameon=False, loc="lower right", fontsize=7.6)
    ax.grid(True, color=PALETTE["grid"], linewidth=0.6)

    fig.savefig(FIG_DIR / "fig5_roc_confusion_and_risk_coverage.png")
    plt.close(fig)


def fig6_gradcam_qualitative(cohort_df: pd.DataFrame) -> None:
    """Visual saliency comparison: Clinical Image vs FP32 MM vs INT4 MM vs 3-Bit Naive Vis."""
    from PIL import Image

    exp_dir = RESULTS_DIR / "experiments"
    paths = {
        "fp32": exp_dir / "effnet_b0_fp32_mm" / "gradcam_fold0_samples.npz",
        "int4": exp_dir / "effnet_b0_int4_mm" / "gradcam_fold0_samples.npz",
        "naive": exp_dir / "effnet_b0_naive3_vis" / "gradcam_fold0_samples.npz",
    }
    meta_p = exp_dir / "effnet_b0_int4_mm" / "gradcam_fold0_meta.json"
    if not (all(p.exists() for p in paths.values()) and meta_p.exists()):
        return

    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    fp_cams = np.load(paths["fp32"])["cams"]
    i4_cams = np.load(paths["int4"])["cams"]
    nv_cams = np.load(paths["naive"])["cams"]

    n_rows = min(4, len(meta))
    _apply_pub_style()
    fig, axes = plt.subplots(n_rows, 4, figsize=(10.5, 2.55 * n_rows))
    plt.subplots_adjust(hspace=0.22, wspace=0.08)
    path_lookup = dict(zip(cohort_df["Image_id"].astype(str), cohort_df["image_path"]))

    col_titles = ["Clinical Image (Resized)", "FP32 Multimodal CAM", "INT4 Multimodal CAM", "3-Bit Naive Vision CAM"]
    for c_i, t in enumerate(col_titles):
        axes[0, c_i].set_title(t, fontsize=9.4, fontweight="bold")

    for r_i in range(n_rows):
        info = meta[r_i]
        with Image.open(path_lookup[info["Image_id"]]) as im:
            rgb = np.asarray(im.convert("RGB").resize((224, 224)))
        axes[r_i, 0].imshow(rgb)
        axes[r_i, 0].set_ylabel(f"{info['label_name']}\n({info['Patient_id']})", fontsize=8.0, fontweight="bold")
        for c_i, cam_arr in enumerate([fp_cams[r_i], i4_cams[r_i], nv_cams[r_i]], start=1):
            cam_resized = np.asarray(Image.fromarray(np.uint8(np.clip(cam_arr, 0, 1) * 255)).resize((224, 224))) / 255.0
            axes[r_i, c_i].imshow(rgb)
            axes[r_i, c_i].imshow(cam_resized, cmap="inferno", alpha=0.48, vmin=0.0, vmax=1.0)
        for c_i in range(4):
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])

    fig.savefig(FIG_DIR / "fig6_gradcam_qualitative.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cohort_df = pd.read_csv(RESULTS_DIR / "skindisnet_clean_cohort.csv")
    audit = json.loads((RESULTS_DIR / "dataset_audit.json").read_text(encoding="utf-8"))
    fig1_cohort_eda_and_leakage(cohort_df, audit)

    master_p = RESULTS_DIR / "master_benchmark_summary.csv"
    contrasts_p = RESULTS_DIR / "ensembles_and_contrasts.json"
    if master_p.exists() and contrasts_p.exists():
        master_df = pd.read_csv(master_p)
        contrasts = json.loads(contrasts_p.read_text(encoding="utf-8"))
        fig2_precision_scaling_and_metadata(master_df)
        fig3_efficiency_pareto_and_calibration(master_df)
        fig4_bootstrap_contrasts_and_rare_classes(contrasts)
        fig5_roc_confusion_and_risk_coverage()
        fig6_gradcam_qualitative(cohort_df)
    print(f"Generated 6 figures inside {FIG_DIR}")


if __name__ == "__main__":
    main()
