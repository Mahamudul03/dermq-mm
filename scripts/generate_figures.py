"""Generate 300-DPI publication figures for Computers in Biology and Medicine & web dashboard."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from turboq_link.config import CLASS_NAMES, CLASS_SHORT, PAPER_DIR, RESULTS_DIR

FIG_DIR = PAPER_DIR / "figures"

# Restraint, clean editorial scientific palette (no AI-slop neon gradients)
PALETTE = {
    "ink": "#14212B",
    "slate": "#4B6170",
    "muted": "#8FA1AE",
    "grid": "#E5EAEF",
    "fp32": "#1D4E89",
    "int8": "#2D7D7D",
    "int4": "#6C757D",
    "naive3": "#C84B31",
    "polar3": "#D4882A",
    "turboq": "#0E7C66",
    "meta": "#6C5B7B",
    "leaky": "#9B2226",
}


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def fig1_cohort_eda_and_leakage(cohort_df: pd.DataFrame, audit: dict[str, Any]) -> None:
    """Four-panel clinical cohort profile + patient-vs-image imbalance + age + location Cramer's V + leakage map."""
    _apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    plt.subplots_adjust(hspace=0.36, wspace=0.28)

    # Panel A: Patients vs Originals vs Offline Augmented Trap
    ax = axes[0, 0]
    cs_df = pd.DataFrame(audit["class_summary"])
    shorts = cs_df["short"].tolist()
    x = np.arange(len(shorts))
    w = 0.36
    p_vals = cs_df["patients_n"].tolist()
    i_vals = cs_df["images_n"].tolist()
    ax.bar(x - w / 2, p_vals, width=w, color=PALETTE["fp32"], label="Unique Patients (n=416)")
    ax.bar(x + w / 2, i_vals, width=w, color=PALETTE["int8"], label="Original Captures (n=1,710)")
    for xi, pv, iv in zip(x, p_vals, i_vals):
        ax.text(xi - w / 2, pv + 8, str(pv), ha="center", va="bottom", fontsize=7.5, color=PALETTE["fp32"], fontweight="bold")
        ax.text(xi + w / 2, iv + 8, str(iv), ha="center", va="bottom", fontsize=7.5, color=PALETTE["int8"], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(shorts)
    ax.set_ylabel("Count")
    ax.set_ylim(0, 620)
    ax.set_title("A. Cohort Imbalance (Patient IR = 7.67:1)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.6)

    # Panel B: Patient-level Age Distribution (Kruskal-Wallis H=60.76, p=8.46e-12)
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
    ax.set_title(f"B. Patient Age by Class (Kruskal-Wallis H={kw_h:.1f}, p={kw_p:.1e})")
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.6)

    # Panel C: Anatomical Macro-Region Share (%) by Class
    ax = axes[1, 0]
    ct = pd.crosstab(pat_df["label_short"], pat_df["macro_region"], normalize="index").loc[order] * 100.0
    reg_cols = ["Upper Extremity", "Lower Extremity", "Trunk & Flexural", "Head & Neck"]
    reg_cols = [c for c in reg_cols if c in ct.columns]
    reg_colors = [PALETTE["fp32"], PALETTE["int8"], PALETTE["polar3"], PALETTE["naive3"]]
    bottom = np.zeros(len(order))
    for col, col_c in zip(reg_cols, reg_colors):
        vals = ct[col].to_numpy()
        ax.bar(order, vals, bottom=bottom, label=col, color=col_c, alpha=0.9)
        bottom += vals
    v_reg = audit["patient_level_inference"]["macro_region_cramers_v"]
    ax.set_ylabel("Patient Share (%)")
    ax.set_title(f"C. Anatomical Region Shift (Cramer's V={v_reg:.3f}, p=5.7e-32)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8)

    # Panel D: Patient Leakage Overlap Audit Across Split Strategies
    ax = axes[1, 1]
    naive_leak = audit["splits"]["naive_image_random_5fold_leaky_patients"]
    naive_pct = audit["splits"]["naive_image_random_5fold_leaky_pct"]
    bars = [
        ("Random Image Split\n(Leaky Baseline)", naive_leak, PALETTE["leaky"]),
        ("Nested Patient Split\n(This Study)", 0, PALETTE["turboq"]),
    ]
    bx = [0, 1]
    vals = [b[1] for b in bars]
    cols = [b[2] for b in bars]
    ax.bar(bx, vals, width=0.48, color=cols)
    ax.text(0, naive_leak + 10, f"{naive_leak}/416 patients\n({naive_pct:.1f}% leaked)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PALETTE["leaky"])
    ax.text(1, 10, "0/416 patients\n(0.0% leaked)\nMin 3 pts/class/fold", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PALETTE["turboq"])
    ax.set_xticks(bx)
    ax.set_xticklabels([b[0] for b in bars])
    ax.set_ylabel("Patients Spanning >1 Fold")
    ax.set_ylim(0, 420)
    ax.set_title("D. 5-Fold Cross-Validation Patient Isolation Audit")
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.6)

    fig.savefig(FIG_DIR / "fig1_cohort_eda_and_leakage.png")
    plt.close(fig)


def fig2_precision_scaling_and_ablation(master_df: pd.DataFrame, contrasts: dict[str, Any]) -> None:
    """Two-panel core result: A) Precision scaling trajectory (FP32->INT8->4b->3b Naive vs Polar vs TurboQ), B) Paired component ablation."""
    _apply_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))
    plt.subplots_adjust(wspace=0.58)

    df_idx = master_df.set_index("id")

    # Panel A: Bit-width trajectory on EfficientNet-B0 Multimodal + Vision vs TurboQ-Link
    ax = axes[0]
    order_ids = [
        ("effnet_b0_fp32_mm", "FP32\n(32b)", PALETTE["fp32"]),
        ("effnet_b0_int8_mm", "INT8\n(8b)", PALETTE["int8"]),
        ("effnet_b0_int4_mm", "LSQ\n(4b)", PALETTE["int4"]),
        ("effnet_b0_naive3_vis", "Naive\n3b Vis", PALETTE["naive3"]),
        ("effnet_b0_naive3_mm", "Naive\n3b MM", "#DF7857"),
        ("effnet_b0_polar3_mm", "Polar\n3b MM", PALETTE["polar3"]),
        ("effnet_b0_turboq3_mm", "TurboQ-Link\n3b MM", PALETTE["turboq"]),
    ]
    present = [(eid, lbl, col) for eid, lbl, col in order_ids if eid in df_idx.index]
    x = np.arange(len(present))
    aucs = [float(df_idx.loc[eid, "oof_auc"]) for eid, _, _ in present]
    f1s = [float(df_idx.loc[eid, "oof_f1"]) for eid, _, _ in present]
    cols = [c for _, _, c in present]

    w = 0.36
    b1 = ax.bar(x - w / 2, aucs, width=w, color=cols, alpha=0.95, label="Macro-AUROC")
    b2 = ax.bar(x + w / 2, f1s, width=w, color=cols, alpha=0.50, hatch="//", edgecolor="#222", linewidth=0.5, label="Macro-F1")
    for bar, v in zip(b1, aucs):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    for bar, v in zip(b2, f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0)

    ax.set_xticks(x)
    ax.set_xticklabels([p[1] for p in present], fontsize=8)
    ax.set_ylabel("5-Fold Patient-Wise OOF Score")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("A. EfficientNet-B0 Precision Scaling & Recovery Trajectory")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.6)

    # Panel B: Paired Bootstrap Delta AUROC Forest Plot (95% CI)
    ax = axes[1]
    paired = contrasts.get("paired_contrasts", {})
    plot_items = []
    label_map = {
        "effnet_b0_polar3_vis_vs_effnet_b0_naive3_vis": "Polar Geometry\n(3b Polar - Naive Vis)",
        "effnet_b0_turboq3_vis_vs_effnet_b0_polar3_vis": "Damped QJL Residual\n(3b Polar+QJL - Polar)",
        "effnet_b0_turboq3_mm_vs_effnet_b0_naive3_mm": "Polar+QJL w/ Metadata\n(TurboQ-Link - Naive MM)",
        "effnet_b0_turboq3_mm_vs_effnet_b0_turboq3_vis": "Metadata @ 3b Polar+QJL\n(TurboQ MM - Vis)",
        "effnet_b0_fp32_mm_vs_effnet_b0_fp32_vis": "Metadata @ FP32\n(FP32 MM - Vis)",
        "effnet_b0_turboq3_mm_vs_effnet_b0_naive3_vis": "Full TurboQ-Link Gain\n(TurboQ MM - Naive Vis)",
        "mbnetv3_turboq3_mm_vs_mbnetv3_naive3_vis": "MobileNetV3 Transfer\n(MNV3 TurboQ - Naive)",
        "effnet_b0_leaky_random_vs_effnet_b0_fp32_mm": "Leakage Inflation Trap\n(Random - Patient Split)",
    }
    for key, nice in label_map.items():
        if key in paired:
            d = paired[key]["delta_b_minus_a"]["macro_auroc"]
            plot_items.append((nice, d["delta_mean"], d["ci_low"], d["ci_high"], d["p_value"], key))

    y = np.arange(len(plot_items))
    ax.axvline(0.0, color="#64748B", linestyle="--", linewidth=1.0)
    for yi, (lbl, mu, lo, hi, pval, key) in enumerate(plot_items):
        c = PALETTE["leaky"] if "leaky" in key else (PALETTE["turboq"] if mu >= 0 else PALETTE["naive3"])
        ax.errorbar(
            mu,
            yi,
            xerr=[[max(0.0, mu - lo)], [max(0.0, hi - mu)]],
            fmt="o",
            color=c,
            ecolor=c,
            elinewidth=1.9,
            capsize=3.5,
            markersize=6.0,
        )
        ax.text(
            hi + 0.008,
            yi,
            f"{mu:+.3f} [{lo:+.3f}, {hi:+.3f}]",
            va="center",
            fontsize=7.3,
            color=PALETTE["ink"],
        )

    ax.set_yticks(y)
    ax.set_yticklabels([p[0] for p in plot_items], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Δ Macro-AUROC (2,000-Cluster Bootstrap 95% CI)")
    ax.set_title("B. Component Contrasts & Patient-Leakage Inflation")
    all_hi = [p[3] for p in plot_items] or [0.1]
    all_lo = [p[2] for p in plot_items] or [-0.1]
    ax.set_xlim(min(-0.07, min(all_lo) - 0.02), max(all_hi) + 0.20)
    ax.grid(axis="x", color=PALETTE["grid"], linewidth=0.6)

    fig.savefig(FIG_DIR / "fig2_precision_scaling_and_ablation.png")
    plt.close(fig)


def fig3_efficiency_pareto_and_calibration(master_df: pd.DataFrame) -> None:
    """Two-panel deployment analysis: A) Packed Disk Size vs Macro-AUROC Pareto frontier, B) ECE vs Macro-AUROC reliability."""
    _apply_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7))
    plt.subplots_adjust(wspace=0.28)

    sub = master_df[(master_df["fold_col"] == "patient_fold") & (master_df["deployed_mb"].notna())].copy()
    color_by_q = {
        "fp32": PALETTE["fp32"],
        "int8_qat": PALETTE["int8"],
        "int4_qat": PALETTE["int4"],
        "naive_3bit": PALETTE["naive3"],
        "polar_3bit": PALETTE["polar3"],
        "turboq_3bit": PALETTE["turboq"],
    }

    # Panel A: Packed MB vs OOF Macro-AUROC (clean sparse annotations avoiding overlaps)
    ax = axes[0]
    label_offsets = {
        "resnet50_fp32_mm": (-56, -13),
        "effnet_b0_fp32_mm": (-15, 7),
        "effnet_b0_fp32_vis": (-62, -4),
        "mbnetv3_fp32_mm": (6, 4),
        "mbnetv3_fp32_vis": (6, -6),
        "effnet_b0_int8_mm": (6, 4),
        "effnet_b0_int4_mm": (6, 4),
        "effnet_b0_turboq3_mm": (6, 5),
        "effnet_b0_naive3_mm": (6, -9),
        "mbnetv3_turboq3_mm": (6, -10),
        "effnet_b0_naive3_vis": (-2, -13),
        "effnet_b0_polar3_vis": (6, -3),
        "effnet_b0_turboq3_vis": (6, 2),
        "mbnetv3_naive3_vis": (-6, 12),
    }
    nice_names = {
        "resnet50_fp32_mm": "ResNet50 FP32",
        "effnet_b0_fp32_mm": "EffB0 FP32 MM",
        "effnet_b0_fp32_vis": "EffB0 FP32 Vis",
        "mbnetv3_fp32_mm": "MNV3 FP32 MM",
        "mbnetv3_fp32_vis": "MNV3 FP32 Vis",
        "effnet_b0_int8_mm": "EffB0 INT8",
        "effnet_b0_int4_mm": "EffB0 INT4",
        "effnet_b0_turboq3_mm": "EffB0 TurboQ-3b",
        "effnet_b0_naive3_mm": "EffB0 Naive3 MM",
        "mbnetv3_turboq3_mm": "MNV3 TurboQ-3b",
        "effnet_b0_naive3_vis": "EffB0 Naive3 Vis",
        "effnet_b0_polar3_vis": "EffB0 Polar3 Vis",
        "effnet_b0_turboq3_vis": "EffB0 TurboQ3 Vis",
        "mbnetv3_naive3_vis": "MNV3 Naive3 Vis",
    }
    for _, row in sub.iterrows():
        q = str(row["quant_mode"])
        c = color_by_q.get(q, PALETTE["slate"])
        marker = "o" if bool(row["multimodal"]) else "^"
        size = 110 if "turboq" in q else 75
        ax.scatter(row["deployed_mb"], row["oof_auc"], color=c, marker=marker, s=size, alpha=0.92, edgecolors="white", linewidth=0.7)
        dx, dy = label_offsets.get(row["id"], (4, 3))
        ax.annotate(nice_names.get(row["id"], row["id"]), (row["deployed_mb"], row["oof_auc"]), xytext=(dx, dy), textcoords="offset points", fontsize=6.9, color=PALETTE["ink"])

    ax.set_xscale("log")
    ax.set_xticks([2, 3, 5, 10, 16, 32, 90])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlim(1.5, 115)
    ax.set_ylim(0.57, 0.77)
    ax.set_xlabel("Deployed Artifact Size on Disk (MB, log scale; .pth vs .tq3)")
    ax.set_ylabel("Patient-Wise 5-Fold OOF Macro-AUROC")
    ax.set_title("A. Real Packed Storage Footprint vs. Discrimination")
    ax.grid(True, which="both", color=PALETTE["grid"], linewidth=0.55)

    # Panel B: Expected Calibration Error (ECE, lower better) vs Macro-F1
    ax = axes[1]
    ece_offsets = {
        "resnet50_fp32_mm": (-48, 7),
        "effnet_b0_int8_mm": (-42, 7),
        "mbnetv3_fp32_mm": (-76, -3),
        "effnet_b0_fp32_mm": (5, 5),
        "effnet_b0_int4_mm": (6, -7),
        "mbnetv3_fp32_vis": (5, -8),
        "effnet_b0_turboq3_mm": (6, 4),
        "effnet_b0_fp32_vis": (-48, 8),
        "effnet_b0_naive3_mm": (6, -7),
        "mbnetv3_turboq3_mm": (6, -5),
        "effnet_b0_polar3_vis": (6, 4),
        "effnet_b0_turboq3_vis": (-32, 9),
        "effnet_b0_naive3_vis": (-68, -11),
        "mbnetv3_naive3_vis": (6, -3),
    }
    for _, row in sub.iterrows():
        q = str(row["quant_mode"])
        c = color_by_q.get(q, PALETTE["slate"])
        marker = "o" if bool(row["multimodal"]) else "^"
        ax.scatter(row["oof_ece"], row["oof_f1"], color=c, marker=marker, s=85, alpha=0.92, edgecolors="white", linewidth=0.7)
        dx, dy = ece_offsets.get(row["id"], (4, 2))
        ax.annotate(nice_names.get(row["id"], row["id"]), (row["oof_ece"], row["oof_f1"]), xytext=(dx, dy), textcoords="offset points", fontsize=6.9, color=PALETTE["ink"])

    ax.set_xlim(0.026, 0.078)
    ax.set_ylim(0.20, 0.425)
    ax.set_xlabel("Expected Calibration Error (ECE, ↓ lower is better)")
    ax.set_ylabel("Patient-Wise 5-Fold OOF Macro-F1 (↑ higher is better)")
    ax.set_title("B. Calibration Reliability vs. Imbalanced Macro-F1")
    ax.grid(True, color=PALETTE["grid"], linewidth=0.6)

    fig.savefig(FIG_DIR / "fig3_efficiency_pareto_and_calibration.png")
    plt.close(fig)


def fig4_roc_confusion_and_risk_coverage() -> None:
    """Three-panel clinical error profile of TurboQ-Link vs FP32: A) Per-class ROC, B) Normalized confusion matrix, C) Selective Risk-Coverage."""
    _apply_pub_style()
    exp_dir = RESULTS_DIR / "experiments"
    tq_sum_p = exp_dir / "effnet_b0_turboq3_mm" / "summary.json"
    fp_oof_p = exp_dir / "effnet_b0_fp32_mm" / "oof_predictions.csv"
    nv_oof_p = exp_dir / "effnet_b0_naive3_vis" / "oof_predictions.csv"
    tq_oof_p = exp_dir / "effnet_b0_turboq3_mm" / "oof_predictions.csv"
    if not (tq_sum_p.exists() and tq_oof_p.exists()):
        return

    from sklearn.metrics import auc, roc_curve

    tq_oof = pd.read_csv(tq_oof_p)
    tq_sum = json.loads(tq_sum_p.read_text(encoding="utf-8"))
    prob_cols = [f"prob_cal_{CLASS_SHORT[c]}" for c in CLASS_NAMES]
    y_true = tq_oof["label_idx"].to_numpy(dtype=int)
    p_tq = tq_oof[prob_cols].to_numpy(dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    plt.subplots_adjust(wspace=0.30)

    # Panel A: OvR ROC curves for TurboQ-Link
    ax = axes[0]
    cls_colors = ["#1D4E89", "#2D7D7D", "#0E7C66", "#D4882A", "#8B5CF6", "#C84B31"]
    for c_i, cname in enumerate(CLASS_NAMES):
        yb = (y_true == c_i).astype(int)
        fpr, tpr, _ = roc_curve(yb, p_tq[:, c_i])
        c_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=cls_colors[c_i], linewidth=1.7, label=f"{CLASS_SHORT[cname]} (AUC={c_auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#94A3B8", linewidth=1.0)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("A. TurboQ-Link 3-Bit Per-Class OvR ROC")
    ax.legend(frameon=False, loc="lower right", fontsize=7.8)
    ax.grid(True, color=PALETTE["grid"], linewidth=0.6)

    # Panel B: Row-normalized confusion matrix (%)
    ax = axes[1]
    cm = np.asarray(tq_sum["oof_image_metrics_cal"]["confusion_matrix"], dtype=float)
    cm_pct = 100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    shorts = [CLASS_SHORT[c] for c in CLASS_NAMES]
    annot = np.empty_like(cm, dtype=object)
    for r in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            annot[r, col] = f"{cm_pct[r, col]:.0f}%\n({int(cm[r, col])})"
    sns.heatmap(
        cm_pct,
        annot=annot,
        fmt="",
        cmap="YlGnBu",
        cbar=False,
        xticklabels=shorts,
        yticklabels=shorts,
        ax=ax,
        annot_kws={"size": 7.5},
    )
    ax.set_xlabel("Predicted Diagnosis")
    ax.set_ylabel("True Diagnosis")
    ax.set_title("B. TurboQ-Link Confusion Matrix (Row % & n)")

    # Panel C: Selective Risk-Coverage curves (abstain on uncertain cases)
    ax = axes[2]
    curves = [("TurboQ-Link 3b MM", p_tq, PALETTE["turboq"])]
    if fp_oof_p.exists():
        fp_oof = pd.read_csv(fp_oof_p)
        curves.append(("EffNet-B0 FP32 MM", fp_oof[prob_cols].to_numpy(dtype=float), PALETTE["fp32"]))
    if nv_oof_p.exists():
        nv_oof = pd.read_csv(nv_oof_p)
        curves.append(("EffNet-B0 3b Naive Vis", nv_oof[prob_cols].to_numpy(dtype=float), PALETTE["naive3"]))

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
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.grid(True, color=PALETTE["grid"], linewidth=0.6)

    fig.savefig(FIG_DIR / "fig4_roc_confusion_and_risk_coverage.png")
    plt.close(fig)


def fig5_gradcam_qualitative(cohort_df: pd.DataFrame) -> None:
    """Visual saliency comparison: Input Capture vs FP32 MM vs 3-Bit Naive Vis vs 3-Bit TurboQ-Link."""
    from PIL import Image

    exp_dir = RESULTS_DIR / "experiments"
    paths = {
        "fp32": exp_dir / "effnet_b0_fp32_mm" / "gradcam_fold0_samples.npz",
        "naive": exp_dir / "effnet_b0_naive3_vis" / "gradcam_fold0_samples.npz",
        "turboq": exp_dir / "effnet_b0_turboq3_mm" / "gradcam_fold0_samples.npz",
    }
    meta_p = exp_dir / "effnet_b0_turboq3_mm" / "gradcam_fold0_meta.json"
    if not (all(p.exists() for p in paths.values()) and meta_p.exists()):
        return

    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    fp_cams = np.load(paths["fp32"])["cams"]
    nv_cams = np.load(paths["naive"])["cams"]
    tq_cams = np.load(paths["turboq"])["cams"]

    n_rows = min(4, len(meta))
    _apply_pub_style()
    fig, axes = plt.subplots(n_rows, 4, figsize=(10.5, 2.55 * n_rows))
    plt.subplots_adjust(hspace=0.22, wspace=0.08)
    path_lookup = dict(zip(cohort_df["Image_id"].astype(str), cohort_df["image_path"]))

    col_titles = ["Clinical Image (Resized)", "FP32 Multimodal CAM", "3-Bit Naive Vision CAM", "TurboQ-Link 3-Bit CAM"]
    for c_i, t in enumerate(col_titles):
        axes[0, c_i].set_title(t, fontsize=9.5, fontweight="bold")

    for r_i in range(n_rows):
        info = meta[r_i]
        img_path = path_lookup[info["Image_id"]]
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB").resize((224, 224)))

        axes[r_i, 0].imshow(rgb)
        axes[r_i, 0].set_ylabel(f"{info['label_name']}\n({info['Patient_id']})", fontsize=8, fontweight="bold")

        for c_i, cam_arr in enumerate([fp_cams[r_i], nv_cams[r_i], tq_cams[r_i]], start=1):
            cam_resized = np.asarray(Image.fromarray(np.uint8(np.clip(cam_arr, 0, 1) * 255)).resize((224, 224))) / 255.0
            axes[r_i, c_i].imshow(rgb)
            axes[r_i, c_i].imshow(cam_resized, cmap="inferno", alpha=0.48, vmin=0.0, vmax=1.0)

        for c_i in range(4):
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])

    fig.savefig(FIG_DIR / "fig5_gradcam_qualitative.png")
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
        fig2_precision_scaling_and_ablation(master_df, contrasts)
        fig3_efficiency_pareto_and_calibration(master_df)
        fig4_roc_confusion_and_risk_coverage()
        fig5_gradcam_qualitative(cohort_df)
    print(f"Generated figures inside {FIG_DIR}")


if __name__ == "__main__":
    main()
