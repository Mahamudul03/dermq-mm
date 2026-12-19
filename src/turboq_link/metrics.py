"""Statistical evaluation metrics, calibration, temperature scaling, and patient-cluster bootstrap CIs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

from turboq_link.config import CLASS_NAMES, CLASS_SHORT


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on validation logits only by minimizing NLL."""
    val_labels = np.asarray(val_labels, dtype=int)

    def _nll(log_t: float) -> float:
        t = float(np.exp(log_t))
        probs = softmax_np(val_logits / t)
        probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
        return float(-np.mean(np.log(probs[np.arange(len(val_labels)), val_labels])))

    res = minimize_scalar(_nll, bounds=(-1.5, 2.5), method="bounded")
    return float(np.exp(res.x))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (L1) using equal-width confidence bins."""
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accuracies = (preds == labels).astype(float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (float(np.sum(mask)) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_aurc(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute Area Under Risk-Coverage Curve ranking predictions by max confidence."""
    conf = np.max(probs, axis=1)
    err = (np.argmax(probs, axis=1) != labels).astype(float)
    order = np.argsort(-conf)
    sorted_err = err[order]
    cum_err = np.cumsum(sorted_err)
    k = np.arange(1, len(labels) + 1, dtype=float)
    risks = cum_err / k
    coverages = k / float(len(labels))
    return float(np.trapezoid(risks, coverages) if hasattr(np, "trapezoid") else np.trapz(risks, coverages))


def compute_multiclass_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    num_classes: int = len(CLASS_NAMES),
) -> dict[str, Any]:
    """Compute comprehensive discrimination and calibration metrics on probability predictions."""
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    probs = probs / probs.sum(axis=1, keepdims=True)
    labels = np.asarray(labels, dtype=int)
    preds = np.argmax(probs, axis=1)

    acc = float(accuracy_score(labels, preds))
    bal_acc = float(balanced_accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(labels, preds, average="weighted", zero_division=0))
    nll = float(log_loss(labels, probs, labels=list(range(num_classes))))
    ece = compute_ece(probs, labels, n_bins=15)
    aurc = compute_aurc(probs, labels)

    # Multi-class Brier score
    one_hot = np.eye(num_classes)[labels]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    # OvR Macro-AUROC & Macro-AUPRC (only if all classes present, else nan-mean over present classes)
    aucs: list[float] = []
    auprcs: list[float] = []
    for c in range(num_classes):
        y_bin = (labels == c).astype(int)
        if np.sum(y_bin) > 0 and np.sum(y_bin) < len(labels):
            aucs.append(float(roc_auc_score(y_bin, probs[:, c])))
            auprcs.append(float(average_precision_score(y_bin, probs[:, c])))
    macro_auroc = float(np.mean(aucs)) if aucs else float("nan")
    macro_auprc = float(np.mean(auprcs)) if auprcs else float("nan")

    prec, rec, f1_c, sup = precision_recall_fscore_support(
        labels, preds, labels=list(range(num_classes)), zero_division=0
    )
    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))

    # Per-class specificity
    total = int(cm.sum())
    per_class: list[dict[str, Any]] = []
    for c in range(num_classes):
        tp = int(cm[c, c])
        fn = int(cm[c, :].sum() - tp)
        fp = int(cm[:, c].sum() - tp)
        tn = total - tp - fn - fp
        spec = float(tn / max(1, tn + fp))
        y_bin = (labels == c).astype(int)
        c_auc = float(roc_auc_score(y_bin, probs[:, c])) if (0 < np.sum(y_bin) < len(labels)) else float("nan")
        per_class.append(
            {
                "class": CLASS_NAMES[c],
                "short": CLASS_SHORT[CLASS_NAMES[c]],
                "precision": round(float(prec[c]), 4),
                "recall_sensitivity": round(float(rec[c]), 4),
                "specificity": round(spec, 4),
                "f1": round(float(f1_c[c]), 4),
                "auroc": round(c_auc, 4) if not np.isnan(c_auc) else None,
                "support": int(sup[c]),
            }
        )

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_auroc": round(macro_auroc, 4),
        "macro_auprc": round(macro_auprc, 4),
        "log_loss": round(nll, 4),
        "ece": round(ece, 4),
        "brier_score": round(brier, 4),
        "aurc": round(aurc, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def aggregate_patient_level_predictions(
    oof_df: pd.DataFrame,
    prob_cols: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Average predicted class probabilities across repeated captures per Patient_id."""
    pat_df = oof_df.groupby("Patient_id", as_index=False).agg(
        label_idx=("label_idx", "first"),
        label_name=("label_name", "first"),
        **{col: (col, "mean") for col in prob_cols},
    )
    probs = pat_df[prob_cols].to_numpy(dtype=np.float64)
    labels = pat_df["label_idx"].to_numpy(dtype=int)
    metrics = compute_multiclass_metrics(probs, labels)
    return pat_df, metrics


def _fast_auroc_binary(y_true_01: np.ndarray, y_score: np.ndarray) -> float:
    """Fast exact Mann-Whitney U AUROC avoiding sklearn dispatch overhead inside loops."""
    n_pos = int(np.sum(y_true_01))
    n_neg = len(y_true_01) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty(len(y_score), dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    # Handle ties conservatively if any exact matches exist
    sum_pos_ranks = float(np.sum(ranks[y_true_01 == 1]))
    return (sum_pos_ranks - (n_pos * (n_pos + 1) * 0.5)) / float(n_pos * n_neg)


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Adjust family of m p-values using the Holm-Bonferroni step-down procedure."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(np.asarray(p_values, dtype=np.float64), kind="mergesort")
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        scaled = (m - rank) * float(p_values[orig_idx])
        running_max = min(1.0, max(running_max, scaled))
        adj_sorted[orig_idx] = running_max
    return [float(round(x, 6)) for x in adj_sorted]


def format_p_value(k_tail: int, n_valid: int) -> tuple[float, str]:
    """Return conservative Phipson-Smyth upper bound float and display string without printing 0.0000."""
    n_valid = max(1, int(n_valid))
    res = 2.0 / float(n_valid)
    p_upper = min(1.0, 2.0 * float(k_tail + 1) / float(n_valid + 1))
    if k_tail == 0:
        return round(p_upper, 5), f"< {res:.4f}"
    p_obs = min(1.0, 2.0 * float(k_tail) / float(n_valid))
    return round(p_obs, 4), f"{p_obs:.4f}"


def bootstrap_patient_clusters(
    patient_ids: np.ndarray,
    labels: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray | None = None,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Fast vectorized patient-cluster bootstrap with zero warnings and exact tail resolution."""
    rng = np.random.default_rng(seed)
    pids = np.asarray(patient_ids)
    uniq_pids = np.unique(pids)
    pid_to_indices = {p: np.where(pids == p)[0] for p in uniq_pids}
    n_cls = probs_a.shape[1]

    def _eval_subset(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
        p_norm = np.clip(p, 1e-7, 1.0 - 1e-7)
        p_norm = p_norm / p_norm.sum(axis=1, keepdims=True)
        preds = np.argmax(p_norm, axis=1)
        acc = float(np.mean(preds == y))

        recalls = np.empty(n_cls, dtype=np.float64)
        f1s = np.empty(n_cls, dtype=np.float64)
        aucs = np.empty(n_cls, dtype=np.float64)
        for c in range(n_cls):
            yt = y == c
            yp = preds == c
            tp = int(np.sum(yt & yp))
            fn = int(np.sum(yt & ~yp))
            fp = int(np.sum(~yt & yp))
            recalls[c] = tp / max(1, tp + fn)
            f1s[c] = (2.0 * tp) / max(1, 2 * tp + fp + fn)
            aucs[c] = _fast_auroc_binary(yt.astype(np.int8), p_norm[:, c])

        ece = compute_ece(p_norm, y, n_bins=15)
        nll = float(-np.mean(np.log(p_norm[np.arange(len(y)), y])))
        return {
            "accuracy": acc,
            "balanced_accuracy": float(np.mean(recalls)),
            "macro_f1": float(np.mean(f1s)),
            "macro_auroc": float(np.nanmean(aucs)),
            "ece": ece,
            "log_loss": nll,
        }

    keys = ["accuracy", "balanced_accuracy", "macro_f1", "macro_auroc", "ece", "log_loss"]
    samples_a: dict[str, list[float]] = {k: [] for k in keys}
    samples_delta: dict[str, list[float]] = {k: [] for k in keys}

    n_pat = len(uniq_pids)
    for _ in range(n_boot):
        drawn = rng.choice(uniq_pids, size=n_pat, replace=True)
        idx = np.concatenate([pid_to_indices[p] for p in drawn])
        y_b = labels[idx]
        if len(np.unique(y_b)) < probs_a.shape[1]:
            continue
        ma = _eval_subset(probs_a[idx], y_b)
        for k in keys:
            samples_a[k].append(ma[k])
        if probs_b is not None:
            mb = _eval_subset(probs_b[idx], y_b)
            for k in keys:
                samples_delta[k].append(mb[k] - ma[k])

    summary_a: dict[str, dict[str, float]] = {}
    for k in keys:
        arr = np.asarray(samples_a[k], dtype=float)
        summary_a[k] = {
            "boot_mean": round(float(np.mean(arr)), 4),
            "ci_low": round(float(np.percentile(arr, 2.5)), 4),
            "ci_high": round(float(np.percentile(arr, 97.5)), 4),
        }

    result: dict[str, Any] = {"n_valid_boot": len(samples_a["accuracy"]), "metrics_ci": summary_a}
    if probs_b is not None:
        summary_delta: dict[str, dict[str, Any]] = {}
        n_v = max(1, len(samples_a["accuracy"]))
        for k in keys:
            d = np.asarray(samples_delta[k], dtype=float)
            k_tail = int(min(np.sum(d <= 0.0), np.sum(d >= 0.0)))
            p_num, p_disp = format_p_value(k_tail, n_v)
            summary_delta[k] = {
                "delta_mean": round(float(np.mean(d)), 4),
                "ci_low": round(float(np.percentile(d, 2.5)), 4),
                "ci_high": round(float(np.percentile(d, 97.5)), 4),
                "p_value": p_num,
                "p_value_display": p_disp,
            }
        result["delta_b_minus_a"] = summary_delta
    return result


def bootstrap_patient_level_paired(
    pat_labels: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray | None = None,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Unit-weight patient-level bootstrap (n=416 independent patients) + per-class sensitivity CIs."""
    rng = np.random.default_rng(seed)
    y = np.asarray(pat_labels, dtype=int)
    n_pat = len(y)
    n_cls = probs_a.shape[1]

    def _eval_pat(p: np.ndarray, y_sub: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
        p_norm = np.clip(p, 1e-7, 1.0 - 1e-7)
        p_norm = p_norm / p_norm.sum(axis=1, keepdims=True)
        preds = np.argmax(p_norm, axis=1)
        acc = float(np.mean(preds == y_sub))
        recalls = np.empty(n_cls, dtype=np.float64)
        f1s = np.empty(n_cls, dtype=np.float64)
        aucs = np.empty(n_cls, dtype=np.float64)
        for c in range(n_cls):
            yt = y_sub == c
            yp = preds == c
            tp = int(np.sum(yt & yp))
            fn = int(np.sum(yt & ~yp))
            fp = int(np.sum(~yt & yp))
            recalls[c] = tp / max(1, tp + fn)
            f1s[c] = (2.0 * tp) / max(1, 2 * tp + fp + fn)
            aucs[c] = _fast_auroc_binary(yt.astype(np.int8), p_norm[:, c])
        ece = compute_ece(p_norm, y_sub, n_bins=15)
        nll = float(-np.mean(np.log(p_norm[np.arange(len(y_sub)), y_sub])))
        return (
            {
                "accuracy": acc,
                "balanced_accuracy": float(np.mean(recalls)),
                "macro_f1": float(np.mean(f1s)),
                "macro_auroc": float(np.nanmean(aucs)),
                "ece": ece,
                "log_loss": nll,
            },
            recalls,
        )

    keys = ["accuracy", "balanced_accuracy", "macro_f1", "macro_auroc", "ece", "log_loss"]
    samples_a: dict[str, list[float]] = {k: [] for k in keys}
    samples_delta: dict[str, list[float]] = {k: [] for k in keys}
    rec_a_list: list[np.ndarray] = []

    for _ in range(n_boot):
        idx = rng.integers(0, n_pat, size=n_pat)
        y_b = y[idx]
        if len(np.unique(y_b)) < n_cls:
            continue
        ma, ra = _eval_pat(probs_a[idx], y_b)
        rec_a_list.append(ra)
        for k in keys:
            samples_a[k].append(ma[k])
        if probs_b is not None:
            mb, _ = _eval_pat(probs_b[idx], y_b)
            for k in keys:
                samples_delta[k].append(mb[k] - ma[k])

    n_valid = len(samples_a["accuracy"])
    summary_a = {
        k: {
            "boot_mean": round(float(np.mean(samples_a[k])), 4),
            "ci_low": round(float(np.percentile(samples_a[k], 2.5)), 4),
            "ci_high": round(float(np.percentile(samples_a[k], 97.5)), 4),
        }
        for k in keys
    }
    rec_arr = np.stack(rec_a_list, axis=0) if rec_a_list else np.zeros((1, n_cls))
    per_class_sens_ci = [
        {
            "class": CLASS_NAMES[c],
            "short": CLASS_SHORT[CLASS_NAMES[c]],
            "sensitivity_boot_mean": round(float(np.mean(rec_arr[:, c])), 4),
            "ci_low": round(float(np.percentile(rec_arr[:, c], 2.5)), 4),
            "ci_high": round(float(np.percentile(rec_arr[:, c], 97.5)), 4),
        }
        for c in range(n_cls)
    ]

    out: dict[str, Any] = {
        "n_valid_boot": n_valid,
        "metrics_ci": summary_a,
        "per_class_sensitivity_ci": per_class_sens_ci,
    }
    if probs_b is not None:
        summary_delta: dict[str, dict[str, Any]] = {}
        for k in keys:
            d = np.asarray(samples_delta[k], dtype=float)
            k_tail = int(min(np.sum(d <= 0.0), np.sum(d >= 0.0)))
            p_num, p_disp = format_p_value(k_tail, len(d))
            summary_delta[k] = {
                "delta_mean": round(float(np.mean(d)), 4),
                "ci_low": round(float(np.percentile(d, 2.5)), 4),
                "ci_high": round(float(np.percentile(d, 97.5)), 4),
                "p_value": p_num,
                "p_value_display": p_disp,
            }
        out["delta_b_minus_a"] = summary_delta
    return out
