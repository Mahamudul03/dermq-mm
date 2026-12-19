"""Audit all cross-patient dHash <= 4 pairs (same vs cross diagnosis, pixel MSE & SSIM)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import uniform_filter

from dermq_mm.config import RESULTS_DIR
from dermq_mm.data_audit import compute_dhash


def _ssim_gray(a: np.ndarray, b: np.ndarray, win_size: int = 7) -> float:
    """Standard luminance-contrast-structure SSIM on float64 [0, 1] grayscale images."""
    c1 = 0.01**2
    c2 = 0.03**2
    mu_a = uniform_filter(a, size=win_size)
    mu_b = uniform_filter(b, size=win_size)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sig_a2 = uniform_filter(a * a, size=win_size) - mu_a2
    sig_b2 = uniform_filter(b * b, size=win_size) - mu_b2
    sig_ab = uniform_filter(a * b, size=win_size) - mu_ab

    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def audit_cross_patient_dhash() -> dict[str, Any]:
    audit_path = RESULTS_DIR / "dataset_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    cohort_csv = RESULTS_DIR / "skindisnet_clean_cohort.csv"

    if not cohort_csv.exists():
        examples = audit["cohort"].get("cross_patient_dhash_examples", [])
        same_ex = sum(1 for e in examples if e["diag_a"] == e["diag_b"])
        summary = {
            "source": "dataset_audit_examples_only",
            "total_cross_patient_pairs": int(audit["cohort"]["cross_patient_dhash_le_4_pairs"]),
            "examples_checked": len(examples),
            "examples_same_diagnosis": same_ex,
            "examples_cross_diagnosis": len(examples) - same_ex,
            "note": "Local clean cohort CSV unavailable; pixel MSE/SSIM skipped.",
        }
        audit["cohort"]["cross_patient_dhash_audit"] = summary
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        return summary

    df = pd.read_csv(cohort_csv)
    paths = [Path(p) for p in df["image_path"].tolist()]
    images_accessible = all(p.exists() for p in paths[:5])
    if not images_accessible:
        examples = audit["cohort"].get("cross_patient_dhash_examples", [])
        same_ex = sum(1 for e in examples if e["diag_a"] == e["diag_b"])
        summary = {
            "source": "dataset_audit_examples_only",
            "total_cross_patient_pairs": int(audit["cohort"]["cross_patient_dhash_le_4_pairs"]),
            "examples_checked": len(examples),
            "examples_same_diagnosis": same_ex,
            "examples_cross_diagnosis": len(examples) - same_ex,
            "note": "Raw image files unavailable on disk; pixel MSE/SSIM skipped.",
        }
        audit["cohort"]["cross_patient_dhash_audit"] = summary
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        return summary

    # Recompute or load 64-bit dHash
    if "dhash" in df.columns:
        hashes = [int(h) for h in df["dhash"].tolist()]
    else:
        hashes = [compute_dhash(p) for p in paths]

    pids = df["Patient_id"].astype(str).tolist()
    iids = df["Image_id"].astype(str).tolist()
    diags = df["label_name"].astype(str).tolist()

    pair_indices: list[tuple[int, int, int]] = []
    for i in range(len(hashes)):
        hi = hashes[i]
        for j in range(i + 1, len(hashes)):
            dist = (hi ^ hashes[j]).bit_count()
            if dist <= 4 and pids[i] != pids[j]:
                pair_indices.append((i, j, dist))

    # Load only images participating in cross-patient pairs into float64 RGB + gray [0,1]
    needed = sorted({idx for i, j, _ in pair_indices for idx in (i, j)})
    rgb_cache: dict[int, np.ndarray] = {}
    gray_cache: dict[int, np.ndarray] = {}
    for idx in needed:
        with Image.open(paths[idx]) as im:
            arr = np.asarray(im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float64) / 255.0
        rgb_cache[idx] = arr
        gray_cache[idx] = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    same_dx = 0
    cross_dx = 0
    mses_01: list[float] = []
    ssims: list[float] = []
    hammings: list[int] = []
    detailed: list[dict[str, Any]] = []

    for i, j, dist in pair_indices:
        is_same = diags[i] == diags[j]
        if is_same:
            same_dx += 1
        else:
            cross_dx += 1
        mse_val = float(np.mean((rgb_cache[i] - rgb_cache[j]) ** 2))
        ssim_val = _ssim_gray(gray_cache[i], gray_cache[j])
        mses_01.append(mse_val)
        ssims.append(ssim_val)
        hammings.append(dist)
        detailed.append(
            {
                "patient_a": pids[i],
                "patient_b": pids[j],
                "image_a": iids[i],
                "image_b": iids[j],
                "diag_a": diags[i],
                "diag_b": diags[j],
                "same_diagnosis": is_same,
                "hamming": dist,
                "rgb_mse_01": round(mse_val, 5),
                "ssim": round(ssim_val, 4),
            }
        )

    mse_arr = np.asarray(mses_01, dtype=np.float64)
    ssim_arr = np.asarray(ssims, dtype=np.float64)
    top5_ssim = sorted(detailed, key=lambda r: r["ssim"], reverse=True)[:5]

    summary = {
        "source": "full_local_pixel_audit",
        "total_cross_patient_pairs": len(pair_indices),
        "same_diagnosis_pairs": same_dx,
        "same_diagnosis_pct": round(100.0 * same_dx / max(1, len(pair_indices)), 1),
        "cross_diagnosis_pairs": cross_dx,
        "cross_diagnosis_pct": round(100.0 * cross_dx / max(1, len(pair_indices)), 1),
        "hamming_exact_0_pairs": int(sum(1 for h in hammings if h == 0)),
        "pixel_rgb_mse_01_mean": round(float(mse_arr.mean()), 5),
        "pixel_rgb_mse_01_median": round(float(np.median(mse_arr)), 5),
        "pixel_rgb_mse_01_min": round(float(mse_arr.min()), 5),
        "pixel_rgb_mse_01_max": round(float(mse_arr.max()), 5),
        "ssim_mean": round(float(ssim_arr.mean()), 4),
        "ssim_median": round(float(np.median(ssim_arr)), 4),
        "ssim_min": round(float(ssim_arr.min()), 4),
        "ssim_max": round(float(ssim_arr.max()), 4),
        "pairs_ssim_ge_0_90": int(np.sum(ssim_arr >= 0.90)),
        "pairs_ssim_ge_0_80": int(np.sum(ssim_arr >= 0.80)),
        "pairs_ssim_ge_0_70": int(np.sum(ssim_arr >= 0.70)),
        "pairs_ssim_lt_0_50": int(np.sum(ssim_arr < 0.50)),
        "top5_highest_ssim_pairs": top5_ssim,
    }
    audit["cohort"]["cross_patient_dhash_audit"] = summary
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    res = audit_cross_patient_dhash()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
