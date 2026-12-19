"""Clinical dataset audit, perceptual near-duplicate analysis, metadata cleaning, and EDA."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

from dermq_mm.config import (
    CLASS_NAMES,
    CLASS_SHORT,
    CLASS_TO_IDX,
    FOLDER_BY_DIAGNOSIS,
)

# Canonical anatomical mapping unifying whitespace/punctuation inconsistencies in SkinDisNet_Metadata.csv
LOCATION_CANONICAL_MAP: dict[str, str] = {
    "arm": "Arm",
    "arm & forearm": "Arm & Forearm",
    "back": "Back",
    "belly": "Belly",
    "cheek": "Cheek",
    "chest": "Chest",
    "chin": "Chin",
    "ear": "Ear",
    "elbow": "Elbow",
    "face": "Face",
    "finger": "Finger",
    "finger and nail": "Finger & Nail",
    "foot": "Foot",
    "foot & leg": "Foot & Leg",
    "foot &toe": "Foot & Toe",
    "foot & toe": "Foot & Toe",
    "forearm": "Forearm",
    "forehead": "Forehead",
    "hand": "Hand",
    "hand & finger": "Hand & Finger",
    "hand & forearm": "Hand & Forearm",
    "head": "Head",
    "head & forehead": "Head & Forehead",
    "heel": "Heel",
    "hip": "Hip",
    "knee": "Knee",
    "leg": "Leg",
    "leg (shin) & foot": "Leg (Shin) & Foot",
    "lip": "Lip",
    "lip side & chin": "Lip Side & Chin",
    "lower abdomen": "Lower Abdomen",
    "neck": "Neck",
    "palm": "Palm",
    "palm & finger": "Palm & Finger",
    "shin": "Shin",
    "shoulder": "Shoulder",
    "sole": "Sole",
    "toe": "Toe",
    "toe_nail": "Toe Nail",
    "toe nail": "Toe Nail",
    "underarm": "Underarm",
    "underarm & back": "Underarm & Back",
}

MACRO_REGION_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Upper Extremity", ("hand", "finger", "palm", "arm", "forearm", "elbow")),
    ("Lower Extremity", ("foot", "toe", "leg", "shin", "knee", "heel", "sole")),
    ("Head & Neck", ("face", "cheek", "chin", "lip", "ear", "forehead", "head", "neck")),
    ("Trunk & Flexural", ("back", "belly", "chest", "abdomen", "shoulder", "hip", "underarm")),
)


def normalize_lesion_location(raw: Any) -> str:
    """Normalize whitespace, typos, and separators in raw Lesion_location strings."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return "Unknown"
    cleaned = re.sub(r"\s+", " ", str(raw).strip())
    key = cleaned.lower()
    if key in LOCATION_CANONICAL_MAP:
        return LOCATION_CANONICAL_MAP[key]
    return cleaned


def map_macro_region(clean_loc: str) -> str:
    """Group canonical anatomical locations into 4 body-site macro-regions."""
    low = clean_loc.lower()
    for region, keywords in MACRO_REGION_RULES:
        if any(k in low for k in keywords):
            return region
    return "Other"


def compute_md5(path: Path) -> str:
    """Return hex MD5 digest of a file."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(path: Path, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash for perceptual near-duplicate detection."""
    with Image.open(path) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def hamming_distance(h1: int, h2: int) -> int:
    """Bitwise Hamming distance between two integer hashes."""
    return (h1 ^ h2).bit_count()


def _sorted_mode(series: pd.Series) -> Any:
    """Deterministic mode breaking ties lexicographically."""
    vc = series.value_counts(dropna=True)
    if vc.empty:
        return series.iloc[0]
    max_cnt = vc.iloc[0]
    top_vals = sorted(str(idx) for idx, cnt in vc.items() if cnt == max_cnt)
    chosen = top_vals[0]
    for v in series:
        if str(v) == chosen:
            return v
    return vc.index[0]


def load_and_audit_cohort(dataset_root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load SkinDisNet_2 metadata, verify files, detect duplicates, and return clean table + audit report."""
    meta_path = dataset_root / "SkinDisNet_Metadata.csv"
    pre_root = dataset_root / "Preprocessed"
    aug_root = dataset_root / "Augmented"

    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")
    if not pre_root.exists():
        raise FileNotFoundError(f"Preprocessed folder not found: {pre_root}")

    df = pd.read_csv(meta_path)
    df["raw_location"] = df["Leision_location"].astype(str)
    df["location_clean"] = df["Leision_location"].apply(normalize_lesion_location)
    df["macro_region"] = df["location_clean"].apply(map_macro_region)
    df["sex_clean"] = df["Sex"].astype(str).str.strip().str.title()
    df["age_years"] = pd.to_numeric(df["Age"], errors="coerce")
    df["label_name"] = df["Diagnosis"].astype(str).str.strip()
    df["label_short"] = df["label_name"].map(CLASS_SHORT)
    df["label_idx"] = df["label_name"].map(CLASS_TO_IDX)

    if df["label_idx"].isna().any():
        unknown = df.loc[df["label_idx"].isna(), "label_name"].unique().tolist()
        raise ValueError(f"Unexpected diagnosis labels: {unknown}")

    rel_paths: list[str] = []
    abs_paths: list[str] = []
    md5s: list[str] = []
    dhashes: list[int] = []
    widths: list[int] = []
    heights: list[int] = []
    file_sizes: list[int] = []

    missing = 0
    for row in df.itertuples(index=False):
        folder = str(row.Folder_name).strip()
        image_id = str(row.Image_id).strip()
        p = pre_root / folder / f"{image_id}.jpg"
        if not p.exists():
            # Fallback to canonical folder mapping if whitespace differs
            p = pre_root / FOLDER_BY_DIAGNOSIS[str(row.Diagnosis).strip()] / f"{image_id}.jpg"
        if not p.exists():
            missing += 1
            rel_paths.append("")
            abs_paths.append("")
            md5s.append("")
            dhashes.append(-1)
            widths.append(0)
            heights.append(0)
            file_sizes.append(0)
            continue

        rel_paths.append(str(p.relative_to(pre_root)).replace("\\", "/"))
        abs_paths.append(str(p))
        md5s.append(compute_md5(p))
        dhashes.append(compute_dhash(p))
        with Image.open(p) as im:
            w, h = im.size
        widths.append(w)
        heights.append(h)
        file_sizes.append(p.stat().st_size)

    if missing > 0:
        raise FileNotFoundError(f"{missing} images referenced in metadata are missing on disk.")

    df["rel_path"] = rel_paths
    df["image_path"] = abs_paths
    df["md5"] = md5s
    df["dhash"] = dhashes
    df["width"] = widths
    df["height"] = heights
    df["file_bytes"] = file_sizes

    # Duplicate audit
    n_unique_md5 = int(df["md5"].nunique())
    md5_dup_pairs = int(len(df) - n_unique_md5)

    # Pairwise perceptual dhash similarity check (64-bit <= 4 bits; exact Python uint64 ints)
    hashes = [int(h) for h in df["dhash"].tolist()]
    pids = df["Patient_id"].astype(str).to_numpy()
    diags = df["label_name"].to_numpy()
    within_patient_near_dups = 0
    cross_patient_near_dups = 0
    cross_patient_examples: list[dict[str, Any]] = []
    for i in range(len(hashes)):
        hi = hashes[i]
        for j in range(i + 1, len(hashes)):
            dist = (hi ^ hashes[j]).bit_count()
            if dist <= 4:
                if pids[i] == pids[j]:
                    within_patient_near_dups += 1
                else:
                    cross_patient_near_dups += 1
                    if len(cross_patient_examples) < 10:
                        cross_patient_examples.append(
                            {
                                "patient_a": str(pids[i]),
                                "patient_b": str(pids[j]),
                                "diag_a": str(diags[i]),
                                "diag_b": str(diags[j]),
                                "hamming": dist,
                            }
                        )

    # Check within-patient consistency ("first" baseline + deterministic "mode" sensitivity)
    pat_agg = df.groupby("Patient_id", as_index=False).agg(
        n_images=("Image_id", "count"),
        n_diagnoses=("label_name", "nunique"),
        diagnosis=("label_name", "first"),
        age_years=("age_years", "first"),
        age_median_pat=("age_years", "median"),
        n_ages=("age_years", "nunique"),
        sex_clean=("sex_clean", "first"),
        n_sexes=("sex_clean", "nunique"),
        location_clean=("location_clean", "first"),
        location_mode=("location_clean", _sorted_mode),
        n_locations=("location_clean", "nunique"),
        macro_region=("macro_region", "first"),
        macro_region_mode=("macro_region", _sorted_mode),
        n_macro_regions=("macro_region", "nunique"),
    )

    # Count offline Augmented directory for leakage-risk documentation only
    aug_count = 0
    aug_by_class: dict[str, int] = {}
    if aug_root.exists():
        for cls_dir in sorted(aug_root.iterdir()):
            if cls_dir.is_dir():
                c = sum(1 for f in cls_dir.iterdir() if f.is_file())
                aug_by_class[cls_dir.name] = c
                aug_count += c

    # Inferential statistics strictly at PATIENT level (n=416) to avoid intra-patient pseudo-replication
    age_groups = [
        pat_agg.loc[pat_agg["diagnosis"] == cname, "age_years"].to_numpy()
        for cname in CLASS_NAMES
    ]
    kw_stat, kw_p = stats.kruskal(*age_groups)

    sex_ct = pd.crosstab(pat_agg["diagnosis"], pat_agg["sex_clean"])
    chi2_sex, p_sex, dof_sex, _ = stats.chi2_contingency(sex_ct)
    n_pat = len(pat_agg)
    cramers_v_sex = float(np.sqrt(chi2_sex / (n_pat * (min(sex_ct.shape) - 1))))

    reg_ct = pd.crosstab(pat_agg["diagnosis"], pat_agg["macro_region"])
    chi2_reg, p_reg, dof_reg, _ = stats.chi2_contingency(reg_ct)
    cramers_v_reg = float(np.sqrt(chi2_reg / (n_pat * (min(reg_ct.shape) - 1))))

    # Top-10 clean anatomical locations + Other chi-square (patient level)
    top_locs = pat_agg["location_clean"].value_counts().nlargest(8).index
    pat_agg["loc_top8"] = pat_agg["location_clean"].where(pat_agg["location_clean"].isin(top_locs), "Other")
    loc_ct = pd.crosstab(pat_agg["diagnosis"], pat_agg["loc_top8"])
    chi2_loc, p_loc, dof_loc, _ = stats.chi2_contingency(loc_ct)
    cramers_v_loc = float(np.sqrt(chi2_loc / (n_pat * (min(loc_ct.shape) - 1))))

    # Sensitivity checks using patient-level deterministic mode & median age
    reg_mode_ct = pd.crosstab(pat_agg["diagnosis"], pat_agg["macro_region_mode"])
    chi2_reg_mode, p_reg_mode, dof_reg_mode, _ = stats.chi2_contingency(reg_mode_ct)
    cramers_v_reg_mode = float(np.sqrt(chi2_reg_mode / (n_pat * (min(reg_mode_ct.shape) - 1))))

    top_locs_mode = pat_agg["location_mode"].value_counts().head(8).index.tolist()
    pat_agg["loc_mode_top8"] = pat_agg["location_mode"].where(pat_agg["location_mode"].isin(top_locs_mode), "Other")
    loc_mode_ct = pd.crosstab(pat_agg["diagnosis"], pat_agg["loc_mode_top8"])
    chi2_loc_mode, p_loc_mode, dof_loc_mode, _ = stats.chi2_contingency(loc_mode_ct)
    cramers_v_loc_mode = float(np.sqrt(chi2_loc_mode / (n_pat * (min(loc_mode_ct.shape) - 1))))

    age_mode_groups = [pat_agg.loc[pat_agg["diagnosis"] == c, "age_median_pat"].to_numpy() for c in CLASS_NAMES]
    kw_mode_stat, kw_mode_p = stats.kruskal(*age_mode_groups)

    # Per-class descriptive table (Table 1 of manuscript)
    class_summary: list[dict[str, Any]] = []
    for cname in CLASS_NAMES:
        p_sub = pat_agg[pat_agg["diagnosis"] == cname]
        i_sub = df[df["label_name"] == cname]
        q25, med, q75 = np.percentile(p_sub["age_years"], [25, 50, 75])
        n_fem = int((p_sub["sex_clean"] == "Female").sum())
        n_mal = int((p_sub["sex_clean"] == "Male").sum())
        imgs_per_pat = p_sub["n_images"].to_numpy()
        class_summary.append(
            {
                "diagnosis": cname,
                "short": CLASS_SHORT[cname],
                "patients_n": int(len(p_sub)),
                "patients_pct": round(100.0 * len(p_sub) / n_pat, 1),
                "images_n": int(len(i_sub)),
                "images_pct": round(100.0 * len(i_sub) / len(df), 1),
                "images_per_patient_mean": round(float(imgs_per_pat.mean()), 2),
                "images_per_patient_sd": round(float(imgs_per_pat.std(ddof=1)), 2),
                "images_per_patient_min": int(imgs_per_pat.min()),
                "images_per_patient_max": int(imgs_per_pat.max()),
                "age_median": round(float(med), 1),
                "age_iqr_q25": round(float(q25), 1),
                "age_iqr_q75": round(float(q75), 1),
                "age_mean": round(float(p_sub["age_years"].mean()), 1),
                "age_sd": round(float(p_sub["age_years"].std(ddof=1)), 1),
                "female_patients_n": n_fem,
                "female_patients_pct": round(100.0 * n_fem / len(p_sub), 1),
                "male_patients_n": n_mal,
                "male_patients_pct": round(100.0 * n_mal / len(p_sub), 1),
                "top_location": str(p_sub["location_clean"].mode().iloc[0]),
            }
        )

    pat_counts = [row["patients_n"] for row in class_summary]
    img_counts = [row["images_n"] for row in class_summary]

    audit_report: dict[str, Any] = {
        "cohort": {
            "total_images": int(len(df)),
            "total_patients": int(n_pat),
            "unique_md5_count": n_unique_md5,
            "exact_duplicate_files": md5_dup_pairs,
            "within_patient_dhash_le_4_pairs": within_patient_near_dups,
            "cross_patient_dhash_le_4_pairs": cross_patient_near_dups,
            "cross_patient_dhash_examples": cross_patient_examples,
            "missing_image_files": missing,
            "missing_age_count": int(df["age_years"].isna().sum()),
            "raw_location_unique_count": int(df["raw_location"].nunique()),
            "clean_location_unique_count": int(df["location_clean"].nunique()),
            "macro_region_counts": {str(k): int(v) for k, v in pat_agg["macro_region"].value_counts().items()},
            "patients_with_multiple_diagnoses": int((pat_agg["n_diagnoses"] > 1).sum()),
            "patients_with_multiple_ages": int((pat_agg["n_ages"] > 1).sum()),
            "patients_with_multiple_sexes": int((pat_agg["n_sexes"] > 1).sum()),
            "patients_with_multiple_locations": int((pat_agg["n_locations"] > 1).sum()),
            "patients_with_multiple_macro_regions": int((pat_agg["n_macro_regions"] > 1).sum()),
            "image_resolution_unique": sorted({f"{w}x{h}" for w, h in zip(widths, heights)}),
            "mean_image_kb": round(float(np.mean(file_sizes) / 1024.0), 1),
            "offline_augmented_total": aug_count,
            "offline_augmented_by_class": aug_by_class,
            "patient_imbalance_ratio": round(max(pat_counts) / min(pat_counts), 2),
            "image_imbalance_ratio": round(max(img_counts) / min(img_counts), 2),
        },
        "patient_level_inference": {
            "age_kruskal_wallis_H": round(float(kw_stat), 3),
            "age_kruskal_wallis_p": float(kw_p),
            "sex_chi2": round(float(chi2_sex), 3),
            "sex_dof": int(dof_sex),
            "sex_p": float(p_sex),
            "sex_cramers_v": round(cramers_v_sex, 3),
            "macro_region_chi2": round(float(chi2_reg), 3),
            "macro_region_dof": int(dof_reg),
            "macro_region_p": float(p_reg),
            "macro_region_cramers_v": round(cramers_v_reg, 3),
            "top8_location_chi2": round(float(chi2_loc), 3),
            "top8_location_dof": int(dof_loc),
            "top8_location_p": float(p_loc),
            "top8_location_cramers_v": round(cramers_v_loc, 3),
            "age_median_pat_kruskal_wallis_H": round(float(kw_mode_stat), 3),
            "age_median_pat_kruskal_wallis_p": float(kw_mode_p),
            "macro_region_mode_chi2": round(float(chi2_reg_mode), 3),
            "macro_region_mode_dof": int(dof_reg_mode),
            "macro_region_mode_p": float(p_reg_mode),
            "macro_region_mode_cramers_v": round(cramers_v_reg_mode, 3),
            "top8_location_mode_chi2": round(float(chi2_loc_mode), 3),
            "top8_location_mode_dof": int(dof_loc_mode),
            "top8_location_mode_p": float(p_loc_mode),
            "top8_location_mode_cramers_v": round(cramers_v_loc_mode, 3),
        },
        "class_summary": class_summary,
        "location_normalization": {
            "raw_to_clean": {
                raw: normalize_lesion_location(raw)
                for raw in sorted(df["raw_location"].unique())
            }
        },
    }
    return df, audit_report


def save_audit_outputs(df: pd.DataFrame, report: dict[str, Any], out_dir: Path) -> None:
    """Persist cleaned cohort CSV, summary CSV, and JSON audit report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "skindisnet_clean_cohort.csv", index=False)
    pd.DataFrame(report["class_summary"]).to_csv(out_dir / "cohort_class_summary.csv", index=False)
    with open(out_dir / "dataset_audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
