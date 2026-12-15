"""Leakage-free patient-grouped splitting and controlled naive random-split baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from turboq_link.config import N_FOLDS, RANDOM_SEED


def assign_patient_grouped_folds(
    df: pd.DataFrame,
    n_splits: int = N_FOLDS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Assign deterministic 5-fold splits stratified strictly on unique patients (0 patient overlap).

    Since every patient in SkinDisNet has a unique diagnosis, stratifying at the patient table
    guarantees balanced rare-class patient counts (AD >= 3, SD >= 3 per fold) while avoiding
    single-patient fold degeneracies; we also pick the seed among a small deterministic grid
    that minimizes per-fold image-count imbalance.
    """
    out = df.copy().reset_index(drop=True)
    pat_df = (
        out.groupby("Patient_id", as_index=False)
        .agg(label_idx=("label_idx", "first"), n_images=("Image_id", "count"))
        .sort_values("Patient_id")
        .reset_index(drop=True)
    )

    if out.groupby("Patient_id")["label_idx"].nunique().max() > 1:
        raise ValueError("Cannot stratify by patient when a patient has >1 diagnosis.")

    best_map: dict[str, int] | None = None
    best_score = float("inf")
    for trial_seed in range(seed, seed + 64):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=trial_seed)
        pat_folds = np.full(len(pat_df), -1, dtype=int)
        for fold_idx, (_, val_idx) in enumerate(skf.split(pat_df, pat_df["label_idx"])):
            pat_folds[val_idx] = fold_idx

        fold_img_totals = np.array(
            [pat_df.loc[pat_folds == f, "n_images"].sum() for f in range(n_splits)],
            dtype=float,
        )
        # Prefer low variance across fold total images and per-class image counts
        class_img_var = 0.0
        for cls_idx in sorted(pat_df["label_idx"].unique()):
            c_totals = [
                pat_df.loc[(pat_folds == f) & (pat_df["label_idx"] == cls_idx), "n_images"].sum()
                for f in range(n_splits)
            ]
            class_img_var += float(np.var(c_totals))
        score = float(np.std(fold_img_totals)) + 0.25 * class_img_var
        if score < best_score:
            best_score = score
            best_map = {
                str(pid): int(f)
                for pid, f in zip(pat_df["Patient_id"].tolist(), pat_folds.tolist())
            }

    assert best_map is not None
    out["patient_fold"] = out["Patient_id"].astype(str).map(best_map)

    pat_fold_counts = out.groupby("Patient_id")["patient_fold"].nunique()
    if (pat_fold_counts != 1).any():
        bad = pat_fold_counts[pat_fold_counts != 1].to_dict()
        raise AssertionError(f"Patient leakage detected across folds: {bad}")

    return out


def assign_naive_image_random_folds(
    df: pd.DataFrame,
    n_splits: int = N_FOLDS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Controlled leaky split ignoring Patient_id ONLY for demonstrating inflation bias."""
    out = df.copy().reset_index(drop=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [-1] * len(out)
    for fold_idx, (_, val_idx) in enumerate(skf.split(out, out["label_idx"])):
        for idx in val_idx:
            folds[idx] = int(fold_idx)
    out["naive_random_fold"] = folds
    return out


def verify_fold_isolation(df: pd.DataFrame, fold_col: str = "patient_fold") -> dict[str, int]:
    """Assert zero patient overlap between any train/val/test partition in a 5-fold scheme."""
    folds = sorted(df[fold_col].unique().tolist())
    max_overlap = 0
    for f in folds:
        test_pids = set(df.loc[df[fold_col] == f, "Patient_id"])
        dev_pids = set(df.loc[df[fold_col] != f, "Patient_id"])
        overlap = len(test_pids.intersection(dev_pids))
        max_overlap = max(max_overlap, overlap)
        if overlap > 0:
            raise AssertionError(f"Overlap of {overlap} patients in fold {f}")

    min_patients_per_fold_class = int(
        df.groupby([fold_col, "label_name"])["Patient_id"].nunique().min()
    )
    return {
        "n_folds": len(folds),
        "max_patient_overlap": max_overlap,
        "min_patients_per_class_per_fold": min_patients_per_fold_class,
    }


def get_nested_fold_indices(
    df: pd.DataFrame,
    test_fold: int,
    fold_col: str = "patient_fold",
    enforce_isolation: bool = True,
) -> tuple[pd.Index, pd.Index, pd.Index]:
    """Return nested (train_idx, val_idx, test_idx) using rotating inner val fold."""
    all_folds = sorted(df[fold_col].unique().tolist())
    val_fold = all_folds[(all_folds.index(test_fold) + 1) % len(all_folds)]
    train_folds = [f for f in all_folds if f not in (test_fold, val_fold)]

    train_idx = df.index[df[fold_col].isin(train_folds)]
    val_idx = df.index[df[fold_col] == val_fold]
    test_idx = df.index[df[fold_col] == test_fold]

    if enforce_isolation:
        p_tr = set(df.loc[train_idx, "Patient_id"])
        p_va = set(df.loc[val_idx, "Patient_id"])
        p_te = set(df.loc[test_idx, "Patient_id"])
        assert len(p_tr & p_va) == 0, "Train/Val patient overlap!"
        assert len(p_tr & p_te) == 0, "Train/Test patient overlap!"
        assert len(p_va & p_te) == 0, "Val/Test patient overlap!"
    return train_idx, val_idx, test_idx
