"""Run full SkinDisNet audit, metadata normalization, statistical tests, and patient-grouped splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from dermq_mm.config import DEFAULT_DATASET_ROOT, RESULTS_DIR
from dermq_mm.data_audit import load_and_audit_cohort, save_audit_outputs
from dermq_mm.splits import (
    assign_naive_image_random_folds,
    assign_patient_grouped_folds,
    verify_fold_isolation,
)


def main() -> None:
    if len(sys.argv) > 1:
        dataset_root = Path(sys.argv[1])
    elif DEFAULT_DATASET_ROOT is not None:
        dataset_root = DEFAULT_DATASET_ROOT
    else:
        raise FileNotFoundError(
            "Dataset root not provided. Pass it as a CLI argument or set the SKINDISNET_ROOT environment variable."
        )
    if not dataset_root.exists():
        raise FileNotFoundError(f"SkinDisNet dataset directory does not exist: {dataset_root}")

    print(f"Auditing dataset at: {dataset_root}")

    df, report = load_and_audit_cohort(dataset_root)
    df = assign_patient_grouped_folds(df)
    df = assign_naive_image_random_folds(df)

    isolation = verify_fold_isolation(df, fold_col="patient_fold")
    naive_overlap_patients = int(
        (df.groupby("Patient_id")["naive_random_fold"].nunique() > 1).sum()
    )

    report["splits"] = {
        "patient_grouped_5fold": isolation,
        "naive_image_random_5fold_leaky_patients": naive_overlap_patients,
        "naive_image_random_5fold_leaky_pct": round(
            100.0 * naive_overlap_patients / report["cohort"]["total_patients"], 1
        ),
        "fold_patient_matrix": (
            df.groupby(["patient_fold", "label_short"])["Patient_id"]
            .nunique()
            .unstack(fill_value=0)
            .to_dict()
        ),
        "fold_image_matrix": (
            df.groupby(["patient_fold", "label_short"])["Image_id"]
            .count()
            .unstack(fill_value=0)
            .to_dict()
        ),
    }

    save_audit_outputs(df, report, RESULTS_DIR)
    print(json.dumps(report["cohort"], indent=2))
    print("\n--- Patient-Level Statistical Tests (n=416) ---")
    print(json.dumps(report["patient_level_inference"], indent=2))
    print("\n--- Split Audit ---")
    print(json.dumps(report["splits"], indent=2))


if __name__ == "__main__":
    main()
