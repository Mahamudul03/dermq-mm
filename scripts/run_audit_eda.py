"""Run full SkinDisNet audit, metadata normalization, statistical tests, and patient-grouped splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from turboq_link.config import DEFAULT_DATASET_ROOT, RESULTS_DIR
from turboq_link.data_audit import load_and_audit_cohort, save_audit_outputs
from turboq_link.splits import (
    assign_naive_image_random_folds,
    assign_patient_grouped_folds,
    verify_fold_isolation,
)


def main() -> None:
    dataset_root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATASET_ROOT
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
