"""Export verified experiment JSON data and publication charts for the GitHub Pages dashboard."""

from __future__ import annotations

import json
import shutil
from typing import Any

import pandas as pd

from turboq_link.config import DOCS_DIR, PAPER_DIR, RESULTS_DIR


def main() -> None:
    assets_dir = DOCS_DIR / "assets"
    figs_out = assets_dir / "figures"
    assets_dir.mkdir(parents=True, exist_ok=True)
    figs_out.mkdir(parents=True, exist_ok=True)

    audit = json.loads((RESULTS_DIR / "dataset_audit.json").read_text(encoding="utf-8"))
    master_df = pd.read_csv(RESULTS_DIR / "master_benchmark_summary.csv")
    contrasts = json.loads((RESULTS_DIR / "ensembles_and_contrasts.json").read_text(encoding="utf-8"))

    # Per-class detailed performance for key models
    key_models = [
        "metadata_mlp",
        "effnet_b0_fp32_vis",
        "effnet_b0_fp32_mm",
        "effnet_b0_naive3_vis",
        "effnet_b0_naive3_mm",
        "effnet_b0_polar3_mm",
        "effnet_b0_turboq3_mm",
        "mbnetv3_fp32_mm",
        "mbnetv3_naive3_vis",
        "mbnetv3_turboq3_mm",
        "resnet50_fp32_mm",
        "densenet121_fp32_mm",
        "effnet_b0_leaky_random",
    ]
    per_model_details: dict[str, Any] = {}
    for eid in key_models:
        sf = RESULTS_DIR / "experiments" / eid / "summary.json"
        if sf.exists():
            raw = json.loads(sf.read_text(encoding="utf-8"))
            per_model_details[eid] = {
                "oof_image_metrics_cal": raw["oof_image_metrics_cal"],
                "oof_patient_metrics_cal": raw["oof_patient_metrics_cal"],
                "patient_cluster_bootstrap": raw["patient_cluster_bootstrap"],
                "fold_results": raw["fold_results"],
                "benchmark": raw["benchmark"],
            }

    master_clean = master_df.astype(object).where(pd.notna(master_df), None)
    payload = {
        "cohort": audit["cohort"],
        "patient_level_inference": audit["patient_level_inference"],
        "class_summary": audit["class_summary"],
        "splits": audit["splits"],
        "master_benchmark": master_clean.to_dict(orient="records"),
        "ensembles": contrasts.get("ensembles", []),
        "paired_contrasts": contrasts.get("paired_contrasts", {}),
        "per_model_details": per_model_details,
    }
    (assets_dir / "results_bundle.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )

    # Copy publication figures into docs/assets/figures
    fig_src = PAPER_DIR / "figures"
    if fig_src.exists():
        for png in fig_src.glob("*.png"):
            shutil.copy2(png, figs_out / png.name)

    print(f"Exported verified results bundle to {assets_dir / 'results_bundle.json'}")


if __name__ == "__main__":
    main()
