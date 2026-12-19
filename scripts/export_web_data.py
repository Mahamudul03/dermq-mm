"""Export verified experiment JSON data and 300-DPI figures for the GitHub Pages dashboard."""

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
    if figs_out.exists():
        shutil.rmtree(figs_out)
    figs_out.mkdir(parents=True, exist_ok=True)

    audit = json.loads((RESULTS_DIR / "dataset_audit.json").read_text(encoding="utf-8"))
    master_df = pd.read_csv(RESULTS_DIR / "master_benchmark_summary.csv")
    contrasts = json.loads((RESULTS_DIR / "ensembles_and_contrasts.json").read_text(encoding="utf-8"))

    per_model_details: dict[str, Any] = {}
    for eid in master_df["id"].tolist():
        sf = RESULTS_DIR / "experiments" / eid / "summary.json"
        if sf.exists():
            raw = json.loads(sf.read_text(encoding="utf-8"))
            per_model_details[eid] = {
                "oof_image_metrics_cal": raw["oof_image_metrics_cal"],
                "oof_patient_metrics_cal": raw["oof_patient_metrics_cal"],
                "patient_cluster_bootstrap": raw["patient_cluster_bootstrap"],
                "patient_level_bootstrap": raw.get("patient_level_bootstrap"),
                "fold_results": raw["fold_results"],
                "benchmark": raw["benchmark"],
                "evaluated_from_unpacked_binary": raw.get("evaluated_from_unpacked_binary", False),
                "max_fold_unpack_logit_diff": raw.get("max_fold_unpack_logit_diff"),
                "max_fold_gpu_vs_qat_logit_diff": raw.get("max_fold_gpu_vs_qat_logit_diff"),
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

    fig_src = PAPER_DIR / "figures"
    if fig_src.exists():
        for png in sorted(fig_src.glob("*.png")):
            shutil.copy2(png, figs_out / png.name)

    print(f"Exported verified results bundle ({len(per_model_details)} models) to {assets_dir / 'results_bundle.json'}")


if __name__ == "__main__":
    main()
