"""Export a compact, verified JSON bundle for the DermQ-MM GitHub Pages showcase."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from dermq_mm.config import PROJECT_ROOT, RESULTS_DIR

DOCS_DATA_DIR = PROJECT_ROOT / "docs" / "data"


def _csv_records(path: Path) -> list[dict[str, Any]]:
    df = pd.read_csv(path)
    return [
        {k: (None if pd.isna(v) else v) for k, v in row.items()}
        for row in df.to_dict(orient="records")
    ]


def build_bundle() -> dict[str, Any]:
    audit = json.loads((RESULTS_DIR / "dataset_audit.json").read_text(encoding="utf-8"))
    ec = json.loads((RESULTS_DIR / "ensembles_and_contrasts.json").read_text(encoding="utf-8"))
    lat = json.loads((RESULTS_DIR / "latency_benchmark_clean.json").read_text(encoding="utf-8"))
    master = _csv_records(RESULTS_DIR / "master_benchmark_summary.csv")

    tables_dir = RESULTS_DIR / "tables"
    table1 = _csv_records(tables_dir / "table1_diagnostic_performance.csv")
    table2 = _csv_records(tables_dir / "table2_storage_compression.csv")
    table3 = _csv_records(tables_dir / "table3_inference_latency.csv")

    # Compact per-model patient sensitivity with 95% bootstrap CIs (no raw image paths or patient photos).
    per_model_sens: dict[str, Any] = {}
    exp_root = RESULTS_DIR / "experiments"
    for eid in (
        "metadata_mlp",
        "resnet50_fp32_mm",
        "effnet_b0_fp32_mm",
        "effnet_b0_fp16_mm",
        "effnet_b0_int8_mm",
        "effnet_b0_int4_mm",
        "effnet_b0_int4_mm_kd",
        "effnet_b0_int4_mm_cb",
        "mbnetv3_fp32_mm",
        "mbnetv3_int8_mm",
        "mbnetv3_int4_mm",
    ):
        sf = exp_root / eid / "summary.json"
        if not sf.exists():
            continue
        s = json.loads(sf.read_text(encoding="utf-8"))
        pm = s.get("oof_patient_metrics_cal") or {}
        ci_list = (s.get("patient_level_bootstrap") or {}).get("per_class_sensitivity_ci", [])
        ci_by_short = {x["short"]: x for x in ci_list}
        classes = []
        for pc in pm.get("per_class", []):
            sh = pc["short"]
            ci = ci_by_short.get(sh, {})
            classes.append(
                {
                    "short": sh,
                    "name": pc["class"],
                    "support": pc["support"],
                    "sensitivity": pc["recall_sensitivity"],
                    "ci_low": ci.get("ci_low", pc["recall_sensitivity"]),
                    "ci_high": ci.get("ci_high", pc["recall_sensitivity"]),
                    "auroc": pc["auroc"],
                    "f1": pc["f1"],
                }
            )
        per_model_sens[eid] = {"label": s["label"], "classes": classes}

    # Trim location_normalization map and cross_patient_dhash_examples IDs to keep bundle concise & clean.
    cohort = {k: v for k, v in audit["cohort"].items() if k != "cross_patient_dhash_examples"}

    return {
        "project": {
            "name": "DermQ-MM",
            "title": "Leakage-Aware Patient-Wise Evaluation of FP32/FP16/INT8/INT4 Quantized Multimodal Mobile Dermatology Models on SkinDisNet",
            "author": "Mahamudul Hasan",
            "affiliation": "Department of Statistics, Begum Rokeya University, Rangpur, Bangladesh",
            "repo_url": "https://github.com/Mahamudul03/dermq-mm",
            "dataset_doi": "https://doi.org/10.17632/yj3md44hxg.2",
        },
        "cohort": cohort,
        "patient_level_inference": audit["patient_level_inference"],
        "class_summary": audit["class_summary"],
        "splits": audit["splits"],
        "master_benchmark": master,
        "latency_clean": list(lat.values()),
        "ensembles": ec["ensembles"],
        "primary_confirmatory": ec["primary_confirmatory"],
        "secondary_exploratory": ec["secondary_exploratory"],
        "tables": {
            "table1": table1,
            "table2": table2,
            "table3": table3,
        },
        "per_model_sensitivity": per_model_sens,
    }


def main() -> None:
    DOCS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    bundle = build_bundle()
    out_path = DOCS_DATA_DIR / "dermq_bundle.json"
    out_path.write_text(json.dumps(bundle, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
