"""Clean sequential idle latency benchmark + publication CSV table exporter for DermQ-MM."""

from __future__ import annotations

import copy
import gc
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from dermq_mm.bitpack import pack_model_dqm, unpack_dqm_into_model
from dermq_mm.config import ARTIFACTS_DIR, CLASS_NAMES, RESULTS_DIR
from dermq_mm.models import DermQMMModel, MetadataOnlyMLP

EXECUTION_MODE = "PyTorch unpacked float32 fallback (no custom INT4/INT8 TensorRT/NPU kernel)"

UNIQUE_ARCH_SPECS: list[dict[str, Any]] = [
    {"id": "metadata_mlp", "label": "Clinical Metadata MLP", "kind": "meta", "backbone": "mlp", "quant": "fp32", "multimodal": True},
    {"id": "resnet50_fp32_mm", "label": "ResNet-50 MM", "kind": "cnn", "backbone": "resnet50", "quant": "fp32", "multimodal": True},
    {"id": "resnet50_fp16_mm", "label": "ResNet-50 MM", "kind": "cnn", "backbone": "resnet50", "quant": "fp16", "multimodal": True},
    {"id": "effnet_b0_fp32_vis", "label": "EfficientNet-B0 Vis", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "fp32", "multimodal": False},
    {"id": "effnet_b0_fp32_mm", "label": "EfficientNet-B0 MM", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "fp32", "multimodal": True},
    {"id": "effnet_b0_fp16_vis", "label": "EfficientNet-B0 Vis", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "fp16", "multimodal": False},
    {"id": "effnet_b0_fp16_mm", "label": "EfficientNet-B0 MM", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "fp16", "multimodal": True},
    {"id": "effnet_b0_int8_vis", "label": "EfficientNet-B0 Vis", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "int8_qat", "multimodal": False},
    {"id": "effnet_b0_int8_mm", "label": "EfficientNet-B0 MM", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "int8_qat", "multimodal": True},
    {"id": "effnet_b0_int4_vis", "label": "EfficientNet-B0 Vis", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "int4_qat", "multimodal": False},
    {"id": "effnet_b0_int4_mm", "label": "EfficientNet-B0 MM", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "int4_qat", "multimodal": True},
    {"id": "mbnetv3_fp32_vis", "label": "MobileNetV3-Large Vis", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "fp32", "multimodal": False},
    {"id": "mbnetv3_fp32_mm", "label": "MobileNetV3-Large MM", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "fp32", "multimodal": True},
    {"id": "mbnetv3_fp16_vis", "label": "MobileNetV3-Large Vis", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "fp16", "multimodal": False},
    {"id": "mbnetv3_fp16_mm", "label": "MobileNetV3-Large MM", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "fp16", "multimodal": True},
    {"id": "mbnetv3_int8_vis", "label": "MobileNetV3-Large Vis", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "int8_qat", "multimodal": False},
    {"id": "mbnetv3_int8_mm", "label": "MobileNetV3-Large MM", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "int8_qat", "multimodal": True},
    {"id": "mbnetv3_int4_vis", "label": "MobileNetV3-Large Vis", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "int4_qat", "multimodal": False},
    {"id": "mbnetv3_int4_mm", "label": "MobileNetV3-Large MM", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "int4_qat", "multimodal": True},
]

PREC_LABEL = {"fp32": "FP32", "fp16": "FP16", "int8_qat": "INT8 (LSQ-QAT)", "int4_qat": "INT4 (LSQ-QAT)"}


@torch.no_grad()
def _time_single_image(
    model: nn.Module,
    x_img: torch.Tensor,
    x_meta: torch.Tensor,
    device: torch.device,
    warmup: int = 15,
    iters: int = 60,
) -> dict[str, float]:
    m = copy.deepcopy(model).to(device).eval()
    xi = x_img.to(device)
    xm = x_meta.to(device)

    for _ in range(warmup):
        _ = m(xi, xm)
    if device.type == "cuda":
        torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = m(xi, xm)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    med = float(np.median(arr))
    q25, q75 = np.percentile(arr, [25, 75])
    del m
    return {
        "median_ms": round(med, 2),
        "iqr_ms": round(float(q75 - q25), 2),
        "fps": round(1000.0 / max(1e-6, med), 1),
    }


def _infer_meta_dim() -> int:
    for cand in (
        ARTIFACTS_DIR / "checkpoints" / "effnet_b0_fp32_mm" / "fold_0.pt",
        ARTIFACTS_DIR / "checkpoints" / "effnet_b0_fp32_mm" / "effnet_b0_fp32_mm.pth",
    ):
        if cand.exists():
            sd = torch.load(cand, map_location="cpu", weights_only=True)
            if "meta_encoder.0.weight" in sd:
                return int(sd["meta_encoder.0.weight"].shape[1])
    return 44


def run_latency_benchmarks() -> dict[str, dict[str, Any]]:
    meta_dim = _infer_meta_dim()
    x_img = torch.randn(1, 3, 224, 224)
    x_meta = torch.randn(1, meta_dim)
    has_cuda = torch.cuda.is_available()
    results_map: dict[str, dict[str, Any]] = {}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for spec in UNIQUE_ARCH_SPECS:
            eid = spec["id"]
            if spec["kind"] == "meta":
                model: nn.Module = MetadataOnlyMLP(meta_dim=meta_dim, num_classes=len(CLASS_NAMES)).eval()
                eval_model = model
            else:
                model = DermQMMModel(
                    backbone_name=spec["backbone"],
                    meta_dim=meta_dim,
                    num_classes=len(CLASS_NAMES),
                    quant_mode=spec["quant"],
                    multimodal=bool(spec["multimodal"]),
                    pretrained=False,
                )
                if spec["quant"] in ("int8_qat", "int4_qat"):
                    model.train()
                    with torch.no_grad():
                        _ = model(x_img, x_meta)
                model.eval()
                if spec["quant"] != "fp32":
                    dqm_p = tmp_dir / f"{eid}.dqm"
                    pack_model_dqm(model, out_path=dqm_p)
                    eval_model = unpack_dqm_into_model(model, dqm_p)
                else:
                    eval_model = model

            cpu_lat = _time_single_image(eval_model, x_img, x_meta, torch.device("cpu"), warmup=15, iters=60)
            gpu_lat = (
                _time_single_image(eval_model, x_img, x_meta, torch.device("cuda"), warmup=15, iters=60)
                if has_cuda
                else None
            )

            rec = {
                "id": eid,
                "model": spec["label"],
                "precision": PREC_LABEL[spec["quant"]],
                "cpu_median_ms": cpu_lat["median_ms"],
                "cpu_iqr_ms": cpu_lat["iqr_ms"],
                "cpu_fps": cpu_lat["fps"],
                "gpu_median_ms": gpu_lat["median_ms"] if gpu_lat else None,
                "gpu_iqr_ms": gpu_lat["iqr_ms"] if gpu_lat else None,
                "gpu_fps": gpu_lat["fps"] if gpu_lat else None,
                "execution_mode": EXECUTION_MODE,
            }
            results_map[eid] = rec
            gpu_str = f"{gpu_lat['median_ms']:.2f}±{gpu_lat['iqr_ms']:.2f} ms ({gpu_lat['fps']:.1f} FPS)" if gpu_lat else "N/A"
            print(f"[LAT] {eid:22s} | CPU {cpu_lat['median_ms']:6.2f}±{cpu_lat['iqr_ms']:5.2f} ms ({cpu_lat['fps']:5.1f} FPS) | GPU {gpu_str}", flush=True)

            del model, eval_model
            gc.collect()
            if has_cuda:
                torch.cuda.empty_cache()

    (RESULTS_DIR / "latency_benchmark_clean.json").write_text(json.dumps(results_map, indent=2), encoding="utf-8")
    return results_map


def _sync_latency_into_summaries(lat_map: dict[str, dict[str, Any]]) -> None:
    """Update cached summary.json benchmarks with clean non-throttled sequential timings."""
    alias_to_arch = {
        "effnet_b0_int4_mm_kd": "effnet_b0_int4_mm",
        "effnet_b0_int4_mm_cb": "effnet_b0_int4_mm",
        "effnet_b0_int4_mm_s101": "effnet_b0_int4_mm",
        "effnet_b0_int4_mm_s202": "effnet_b0_int4_mm",
        "effnet_b0_leaky_random": "effnet_b0_fp32_mm",
    }
    exp_root = RESULTS_DIR / "experiments"
    for exp_dir in sorted(exp_root.iterdir()):
        sf = exp_dir / "summary.json"
        if not sf.exists():
            continue
        eid = exp_dir.name
        lat_key = alias_to_arch.get(eid, eid)
        if lat_key not in lat_map:
            continue
        s = json.loads(sf.read_text(encoding="utf-8"))
        bm = s.get("benchmark")
        if bm is None:
            continue
        lrec = lat_map[lat_key]
        bm["cpu_median_ms"] = lrec["cpu_median_ms"]
        bm["cpu_iqr_ms"] = lrec["cpu_iqr_ms"]
        bm["cpu_fps"] = lrec["cpu_fps"]
        bm["gpu_median_ms"] = lrec["gpu_median_ms"]
        bm["gpu_iqr_ms"] = lrec["gpu_iqr_ms"]
        bm["gpu_fps"] = lrec["gpu_fps"]
        bm["execution_mode_note"] = EXECUTION_MODE
        s["benchmark"] = bm
        sf.write_text(json.dumps(s, indent=2), encoding="utf-8")


def export_three_tables(lat_map: dict[str, dict[str, Any]]) -> None:
    """Export 3 cleanly separated publication-ready CSV tables into results/tables/."""
    tables_dir = RESULTS_DIR / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    exp_root = RESULTS_DIR / "experiments"

    order = [
        "metadata_mlp",
        "resnet50_fp32_mm",
        "resnet50_fp16_mm",
        "effnet_b0_fp32_vis",
        "effnet_b0_fp32_mm",
        "effnet_b0_fp16_vis",
        "effnet_b0_fp16_mm",
        "effnet_b0_int8_vis",
        "effnet_b0_int8_mm",
        "effnet_b0_int4_vis",
        "effnet_b0_int4_mm",
        "effnet_b0_int4_mm_kd",
        "effnet_b0_int4_mm_cb",
        "effnet_b0_int4_mm_s101",
        "effnet_b0_int4_mm_s202",
        "mbnetv3_fp32_vis",
        "mbnetv3_fp32_mm",
        "mbnetv3_fp16_vis",
        "mbnetv3_fp16_mm",
        "mbnetv3_int8_vis",
        "mbnetv3_int8_mm",
        "mbnetv3_int4_vis",
        "mbnetv3_int4_mm",
        "effnet_b0_leaky_random",
    ]

    t1_rows = []
    t2_rows = []
    for eid in order:
        sf = exp_root / eid / "summary.json"
        if not sf.exists():
            continue
        s = json.loads(sf.read_text(encoding="utf-8"))
        im = s["oof_image_metrics_cal"]
        pm = s.get("oof_patient_metrics_cal") or {}
        pb = (s.get("patient_level_bootstrap") or {})
        pb_ci = pb.get("metrics_ci", {})
        pc_sens_ci = {x["short"]: x for x in pb.get("per_class_sensitivity_ci", [])}
        pc_pat = {x["short"]: x for x in pm.get("per_class", [])}

        if pm and "macro_auroc" in pb_ci:
            pat_auc_str = f"{pm['macro_auroc']:.4f} [{pb_ci['macro_auroc']['ci_low']:.4f}, {pb_ci['macro_auroc']['ci_high']:.4f}]"
            ad_str = f"{pc_pat['AD']['recall_sensitivity']:.3f} [{pc_sens_ci['AD']['ci_low']:.3f}, {pc_sens_ci['AD']['ci_high']:.3f}]"
            sd_str = f"{pc_pat['SD']['recall_sensitivity']:.3f} [{pc_sens_ci['SD']['ci_low']:.3f}, {pc_sens_ci['SD']['ci_high']:.3f}]"
        else:
            pat_auc_str = "N/A"
            ad_str = "N/A"
            sd_str = "N/A"

        t1_rows.append(
            {
                "experiment_id": eid,
                "Model": s["label"],
                "Precision": PREC_LABEL.get(s["quant_mode"], s["quant_mode"]),
                "Multimodal": "Yes" if s["multimodal"] else "No",
                "Patient Macro-AUROC [95% CI]": pat_auc_str,
                "Patient Macro-F1": f"{pm['macro_f1']:.4f}" if pm else "N/A",
                "Patient Balanced Acc": f"{pm['balanced_accuracy']:.4f}" if pm else "N/A",
                "Patient Accuracy": f"{pm['accuracy']:.4f}" if pm else "N/A",
                "AD Sensitivity [95% CI]": ad_str,
                "SD Sensitivity [95% CI]": sd_str,
                "Patient ECE": f"{pm['ece']:.4f}" if pm else "N/A",
                "Patient NLL": f"{pm['log_loss']:.4f}" if pm else "N/A",
                "Patient AURC": f"{pm['aurc']:.4f}" if pm else "N/A",
                "Image Macro-AUROC": f"{im['macro_auroc']:.4f}",
                "Image Macro-F1": f"{im['macro_f1']:.4f}",
            }
        )

        bm = s.get("benchmark") or {}
        if bm and eid != "effnet_b0_leaky_random":
            t2_rows.append(
                {
                    "experiment_id": eid,
                    "Model": s["label"],
                    "Precision": PREC_LABEL.get(s["quant_mode"], s["quant_mode"]),
                    "Params (M)": f"{bm['params_millions']:.3f}",
                    "FP32 Baseline .pth (MB)": f"{bm.get('fp32_baseline_mb', bm['fp32_state_dict_mb']):.4f}",
                    "Packed .dqm (MB)": f"{bm['deployed_artifact_mb']:.4f}",
                    "Compression Ratio (vs FP32)": f"{bm.get('compression_vs_fp32_baseline', 1.0):.2f}x",
                    "Payload bpw": f"{bm['effective_bpw_payload']:.3f}",
                    "Whole-Model bpw": f"{bm['effective_bpw_whole_model']:.3f}",
                    "CPU Pack/Unpack Max Logit Diff": f"{float(s.get('max_fold_unpack_logit_diff', 0.0)):.7f}",
                }
            )

    t3_rows = [
        {
            "experiment_id": eid,
            "Model": rec["model"],
            "Precision": rec["precision"],
            "CPU Median ± IQR (ms)": f"{rec['cpu_median_ms']:.2f} ± {rec['cpu_iqr_ms']:.2f}",
            "CPU FPS": f"{rec['cpu_fps']:.1f}",
            "GPU Median ± IQR (ms)": f"{rec['gpu_median_ms']:.2f} ± {rec['gpu_iqr_ms']:.2f}" if rec["gpu_median_ms"] is not None else "N/A",
            "GPU FPS": f"{rec['gpu_fps']:.1f}" if rec["gpu_fps"] is not None else "N/A",
            "Execution Mode": rec["execution_mode"],
        }
        for eid, rec in lat_map.items()
    ]

    pd.DataFrame(t1_rows).to_csv(tables_dir / "table1_diagnostic_performance.csv", index=False)
    pd.DataFrame(t2_rows).to_csv(tables_dir / "table2_storage_compression.csv", index=False)
    pd.DataFrame(t3_rows).to_csv(tables_dir / "table3_inference_latency.csv", index=False)
    print(f"Exported 3 tables to {tables_dir}")


def main() -> None:
    lat_map = run_latency_benchmarks()
    _sync_latency_into_summaries(lat_map)
    export_three_tables(lat_map)


if __name__ == "__main__":
    main()
