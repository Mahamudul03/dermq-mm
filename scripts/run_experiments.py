"""Master experiment runner for TurboQ-Link: 5-fold patient-wise ablations, CIs, .tq3 benchmarks, Grad-CAM."""

from __future__ import annotations

import argparse
import gc
import json
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from turboq_link.benchmark import benchmark_model_artifact
from turboq_link.config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    CLASS_SHORT,
    N_FOLDS,
    RANDOM_SEED,
    RESULTS_DIR,
)
from turboq_link.dataset import FoldMetadataEncoder, build_transforms
from turboq_link.metrics import (
    aggregate_patient_level_predictions,
    bootstrap_patient_clusters,
    compute_multiclass_metrics,
)
from turboq_link.models import MetadataOnlyMLP, TurboQLinkModel, count_quantized_layers
from turboq_link.quantization import QuantMode
from turboq_link.splits import get_nested_fold_indices
from turboq_link.trainer import TrainConfig, compute_gradcam_map, train_and_evaluate_fold_fast


def preload_image_tensor_u8(paths: list[str], device: torch.device, resize_to: int = 240) -> torch.Tensor:
    """Decode all 1,710 images once into a contiguous (N, 3, H, W) uint8 tensor (~282 MB VRAM)."""
    n = len(paths)
    buf = np.empty((n, resize_to, resize_to, 3), dtype=np.uint8)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB").resize((resize_to, resize_to), Image.Resampling.BILINEAR), dtype=np.uint8)
            buf[i] = arr
    t = torch.from_numpy(buf).permute(0, 3, 1, 2).contiguous()
    if device.type == "cuda":
        t = t.to(device)
    return t


EXPERIMENT_SPECS: list[dict[str, Any]] = [
    {"id": "metadata_mlp", "label": "Clinical Metadata MLP (FP32)", "kind": "meta", "backbone": "mlp", "quant": "fp32", "multimodal": True, "fold_col": "patient_fold", "bs": 64, "epochs": 24},
    {"id": "resnet50_fp32_mm", "label": "ResNet-50 FP32 Multimodal", "kind": "cnn", "backbone": "resnet50", "quant": "fp32", "multimodal": True, "fold_col": "patient_fold", "bs": 24, "epochs": 16},
    {"id": "densenet121_fp32_mm", "label": "DenseNet-121 FP32 Multimodal", "kind": "cnn", "backbone": "densenet121", "quant": "fp32", "multimodal": True, "fold_col": "patient_fold", "bs": 16, "epochs": 16},
    {"id": "effnet_b0_fp32_vis", "label": "EfficientNet-B0 FP32 Vision-Only", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "fp32", "multimodal": False, "fold_col": "patient_fold", "bs": 32, "epochs": 16},
    {"id": "effnet_b0_fp32_mm", "label": "EfficientNet-B0 FP32 Multimodal", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "fp32", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16},
    {"id": "mbnetv3_fp32_vis", "label": "MobileNetV3-Large FP32 Vision-Only", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "fp32", "multimodal": False, "fold_col": "patient_fold", "bs": 32, "epochs": 16},
    {"id": "mbnetv3_fp32_mm", "label": "MobileNetV3-Large FP32 Multimodal", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "fp32", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16},
    {"id": "effnet_b0_int8_mm", "label": "EfficientNet-B0 INT8 QAT Multimodal", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "int8_qat", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16},
    {"id": "effnet_b0_int4_mm", "label": "EfficientNet-B0 4-Bit LSQ Multimodal", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "int4_qat", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16},
    {"id": "effnet_b0_naive3_vis", "label": "EfficientNet-B0 3-Bit Naive Vision-Only", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "naive_3bit", "multimodal": False, "fold_col": "patient_fold", "bs": 32, "epochs": 16},
    {"id": "effnet_b0_naive3_mm", "label": "EfficientNet-B0 3-Bit Naive Multimodal", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "naive_3bit", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16},
    {"id": "effnet_b0_polar3_vis", "label": "EfficientNet-B0 3-Bit Polar Vision-Only", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "polar_3bit", "multimodal": False, "fold_col": "patient_fold", "bs": 32, "epochs": 16},
    {"id": "effnet_b0_polar3_mm", "label": "EfficientNet-B0 3-Bit Polar Multimodal", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "polar_3bit", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16},
    {"id": "effnet_b0_turboq3_vis", "label": "EfficientNet-B0 3-Bit Polar+QJL Vision-Only", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "turboq_3bit", "multimodal": False, "fold_col": "patient_fold", "bs": 32, "epochs": 16},
    {"id": "effnet_b0_turboq3_mm", "label": "TurboQ-Link EfficientNet-B0 (3-Bit Polar+QJL+Meta)", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "turboq_3bit", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16},
    {"id": "mbnetv3_naive3_vis", "label": "MobileNetV3-Large 3-Bit Naive Vision-Only", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "naive_3bit", "multimodal": False, "fold_col": "patient_fold", "bs": 32, "epochs": 16},
    {"id": "mbnetv3_naive3_mm", "label": "MobileNetV3-Large 3-Bit Naive Multimodal", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "naive_3bit", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16},
    {"id": "mbnetv3_turboq3_mm", "label": "TurboQ-Link MobileNetV3-Large (3-Bit Polar+QJL+Meta)", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "turboq_3bit", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16},
    {"id": "effnet_b0_leaky_random", "label": "Leaky Image-Random Split Baseline (EfficientNet-B0 FP32 MM)", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "fp32", "multimodal": True, "fold_col": "naive_random_fold", "bs": 32, "epochs": 16},
]


def _build_model(spec: dict[str, Any], meta_dim: int, seed: int) -> torch.nn.Module:
    if spec["kind"] == "meta":
        return MetadataOnlyMLP(meta_dim=meta_dim, num_classes=len(CLASS_NAMES))
    qmode: QuantMode = spec["quant"]
    return TurboQLinkModel(
        backbone_name=spec["backbone"],
        meta_dim=meta_dim,
        num_classes=len(CLASS_NAMES),
        quant_mode=qmode,
        multimodal=bool(spec["multimodal"]),
        pretrained=True,
        seed=seed,
    )


def _find_gradcam_target_layer(model: torch.nn.Module, backbone_name: str) -> torch.nn.Module | None:
    if backbone_name in ("efficientnet_b0", "mobilenetv3_large_100"):
        return getattr(model.backbone, "conv_head", None)
    return None


def run_single_experiment(
    spec: dict[str, Any],
    df: pd.DataFrame,
    imgs_u8: torch.Tensor,
    device: torch.device,
    force: bool = False,
) -> dict[str, Any]:
    exp_id = spec["id"]
    exp_dir = RESULTS_DIR / "experiments" / exp_id
    summary_file = exp_dir / "summary.json"
    oof_file = exp_dir / "oof_predictions.csv"
    ckpt_dir = ARTIFACTS_DIR / "checkpoints" / exp_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    if summary_file.exists() and oof_file.exists() and not force:
        print(f"[SKIP cached] {exp_id}")
        return json.loads(summary_file.read_text(encoding="utf-8"))

    t_start = time.perf_counter()
    print(f"\n=== Running Experiment: {exp_id} ({spec['label']}) ===", flush=True)
    fold_col = spec["fold_col"]
    fold_results = []
    oof_rows: list[pd.DataFrame] = []
    bench_result: dict[str, Any] | None = None
    layer_counts: dict[str, int] | None = None
    sample_gradcam_path = exp_dir / "gradcam_fold0_samples.npz"

    prob_cols_raw = [f"prob_raw_{CLASS_SHORT[c]}" for c in CLASS_NAMES]
    prob_cols_cal = [f"prob_cal_{CLASS_SHORT[c]}" for c in CLASS_NAMES]
    is_meta_only = spec["kind"] == "meta"

    for test_fold in range(N_FOLDS):
        train_idx, val_idx, test_idx = get_nested_fold_indices(
            df,
            test_fold=test_fold,
            fold_col=fold_col,
            enforce_isolation=(fold_col == "patient_fold"),
        )
        tr_df = df.loc[train_idx].reset_index(drop=True)
        va_df = df.loc[val_idx].reset_index(drop=True)
        te_df = df.loc[test_idx].reset_index(drop=True)

        enc = FoldMetadataEncoder().fit(tr_df)
        x_tr_meta = enc.transform(tr_df)
        x_va_meta = enc.transform(va_df)
        x_te_meta = enc.transform(te_df)

        model = _build_model(spec, meta_dim=x_tr_meta.shape[1], seed=RANDOM_SEED + test_fold)
        if layer_counts is None:
            layer_counts = count_quantized_layers(model)

        cfg = TrainConfig(
            epochs=int(spec["epochs"]),
            batch_size=int(spec["bs"]),
            seed=RANDOM_SEED + test_fold,
            lr_backbone=1.5e-3 if is_meta_only else 2.5e-4,
            lr_head=1.0e-3,
        )
        res = train_and_evaluate_fold_fast(
            model=model,
            imgs_u8=imgs_u8,
            tr_idx=np.asarray(train_idx, dtype=np.int64),
            va_idx=np.asarray(val_idx, dtype=np.int64),
            te_idx=np.asarray(test_idx, dtype=np.int64),
            tr_meta=x_tr_meta,
            va_meta=x_va_meta,
            te_meta=x_te_meta,
            tr_labels=tr_df["label_idx"].to_numpy(dtype=int),
            va_labels=va_df["label_idx"].to_numpy(dtype=int),
            te_labels=te_df["label_idx"].to_numpy(dtype=int),
            te_pids=te_df["Patient_id"].astype(str).tolist(),
            te_iids=te_df["Image_id"].astype(str).tolist(),
            num_classes=len(CLASS_NAMES),
            cfg=cfg,
            device=device,
            is_meta_only=is_meta_only,
        )

        sub = te_df[["Patient_id", "Image_id", "label_name", "label_short", "label_idx", "age_years", "sex_clean", "location_clean", "macro_region"]].copy()
        sub["test_fold"] = test_fold
        sub["temperature"] = res["temperature"]
        for c_i, col in enumerate(prob_cols_raw):
            sub[col] = res["test_probs_raw"][:, c_i]
        for c_i, col in enumerate(prob_cols_cal):
            sub[col] = res["test_probs_cal"][:, c_i]
        oof_rows.append(sub)

        fold_summary = {
            "fold": test_fold,
            "best_epoch": res["best_epoch"],
            "temperature": res["temperature"],
            "n_train": len(tr_df),
            "n_val": len(va_df),
            "n_test": len(te_df),
            "raw": {k: v for k, v in res["fold_metrics_raw"].items() if k not in ("per_class", "confusion_matrix")},
            "cal": {k: v for k, v in res["fold_metrics_cal"].items() if k not in ("per_class", "confusion_matrix")},
        }
        fold_results.append(fold_summary)
        print(
            f"  Fold {test_fold} | ep={res['best_epoch']:02d} T={res['temperature']:.2f} | "
            f"AUC={fold_summary['cal']['macro_auroc']:.4f} F1={fold_summary['cal']['macro_f1']:.4f} "
            f"BalAcc={fold_summary['cal']['balanced_accuracy']:.4f} ECE={fold_summary['cal']['ece']:.4f}",
            flush=True,
        )

        if test_fold == 0 and spec["kind"] == "cnn":
            bench_result = benchmark_model_artifact(
                res["model"], name=exp_id, meta_dim=x_tr_meta.shape[1], tmp_dir=ckpt_dir, run_gpu=torch.cuda.is_available()
            )
            if exp_id in ("effnet_b0_fp32_mm", "effnet_b0_naive3_vis", "effnet_b0_turboq3_mm"):
                target_layer = _find_gradcam_target_layer(res["model"], spec["backbone"])
                if target_layer is not None:
                    chosen_rows = []
                    for c_idx in range(len(CLASS_NAMES)):
                        m = te_df.index[te_df["label_idx"] == c_idx].tolist()
                        if m:
                            chosen_rows.append(m[0])
                    cams = []
                    cam_meta = []
                    eval_tf = build_transforms(is_train=False)
                    dev_model = res["model"].to(device)
                    for r_idx in chosen_rows:
                        with Image.open(te_df.loc[r_idx, "image_path"]) as im:
                            xi = eval_tf(im.convert("RGB")).unsqueeze(0).to(device)
                        xm = torch.from_numpy(x_te_meta[r_idx : r_idx + 1]).to(device)
                        c_true = int(te_df.loc[r_idx, "label_idx"])
                        cam = compute_gradcam_map(dev_model, target_layer, xi, xm, class_idx=c_true)
                        cams.append(cam)
                        cam_meta.append(
                            {
                                "Image_id": str(te_df.loc[r_idx, "Image_id"]),
                                "Patient_id": str(te_df.loc[r_idx, "Patient_id"]),
                                "label_name": str(te_df.loc[r_idx, "label_name"]),
                                "prob_pred": float(res["test_probs_cal"][r_idx, c_true]),
                                "pred_idx": int(np.argmax(res["test_probs_cal"][r_idx])),
                            }
                        )
                    np.savez_compressed(sample_gradcam_path, cams=np.stack(cams))
                    (exp_dir / "gradcam_fold0_meta.json").write_text(json.dumps(cam_meta, indent=2), encoding="utf-8")

        del res, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oof_df = pd.concat(oof_rows, ignore_index=True)
    oof_df.to_csv(oof_file, index=False)

    y_all = oof_df["label_idx"].to_numpy(dtype=int)
    p_raw = oof_df[prob_cols_raw].to_numpy(dtype=np.float64)
    p_cal = oof_df[prob_cols_cal].to_numpy(dtype=np.float64)

    img_metrics_raw = compute_multiclass_metrics(p_raw, y_all)
    img_metrics_cal = compute_multiclass_metrics(p_cal, y_all)

    if fold_col == "patient_fold":
        _, pat_metrics_cal = aggregate_patient_level_predictions(oof_df, prob_cols_cal)
        boot_img = bootstrap_patient_clusters(
            oof_df["Patient_id"].to_numpy(), y_all, p_cal, probs_b=None, n_boot=2000, seed=RANDOM_SEED
        )
    else:
        pat_metrics_cal = None
        boot_img = None

    fold_stat_keys = ["accuracy", "balanced_accuracy", "macro_f1", "macro_auroc", "log_loss", "ece", "aurc"]
    fold_mean_sd = {}
    for k in fold_stat_keys:
        vals = np.array([fr["cal"][k] for fr in fold_results], dtype=float)
        fold_mean_sd[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "sd": round(float(np.std(vals, ddof=1)), 4),
        }

    elapsed = round(time.perf_counter() - t_start, 1)
    summary = {
        "id": exp_id,
        "label": spec["label"],
        "kind": spec["kind"],
        "backbone": spec["backbone"],
        "quant_mode": spec["quant"],
        "multimodal": spec["multimodal"],
        "fold_col": fold_col,
        "elapsed_sec": elapsed,
        "layer_counts": layer_counts,
        "benchmark": bench_result,
        "fold_results": fold_results,
        "fold_mean_sd_cal": fold_mean_sd,
        "oof_image_metrics_raw": img_metrics_raw,
        "oof_image_metrics_cal": img_metrics_cal,
        "oof_patient_metrics_cal": pat_metrics_cal,
        "patient_cluster_bootstrap": boot_img,
    }
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"--> DONE {exp_id} in {elapsed}s | OOF Image AUC={img_metrics_cal['macro_auroc']:.4f} "
        f"F1={img_metrics_cal['macro_f1']:.4f} Acc={img_metrics_cal['accuracy']:.4f} ECE={img_metrics_cal['ece']:.4f}",
        flush=True,
    )
    return summary


def compute_oof_ensembles_and_contrasts() -> dict[str, Any]:
    """Compute post-hoc soft-voting ensembles and paired patient-cluster bootstrap contrasts."""
    exp_dir = RESULTS_DIR / "experiments"

    def _load_oof(eid: str) -> pd.DataFrame:
        return pd.read_csv(exp_dir / eid / "oof_predictions.csv").sort_values(["Patient_id", "Image_id"]).reset_index(drop=True)

    prob_cols_cal = [f"prob_cal_{CLASS_SHORT[c]}" for c in CLASS_NAMES]
    contrasts: dict[str, Any] = {}
    ens_records = []

    if all((exp_dir / eid / "oof_predictions.csv").exists() for eid in ("effnet_b0_fp32_vis", "mbnetv3_fp32_vis")):
        e_df = _load_oof("effnet_b0_fp32_vis")
        m_df = _load_oof("mbnetv3_fp32_vis")
        p_vis_ens = 0.5 * (e_df[prob_cols_cal].to_numpy() + m_df[prob_cols_cal].to_numpy())
        y = e_df["label_idx"].to_numpy(dtype=int)
        ens_vis_m = compute_multiclass_metrics(p_vis_ens, y)
        e_pat_df = e_df.copy()
        for ci, ccol in enumerate(prob_cols_cal):
            e_pat_df[ccol] = p_vis_ens[:, ci]
        _, pat_vis_m = aggregate_patient_level_predictions(e_pat_df, prob_cols_cal)
        ens_records.append(
            {
                "id": "ens2_fp32_vis",
                "label": "FP32 2-CNN Vision Ensemble (EffNet-B0 + MobileNetV3)",
                "oof_image_metrics_cal": ens_vis_m,
                "oof_patient_metrics_cal": pat_vis_m,
            }
        )

    if all((exp_dir / eid / "oof_predictions.csv").exists() for eid in ("effnet_b0_fp32_mm", "resnet50_fp32_mm", "mbnetv3_fp32_mm")):
        d1 = _load_oof("effnet_b0_fp32_mm")
        d2 = _load_oof("resnet50_fp32_mm")
        d3 = _load_oof("mbnetv3_fp32_mm")
        p_mm_ens = (d1[prob_cols_cal].to_numpy() + d2[prob_cols_cal].to_numpy() + d3[prob_cols_cal].to_numpy()) / 3.0
        y = d1["label_idx"].to_numpy(dtype=int)
        ens_mm_m = compute_multiclass_metrics(p_mm_ens, y)
        e_pat_df = d1.copy()
        for ci, ccol in enumerate(prob_cols_cal):
            e_pat_df[ccol] = p_mm_ens[:, ci]
        _, pat_mm_m = aggregate_patient_level_predictions(e_pat_df, prob_cols_cal)
        ens_records.append(
            {
                "id": "ens3_fp32_mm_rn",
                "label": "FP32 3-CNN Multimodal Ensemble (EffNet-B0 + ResNet-50 + MobileNetV3)",
                "oof_image_metrics_cal": ens_mm_m,
                "oof_patient_metrics_cal": pat_mm_m,
            }
        )

    if all((exp_dir / eid / "oof_predictions.csv").exists() for eid in ("effnet_b0_fp32_mm", "densenet121_fp32_mm", "mbnetv3_fp32_mm")):
        d1 = _load_oof("effnet_b0_fp32_mm")
        d2 = _load_oof("densenet121_fp32_mm")
        d3 = _load_oof("mbnetv3_fp32_mm")
        p_mm_ens = (d1[prob_cols_cal].to_numpy() + d2[prob_cols_cal].to_numpy() + d3[prob_cols_cal].to_numpy()) / 3.0
        y = d1["label_idx"].to_numpy(dtype=int)
        ens_mm_m = compute_multiclass_metrics(p_mm_ens, y)
        e_pat_df = d1.copy()
        for ci, ccol in enumerate(prob_cols_cal):
            e_pat_df[ccol] = p_mm_ens[:, ci]
        _, pat_mm_m = aggregate_patient_level_predictions(e_pat_df, prob_cols_cal)
        ens_records.append(
            {
                "id": "ens3_fp32_mm",
                "label": "FP32 3-CNN Multimodal Ensemble (EffNet-B0 + DenseNet121 + MobileNetV3)",
                "oof_image_metrics_cal": ens_mm_m,
                "oof_patient_metrics_cal": pat_mm_m,
            }
        )

    pairs = [
        ("effnet_b0_naive3_vis", "effnet_b0_polar3_vis", "Polar Effect at 3-Bit Vision-Only (Polar - Naive Vis)"),
        ("effnet_b0_polar3_vis", "effnet_b0_turboq3_vis", "Damped QJL Effect at 3-Bit Vision-Only (Polar+QJL - Polar)"),
        ("effnet_b0_naive3_vis", "effnet_b0_naive3_mm", "Metadata Rescue at Naive 3-Bit (Naive MM - Naive Vis)"),
        ("effnet_b0_naive3_mm", "effnet_b0_turboq3_mm", "Polar+QJL at 3-Bit Multimodal (TurboQ-Link - Naive MM)"),
        ("effnet_b0_naive3_vis", "effnet_b0_turboq3_mm", "Full TurboQ-Link Gain vs 3-Bit Naive Vision (TurboQ-Link - Naive Vis)"),
        ("effnet_b0_turboq3_vis", "effnet_b0_turboq3_mm", "Metadata Anchoring at 3-Bit Polar+QJL (MM - Vision-Only)"),
        ("effnet_b0_fp32_vis", "effnet_b0_fp32_mm", "Metadata Anchoring at FP32 (MM - Vision-Only)"),
        ("effnet_b0_fp32_mm", "effnet_b0_turboq3_mm", "Quantization Retention vs FP32 Reference (TurboQ-Link - FP32 MM)"),
        ("mbnetv3_naive3_vis", "mbnetv3_turboq3_mm", "MobileNetV3 Full TurboQ-Link Gain vs 3-Bit Naive Vision"),
        ("effnet_b0_fp32_mm", "effnet_b0_leaky_random", "Patient-Leakage Inflation Bias (Random Split - Patient Split)"),
    ]
    for id_a, id_b, desc in pairs:
        if not ((exp_dir / id_a / "oof_predictions.csv").exists() and (exp_dir / id_b / "oof_predictions.csv").exists()):
            continue
        da = _load_oof(id_a)
        db = _load_oof(id_b)
        if len(da) != len(db):
            continue
        y = da["label_idx"].to_numpy(dtype=int)
        pids = da["Patient_id"].to_numpy()
        pa = da[prob_cols_cal].to_numpy(dtype=np.float64)
        pb = db[prob_cols_cal].to_numpy(dtype=np.float64)
        contrasts[f"{id_b}_vs_{id_a}"] = {
            "description": desc,
            "model_a": id_a,
            "model_b": id_b,
            **bootstrap_patient_clusters(pids, y, pa, pb, n_boot=2000, seed=RANDOM_SEED),
        }

    out = {"ensembles": ens_records, "paired_contrasts": contrasts}
    (RESULTS_DIR / "ensembles_and_contrasts.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full TurboQ-Link SkinDisNet experiment suite.")
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of experiment IDs.")
    parser.add_argument("--force", action="store_true", help="Re-run even if cached results exist.")
    args = parser.parse_args()

    cohort_csv = RESULTS_DIR / "skindisnet_clean_cohort.csv"
    if not cohort_csv.exists():
        raise FileNotFoundError(f"Clean cohort CSV missing: {cohort_csv}. Run scripts/run_audit_eda.py first.")

    df = pd.read_csv(cohort_csv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    imgs_u8 = preload_image_tensor_u8(df["image_path"].tolist(), device=device, resize_to=240)
    print(f"Loaded tensor cache {tuple(imgs_u8.shape)} on {imgs_u8.device} ({imgs_u8.numel() / (1024**2):.1f} MB)", flush=True)

    specs = EXPERIMENT_SPECS
    if args.only:
        spec_map = {s["id"]: s for s in EXPERIMENT_SPECS}
        specs = [spec_map[eid] for eid in args.only if eid in spec_map]

    for spec in specs:
        run_single_experiment(spec, df=df, imgs_u8=imgs_u8, device=device, force=args.force)

    master_rows = []
    for spec in EXPERIMENT_SPECS:
        sf = RESULTS_DIR / "experiments" / spec["id"] / "summary.json"
        if not sf.exists():
            continue
        s = json.loads(sf.read_text(encoding="utf-8"))
        im = s["oof_image_metrics_cal"]
        pm = s["oof_patient_metrics_cal"] or {}
        bm = s["benchmark"] or {}
        fms = s["fold_mean_sd_cal"]
        boot = (s.get("patient_cluster_bootstrap") or {}).get("metrics_ci", {})
        master_rows.append(
            {
                "id": s["id"],
                "label": s["label"],
                "backbone": s["backbone"],
                "quant_mode": s["quant_mode"],
                "multimodal": s["multimodal"],
                "fold_col": s["fold_col"],
                "oof_auc": im["macro_auroc"],
                "oof_auc_ci": f"{boot['macro_auroc']['ci_low']:.4f}-{boot['macro_auroc']['ci_high']:.4f}" if boot else "",
                "oof_f1": im["macro_f1"],
                "oof_bal_acc": im["balanced_accuracy"],
                "oof_acc": im["accuracy"],
                "oof_ece": im["ece"],
                "oof_nll": im["log_loss"],
                "oof_aurc": im["aurc"],
                "pat_auc": pm.get("macro_auroc"),
                "pat_f1": pm.get("macro_f1"),
                "pat_acc": pm.get("accuracy"),
                "fold_auc_mean_sd": f"{fms['macro_auroc']['mean']:.4f}±{fms['macro_auroc']['sd']:.4f}",
                "fold_f1_mean_sd": f"{fms['macro_f1']['mean']:.4f}±{fms['macro_f1']['sd']:.4f}",
                "params_m": bm.get("params_millions"),
                "pth_mb": bm.get("fp32_state_dict_mb"),
                "deployed_mb": bm.get("deployed_artifact_mb"),
                "compression_x": bm.get("compression_vs_pth"),
                "eff_bpw_payload": bm.get("effective_bpw_payload"),
                "eff_bpw_whole": bm.get("effective_bpw_whole_model"),
                "cpu_ms": bm.get("cpu_median_ms"),
                "cpu_fps": bm.get("cpu_fps"),
                "gpu_ms": bm.get("gpu_median_ms"),
                "gpu_fps": bm.get("gpu_fps"),
                "elapsed_sec": s["elapsed_sec"],
            }
        )
    master_df = pd.DataFrame(master_rows)
    master_df.to_csv(RESULTS_DIR / "master_benchmark_summary.csv", index=False)
    compute_oof_ensembles_and_contrasts()
    print("\n=== Saved master_benchmark_summary.csv & ensembles_and_contrasts.json ===")


if __name__ == "__main__":
    main()
