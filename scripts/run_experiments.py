"""Master experiment runner for DermQ-MM: FP32/FP16/INT8/INT4 patient-wise 5-fold suite."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from dermq_mm.benchmark import benchmark_model_artifact
from dermq_mm.bitpack import pack_model_dqm, roundtrip_fp16_weights, unpack_dqm_into_model
from dermq_mm.config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    CLASS_SHORT,
    N_FOLDS,
    RANDOM_SEED,
    RESULTS_DIR,
)
from dermq_mm.dataset import FoldMetadataEncoder, build_transforms
from dermq_mm.metrics import (
    aggregate_patient_level_predictions,
    bootstrap_patient_clusters,
    bootstrap_patient_level_paired,
    compute_multiclass_metrics,
    fit_temperature,
    holm_bonferroni_adjust,
    softmax_np,
)
from dermq_mm.models import DermQMMModel, MetadataOnlyMLP, count_quantized_layers
from dermq_mm.quantization import QuantMode
from dermq_mm.splits import get_nested_fold_indices
from dermq_mm.trainer import (
    TrainConfig,
    _build_gpu_transforms,
    compute_gradcam_map,
    predict_tensor_logits,
    train_and_evaluate_fold_fast,
)


def preload_image_tensor_u8(paths: list[str], device: torch.device, resize_to: int = 240) -> torch.Tensor:
    """Decode all cohort images once into a contiguous (N, 3, H, W) uint8 tensor (~282 MB VRAM)."""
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
    {"id": "metadata_mlp", "label": "Clinical Metadata MLP (FP32)", "kind": "meta", "backbone": "mlp", "quant": "fp32", "multimodal": True, "fold_col": "patient_fold", "bs": 64, "epochs": 24, "seed_offset": 0},
    {"id": "resnet50_fp32_mm", "label": "ResNet-50 FP32 Multimodal", "kind": "cnn", "backbone": "resnet50", "quant": "fp32", "multimodal": True, "fold_col": "patient_fold", "bs": 24, "epochs": 16, "seed_offset": 0, "save_ckpt": True},
    {"id": "resnet50_fp16_mm", "label": "ResNet-50 FP16 Multimodal", "kind": "cnn", "backbone": "resnet50", "quant": "fp16", "multimodal": True, "fold_col": "patient_fold", "bs": 24, "epochs": 16, "seed_offset": 0, "fp32_source": "resnet50_fp32_mm"},
    {"id": "effnet_b0_fp32_vis", "label": "EfficientNet-B0 FP32 Vision-Only", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "fp32", "multimodal": False, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0, "save_ckpt": True},
    {"id": "effnet_b0_fp32_mm", "label": "EfficientNet-B0 FP32 Multimodal", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "fp32", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0, "save_ckpt": True},
    {"id": "effnet_b0_fp16_vis", "label": "EfficientNet-B0 FP16 Vision-Only", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "fp16", "multimodal": False, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0, "fp32_source": "effnet_b0_fp32_vis"},
    {"id": "effnet_b0_fp16_mm", "label": "EfficientNet-B0 FP16 Multimodal", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "fp16", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0, "fp32_source": "effnet_b0_fp32_mm"},
    {"id": "mbnetv3_fp32_vis", "label": "MobileNetV3-Large FP32 Vision-Only", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "fp32", "multimodal": False, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0, "save_ckpt": True},
    {"id": "mbnetv3_fp32_mm", "label": "MobileNetV3-Large FP32 Multimodal", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "fp32", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0, "save_ckpt": True},
    {"id": "mbnetv3_fp16_vis", "label": "MobileNetV3-Large FP16 Vision-Only", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "fp16", "multimodal": False, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0, "fp32_source": "mbnetv3_fp32_vis"},
    {"id": "mbnetv3_fp16_mm", "label": "MobileNetV3-Large FP16 Multimodal", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "fp16", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0, "fp32_source": "mbnetv3_fp32_mm"},
    {"id": "effnet_b0_int8_vis", "label": "EfficientNet-B0 INT8 QAT Vision-Only", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "int8_qat", "multimodal": False, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0},
    {"id": "effnet_b0_int8_mm", "label": "EfficientNet-B0 INT8 QAT Multimodal", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "int8_qat", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0},
    {"id": "effnet_b0_int4_vis", "label": "EfficientNet-B0 INT4 LSQ Vision-Only", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "int4_qat", "multimodal": False, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0},
    {"id": "effnet_b0_int4_mm", "label": "EfficientNet-B0 INT4 LSQ Multimodal", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "int4_qat", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0},
    {"id": "effnet_b0_int4_mm_kd", "label": "EfficientNet-B0 INT4 LSQ+KD Multimodal", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "int4_qat", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0, "kd_teacher": "effnet_b0_fp32_mm", "kd_alpha": 0.35, "kd_temp": 3.0},
    {"id": "effnet_b0_int4_mm_cb", "label": "EfficientNet-B0 INT4 Focal-CB Multimodal", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "int4_qat", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0, "loss_type": "focal_cb", "focal_gamma": 1.5, "cb_beta": 0.995},
    {"id": "effnet_b0_int4_mm_s101", "label": "EfficientNet-B0 INT4 Multimodal (Seed 101)", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "int4_qat", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 59},
    {"id": "effnet_b0_int4_mm_s202", "label": "EfficientNet-B0 INT4 Multimodal (Seed 202)", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "int4_qat", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 160},
    {"id": "mbnetv3_int8_vis", "label": "MobileNetV3-Large INT8 QAT Vision-Only", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "int8_qat", "multimodal": False, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0},
    {"id": "mbnetv3_int8_mm", "label": "MobileNetV3-Large INT8 QAT Multimodal", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "int8_qat", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0},
    {"id": "mbnetv3_int4_vis", "label": "MobileNetV3-Large INT4 LSQ Vision-Only", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "int4_qat", "multimodal": False, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0},
    {"id": "mbnetv3_int4_mm", "label": "MobileNetV3-Large INT4 LSQ Multimodal", "kind": "cnn", "backbone": "mobilenetv3_large_100", "quant": "int4_qat", "multimodal": True, "fold_col": "patient_fold", "bs": 32, "epochs": 16, "seed_offset": 0},
    {"id": "effnet_b0_leaky_random", "label": "Leaky Image-Random Split Baseline (EfficientNet-B0 FP32 MM)", "kind": "cnn", "backbone": "efficientnet_b0", "quant": "fp32", "multimodal": True, "fold_col": "naive_random_fold", "bs": 32, "epochs": 16, "seed_offset": 0},
]

PRIMARY_CONFIRMATORY_PAIRS: list[tuple[str, str, str]] = [
    ("effnet_b0_fp32_mm", "effnet_b0_leaky_random", "Patient-Leakage Inflation Bias (Random Split - Patient Split)"),
    ("effnet_b0_int4_vis", "effnet_b0_int4_mm", "Clinical Metadata Gain at INT4 (EffNet-B0 INT4 MM - Vision-Only)"),
    ("metadata_mlp", "effnet_b0_int4_mm", "Visual Gain Beyond Metadata at INT4 (INT4 MM - Metadata MLP)"),
    ("effnet_b0_fp32_mm", "effnet_b0_int4_mm", "INT4 Retention vs FP32 Reference (INT4 MM - FP32 MM)"),
]

SECONDARY_EXPLORATORY_PAIRS: list[tuple[str, str, str]] = [
    ("effnet_b0_int8_mm", "effnet_b0_int4_mm", "INT4 vs INT8 Precision Comparison (INT4 MM - INT8 MM)"),
    ("effnet_b0_fp32_mm", "effnet_b0_fp16_mm", "FP16 vs FP32 Precision Comparison (FP16 MM - FP32 MM)"),
    ("effnet_b0_int4_mm", "effnet_b0_int4_mm_kd", "FP32-to-INT4 Knowledge Distillation Gain (INT4-KD - INT4-CE)"),
    ("effnet_b0_int4_mm", "effnet_b0_int4_mm_cb", "Class-Balanced Focal Loss vs Weighted CE at INT4 (INT4-CB - INT4-CE)"),
    ("mbnetv3_int4_vis", "mbnetv3_int4_mm", "MobileNetV3 Clinical Metadata Gain at INT4 (MM - Vision-Only)"),
    ("metadata_mlp", "mbnetv3_int4_mm", "MobileNetV3 Visual Gain Beyond Metadata at INT4 (INT4 MM - Metadata MLP)"),
    ("effnet_b0_fp32_vis", "effnet_b0_fp32_mm", "Clinical Metadata Gain at FP32 (EffNet-B0 MM - Vision-Only)"),
    ("metadata_mlp", "effnet_b0_fp32_mm", "Visual Gain Beyond Metadata at FP32 (FP32 MM - Metadata MLP)"),
]


def _resolve_fp32_baseline_mb(spec: dict[str, Any]) -> float | None:
    """Look up matched FP32 baseline .pth size on disk for honest compression denominator reporting."""
    bb = spec["backbone"]
    mm = bool(spec["multimodal"])
    cand_ids: list[str] = []
    if bb == "efficientnet_b0":
        cand_ids = ["effnet_b0_fp32_mm" if mm else "effnet_b0_fp32_vis", "effnet_b0_fp32_mm"]
    elif bb == "mobilenetv3_large_100":
        cand_ids = ["mbnetv3_fp32_mm" if mm else "mbnetv3_fp32_vis", "mbnetv3_fp32_mm"]
    elif bb == "resnet50":
        cand_ids = ["resnet50_fp32_mm"]
    for cid in cand_ids:
        sf = RESULTS_DIR / "experiments" / cid / "summary.json"
        if sf.exists():
            bm = json.loads(sf.read_text(encoding="utf-8")).get("benchmark") or {}
            if bm.get("fp32_state_dict_mb"):
                return float(bm["fp32_state_dict_mb"])
    return None


def _build_model(spec: dict[str, Any], meta_dim: int, pretrained: bool = True) -> torch.nn.Module:
    if spec["kind"] == "meta":
        return MetadataOnlyMLP(meta_dim=meta_dim, num_classes=len(CLASS_NAMES))
    qmode: QuantMode = spec["quant"]
    return DermQMMModel(
        backbone_name=spec["backbone"],
        meta_dim=meta_dim,
        num_classes=len(CLASS_NAMES),
        quant_mode=qmode,
        multimodal=bool(spec["multimodal"]),
        pretrained=pretrained,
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
    is_quantized = spec["quant"] != "fp32"
    is_fp16 = spec["quant"] == "fp16"
    fp32_src = spec.get("fp32_source")
    fold_unpack_diffs: list[float] = []
    fold_gpu_vs_qat_diffs: list[float] = []
    seed_offset = int(spec.get("seed_offset", 0))
    _, eval_tf = _build_gpu_transforms(image_size=224)

    for test_fold in range(N_FOLDS):
        fold_seed = RANDOM_SEED + seed_offset + test_fold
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

        cached_fp32_pt = (
            ARTIFACTS_DIR / "checkpoints" / str(fp32_src) / f"fold_{test_fold}.pt"
            if (is_fp16 and fp32_src)
            else None
        )
        use_cached_fp32 = cached_fp32_pt is not None and cached_fp32_pt.exists()

        if use_cached_fp32 and cached_fp32_pt is not None:
            model = _build_model(spec, meta_dim=x_tr_meta.shape[1], pretrained=False)
            model.load_state_dict(torch.load(cached_fp32_pt, map_location="cpu", weights_only=True))
            model.eval()
            if layer_counts is None:
                layer_counts = count_quantized_layers(model)

            va_m_t = torch.as_tensor(np.array(x_va_meta, copy=True), dtype=torch.float32, device=device)
            te_m_t = torch.as_tensor(np.array(x_te_meta, copy=True), dtype=torch.float32, device=device)
            ref_cpu = roundtrip_fp16_weights(model)
            ref_gpu = copy.deepcopy(ref_cpu).to(device).eval()
            val_logits = predict_tensor_logits(
                ref_gpu, imgs_u8, va_m_t, np.asarray(val_idx, dtype=np.int64), eval_tf, int(spec["bs"]) * 2, device
            )
            temperature = fit_temperature(val_logits, va_df["label_idx"].to_numpy(dtype=int))
            test_logits_ref = predict_tensor_logits(
                ref_gpu, imgs_u8, te_m_t, np.asarray(test_idx, dtype=np.int64), eval_tf, int(spec["bs"]) * 2, device
            )
            del ref_gpu
            res: dict[str, Any] = {
                "model": model,
                "best_epoch": -1,
                "temperature": round(temperature, 4),
                "test_logits": test_logits_ref,
                "test_labels": te_df["label_idx"].to_numpy(dtype=int),
            }
        else:
            model = _build_model(spec, meta_dim=x_tr_meta.shape[1], pretrained=True)
            if layer_counts is None:
                layer_counts = count_quantized_layers(model)

            teacher_model = None
            if spec.get("kd_teacher"):
                t_ckpt = ARTIFACTS_DIR / "checkpoints" / str(spec["kd_teacher"]) / f"fold_{test_fold}.pt"
                if not t_ckpt.exists():
                    raise FileNotFoundError(f"KD teacher checkpoint missing: {t_ckpt}. Run {spec['kd_teacher']} first.")
                teacher_model = DermQMMModel(
                    backbone_name=spec["backbone"],
                    meta_dim=x_tr_meta.shape[1],
                    num_classes=len(CLASS_NAMES),
                    quant_mode="fp32",
                    multimodal=bool(spec["multimodal"]),
                    pretrained=False,
                )
                teacher_model.load_state_dict(torch.load(t_ckpt, map_location="cpu", weights_only=True))

            cfg = TrainConfig(
                epochs=int(spec["epochs"]),
                batch_size=int(spec["bs"]),
                seed=fold_seed,
                lr_backbone=1.5e-3 if is_meta_only else 2.5e-4,
                lr_head=1.0e-3,
                loss_type=str(spec.get("loss_type", "weighted_ce")),
                focal_gamma=float(spec.get("focal_gamma", 1.5)),
                cb_beta=float(spec.get("cb_beta", 0.995)),
                kd_alpha=float(spec.get("kd_alpha", 0.0)),
                kd_temp=float(spec.get("kd_temp", 3.0)),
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
                teacher_model=teacher_model,
            )
            if teacher_model is not None:
                del teacher_model

            if spec.get("save_ckpt"):
                torch.save({k: v.detach().cpu() for k, v in res["model"].state_dict().items()}, ckpt_dir / f"fold_{test_fold}.pt")

        eval_model_for_cam = res["model"]
        if is_quantized:
            fold_dqm = ckpt_dir / f"fold_{test_fold}.dqm"
            cpu_m = copy.deepcopy(res["model"]).cpu().eval()
            pack_model_dqm(cpu_m, out_path=fold_dqm)
            unpacked_cpu = unpack_dqm_into_model(cpu_m, fold_dqm)
            ref_cpu = roundtrip_fp16_weights(cpu_m) if is_fp16 else cpu_m
            # 1) Exact CPU binary round-trip verification (proves .dqm pack/unpack fidelity)
            sample_idx_cpu = np.asarray(test_idx[: min(8, len(test_idx))], dtype=np.int64)
            x_s_cpu = eval_tf(imgs_u8[sample_idx_cpu].to("cpu"))
            xm_s_cpu = torch.as_tensor(np.array(x_te_meta[: len(sample_idx_cpu)], copy=True), dtype=torch.float32)
            with torch.no_grad():
                y_before_cpu = ref_cpu(x_s_cpu, xm_s_cpu)
                y_after_cpu = unpacked_cpu(x_s_cpu, xm_s_cpu)
            serial_diff = float((y_before_cpu - y_after_cpu).abs().max().item())
            assert serial_diff <= 1e-4, f"Binary serialization mismatch in {exp_id} fold {test_fold}: {serial_diff}"

            max_w_diff = 0.0
            for m1, m2 in zip(ref_cpu.modules(), unpacked_cpu.modules()):
                if hasattr(m1, "w_quant") and not isinstance(m1.w_quant, torch.nn.Identity):
                    with torch.no_grad():
                        w_ref = m1.w_quant(m1.weight)
                    max_w_diff = max(max_w_diff, float((w_ref - m2.weight).abs().max().item()))
                elif is_fp16 and isinstance(m1, (torch.nn.Conv2d, torch.nn.Linear)):
                    max_w_diff = max(max_w_diff, float((m1.weight - m2.weight).abs().max().item()))
            assert max_w_diff <= 1e-4, f"Weight decode mismatch in {exp_id} fold {test_fold}: {max_w_diff}"

            # 2) Evaluate full test fold strictly from the unpacked disk binary on GPU
            unpacked_m = unpacked_cpu.to(device).eval()
            te_m_t = torch.as_tensor(np.array(x_te_meta, copy=True), dtype=torch.float32, device=device)
            unpacked_logits = predict_tensor_logits(
                unpacked_m,
                imgs_u8,
                te_m_t,
                np.asarray(test_idx, dtype=np.int64),
                eval_tf,
                int(spec["bs"]) * 2,
                device,
                is_meta_only=False,
            )
            gpu_fold_diff = float(np.max(np.abs(res["test_logits"] - unpacked_logits)))
            fold_unpack_diffs.append(round(serial_diff, 7))
            fold_gpu_vs_qat_diffs.append(round(gpu_fold_diff, 7))
            t_cal = float(res["temperature"])
            res["test_logits"] = unpacked_logits
            res["test_probs_raw"] = softmax_np(unpacked_logits)
            res["test_probs_cal"] = softmax_np(unpacked_logits / t_cal)
            res["fold_metrics_raw"] = compute_multiclass_metrics(res["test_probs_raw"], res["test_labels"], num_classes=len(CLASS_NAMES))
            res["fold_metrics_cal"] = compute_multiclass_metrics(res["test_probs_cal"], res["test_labels"], num_classes=len(CLASS_NAMES))
            eval_model_for_cam = unpacked_m
            fold_unpack_diff_str = f" | serial_diff={serial_diff:.2e} w_diff={max_w_diff:.2e} gpu_diff={gpu_fold_diff:.2e}"
        else:
            fold_unpack_diff_str = ""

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
        src_tag = " [from cached FP32]" if use_cached_fp32 else ""
        print(
            f"  Fold {test_fold}{src_tag} | ep={res['best_epoch']:02d} T={res['temperature']:.2f} | "
            f"AUC={fold_summary['cal']['macro_auroc']:.4f} F1={fold_summary['cal']['macro_f1']:.4f} "
            f"BalAcc={fold_summary['cal']['balanced_accuracy']:.4f} ECE={fold_summary['cal']['ece']:.4f}{fold_unpack_diff_str}",
            flush=True,
        )

        if test_fold == 0 and spec["kind"] == "cnn":
            fp32_ref_mb = _resolve_fp32_baseline_mb(spec)
            bench_result = benchmark_model_artifact(
                res["model"],
                name=exp_id,
                meta_dim=x_tr_meta.shape[1],
                tmp_dir=ckpt_dir,
                run_gpu=torch.cuda.is_available(),
                fp32_baseline_mb=fp32_ref_mb,
            )
            if exp_id in ("effnet_b0_fp32_mm", "effnet_b0_int4_mm"):
                target_layer = _find_gradcam_target_layer(eval_model_for_cam, spec["backbone"])
                if target_layer is not None:
                    chosen_rows = []
                    for c_idx in range(len(CLASS_NAMES)):
                        m = te_df.index[te_df["label_idx"] == c_idx].tolist()
                        if m:
                            chosen_rows.append(m[0])
                    cams = []
                    cam_meta = []
                    eval_img_tf = build_transforms(is_train=False)
                    dev_model = eval_model_for_cam.to(device)
                    for r_idx in chosen_rows:
                        with Image.open(te_df.loc[r_idx, "image_path"]) as im:
                            xi = eval_img_tf(im.convert("RGB")).unsqueeze(0).to(device)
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

        if is_quantized:
            del unpacked_m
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
        pat_df, pat_metrics_cal = aggregate_patient_level_predictions(oof_df, prob_cols_cal)
        boot_img = bootstrap_patient_clusters(
            oof_df["Patient_id"].to_numpy(), y_all, p_cal, probs_b=None, n_boot=5000, seed=RANDOM_SEED
        )
        boot_pat = bootstrap_patient_level_paired(
            pat_df["label_idx"].to_numpy(dtype=int),
            pat_df[prob_cols_cal].to_numpy(dtype=np.float64),
            probs_b=None,
            n_boot=5000,
            seed=RANDOM_SEED,
        )
    else:
        pat_metrics_cal = None
        boot_img = None
        boot_pat = None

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
        "evaluated_from_unpacked_binary": is_quantized,
        "fold_unpack_max_logit_diffs": fold_unpack_diffs if is_quantized else [],
        "max_fold_unpack_logit_diff": float(round(max(fold_unpack_diffs), 7)) if fold_unpack_diffs else 0.0,
        "fold_gpu_vs_qat_logit_diffs": fold_gpu_vs_qat_diffs if is_quantized else [],
        "max_fold_gpu_vs_qat_logit_diff": float(round(max(fold_gpu_vs_qat_diffs), 7)) if fold_gpu_vs_qat_diffs else 0.0,
        "benchmark": bench_result,
        "fold_results": fold_results,
        "fold_mean_sd_cal": fold_mean_sd,
        "oof_image_metrics_raw": img_metrics_raw,
        "oof_image_metrics_cal": img_metrics_cal,
        "oof_patient_metrics_cal": pat_metrics_cal,
        "patient_cluster_bootstrap": boot_img,
        "patient_level_bootstrap": boot_pat,
    }
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"--> DONE {exp_id} in {elapsed}s | OOF Image AUC={img_metrics_cal['macro_auroc']:.4f} "
        f"F1={img_metrics_cal['macro_f1']:.4f} Acc={img_metrics_cal['accuracy']:.4f} ECE={img_metrics_cal['ece']:.4f}",
        flush=True,
    )
    return summary


def _apply_family_holm(contrasts: dict[str, Any], keys: list[str]) -> None:
    """Apply Holm-Bonferroni adjustment to both macro_auroc and macro_f1 inside one hypothesis family."""
    for metric in ("macro_auroc", "macro_f1"):
        img_keys = [k for k in keys if k in contrasts]
        img_raw = [float(contrasts[k]["delta_b_minus_a"][metric]["p_value"]) for k in img_keys]
        img_adj = holm_bonferroni_adjust(img_raw)
        for ckey, padj in zip(img_keys, img_adj):
            contrasts[ckey]["delta_b_minus_a"][metric]["p_value_holm"] = padj
            contrasts[ckey]["delta_b_minus_a"][metric]["p_value_holm_display"] = "< 0.0004" if padj < 0.0004 else f"{padj:.4f}"

        pat_keys = [k for k in keys if k in contrasts and contrasts[k].get("patient_level") is not None]
        pat_raw = [float(contrasts[k]["patient_level"]["delta_b_minus_a"][metric]["p_value"]) for k in pat_keys]
        pat_adj = holm_bonferroni_adjust(pat_raw)
        for ckey, padj in zip(pat_keys, pat_adj):
            contrasts[ckey]["patient_level"]["delta_b_minus_a"][metric]["p_value_holm"] = padj
            contrasts[ckey]["patient_level"]["delta_b_minus_a"][metric]["p_value_holm_display"] = "< 0.0004" if padj < 0.0004 else f"{padj:.4f}"


def compute_oof_ensembles_and_contrasts() -> dict[str, Any]:
    """Compute post-hoc ensembles and two-family Holm-Bonferroni paired 5,000-bootstrap contrasts."""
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

    families: dict[str, list[tuple[str, str, str]]] = {
        "primary_confirmatory": PRIMARY_CONFIRMATORY_PAIRS,
        "secondary_exploratory": SECONDARY_EXPLORATORY_PAIRS,
    }
    family_keys: dict[str, list[str]] = {"primary_confirmatory": [], "secondary_exploratory": []}

    for family_name, pairs in families.items():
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
            img_boot = bootstrap_patient_clusters(pids, y, pa, pb, n_boot=5000, seed=RANDOM_SEED)

            pat_boot = None
            if id_a != "effnet_b0_leaky_random" and id_b != "effnet_b0_leaky_random":
                p_df_a, _ = aggregate_patient_level_predictions(da, prob_cols_cal)
                p_df_b, _ = aggregate_patient_level_predictions(db, prob_cols_cal)
                p_df_a = p_df_a.sort_values("Patient_id").reset_index(drop=True)
                p_df_b = p_df_b.sort_values("Patient_id").reset_index(drop=True)
                pat_boot = bootstrap_patient_level_paired(
                    p_df_a["label_idx"].to_numpy(dtype=int),
                    p_df_a[prob_cols_cal].to_numpy(dtype=np.float64),
                    p_df_b[prob_cols_cal].to_numpy(dtype=np.float64),
                    n_boot=5000,
                    seed=RANDOM_SEED,
                )

            ckey = f"{id_b}_vs_{id_a}"
            contrasts[ckey] = {
                "family": family_name,
                "description": desc,
                "model_a": id_a,
                "model_b": id_b,
                **img_boot,
                "patient_level": pat_boot,
            }
            family_keys[family_name].append(ckey)

        _apply_family_holm(contrasts, family_keys[family_name])

    out = {
        "ensembles": ens_records,
        "holm_families": {
            "primary_confirmatory": family_keys["primary_confirmatory"],
            "secondary_exploratory": family_keys["secondary_exploratory"],
        },
        "primary_confirmatory": {k: contrasts[k] for k in family_keys["primary_confirmatory"]},
        "secondary_exploratory": {k: contrasts[k] for k in family_keys["secondary_exploratory"]},
        "paired_contrasts": contrasts,
    }
    (RESULTS_DIR / "ensembles_and_contrasts.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def refresh_cached_summaries_and_master() -> None:
    """Recompute tie-aware 5,000-bootstrap CIs, standardize schema floats, and rebuild master CSV + contrasts."""
    prob_cols_cal = [f"prob_cal_{CLASS_SHORT[c]}" for c in CLASS_NAMES]
    master_rows = []
    for spec in EXPERIMENT_SPECS:
        eid = spec["id"]
        exp_dir = RESULTS_DIR / "experiments" / eid
        sf = exp_dir / "summary.json"
        of = exp_dir / "oof_predictions.csv"
        if not (sf.exists() and of.exists()):
            continue
        s = json.loads(sf.read_text(encoding="utf-8"))
        oof_df = pd.read_csv(of)
        y_all = oof_df["label_idx"].to_numpy(dtype=int)
        p_cal = oof_df[prob_cols_cal].to_numpy(dtype=np.float64)

        # Standardize quantized parity fields so they are always numeric floats (never null).
        if s.get("max_fold_unpack_logit_diff") is None:
            s["max_fold_unpack_logit_diff"] = 0.0
        else:
            s["max_fold_unpack_logit_diff"] = float(s["max_fold_unpack_logit_diff"])
        if s.get("max_fold_gpu_vs_qat_logit_diff") is None:
            s["max_fold_gpu_vs_qat_logit_diff"] = 0.0
        else:
            s["max_fold_gpu_vs_qat_logit_diff"] = float(s["max_fold_gpu_vs_qat_logit_diff"])

        if s.get("fold_col") == "patient_fold":
            pat_df, pat_metrics = aggregate_patient_level_predictions(oof_df, prob_cols_cal)
            s["oof_patient_metrics_cal"] = pat_metrics
            # Always refresh bootstraps with exact tie-aware _fast_auroc_binary.
            s["patient_cluster_bootstrap"] = bootstrap_patient_clusters(
                oof_df["Patient_id"].to_numpy(), y_all, p_cal, probs_b=None, n_boot=5000, seed=RANDOM_SEED
            )
            s["patient_level_bootstrap"] = bootstrap_patient_level_paired(
                pat_df["label_idx"].to_numpy(dtype=int),
                pat_df[prob_cols_cal].to_numpy(dtype=np.float64),
                probs_b=None,
                n_boot=5000,
                seed=RANDOM_SEED,
            )

        bm = s.get("benchmark") or {}
        if bm and "compression_vs_fp32_baseline" not in bm:
            fp32_ref = _resolve_fp32_baseline_mb(spec)
            if fp32_ref and bm.get("deployed_artifact_mb"):
                bm["fp32_baseline_mb"] = round(fp32_ref, 4)
                bm["compression_vs_fp32_baseline"] = round(fp32_ref / float(bm["deployed_artifact_mb"]), 2)
                bm["execution_mode_note"] = "Unpacked float32 PyTorch fallback (no custom low-bit TensorRT/NPU kernel)"
                s["benchmark"] = bm

        sf.write_text(json.dumps(s, indent=2), encoding="utf-8")

        im = s["oof_image_metrics_cal"]
        pm = s.get("oof_patient_metrics_cal") or {}
        fms = s["fold_mean_sd_cal"]
        boot_img = (s.get("patient_cluster_bootstrap") or {}).get("metrics_ci", {})
        boot_pat = (s.get("patient_level_bootstrap") or {}).get("metrics_ci", {})
        master_rows.append(
            {
                "id": s["id"],
                "label": s["label"],
                "backbone": s["backbone"],
                "quant_mode": s["quant_mode"],
                "multimodal": s["multimodal"],
                "fold_col": s["fold_col"],
                "oof_auc": im["macro_auroc"],
                "oof_auc_ci": f"{boot_img['macro_auroc']['ci_low']:.4f}-{boot_img['macro_auroc']['ci_high']:.4f}" if boot_img else "",
                "oof_f1": im["macro_f1"],
                "oof_bal_acc": im["balanced_accuracy"],
                "oof_acc": im["accuracy"],
                "oof_ece": im["ece"],
                "oof_nll": im["log_loss"],
                "oof_aurc": im["aurc"],
                "pat_auc": pm.get("macro_auroc"),
                "pat_auc_ci": f"{boot_pat['macro_auroc']['ci_low']:.4f}-{boot_pat['macro_auroc']['ci_high']:.4f}" if boot_pat else "",
                "pat_f1": pm.get("macro_f1"),
                "pat_acc": pm.get("accuracy"),
                "fold_auc_mean_sd": f"{fms['macro_auroc']['mean']:.4f}±{fms['macro_auroc']['sd']:.4f}",
                "fold_f1_mean_sd": f"{fms['macro_f1']['mean']:.4f}±{fms['macro_f1']['sd']:.4f}",
                "params_m": bm.get("params_millions"),
                "pth_mb": bm.get("fp32_state_dict_mb"),
                "fp32_baseline_mb": bm.get("fp32_baseline_mb"),
                "deployed_mb": bm.get("deployed_artifact_mb"),
                "compression_x_shadow": bm.get("compression_vs_pth"),
                "compression_x_fp32": bm.get("compression_vs_fp32_baseline"),
                "eff_bpw_payload": bm.get("effective_bpw_payload"),
                "eff_bpw_whole": bm.get("effective_bpw_whole_model"),
                "max_unpack_diff": float(s.get("max_fold_unpack_logit_diff", 0.0)),
                "max_gpu_vs_qat_diff": float(s.get("max_fold_gpu_vs_qat_logit_diff", 0.0)),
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DermQ-MM SkinDisNet FP32/FP16/INT8/INT4 zero-leakage suite.")
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of experiment IDs.")
    parser.add_argument("--force", action="store_true", help="Re-run even if cached results exist.")
    parser.add_argument("--postprocess-only", action="store_true", help="Only recompute CIs, contrasts, and master CSV.")
    parser.add_argument("--skip-postprocess", action="store_true", help="Skip bootstrap contrast rebuild after batch.")
    args = parser.parse_args()

    if not args.postprocess_only:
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

    if not args.skip_postprocess:
        refresh_cached_summaries_and_master()
        print("\n=== Saved master_benchmark_summary.csv & ensembles_and_contrasts.json ===")


if __name__ == "__main__":
    main()
