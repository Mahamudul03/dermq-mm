"""Unit tests for DermQ-MM leakage prevention, tie-aware metrics, and .dqm binary packing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from dermq_mm.bitpack import (
    pack_kbit_uint8,
    pack_model_dqm,
    roundtrip_fp16_weights,
    unpack_dqm_into_model,
    unpack_kbit_uint8,
)
from dermq_mm.config import CLASS_NAMES, CLASS_TO_IDX
from dermq_mm.data_audit import map_macro_region, normalize_lesion_location
from dermq_mm.dataset import FoldMetadataEncoder
from dermq_mm.metrics import (
    _fast_auroc_binary,
    aggregate_patient_level_predictions,
    bootstrap_patient_clusters,
    bootstrap_patient_level_paired,
    compute_multiclass_metrics,
    format_p_value,
    holm_bonferroni_adjust,
)
from dermq_mm.models import DermQMMModel, count_quantized_layers
from dermq_mm.splits import (
    assign_patient_grouped_folds,
    get_nested_fold_indices,
    verify_fold_isolation,
)
from dermq_mm.trainer import compute_effective_class_weights


def _make_synthetic_cohort() -> pd.DataFrame:
    rows = []
    pid = 1
    for cname in CLASS_NAMES:
        for _ in range(10):
            n_imgs = 2 if (pid % 2 == 0) else 3
            for j in range(n_imgs):
                rows.append(
                    {
                        "Patient_id": f"P_{pid:03d}",
                        "Image_id": f"IMG_{pid:03d}_{j}",
                        "label_name": cname,
                        "label_idx": CLASS_TO_IDX[cname],
                        "age_years": 20.0 + (pid % 40),
                        "sex_clean": "Female" if pid % 2 == 0 else "Male",
                        "location_clean": "Hand" if pid % 3 == 0 else "Foot",
                        "macro_region": "Upper Extremity" if pid % 3 == 0 else "Lower Extremity",
                    }
                )
            pid += 1
    return pd.DataFrame(rows)


def test_patient_grouped_splits_have_zero_overlap() -> None:
    df = _make_synthetic_cohort()
    df = assign_patient_grouped_folds(df, n_splits=5, seed=42)
    audit = verify_fold_isolation(df, fold_col="patient_fold")
    assert audit["max_patient_overlap"] == 0
    assert audit["min_patients_per_class_per_fold"] >= 2

    for test_fold in range(5):
        tr, va, te = get_nested_fold_indices(df, test_fold)
        assert len(tr) > 0 and len(va) > 0 and len(te) > 0


def test_metadata_encoder_handles_unseen_test_locations() -> None:
    train_df = pd.DataFrame(
        {
            "age_years": [10.0, 20.0, 30.0],
            "sex_clean": ["Male", "Female", "Male"],
            "macro_region": ["Upper Extremity", "Lower Extremity", "Head & Neck"],
            "location_clean": ["Hand", "Foot", "Face"],
        }
    )
    test_df = pd.DataFrame(
        {
            "age_years": [25.0],
            "sex_clean": ["Female"],
            "macro_region": ["Trunk & Flexural"],
            "location_clean": ["Shoulder"],
        }
    )
    enc = FoldMetadataEncoder().fit(train_df)
    x_tr = enc.transform(train_df)
    x_te = enc.transform(test_df)
    assert x_tr.shape[1] == x_te.shape[1]
    assert np.isfinite(x_te).all()


def test_location_normalization() -> None:
    assert normalize_lesion_location(" Back ") == "Back"
    assert normalize_lesion_location("Foot &Toe") == "Foot & Toe"
    assert normalize_lesion_location("Toe_Nail") == "Toe Nail"
    assert map_macro_region("Foot & Toe") == "Lower Extremity"
    assert map_macro_region("Palm & Finger") == "Upper Extremity"


def test_bitpack_exact_roundtrip_int4_and_int8() -> None:
    rng = np.random.default_rng(7)
    for bits in (4, 8):
        for n in (1, 7, 8, 9, 17, 1023, 4096):
            qmax = (1 << bits) - 1
            arr = rng.integers(0, qmax + 1, size=n, dtype=np.uint8)
            packed, count = pack_kbit_uint8(arr, bits)
            unpacked = unpack_kbit_uint8(packed, count, bits)
            assert count == n
            assert np.array_equal(arr, unpacked)


def test_fast_auroc_matches_sklearn_with_heavy_ties() -> None:
    y = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1])
    scores = np.array([0.2, 0.2, 0.5, 0.5, 0.5, 0.8, 0.2, 0.8, 0.5, 0.5, 0.8, 0.2, 0.5, 0.2, 0.8, 0.5])
    fast_val = _fast_auroc_binary(y, scores)
    sk_val = float(roc_auc_score(y, scores))
    assert abs(fast_val - sk_val) < 1e-12


def test_fp16_dqm_pack_and_unpack_roundtrip(tmp_path: Path) -> None:
    model = DermQMMModel(
        backbone_name="mobilenetv3_large_100",
        meta_dim=12,
        quant_mode="fp16",
        multimodal=True,
        pretrained=False,
    ).eval()
    counts = count_quantized_layers(model)
    assert counts["fp16_weight"] > 10
    assert counts["lsq"] == 0

    ref_model = roundtrip_fp16_weights(model)
    x_img = torch.randn(2, 3, 224, 224)
    x_meta = torch.randn(2, 12)
    with torch.no_grad():
        y_before = ref_model(x_img, x_meta)

    dqm_file = tmp_path / "mbnet_fp16.dqm"
    stats = pack_model_dqm(model, out_path=dqm_file)
    assert dqm_file.exists()
    assert stats["effective_bpw_quantized_payload"] == 16.0
    assert stats["compression_ratio_vs_fp32"] > 1.8

    reconstructed = unpack_dqm_into_model(model, dqm_file)
    with torch.no_grad():
        y_after = reconstructed(x_img, x_meta)
    assert torch.allclose(y_before, y_after, atol=1e-6, rtol=1e-6)


def test_int4_exact_roundtrip_and_effective_weights(tmp_path: Path) -> None:
    model = DermQMMModel(
        backbone_name="efficientnet_b0",
        meta_dim=12,
        quant_mode="int4_qat",
        multimodal=True,
        pretrained=False,
    )
    counts = count_quantized_layers(model)
    assert counts["lsq"] > 10
    model.train()
    x_img = torch.randn(4, 3, 224, 224)
    x_meta = torch.randn(4, 12)
    _ = model(x_img, x_meta)
    model.eval()
    with torch.no_grad():
        y_before = model(x_img, x_meta)

    q4_path = tmp_path / "eff_int4.dqm"
    stats = pack_model_dqm(model, out_path=q4_path)
    assert stats["dqm_packed_mb"] < 3.5
    unpacked = unpack_dqm_into_model(model, q4_path)
    with torch.no_grad():
        y_after = unpacked(x_img, x_meta)
    assert torch.allclose(y_before, y_after, atol=1e-5, rtol=1e-5)

    w = compute_effective_class_weights(np.array([0] * 5 + [1] * 50), num_classes=2)
    assert w[0] > w[1]


def test_metrics_and_patient_cluster_bootstrap() -> None:
    rng = np.random.default_rng(12)
    pids = np.repeat(np.arange(36), 3)
    labels = np.repeat(np.tile(np.arange(6), 6), 3)
    logits_a = rng.normal(0, 1, size=(len(labels), 6))
    logits_b = logits_a.copy()
    logits_b[np.arange(len(labels)), labels] += 1.5

    def _sm(z: np.ndarray) -> np.ndarray:
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    pa, pb = _sm(logits_a), _sm(logits_b)
    m = compute_multiclass_metrics(pb, labels)
    assert 0.0 <= m["ece"] <= 1.0
    assert m["macro_auroc"] > 0.7

    df = pd.DataFrame({"Patient_id": pids, "label_idx": labels, "label_name": [CLASS_NAMES[i] for i in labels]})
    pcols = [f"p_{i}" for i in range(6)]
    for i, c in enumerate(pcols):
        df[c] = pb[:, i]
    pat_df, pat_m = aggregate_patient_level_predictions(df, pcols)
    assert len(pat_df) == 36
    assert pat_m["accuracy"] >= m["accuracy"] - 0.1

    boot = bootstrap_patient_clusters(pids, labels, pa, pb, n_boot=50, seed=7)
    assert boot["delta_b_minus_a"]["macro_auroc"]["delta_mean"] > 0.0
    assert "p_value_display" in boot["delta_b_minus_a"]["macro_auroc"]

    pat_boot = bootstrap_patient_level_paired(
        pat_df["label_idx"].to_numpy(),
        pat_df[pcols].to_numpy(),
        n_boot=80,
        seed=9,
    )
    assert len(pat_boot["per_class_sensitivity_ci"]) == 6
    adj = holm_bonferroni_adjust([0.001, 0.04, 0.5])
    assert adj == [0.003, 0.08, 0.5]
    p_num, p_disp = format_p_value(0, 5000)
    assert p_num > 0.0 and p_disp == "< 0.0004"
