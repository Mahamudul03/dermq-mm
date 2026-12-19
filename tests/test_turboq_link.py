"""Comprehensive unit tests for leakage prevention, Polar/QJL math, and .tq3 binary packing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from turboq_link.bitpack import (
    pack_kbit_uint8,
    pack_model_tq3,
    unpack_kbit_uint8,
    unpack_tq3_into_model,
)
from turboq_link.config import CLASS_NAMES, CLASS_TO_IDX
from turboq_link.data_audit import map_macro_region, normalize_lesion_location
from turboq_link.dataset import FoldMetadataEncoder
from turboq_link.metrics import (
    aggregate_patient_level_predictions,
    bootstrap_patient_clusters,
    bootstrap_patient_level_paired,
    compute_multiclass_metrics,
    format_p_value,
    holm_bonferroni_adjust,
)
from turboq_link.models import TurboQLinkModel, count_quantized_layers
from turboq_link.quantization import PolarQJLQuantizer
from turboq_link.splits import (
    assign_patient_grouped_folds,
    get_nested_fold_indices,
    verify_fold_isolation,
)
from turboq_link.trainer import compute_effective_class_weights


def _make_synthetic_cohort() -> pd.DataFrame:
    rows = []
    pid = 1
    for cname in CLASS_NAMES:
        for _ in range(10):  # 10 patients per class = 60 patients total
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
            "location_clean": ["Shoulder"],  # Unseen during fit!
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


def test_bitpack_exact_roundtrip_all_bitwidths() -> None:
    rng = np.random.default_rng(7)
    for bits in (1, 2, 3, 4, 8):
        for n in (1, 7, 8, 9, 17, 1023, 4096):
            qmax = (1 << bits) - 1
            arr = rng.integers(0, qmax + 1, size=n, dtype=np.uint8)
            packed, count = pack_kbit_uint8(arr, bits)
            unpacked = unpack_kbit_uint8(packed, count, bits)
            assert count == n
            assert np.array_equal(arr, unpacked)


def test_polar_qjl_orthogonality_budget_and_ste_gradients() -> None:
    pq = PolarQJLQuantizer(block_size=32, radius_bits=2, angle_bits=3, use_qjl=True, qjl_ratio=0.5)
    assert pq.effective_payload_bpw == 3.0

    # Check exact orthogonality of R
    eye = pq.rot_mat @ pq.rot_mat.T
    assert torch.allclose(eye, torch.eye(32), atol=1e-5)

    # Check STE gradient flow through Polar + QJL
    w = torch.randn(16, 48, requires_grad=True)
    w_hat = pq(w)
    assert w_hat.shape == w.shape
    loss = (w_hat**2).sum()
    loss.backward()
    assert w.grad is not None
    assert w.grad.abs().sum().item() > 0.0


def test_turboq_model_pack_and_unpack_roundtrip(tmp_path: Path) -> None:
    model = TurboQLinkModel(
        backbone_name="mobilenetv3_large_100",
        meta_dim=12,
        quant_mode="turboq_3bit",
        multimodal=True,
        pretrained=False,
    ).eval()
    counts = count_quantized_layers(model)
    assert counts["turboq"] > 10

    x_img = torch.randn(2, 3, 224, 224)
    x_meta = torch.randn(2, 12)
    with torch.no_grad():
        y_before = model(x_img, x_meta)

    tq3_file = tmp_path / "test_model.tq3"
    stats = pack_model_tq3(model, out_path=tq3_file)
    assert tq3_file.exists()
    assert stats["compression_ratio_vs_fp32"] > 4.0

    reconstructed = unpack_tq3_into_model(model, tq3_file)
    with torch.no_grad():
        y_after = reconstructed(x_img, x_meta)
    assert torch.allclose(y_before, y_after, atol=1e-4, rtol=1e-4)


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

    # Unit-weight patient-level paired bootstrap + Holm-Bonferroni + p-value formatting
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


def test_int4_exact_roundtrip_and_effective_weights(tmp_path: Path) -> None:
    model = TurboQLinkModel(
        backbone_name="efficientnet_b0",
        meta_dim=12,
        quant_mode="int4_qat",
        multimodal=True,
        pretrained=False,
    )
    model.train()
    x_img = torch.randn(4, 3, 224, 224)
    x_meta = torch.randn(4, 12)
    _ = model(x_img, x_meta)  # initialize LSQ EMA scales
    model.eval()
    with torch.no_grad():
        y_before = model(x_img, x_meta)

    q4_path = tmp_path / "eff_int4.tq3"
    stats = pack_model_tq3(model, out_path=q4_path)
    assert stats["tq3_packed_mb"] < 3.5
    unpacked = unpack_tq3_into_model(model, q4_path)
    with torch.no_grad():
        y_after = unpacked(x_img, x_meta)
    assert torch.allclose(y_before, y_after, atol=1e-5, rtol=1e-5)

    w = compute_effective_class_weights(np.array([0] * 5 + [1] * 50), num_classes=2)
    assert w[0] > w[1]
