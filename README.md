# DermQ-MM: Leakage-aware patient-wise evaluation of FP32/FP16/INT8/INT4 quantized multimodal mobile dermatology models on SkinDisNet.

[![Website](https://img.shields.io/badge/Website-mahamudul03.github.io%2Fdermq--mm-0E7C66)](https://mahamudul03.github.io/dermq-mm/)

**DermQ-MM** is a leakage-aware, patient-wise benchmark evaluating **FP32 → FP16 → INT8 (LSQ-QAT) → INT4 (LSQ-QAT)** quantization paired with compact clinical metadata fusion (`age`, `sex`, `anatomical site`) on **SkinDisNet v2** (`n = 416` patients, `1,710` unaugmented original clinical images, `6` diagnoses).

Every quantized fold (`FP16`, `INT8`, `INT4`) is serialized to a custom packed binary (`.dqm`, magic header `DQMM`), verified for exact CPU round-trip parity (`serial_diff = 0.0`), and evaluated strictly from the unpacked on-disk artifact.

## Key Empirical Findings (Zero-Leakage 5-Fold Patient-Wise CV)

1. **Patient-level leakage dominates apparent accuracy:** Random image-level splitting leaked `335/416 (80.5%)` patients across folds, inflating `EfficientNet-B0 FP32 MM` image Macro-AUROC from `0.7345` to `0.9618` (`Δ = +0.2248 [+0.1854, +0.2658]`, `p < 0.0004`, `p_Holm = 0.0016`) and Macro-F1 by `+0.4115` (`p_Holm = 0.0016`).
2. **INT4 LSQ-QAT + clinical metadata reaches the storage–performance knee:** `effnet_b0_int4_mm` packs to **`2.9321 MB`** (`5.45×` smaller than `15.9752 MB` FP32 `.pth`; `4.009` payload / `5.938` whole-model bpw), achieves **`0.0`** CPU pack/unpack logit diff, and preserves patient Macro-AUROC **`0.7454 [0.7029, 0.7852]`** (`Δ vs FP32 = -0.0268 [-0.0572, +0.0020]`, `p = 0.0680`, `p_Holm = 0.0680`).
3. **Clinical metadata and visual cues are both statistically significant at INT4:** Under the pre-specified `primary_confirmatory` family (`m = 4`, 5,000-resample tie-aware paired bootstrap, Holm–Bonferroni), metadata raised INT4 patient AUROC by **`+0.0692 [+0.0214, +0.1159]`** (`p_Holm = 0.0192`) and Macro-F1 by **`+0.1463`** (`p_Holm = 0.0012`). Beyond tabular metadata alone (`metadata_mlp`: `0.7136`), visual features added **`+0.0318 [+0.0062, +0.0583]`** patient AUROC (`p_Holm = 0.0376`).
4. **FP16 is virtually lossless (`1.92×` smaller):** Evaluated directly from cached `effnet_b0_fp32_mm` fold checkpoints (zero retraining), `effnet_b0_fp16_mm` packs to **`8.3179 MB`** with patient AUROC **`0.7721`** (`Δ vs FP32 = -0.0002`, `p_Holm = 1.0000`).
5. **Exploratory INT4 enhancements are non-significant under paired bootstrap:** In the `secondary_exploratory` family (`m = 8`), FP32→INT4 knowledge distillation (`effnet_b0_int4_mm_kd`: patient AUROC `0.7513`, `Δ = +0.0059`, `p = 0.7204`, `p_Holm = 1.0000`) and effective-number focal loss (`effnet_b0_int4_mm_cb`: patient AUROC `0.7421`, `Δ = -0.0032`, `p = 0.8024`; patient F1 `0.4159`, `Δ = +0.0075`, `p = 0.7456`, `p_Holm = 1.0000`; `SD` sensitivity `0.222 → 0.333`) yielded only small numerical shifts. Three-seed `INT4` stability (`42, 101, 202`) achieved patient AUROC `0.7428–0.7585`.
6. **Clinical framing:** Best single-model patient accuracy is `50.72%` (`INT8`), `48.32%` (`FP16`/`ResNet-50`), `48.08%` (`FP32`), and `47.60%` (`INT4`). Rare classes remain power-limited (`AD n = 15`, `SD n = 18` patients), making these models research-grade decision-support prototypes rather than standalone diagnostic systems.

## Three Evaluation Pillars

SkinDisNet v2 has a **`7.67:1` patient class imbalance** (`EC n = 115` vs `AD n = 15`), so headline accuracy alone hides minority-class collapse. Evaluation is separated into three exported CSV tables under [`results/tables/`](results/tables/):

1. **Diagnostic Performance & Calibration** ([`table1_diagnostic_performance.csv`](results/tables/table1_diagnostic_performance.csv)): Patient-level (`n = 416`, equal patient weight) Macro-AUROC `[95% CI]`, Macro-F1, Balanced Accuracy, Accuracy, rare-class `AD`/`SD` Sensitivity `[95% CI]`, ECE, NLL, and selective risk-coverage AURC, alongside image-level (`n = 1,710`) Macro-AUROC and Macro-F1.
2. **Storage Compression** ([`table2_storage_compression.csv`](results/tables/table2_storage_compression.csv)): Parameter count, FP32 `.pth` baseline size, packed `.dqm` artifact size, compression ratio vs FP32, payload & whole-model effective bits-per-weight (`bpw`), and CPU pack/unpack max logit difference.
3. **CPU/GPU Inference Latency** ([`table3_inference_latency.csv`](results/tables/table3_inference_latency.csv)): Sequential idle `batch=1` timings (15 warmup + 60 timed runs, `torch.cuda.synchronize()`, median ± IQR ms and FPS) measured on **PyTorch unpacked float32 fallback** (no custom INT4/INT8 TensorRT/NPU kernel).

## Compact Results Summary (`EfficientNet-B0` Ladder, `n = 416` Patients)

| Model | Precision | Patient AUROC [95% CI] | Patient F1 | Patient Acc | Packed `.dqm` / `.pth` | Ratio | CPU ms (FPS) | GPU ms (FPS)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `metadata_mlp` | FP32 | `0.7136 [0.6711, 0.7543]` | `0.3659` | `42.31%` | — | — | `0.21 ± 0.02 (4682.7)` | `0.43 ± 0.21 (2335.4)` |
| `resnet50_fp32_mm` | FP32 | `0.7584 [0.7225, 0.7935]` | `0.4161` | `48.32%` | `90.5978 MB` | `1.00×` | `123.97 ± 13.32 (8.1)` | `9.09 ± 2.15 (110.0)` |
| `effnet_b0_fp32_mm` | FP32 | `0.7723 [0.7369, 0.8065]` | `0.4104` | `48.08%` | `15.9752 MB` | `1.00×` | `37.28 ± 4.75 (26.8)` | `7.36 ± 1.92 (135.8)` |
| `effnet_b0_fp16_mm` | FP16 | `0.7721 [0.7368, 0.8064]` | `0.4119` | `48.32%` | `8.3179 MB` | `1.92×` | `37.86 ± 4.40 (26.4)` | `7.28 ± 2.20 (137.3)` |
| `effnet_b0_int8_mm` | INT8 | `0.7756 [0.7368, 0.8126]` | `0.4264` | `50.72%` | `4.8182 MB` | `3.32×` | `60.71 ± 7.97 (16.5)` | `28.08 ± 9.90 (35.6)` |
| `effnet_b0_int4_mm` | INT4 | `0.7454 [0.7029, 0.7852]` | `0.4078` | `47.60%` | `2.9321 MB` | `5.45×` | `70.94 ± 10.55 (14.1)` | `25.43 ± 7.64 (39.3)` |
| `mbnetv3_int4_mm` | INT4 | `0.7309 [0.6934, 0.7657]` | `0.3737` | `47.60%` | `2.7779 MB` | `5.99×` | `50.82 ± 7.88 (19.7)` | `22.53 ± 6.87 (44.4)` |

*\*Latency reflects PyTorch unpacked `float32` fallback execution; integer-packed mobile runtimes (TFLite/ExecuTorch/CoreML) were not benchmarked on device hardware.*

## Cross-Patient Perceptual Hash (`dHash <= 4`) Audit

Exact 64-bit unsigned `dHash` comparison across all `1,710` unaugmented images flagged `101` within-patient and `248` cross-patient pairs (`0` exact MD5 duplicates). Full pixel-level auditing in [`results/dataset_audit.json`](results/dataset_audit.json) (`cohort.cross_patient_dhash_audit`) shows `81.0%` (`201/248`) are cross-diagnosis pairs and **`0/248` pairs reach `SSIM ≥ 0.90`** (max `SSIM = 0.8657`, mean `0.6578`), confirming uniform-skin low-contrast false positives rather than duplicate patient photos.

## Repository Structure

```text
src/dermq_mm/                 # Core Python package (LSQ QAT, .dqm bit-packing, metrics, splits, audit)
scripts/
  run_audit_eda.py            # Metadata normalization, exact MD5/dHash audit, patient-grouped splits
  audit_dhash_pairs.py        # Full pixel MSE/SSIM audit on cross-patient dHash <= 4 pairs
  run_experiments.py          # 5-fold CV runner, .dqm verification, two-family Holm bootstraps
  benchmark_latency_clean.py  # Idle sequential CPU/GPU latency profiler + 3 CSV table exports
  generate_figures.py         # Local 300-DPI figure export (defaults to gitignored paper/figures/)
results/
  dataset_audit.json          # Cohort EDA, statistical tests, and cross-patient dHash pixel audit
  master_benchmark_summary.csv
  ensembles_and_contrasts.json
  tables/                     # table1_diagnostic_performance, table2_storage_compression, table3_inference_latency
  experiments/                # Cached 5-fold summary.json + oof_predictions.csv (20 verified runs)
tests/test_dermq_mm.py        # Unit tests (leakage isolation, tie-aware AUROC, FP16/INT4/INT8 .dqm round-trip)
```

## Quick Reproduction

```bash
pip install -e ".[dev]"
ruff check src tests scripts
pytest -v

# Set local SkinDisNet v2 path (never committed)
export SKINDISNET_ROOT=/path/to/SkinDisNet_2
python scripts/run_audit_eda.py
python scripts/audit_dhash_pairs.py

# Re-run only uncached FP16 specs (optional; requires local GPU)
python scripts/run_experiments.py --only effnet_b0_fp16_vis mbnetv3_fp16_mm mbnetv3_fp16_vis resnet50_fp16_mm

# Recompute two-family Holm contrasts, clean latency timings, and CSV tables
python scripts/benchmark_latency_clean.py
python scripts/run_experiments.py --postprocess-only
```

*FP16 checkpoints:* `effnet_b0_fp16_mm` was evaluated directly from the five saved `effnet_b0_fp32_mm` fold checkpoints. Additional FP16 configurations (`effnet_b0_fp16_vis`, `mbnetv3_fp16_mm`, `mbnetv3_fp16_vis`, and `resnet50_fp16_mm`) are defined in `EXPERIMENT_SPECS` and can be run with `--only` on a CUDA-enabled machine.

## Data Privacy & License Notice

SkinDisNet v2 is publicly distributed by its original authors on Mendeley Data (`DOI: 10.17632/yj3md44hxg.2`) under **CC BY-NC 4.0**. **Zero raw patient photographs, cohort path manifests (`skindisnet_clean_cohort.csv`), model weights (`.pt`/`.pth`/`.dqm`), or manuscripts (`paper/`) are redistributed in this repository.** Code is licensed under the MIT License.
