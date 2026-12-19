# DermQ-MM: Leakage-aware patient-wise evaluation of FP32/FP16/INT8/INT4 quantized multimodal mobile dermatology models on SkinDisNet.

[![CI](https://github.com/Mahamudul03/turboq-link/actions/workflows/ci.yml/badge.svg)](https://github.com/Mahamudul03/turboq-link/actions/workflows/ci.yml)
[![Dashboard](https://img.shields.io/badge/Dashboard-GitHub_Pages-0E7C66)](https://mahamudul03.github.io/turboq-link/)

An end-to-end, **zero-leakage**, patient-wise empirical benchmark evaluating low-bit quantization (`FP32`, `INT8`, **`INT4`**, and the sub-4-bit `3-bit` boundary) paired with compact clinical metadata fusion (`Age`, `Sex`, `Lesion Site`) on the **SkinDisNet v2** dermatology cohort (`n = 416` unique patients, `1,710` unaugmented original captures).

## Core Empirical Findings

1. **Patient-Level Data Leakage Inflates Random-Split Benchmarks:**
   - Under naive image-random 5-fold splitting, **`335/416 (80.5%)` patients overlap** across train and test folds, producing inflated metrics relative to patient-grouped evaluation (`0/416 = 0.0%` overlap).
   - All `11,970` pre-supplied offline-augmented derivatives are strictly excluded from validation and testing; stochastic augmentations and metadata encoders are fitted strictly inside each training fold.

2. **`INT4` LSQ-QAT + Clinical Metadata Provides the Strongest Compact Trade-Off:**
   - On `EfficientNet-B0`, **`INT4` multimodal** compresses to **`2.93 MB`** on disk (`5.45×` smaller than matched `FP32` baseline `.pth`, `81.6%` storage saved), achieves **`0.00e+00`** bit-exact binary round-trip parity across all 5 outer folds (`CPU` serialization and `GPU` unpacked inference), and retains competitive discrimination and calibration with **`INT4` + Knowledge Distillation** and **`INT4` Focal Class-Balanced Loss** variants.
   - `INT8` multimodal serves as the high-accuracy integer ceiling, while `FP32` multimodal serves as the full-precision ceiling.

3. **Clinical Metadata Drives the Dominant Multimodal Recovery Across Bit-Widths:**
   - Across both `EfficientNet-B0` and `MobileNetV3-Large`, adding compact `FP32` clinical metadata (`Age`, `Sex`, canonicalized `40` lesion sites / `4` macro-regions) yields substantial patient-level AUROC, Macro-F1, and accuracy gains over vision-only quantized models.
   - Sub-4-bit `3-bit` experiments (`Naive 3-bit`, `Polar 3-bit`, `Polar + 1-Bit QJL 3-bit`) are evaluated strictly as the lower-precision degradation boundary, with exact reporting of both `CPU` serialization parity (`0.00e+00`) and cross-hardware floating-point rounding jitter on trigonometric polar layers.

4. **Transparent Statistical & Deployment Reporting:**
   - Includes **5,000-resample patient-level (`n = 416`)** and **patient-cluster (`n = 1,710`)** paired bootstraps with **Holm–Bonferroni multiplicity adjustment**, per-class sensitivity 95% CIs, deterministic `first` vs `mode` patient metadata sensitivity checks, and 3-seed stability (`42, 101, 202`).
   - Compression ratios report **both** denominators explicitly (`vs FP32 baseline .pth` and `vs QAT shadow .pth`), and inference latency explicitly states PyTorch unpacked `float32` fallback execution (no custom low-bit TensorRT/NPU kernel).

## Interactive JupyterLab Notebooks (`notebooks/`)

All analysis tables, binary `.tq3` parity audits, `5,000`-bootstrap contrasts, and figures are packaged in **5 executed Anaconda JupyterLab notebooks** (kernel: `skindisnet-gpu`, Python 3.12 + PyTorch CUDA):

- `notebooks/00_Environment_and_Data_Audit.ipynb` — Environment check, MD5/dhash audit, canonicalization (`44 -> 40`), statistical EDA (`first` vs `mode`), leakage audit.
- `notebooks/01_Precision_Scaling_FP32_INT8_INT4_3Bit.ipynb` — Full 27-run benchmark matrix, ensembles, precision scaling, and disk Pareto plots.
- `notebooks/02_INT4_Distillation_FocalCB_and_MultiSeed.ipynb` — `INT4-KD`, `INT4 Focal-CB`, rare-class AD/SD sensitivity, 3-seed stability, risk-coverage triage.
- `notebooks/03_Unpacked_Binary_and_Statistical_Verification.ipynb` — Live `.tq3` round-trip verification, compression denominators, Holm–Bonferroni 5,000-bootstrap contrasts, per-class CIs.
- `notebooks/04_Publication_Figures_and_Summary_Tables.ipynb` — Inline 300-DPI figure verification and offline reproducibility export.

## Repository Structure

```text
turboq-link/
├── src/turboq_link/        # Core package: audit, splits, quantization, bitpack, models, metrics, trainer, benchmark
├── scripts/
│   ├── run_audit_eda.py    # Clinical cohort audit, statistical tests & patient-grouped 5-fold split generation
│   ├── run_experiments.py  # 27-run suite (unpacked .tq3 OOF evaluation + 5,000-bootstrap Holm-Bonferroni)
│   ├── build_notebooks.py  # Builds the 5 reproducible JupyterLab .ipynb notebooks
│   ├── generate_figures.py # Generates 6 300-DPI figures from verified results/
│   └── export_web_data.py  # Exports verified JSON bundle & figures for GitHub Pages
├── notebooks/              # Executed Anaconda JupyterLab notebooks (.ipynb)
├── results/                # Verified JSON summaries, CSV tables, OOF predictions (no raw patient photos)
├── docs/                   # Clean editorial interactive dashboard (GitHub Pages)
└── tests/                  # Pytest unit tests for leakage prevention, quantization & bitpack parity
```

## Quickstart & Reproducibility

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e ".[dev]"
pytest -v
ruff check src tests scripts
```

Download **SkinDisNet v2** from Mendeley Data ([DOI: 10.17632/yj3md44hxg.2](https://data.mendeley.com/datasets/yj3md44hxg/2), CC BY-NC 4.0) and run:

```bash
export SKINDISNET_ROOT="/path/to/SkinDisNet_2"
python scripts/run_audit_eda.py
python scripts/run_experiments.py
python scripts/generate_figures.py
python scripts/export_web_data.py
python scripts/build_notebooks.py
```

Open `notebooks/` inside **Anaconda JupyterLab** (`jupyter lab notebooks/`) to inspect and re-run every cell interactively.

## Data Privacy Notice

Raw clinical skin photographs and local file-path manifests are **never redistributed** in this repository, respecting patient confidentiality and CC BY-NC 4.0 licensing terms. All summary metrics, out-of-fold probabilities, compression benchmarks, and visualizations in `results/` and `docs/` derive strictly from the included reproducible pipeline.

## Author

**Mahamudul Hasan** — Department of Statistics, Begum Rokeya University, Rangpur 5404, Bangladesh.
