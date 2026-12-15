# TurboQ-Link: Stabilizing 3-Bit Quantized Mobile Vision Backbones with Polar Preconditioning, 1-Bit QJL Residual Correction, and Clinical Metadata Anchoring

[![CI](https://github.com/Mahamudul03/turboq-link/actions/workflows/ci.yml/badge.svg)](https://github.com/Mahamudul03/turboq-link/actions/workflows/ci.yml)
[![Dashboard](https://img.shields.io/badge/Dashboard-GitHub_Pages-0E7C66)](https://mahamudul03.github.io/turboq-link/)

An end-to-end, **zero-leakage**, patient-wise empirical study evaluating ultra-low-precision (`3-bit`) quantization for smartphone-based six-class clinical dermatology on the **SkinDisNet** cohort (`n = 416` unique patients, `1,710` unaugmented original captures).

## Key Methodological & Algorithmic Contributions

1. **Leakage-Aware Nested Patient-Wise Evaluation (`0.0%` Patient Overlap):**
   - Strictly groups all repeated captures by `Patient_id` via patient-stratified 5-fold cross-validation (`StratifiedKFold` on patient records), ensuring **>= 3 independent patients per diagnosis** (including rare Atopic Dermatitis `n=15` and Seborrheic Dermatitis `n=18`) in every outer fold.
   - Excludes the `11,970` pre-supplied offline augmented derivatives from validation and testing; applies stochastic geometric/photometric augmentations strictly inside each training fold at runtime.
   - Fits clinical metadata standardization (`Age`) and categorical encoders (`Sex`, `40` canonical normalized anatomical sites, `4` macro-regions) **strictly per training fold**.
   - Quantifies the severity of naive image-level random splitting (`335/416 = 80.5%` patients leaking across train/validation partitions).

2. **Hadamard–Polar + MMSE-Damped 1-Bit QJL Quantization (`3.00 bpw` Payload):**
   - **Stage 1 (Orthogonal Walsh–Hadamard Preconditioning):** Rotates weight blocks $y = H_B (d \odot w)$ via orthonormal Hadamard–Rademacher transforms ($R^\top R = I_B$) to eliminate outlier heavy tails.
   - **Stage 2 (Pairwise Polar Coding):** Converts $(y_{2k}, y_{2k+1}) \to (r_k, \theta_k)$ using zero-overhead `3-bit` circular midpoint quantization for uniform angles ($\theta_k \in [-\pi, \pi]$) and 94th-percentile-clipped `2-bit` quantization for Rayleigh-distributed radii ($r_k \ge 0$), totaling `2.50` bits/parameter.
   - **Stage 3 (MMSE-Damped 1-Bit QJL Residual Correction):** Encodes residual $e = y - \hat{y}$ with $m = B/2$ (`0.50` bits/parameter) 1-bit Johnson–Lindenstrauss sign projections scaled by the analytical shrinkage factor $\lambda^* = \left(1 + \frac{\pi B}{2 m}\right)^{-1}$ to prevent multi-layer BatchNorm variance amplification while keeping the quantized payload strictly at **`3.00 bits/weight`**.
   - **Stage 4 (Clinical Metadata Anchoring):** Compact `FP32` metadata MLP (`Age`, `Sex`, `Lesion Site`) fused via attribute-guided residual gating.

3. **Bit-Exact `.tq3` Binary Serialization & Hardware Profiling:**
   - Tightly packs `3-bit` (8 values $\to$ 3 bytes), `2-bit`, and `1-bit` codes alongside exact FP32 scale headers into verified `.tq3` binary artifacts with **bit-exact round-trip parity** (`max logit diff = 0.0`) and true CPU/GPU inference timing.

## Repository Structure

```text
turboq-link/
├── src/turboq_link/
│   ├── config.py           # Taxonomy, paths, broken-drive HF cache guard
│   ├── data_audit.py       # MD5 + dhash duplicate audit, location cleanup, patient-level EDA
│   ├── splits.py           # Zero-leakage 5-fold patient splits + naive random baseline
│   ├── dataset.py          # Fold-isolated FoldMetadataEncoder + PyTorch datasets
│   ├── quantization.py     # LSQ (INT8/4b/3b), PolarQuant, MMSE-damped 1-bit QJL
│   ├── bitpack.py          # Vectorized 1/2/3/4/8-bit packer & exact .tq3 binary deserializer
│   ├── models.py           # MetadataMLP, TurboQLinkModel, layer converter
│   ├── metrics.py          # Macro-AUROC/F1, ECE, AURC, temperature scaling, 2000-iter cluster bootstrap
│   ├── trainer.py          # Nested AMP training loop & Grad-CAM extractor
│   └── benchmark.py        # Disk artifact (.pth vs .tq3) & CPU/GPU latency profiler
├── scripts/
│   ├── run_audit_eda.py    # Clinical audit, statistical inference & split generation
│   ├── run_experiments.py  # Full 5-fold ablation suite & statistical contrasts
│   ├── generate_figures.py # 300-DPI publication figures for manuscript & web
│   └── export_web_data.py  # Verified JSON bundle exporter for GitHub Pages
├── docs/                   # Static editorial research dashboard (GitHub Pages)
├── paper/                  # Computers in Biology and Medicine manuscript builder & figures
└── tests/                  # Unit tests verifying zero patient leakage, math & bitpack parity
```

## Quickstart & Reproducibility

### 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e ".[dev]"
pytest -v
```

### 2. Run Clinical Data Audit & Experiments

Obtain the raw SkinDisNet v2 dataset from Mendeley Data ([DOI: 10.17632/yj3md44hxg.2](https://data.mendeley.com/datasets/yj3md44hxg/2), CC BY-NC 4.0) and set `SKINDISNET_ROOT`:

```bash
export SKINDISNET_ROOT="/path/to/SkinDisNet_2"
python scripts/run_audit_eda.py
python scripts/run_experiments.py
python scripts/generate_figures.py
python scripts/export_web_data.py
```

## Ethical & Data Privacy Notice

Raw clinical skin photographs are **never redistributed** in this repository to respect patient confidentiality and CC BY-NC 4.0 licensing terms. All summary tables, out-of-fold evaluation metrics, `.tq3` compression logs, and visualizations in `results/` and `docs/` are generated transparently by the included pipeline.

## Target Venue & Citation

Formatted for submission to ***Computers in Biology and Medicine*** (Elsevier, Subscription track).
Author: **Mahamudul Hasan**, Department of Statistics, Begum Rokeya University, Rangpur 5404, Bangladesh.
