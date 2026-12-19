"""Real on-disk artifact serialization benchmark and CPU/GPU single-image inference latency profiler."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from dermq_mm.bitpack import pack_model_dqm, roundtrip_fp16_weights, unpack_dqm_into_model


@torch.no_grad()
def _time_inference_ms(
    model: nn.Module,
    x_img: torch.Tensor,
    x_meta: torch.Tensor,
    device: torch.device,
    warmup: int = 10,
    iters: int = 50,
) -> dict[str, float]:
    model = model.to(device).eval()
    xi = x_img.to(device)
    xm = x_meta.to(device)

    for _ in range(warmup):
        _ = model(xi, xm)
    if device.type == "cuda":
        torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = model(xi, xm)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    med = float(np.median(arr))
    q25, q75 = np.percentile(arr, [25, 75])
    return {
        "median_ms": round(med, 2),
        "iqr_ms": round(float(q75 - q25), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "fps": round(1000.0 / max(1e-6, med), 1),
    }


def benchmark_model_artifact(
    model: nn.Module,
    name: str,
    meta_dim: int,
    tmp_dir: Path,
    run_gpu: bool = True,
    fp32_baseline_mb: float | None = None,
) -> dict[str, Any]:
    """Measure real .pth MB, packed .dqm MB, unpack logit parity, and CPU/GPU latency of deployed model."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cpu_model = copy.deepcopy(model).cpu().eval()

    pth_path = tmp_dir / f"{name}.pth"
    torch.save(cpu_model.state_dict(), pth_path)
    pth_mb = round(pth_path.stat().st_size / (1024.0 * 1024.0), 4)
    ref_fp32_mb = float(fp32_baseline_mb) if fp32_baseline_mb is not None else pth_mb

    n_params = sum(p.numel() for p in cpu_model.parameters())
    fp32_weight_mb = round((n_params * 4) / (1024.0 * 1024.0), 4)

    x_img = torch.randn(1, 3, 224, 224)
    x_meta = torch.randn(1, meta_dim)

    quant_mode = getattr(cpu_model, "quant_mode", "fp32")
    is_quantized = quant_mode != "fp32"
    if is_quantized:
        dqm_path = tmp_dir / f"{name}.dqm"
        pack_stats = pack_model_dqm(cpu_model, out_path=dqm_path)
        unpacked = unpack_dqm_into_model(cpu_model, dqm_path)
        ref_model = roundtrip_fp16_weights(cpu_model) if quant_mode == "fp16" else cpu_model
        with torch.no_grad():
            out_q = ref_model(x_img, x_meta)
            out_u = unpacked(x_img, x_meta)
            roundtrip_max_diff = float((out_q - out_u).abs().max().item())
        deployed_mb = pack_stats["dqm_packed_mb"]
        compression_vs_shadow = round(pth_mb / max(1e-6, deployed_mb), 2)
        compression_vs_baseline = round(ref_fp32_mb / max(1e-6, deployed_mb), 2)
        eff_bpw_payload = pack_stats["effective_bpw_quantized_payload"]
        eff_bpw_total = pack_stats["effective_bpw_whole_model"]
        eval_model = unpacked
    else:
        pack_stats = None
        roundtrip_max_diff = 0.0
        deployed_mb = pth_mb
        compression_vs_shadow = 1.0
        compression_vs_baseline = round(ref_fp32_mb / max(1e-6, deployed_mb), 2)
        eff_bpw_payload = 32.0
        eff_bpw_total = 32.0
        eval_model = cpu_model

    cpu_lat = _time_inference_ms(eval_model, x_img, x_meta, torch.device("cpu"), warmup=6, iters=30)
    gpu_lat = None
    if run_gpu and torch.cuda.is_available():
        gpu_lat = _time_inference_ms(eval_model, x_img, x_meta, torch.device("cuda"), warmup=10, iters=50)

    return {
        "model": name,
        "quant_mode": getattr(cpu_model, "quant_mode", "fp32"),
        "params_millions": round(n_params / 1e6, 3),
        "fp32_state_dict_mb": pth_mb,
        "fp32_baseline_mb": round(ref_fp32_mb, 4),
        "fp32_raw_params_mb": fp32_weight_mb,
        "deployed_artifact_mb": deployed_mb,
        "compression_vs_pth": compression_vs_shadow,
        "compression_vs_fp32_baseline": compression_vs_baseline,
        "effective_bpw_payload": eff_bpw_payload,
        "effective_bpw_whole_model": eff_bpw_total,
        "roundtrip_max_logit_diff": round(roundtrip_max_diff, 7),
        "execution_mode_note": "Unpacked float32 PyTorch fallback (no custom low-bit TensorRT/NPU kernel)",
        "cpu_median_ms": cpu_lat["median_ms"],
        "cpu_iqr_ms": cpu_lat["iqr_ms"],
        "cpu_fps": cpu_lat["fps"],
        "gpu_median_ms": gpu_lat["median_ms"] if gpu_lat else None,
        "gpu_iqr_ms": gpu_lat["iqr_ms"] if gpu_lat else None,
        "gpu_fps": gpu_lat["fps"] if gpu_lat else None,
    }
