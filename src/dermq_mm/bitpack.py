"""Binary bit-packing & unpacking (.dqm format) for DermQ-MM FP16, INT8, and INT4 models."""

from __future__ import annotations

import copy
import io
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from dermq_mm.quantization import LSQQuantizer, QATConv2d, QATLinear

MAGIC = b"DQMM"
VERSION = 1


def pack_kbit_uint8(codes: np.ndarray, bits: int) -> tuple[bytes, int]:
    """Vectorized tight k-bit packing of uint8 codes in [0, 2^bits - 1]."""
    flat = np.asarray(codes, dtype=np.uint8).reshape(-1)
    n_elems = int(flat.size)
    if bits not in (4, 8):
        raise ValueError(f"Unsupported bit-width for DermQ-MM: {bits} (expected 4 or 8)")
    if bits == 8 or n_elems == 0:
        return flat.tobytes(), n_elems

    # bits == 4: pack 2 x 4-bit values cleanly into 1 byte
    pad = (-n_elems) % 2
    padded = np.pad(flat & 0xF, (0, pad)) if pad else (flat & 0xF)
    g = padded.reshape(-1, 2)
    packed = g[:, 0] | (g[:, 1] << 4)
    return packed.astype(np.uint8).tobytes(), n_elems


def unpack_kbit_uint8(data: bytes, n_elems: int, bits: int) -> np.ndarray:
    """Vectorized unpacker inverting pack_kbit_uint8."""
    if n_elems == 0:
        return np.empty(0, dtype=np.uint8)
    raw = np.frombuffer(data, dtype=np.uint8)
    if bits == 8:
        return raw[:n_elems].copy()
    if bits == 4:
        lo = raw & 0xF
        hi = (raw >> 4) & 0xF
        out = np.stack([lo, hi], axis=1).reshape(-1)
        return out[:n_elems].astype(np.uint8)
    raise ValueError(f"Unsupported bit-width for DermQ-MM: {bits} (expected 4 or 8)")


def _is_backbone_fp16_target(module_name: str, mod: nn.Module) -> bool:
    """Store Conv2d/Linear weights inside the visual backbone and vis_head as float16."""
    if not isinstance(mod, (nn.Conv2d, nn.Linear)):
        return False
    return module_name.startswith("backbone.") or module_name == "vis_head"


def pack_model_dqm(model: nn.Module, out_path: Path | None = None) -> dict[str, Any]:
    """Serialize model parameters into packed .dqm binary payload and return exact size metrics."""
    buf = io.BytesIO()
    buf.write(MAGIC)
    buf.write(struct.pack("<I", VERSION))

    manifest: list[dict[str, Any]] = []
    payload_blobs: list[bytes] = []

    quantized_weight_params = 0
    quantized_raw_bits = 0
    total_params = 0
    handled_param_ids: set[int] = set()
    quant_mode = getattr(model, "quant_mode", "fp32")

    for name, mod in model.named_modules():
        if isinstance(mod, (QATConv2d, QATLinear)):
            w = mod.weight.detach().cpu()
            total_params += w.numel()
            handled_param_ids.add(id(mod.weight))

            if isinstance(mod.w_quant, LSQQuantizer):
                q_codes, scale, zp = mod.w_quant.quantize_codes(w)
                packed_bytes, n_elems = pack_kbit_uint8(q_codes.numpy(), mod.w_quant.bits)
                scale_bytes = scale.to(torch.float32).numpy().tobytes()
                zp_bytes = zp.numpy().tobytes()
                quantized_weight_params += n_elems
                quantized_raw_bits += len(packed_bytes) * 8
                manifest.append(
                    {
                        "layer": name,
                        "kind": "lsq",
                        "bits": mod.w_quant.bits,
                        "shape": list(w.shape),
                        "n_elems": n_elems,
                        "payload_len": len(packed_bytes),
                        "scale_len": len(scale_bytes),
                        "zp_len": len(zp_bytes),
                    }
                )
                payload_blobs.extend([packed_bytes, scale_bytes, zp_bytes])

            if mod.bias is not None:
                handled_param_ids.add(id(mod.bias))
                b_bytes = mod.bias.detach().cpu().to(torch.float32).numpy().tobytes()
                total_params += mod.bias.numel()
                manifest.append(
                    {
                        "layer": name,
                        "attr": "bias",
                        "kind": "fp32_param",
                        "shape": list(mod.bias.shape),
                        "len": len(b_bytes),
                    }
                )
                payload_blobs.append(b_bytes)

            if isinstance(mod.a_quant, LSQQuantizer):
                handled_param_ids.add(id(mod.a_quant.scale))
                as_bytes = mod.a_quant.scale.abs().clamp(min=1e-6).detach().cpu().to(torch.float32).numpy().tobytes()
                az_bytes = (
                    mod.a_quant.zero_point.round()
                    .clamp(0, mod.a_quant.qmax)
                    .detach()
                    .cpu()
                    .to(torch.uint8)
                    .numpy()
                    .tobytes()
                )
                total_params += mod.a_quant.scale.numel()
                manifest.append(
                    {
                        "layer": name,
                        "kind": "act_lsq",
                        "scale_len": len(as_bytes),
                        "zp_len": len(az_bytes),
                    }
                )
                payload_blobs.extend([as_bytes, az_bytes])

        elif quant_mode == "fp16" and _is_backbone_fp16_target(name, mod):
            w = mod.weight.detach().cpu()
            total_params += w.numel()
            handled_param_ids.add(id(mod.weight))
            w_bytes = w.to(torch.float16).numpy().tobytes()
            quantized_weight_params += w.numel()
            quantized_raw_bits += len(w_bytes) * 8
            manifest.append(
                {
                    "layer": name,
                    "attr": "weight",
                    "kind": "fp16_param",
                    "shape": list(w.shape),
                    "len": len(w_bytes),
                }
            )
            payload_blobs.append(w_bytes)

            if mod.bias is not None:
                handled_param_ids.add(id(mod.bias))
                b_bytes = mod.bias.detach().cpu().to(torch.float32).numpy().tobytes()
                total_params += mod.bias.numel()
                manifest.append(
                    {
                        "layer": name,
                        "attr": "bias",
                        "kind": "fp32_param",
                        "shape": list(mod.bias.shape),
                        "len": len(b_bytes),
                    }
                )
                payload_blobs.append(b_bytes)

    # Pack remaining tensors (BatchNorm stats, Metadata MLP, LayerNorm, biases) in exact FP32.
    for pname, param in model.named_parameters():
        if id(param) in handled_param_ids:
            continue
        total_params += param.numel()
        p_bytes = param.detach().cpu().to(torch.float32).numpy().tobytes()
        manifest.append(
            {
                "name": pname,
                "kind": "fp32_named_param",
                "shape": list(param.shape),
                "len": len(p_bytes),
            }
        )
        payload_blobs.append(p_bytes)

    for bname, buf_tensor in model.named_buffers():
        if any(k in bname for k in ("zero_point", "initialized", "scale")):
            continue
        if buf_tensor.dtype in (torch.float32, torch.float16, torch.bfloat16):
            b_bytes = buf_tensor.detach().cpu().to(torch.float32).numpy().tobytes()
            manifest.append(
                {
                    "name": bname,
                    "kind": "fp32_buffer",
                    "shape": list(buf_tensor.shape),
                    "len": len(b_bytes),
                }
            )
            payload_blobs.append(b_bytes)

    manifest_bytes = json.dumps(manifest).encode("utf-8")
    buf.write(struct.pack("<I", len(manifest_bytes)))
    buf.write(manifest_bytes)
    for blob in payload_blobs:
        buf.write(blob)

    raw_bytes = buf.getvalue()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw_bytes)

    fp32_baseline_bytes = total_params * 4
    total_packed_bytes = len(raw_bytes)
    return {
        "total_params": total_params,
        "quantized_weight_params": quantized_weight_params,
        "fp32_theoretical_mb": round(fp32_baseline_bytes / (1024 * 1024), 4),
        "dqm_packed_mb": round(total_packed_bytes / (1024 * 1024), 4),
        "dqm_packed_bytes": total_packed_bytes,
        "effective_bpw_quantized_payload": round(
            quantized_raw_bits / max(1, quantized_weight_params), 3
        ),
        "effective_bpw_whole_model": round((total_packed_bytes * 8) / max(1, total_params), 3),
        "compression_ratio_vs_fp32": round(fp32_baseline_bytes / max(1, total_packed_bytes), 2),
    }


def unpack_dqm_into_model(template_model: nn.Module, dqm_path: Path) -> nn.Module:
    """Reconstruct an unpacked float32-executable copy of template_model strictly from .dqm bytes."""
    raw = dqm_path.read_bytes()
    if raw[:4] != MAGIC:
        raise ValueError(f"Invalid .dqm header: {raw[:4]!r}")
    version = struct.unpack("<I", raw[4:8])[0]
    if version != VERSION:
        raise ValueError(f"Unsupported .dqm version: {version}")
    man_len = struct.unpack("<I", raw[8:12])[0]
    manifest = json.loads(raw[12 : 12 + man_len].decode("utf-8"))
    offset = 12 + man_len

    model = copy.deepcopy(template_model).cpu().eval()
    modules = dict(model.named_modules())
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())

    def _read(n: int) -> bytes:
        nonlocal offset
        chunk = raw[offset : offset + n]
        offset += n
        return chunk

    for entry in manifest:
        kind = entry["kind"]
        if kind == "lsq":
            mod = modules[entry["layer"]]
            packed = _read(entry["payload_len"])
            scale_b = _read(entry["scale_len"])
            zp_b = _read(entry["zp_len"])
            q_arr = unpack_kbit_uint8(packed, entry["n_elems"], entry["bits"])
            q_t = torch.from_numpy(q_arr.copy()).reshape(*entry["shape"]).to(torch.float32)
            scale = torch.from_numpy(np.frombuffer(scale_b, dtype=np.float32).copy())
            zp = torch.from_numpy(np.frombuffer(zp_b, dtype=np.uint8).astype(np.float32).copy())
            if scale.numel() > 1:
                view_shape = [entry["shape"][0]] + [1] * (len(entry["shape"]) - 1)
                scale_v = scale.view(*view_shape)
                zp_v = zp.view(*view_shape)
            else:
                scale_v = scale.view(1)
                zp_v = zp.view(1)
            w_rec = (q_t - zp_v) * scale_v
            with torch.no_grad():
                mod.weight.copy_(w_rec)
                mod.w_quant = nn.Identity()

        elif kind in ("fp16_param", "fp32_param"):
            mod = modules[entry["layer"]]
            b_bytes = _read(entry["len"])
            np_dt = np.float32 if kind == "fp32_param" else np.float16
            t = torch.from_numpy(np.frombuffer(b_bytes, dtype=np_dt).astype(np.float32).copy()).reshape(*entry["shape"])
            with torch.no_grad():
                getattr(mod, entry["attr"]).copy_(t)

        elif kind == "act_lsq":
            mod = modules[entry["layer"]]
            as_b = _read(entry["scale_len"])
            az_b = _read(entry["zp_len"])
            np_dt = np.float32 if entry["scale_len"] == 4 * mod.a_quant.scale.numel() else np.float16
            sc = torch.from_numpy(np.frombuffer(as_b, dtype=np_dt).astype(np.float32).copy())
            zp = torch.from_numpy(np.frombuffer(az_b, dtype=np.uint8).astype(np.float32).copy())
            with torch.no_grad():
                mod.a_quant.scale.copy_(sc.to(mod.a_quant.scale.dtype))
                mod.a_quant.zero_point.copy_(zp.to(mod.a_quant.zero_point.dtype))
                mod.a_quant.initialized.fill_(True)
                mod.a_quant._is_initialized = True

        elif kind in ("fp16_named_param", "fp32_named_param"):
            p_bytes = _read(entry["len"])
            np_dt = np.float32 if kind == "fp32_named_param" else np.float16
            t = torch.from_numpy(np.frombuffer(p_bytes, dtype=np_dt).astype(np.float32).copy()).reshape(*entry["shape"])
            with torch.no_grad():
                params[entry["name"]].copy_(t)

        elif kind in ("fp16_buffer", "fp32_buffer"):
            b_bytes = _read(entry["len"])
            np_dt = np.float32 if kind == "fp32_buffer" else np.float16
            t = torch.from_numpy(np.frombuffer(b_bytes, dtype=np_dt).astype(np.float32).copy()).reshape(*entry["shape"])
            with torch.no_grad():
                buffers[entry["name"]].copy_(t.to(buffers[entry["name"]].dtype))

    return model


def roundtrip_fp16_weights(model: nn.Module) -> nn.Module:
    """Return a CPU copy with backbone/head Conv2d/Linear weights rounded to float16 precision."""
    out = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        for name, mod in out.named_modules():
            if _is_backbone_fp16_target(name, mod):
                mod.weight.copy_(mod.weight.to(torch.float16).to(torch.float32))
    return out
