"""Learned Step-Size Quantization (LSQ) for FP32, FP16, INT8, and INT4 dermatology backbones."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

QuantMode = Literal["fp32", "fp16", "int8_qat", "int4_qat"]


def ste_round(x: torch.Tensor) -> torch.Tensor:
    """Round tensor in forward pass while passing gradients straight through."""
    return (x.round() - x).detach() + x


def _sym_or_affine_quant_ste(
    x: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    qmax: int,
    grad_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unsigned uniform affine STE quantizer returning (dequantized_x, integer_codes)."""
    s = scale.abs().clamp(min=1e-6)
    s_scaled = s * grad_scale + (s - s * grad_scale).detach()
    z = zero_point.round().clamp(0, qmax).detach()
    q_real = x / s_scaled + z
    q = ste_round(q_real).clamp(0.0, float(qmax))
    x_hat = (q - z) * s_scaled
    return x_hat, q.detach()


class LSQQuantizer(nn.Module):
    """Learnable Step-Size Quantizer (LSQ) for weights and activations using uint codes [0, 2^b - 1]."""

    def __init__(self, bits: int = 4, per_channel: bool = False, num_channels: int = 1) -> None:
        super().__init__()
        self.bits = int(bits)
        self.qmax = (1 << self.bits) - 1
        self.per_channel = per_channel
        self._is_initialized = False
        self._ema_step = 0
        shape = (num_channels,) if per_channel else (1,)
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))
        self.scale = nn.Parameter(torch.ones(shape, dtype=torch.float32))
        self.register_buffer("zero_point", torch.zeros(shape, dtype=torch.float32))

    @torch.no_grad()
    def init_from_tensor(self, x: torch.Tensor) -> None:
        if self.per_channel:
            flat = x.detach().reshape(x.shape[0], -1)
            x_min = flat.min(dim=1).values
            x_max = flat.max(dim=1).values
        else:
            # Guard activation dynamic range against rare spikes via subsampled 0.1%/99.9% quantiles.
            flat = x.detach().flatten()
            if flat.numel() > 65536:
                flat = flat[:: max(1, flat.numel() // 65536)]
            x_min = torch.quantile(flat, 0.001).reshape(1)
            x_max = torch.quantile(flat, 0.999).reshape(1)
        span = (x_max - x_min).clamp(min=1e-5)
        scale = span / float(self.qmax)
        zp = (-x_min / scale).round().clamp(0, self.qmax)
        self.scale.copy_(scale.to(self.scale.dtype))
        self.zero_point.copy_(zp.to(self.zero_point.dtype))
        self.initialized.fill_(True)
        self._is_initialized = True

    def _reshape_param(self, p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if not self.per_channel:
            return p.view(1)
        shape = [x.shape[0]] + [1] * (x.ndim - 1)
        return p.view(*shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._is_initialized:
            if bool(self.initialized.item()):
                self._is_initialized = True
            else:
                self.init_from_tensor(x.detach().float())
        if not self.per_channel:
            # Track EMA activation range during training and apply STE bypass to keep VRAM bounded.
            orig_dtype = x.dtype
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                x_f = x.detach().float()
                if self.training:
                    self._ema_step += 1
                    if (self._ema_step & 7) == 1:
                        flat = x_f.flatten()
                        if flat.numel() > 16384:
                            flat = flat[:: max(1, flat.numel() // 16384)]
                        b_min = torch.quantile(flat, 0.001).reshape(1)
                        b_max = torch.quantile(flat, 0.999).reshape(1)
                        b_span = (b_max - b_min).clamp(min=1e-5)
                        b_scale = b_span / float(self.qmax)
                        self.scale.data.mul_(0.85).add_(0.15 * b_scale.to(self.scale.dtype))
                        b_zp = (-b_min / self.scale.data.clamp(min=1e-6)).round().clamp(0, self.qmax)
                        self.zero_point.mul_(0.85).add_(0.15 * b_zp)
                s = self.scale.abs().clamp(min=1e-6).view(1)
                z = self.zero_point.round().clamp(0, self.qmax).view(1)
                q = (x_f / s + z).round().clamp(0.0, float(self.qmax))
                x_hat = ((q - z) * s).to(orig_dtype)
            if not torch.is_grad_enabled():
                return x_hat
            return (x_hat - x).detach() + x

        if not torch.is_grad_enabled():
            q_codes, s_u, z_u = self.quantize_codes(x.detach().float())
            s = self._reshape_param(s_u, x)
            z = self._reshape_param(z_u.to(torch.float32), x)
            return ((q_codes.to(torch.float32) - z) * s).to(x.dtype)

        with torch.amp.autocast("cuda", enabled=False):
            x_f = x.float()
            n_per_scale = max(1, x_f.numel() // max(1, self.scale.numel()))
            grad_scale = 1.0 / math.sqrt(n_per_scale * self.qmax)
            s = self._reshape_param(self.scale, x_f)
            z = self._reshape_param(self.zero_point, x_f)
            x_hat, _ = _sym_or_affine_quant_ste(x_f, s, z, self.qmax, grad_scale)
        return x_hat.to(x.dtype)

    @torch.no_grad()
    def quantize_codes(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (uint8 codes, float32 scale, uint8 zero_point) for binary packing."""
        if not bool(self.initialized.item()):
            self.init_from_tensor(x)
        s = self._reshape_param(self.scale.abs().clamp(min=1e-6), x)
        z = self._reshape_param(self.zero_point.round().clamp(0, self.qmax), x)
        q = (x / s + z).round().clamp(0, self.qmax).to(torch.uint8)
        return q, self.scale.abs().clamp(min=1e-6).detach(), self.zero_point.round().clamp(0, self.qmax).to(torch.uint8)


class QATConv2d(nn.Conv2d):
    """Drop-in Conv2d replacement applying per-channel weight and per-tensor activation LSQ QAT."""

    def __init__(self, base: nn.Conv2d, mode: QuantMode) -> None:
        super().__init__(
            in_channels=base.in_channels,
            out_channels=base.out_channels,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            groups=base.groups,
            bias=base.bias is not None,
            padding_mode=base.padding_mode,
        )
        self.weight.data.copy_(base.weight.data)
        if base.bias is not None and self.bias is not None:
            self.bias.data.copy_(base.bias.data)

        self.mode = mode
        if mode == "int8_qat":
            self.w_quant: nn.Module = LSQQuantizer(bits=8, per_channel=True, num_channels=base.out_channels)
            self.a_quant: nn.Module = LSQQuantizer(bits=8, per_channel=False)
        elif mode == "int4_qat":
            self.w_quant = LSQQuantizer(bits=4, per_channel=True, num_channels=base.out_channels)
            self.a_quant = LSQQuantizer(bits=4, per_channel=False)
        else:
            self.w_quant = nn.Identity()
            self.a_quant = nn.Identity()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x_q = self.a_quant(input)
        w_q = self.w_quant(self.weight)
        return F.conv2d(x_q, w_q, self.bias, self.stride, self.padding, self.dilation, self.groups)


class QATLinear(nn.Linear):
    """Drop-in Linear replacement applying per-channel weight and per-tensor activation LSQ QAT."""

    def __init__(self, base: nn.Linear, mode: QuantMode) -> None:
        super().__init__(
            in_features=base.in_features,
            out_features=base.out_features,
            bias=base.bias is not None,
        )
        self.weight.data.copy_(base.weight.data)
        if base.bias is not None and self.bias is not None:
            self.bias.data.copy_(base.bias.data)

        self.mode = mode
        if mode == "int8_qat":
            self.w_quant: nn.Module = LSQQuantizer(bits=8, per_channel=True, num_channels=base.out_features)
            self.a_quant: nn.Module = LSQQuantizer(bits=8, per_channel=False)
        elif mode == "int4_qat":
            self.w_quant = LSQQuantizer(bits=4, per_channel=True, num_channels=base.out_features)
            self.a_quant = LSQQuantizer(bits=4, per_channel=False)
        else:
            self.w_quant = nn.Identity()
            self.a_quant = nn.Identity()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x_q = self.a_quant(input)
        w_q = self.w_quant(self.weight)
        return F.linear(x_q, w_q, self.bias)


def apply_qat_to_backbone(
    module: nn.Module,
    mode: QuantMode,
    keep_first_conv_high_prec: bool = True,
) -> nn.Module:
    """Recursively replace Conv2d/Linear modules with LSQ QAT layers (stem Conv2d kept INT8)."""
    if mode in ("fp32", "fp16"):
        return module

    counter = {"conv": 0}

    def _recurse(mod: nn.Module) -> None:
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Conv2d):
                idx = counter["conv"]
                counter["conv"] += 1
                layer_mode: QuantMode = "int8_qat" if (keep_first_conv_high_prec and idx == 0) else mode
                setattr(mod, name, QATConv2d(child, mode=layer_mode))
            elif isinstance(child, nn.Linear):
                setattr(mod, name, QATLinear(child, mode=mode))
            else:
                _recurse(child)

    _recurse(module)
    return module
