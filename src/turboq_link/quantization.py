"""Genuine Weight + Activation STE quantization, Walsh-Hadamard Polar conditioning, and 1-bit QJL."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

QuantMode = Literal["fp32", "int8_qat", "int4_qat", "naive_3bit", "polar_3bit", "turboq_3bit"]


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

    def __init__(self, bits: int = 3, per_channel: bool = False, num_channels: int = 1) -> None:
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
            # Guard activation dynamic range against rare single-pixel spikes using subsampled 0.1%/99.9% quantiles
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
            # Activation quantization: track running EMA range during training and apply STE bypass
            # to avoid retaining O(N_act) float32 intermediate scale-division graphs in 4 GB VRAM.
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


def _hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Construct orthonormal n x n Walsh-Hadamard matrix (n must be power of 2)."""
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat(
            [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)],
            dim=0,
        )
    h = h / math.sqrt(float(n))
    return h.to(dtype=dtype)


class PolarQJLQuantizer(nn.Module):
    """Orthogonal Rademacher-Hadamard rotation + Pairwise Polar quantization + optional 1-bit QJL correction.

    Modes:
    - radius_bits=3, angle_bits=3, use_qjl=False -> strictly 3.00 bpw (PolarQuant 3-bit)
    - radius_bits=2, angle_bits=3, use_qjl=True, qjl_ratio=0.5 -> strictly 3.00 bpw (TurboQ budget-matched: 2.5b Polar + 0.5b QJL)
    """

    def __init__(
        self,
        block_size: int = 32,
        radius_bits: int = 2,
        angle_bits: int = 3,
        use_qjl: bool = True,
        qjl_ratio: float = 0.5,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if (block_size & (block_size - 1)) != 0 or block_size < 4:
            raise ValueError(f"block_size must be power of 2 >= 4, got {block_size}")
        self.block_size = block_size
        self.radius_bits = radius_bits
        self.angle_bits = angle_bits
        self.use_qjl = use_qjl
        self.qjl_dim = max(1, int(round(block_size * qjl_ratio))) if use_qjl else 0
        self.seed = seed

        gen = torch.Generator(device="cpu").manual_seed(seed)
        signs = torch.randint(0, 2, (block_size,), generator=gen, dtype=torch.int64) * 2 - 1
        h = _hadamard_matrix(block_size, torch.device("cpu"), torch.float32)
        rot = h * signs.to(torch.float32).unsqueeze(0)  # Orthogonal: rot @ rot.T == I
        self.register_buffer("rot_mat", rot)
        self.register_buffer("r_scale", torch.ones(1, dtype=torch.float32))
        self.register_buffer("r_init", torch.tensor(False, dtype=torch.bool))
        self._r_is_init = False

        if self.use_qjl:
            # Gaussian JL projection generated strictly from seed (regenerable, 0 param storage)
            sketch = torch.randn((self.qjl_dim, block_size), generator=gen, dtype=torch.float32)
            self.register_buffer("qjl_proj", sketch)
            # Optimal MMSE shrinkage damping variance of 1-bit JL estimator: 1 / (1 + (pi * B) / (2 * m))
            self.qjl_shrink = 1.0 / (1.0 + (math.pi * float(block_size)) / (2.0 * float(self.qjl_dim)))
        else:
            self.register_buffer("qjl_proj", torch.empty(0, dtype=torch.float32))
            self.qjl_shrink = 0.0

    @property
    def effective_payload_bpw(self) -> float:
        polar_bpw = 0.5 * (self.radius_bits + self.angle_bits)
        qjl_bpw = float(self.qjl_dim) / float(self.block_size) if self.use_qjl else 0.0
        return polar_bpw + qjl_bpw

    def _pad_to_blocks(self, x_2d: torch.Tensor) -> tuple[torch.Tensor, int]:
        d = x_2d.shape[-1]
        rem = d % self.block_size
        if rem == 0:
            return x_2d, 0
        pad = self.block_size - rem
        return F.pad(x_2d, (0, pad), mode="constant", value=0.0), pad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Polar + damped QJL quantization cleanly inside no_grad with exact STE gradient bypass.

        Since PolarQJLQuantizer parameters are fixed structured buffers (rot_mat, qjl_proj, r_scale),
        computing exact discrete reconstruction under no_grad and applying Straight-Through Estimation
        ((x_hat - x).detach() + x) yields identical forward outputs and identical STE weight gradients
        without retaining O(12x) intermediate trig/projection tensors in GPU VRAM during backward.
        """
        orig_dtype = x.dtype
        orig_shape = x.shape
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            x_f = x.detach().float()
            x_2d = x_f.reshape(x_f.shape[0], -1) if x_f.ndim >= 2 else x_f.reshape(1, -1)
            x_pad, pad = self._pad_to_blocks(x_2d)
            n_rows, d_pad = x_pad.shape
            n_blocks = d_pad // self.block_size
            blocks = x_pad.view(n_rows * n_blocks, self.block_size)

            b_rms = blocks.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
            b_norm = blocks / b_rms

            y = F.linear(b_norm, self.rot_mat)
            pairs = y.view(-1, self.block_size // 2, 2)
            u, v = pairs[..., 0], pairs[..., 1]
            r = torch.sqrt(u * u + v * v + 1e-8)
            theta = torch.atan2(v, u)

            if not self._r_is_init:
                r_flat = r.flatten()
                if r_flat.numel() > 65536:
                    step = max(1, r_flat.numel() // 65536)
                    r_flat = r_flat[::step]
                self.r_scale.fill_(float(torch.quantile(r_flat, 0.94).clamp(min=1e-4).item()))
                self.r_init.fill_(True)
                self._r_is_init = True

            q_r_max = (1 << self.radius_bits) - 1
            delta_r = self.r_scale.clamp(min=1e-4) / float(q_r_max)
            r_hat = (r / delta_r).round().clamp(0.0, float(q_r_max)) * delta_r

            n_th = 1 << self.angle_bits
            step_th = (2.0 * math.pi) / float(n_th)
            theta_idx = ((theta + math.pi) / step_th - 0.5).round().clamp(0.0, float(n_th - 1))
            theta_hat = -math.pi + (theta_idx + 0.5) * step_th

            y_hat = torch.stack([r_hat * torch.cos(theta_hat), r_hat * torch.sin(theta_hat)], dim=-1).view_as(y)

            if self.use_qjl:
                res = y - y_hat
                res_norm = res.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                proj = F.linear(res, self.qjl_proj)
                hard_sign = torch.where(proj >= 0, 1.0, -1.0)
                corr_coeff = self.qjl_shrink * math.sqrt(math.pi / 2.0) / float(self.qjl_dim)
                e_hat = corr_coeff * res_norm * torch.matmul(hard_sign, self.qjl_proj)
                y_tilde = y_hat + e_hat
            else:
                y_tilde = y_hat

            b_hat_norm = torch.matmul(y_tilde, self.rot_mat)
            b_hat = b_hat_norm * b_rms
            x_hat_2d = b_hat.view(n_rows, d_pad)
            if pad > 0:
                x_hat_2d = x_hat_2d[:, :-pad]
            x_hat = x_hat_2d.view(*orig_shape).to(orig_dtype)

        if not torch.is_grad_enabled():
            return x_hat
        return (x_hat - x).detach() + x

    @torch.no_grad()
    def encode_blocks(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode tensor into discrete polar codes, optional 1-bit QJL signs, and block norms."""
        x_2d = x.reshape(x.shape[0], -1) if x.ndim >= 2 else x.reshape(1, -1)
        x_pad, pad = self._pad_to_blocks(x_2d)
        n_rows, d_pad = x_pad.shape
        n_blocks = d_pad // self.block_size
        blocks = x_pad.view(n_rows * n_blocks, self.block_size)

        b_rms = blocks.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
        b_norm = blocks / b_rms
        y = F.linear(b_norm, self.rot_mat)
        pairs = y.view(-1, self.block_size // 2, 2)
        u, v = pairs[..., 0], pairs[..., 1]
        r = torch.sqrt(u * u + v * v + 1e-8)
        theta = torch.atan2(v, u)

        q_r_max = (1 << self.radius_bits) - 1
        delta_r = self.r_scale.clamp(min=1e-4) / float(q_r_max)
        r_codes = (r / delta_r).round().clamp(0, q_r_max).to(torch.uint8)
        r_hat = r_codes.to(torch.float32) * delta_r

        n_th = 1 << self.angle_bits
        step_th = (2.0 * math.pi) / float(n_th)
        th_codes = ((theta + math.pi) / step_th - 0.5).round().clamp(0, n_th - 1).to(torch.uint8)
        theta_hat = -math.pi + (th_codes.to(torch.float32) + 0.5) * step_th

        y_hat = torch.stack([r_hat * torch.cos(theta_hat), r_hat * torch.sin(theta_hat)], dim=-1).view_as(y)

        if self.use_qjl:
            res = y - y_hat
            res_norm = res.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            proj = F.linear(res, self.qjl_proj)
            qjl_bits = (proj >= 0).to(torch.uint8)
        else:
            res_norm = torch.empty(0, dtype=torch.float32)
            qjl_bits = torch.empty(0, dtype=torch.uint8)

        return {
            "orig_shape": torch.tensor(list(x.shape), dtype=torch.int32),
            "pad": torch.tensor([pad], dtype=torch.int32),
            "b_rms_fp32": b_rms.squeeze(-1).to(torch.float32).cpu(),
            "r_scale_fp32": self.r_scale.detach().cpu(),
            "r_codes": r_codes.cpu(),
            "th_codes": th_codes.cpu(),
            "res_norm_fp32": res_norm.squeeze(-1).to(torch.float32).cpu(),
            "qjl_bits": qjl_bits.cpu(),
        }

    @torch.no_grad()
    def decode_blocks(self, encoded: dict[str, torch.Tensor]) -> torch.Tensor:
        """Reconstruct approximate float32 tensor from packed polar + QJL codes."""
        r_codes = encoded["r_codes"].to(torch.float32)
        th_codes = encoded["th_codes"].to(torch.float32)
        b_rms = encoded["b_rms_fp32"].to(torch.float32).unsqueeze(-1)
        r_scale = encoded["r_scale_fp32"].to(torch.float32)

        q_r_max = (1 << self.radius_bits) - 1
        delta_r = r_scale.clamp(min=1e-4) / float(q_r_max)
        r_hat = r_codes * delta_r

        n_th = 1 << self.angle_bits
        step_th = (2.0 * math.pi) / float(n_th)
        theta_hat = -math.pi + (th_codes + 0.5) * step_th

        y_hat = torch.stack([r_hat * torch.cos(theta_hat), r_hat * torch.sin(theta_hat)], dim=-1)
        y_hat = y_hat.view(b_rms.shape[0], self.block_size)

        if self.use_qjl and encoded["qjl_bits"].numel() > 0:
            res_norm = encoded["res_norm_fp32"].to(torch.float32).unsqueeze(-1)
            sign_rec = encoded["qjl_bits"].to(torch.float32) * 2.0 - 1.0
            corr_coeff = self.qjl_shrink * math.sqrt(math.pi / 2.0) / float(self.qjl_dim)
            e_hat = corr_coeff * res_norm * torch.matmul(sign_rec, self.qjl_proj.cpu())
            y_tilde = y_hat + e_hat
        else:
            y_tilde = y_hat

        b_hat_norm = torch.matmul(y_tilde, self.rot_mat.cpu())
        b_hat = b_hat_norm * b_rms
        orig_shape = [int(v) for v in encoded["orig_shape"].tolist()]
        last_dim = int(math.prod(orig_shape[1:])) if len(orig_shape) >= 2 else orig_shape[0]
        pad = int(encoded["pad"].item())
        d_pad = last_dim + pad
        x_2d = b_hat.view(-1, d_pad)
        if pad > 0:
            x_2d = x_2d[:, :-pad]
        return x_2d.view(*orig_shape)


class QATConv2d(nn.Conv2d):
    """Drop-in Conv2d replacement applying genuine Weight + Activation quantization."""

    def __init__(
        self,
        base: nn.Conv2d,
        mode: QuantMode,
        block_size: int = 32,
        seed: int = 42,
    ) -> None:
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
        elif mode == "naive_3bit":
            self.w_quant = LSQQuantizer(bits=3, per_channel=True, num_channels=base.out_channels)
            self.a_quant = LSQQuantizer(bits=3, per_channel=False)
        elif mode == "polar_3bit":
            self.w_quant = PolarQJLQuantizer(
                block_size=block_size, radius_bits=3, angle_bits=3, use_qjl=False, seed=seed
            )
            self.a_quant = LSQQuantizer(bits=3, per_channel=False)
        elif mode == "turboq_3bit":
            self.w_quant = PolarQJLQuantizer(
                block_size=block_size, radius_bits=2, angle_bits=3, use_qjl=True, qjl_ratio=0.5, seed=seed
            )
            self.a_quant = LSQQuantizer(bits=3, per_channel=False)
        else:
            self.w_quant = nn.Identity()
            self.a_quant = nn.Identity()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x_q = self.a_quant(input)
        w_q = self.w_quant(self.weight)
        return F.conv2d(x_q, w_q, self.bias, self.stride, self.padding, self.dilation, self.groups)


class QATLinear(nn.Linear):
    """Drop-in Linear replacement applying genuine Weight + Activation quantization."""

    def __init__(
        self,
        base: nn.Linear,
        mode: QuantMode,
        block_size: int = 32,
        seed: int = 42,
    ) -> None:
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
        elif mode == "naive_3bit":
            self.w_quant = LSQQuantizer(bits=3, per_channel=True, num_channels=base.out_features)
            self.a_quant = LSQQuantizer(bits=3, per_channel=False)
        elif mode == "polar_3bit":
            self.w_quant = PolarQJLQuantizer(
                block_size=block_size, radius_bits=3, angle_bits=3, use_qjl=False, seed=seed
            )
            self.a_quant = LSQQuantizer(bits=3, per_channel=False)
        elif mode == "turboq_3bit":
            self.w_quant = PolarQJLQuantizer(
                block_size=block_size, radius_bits=2, angle_bits=3, use_qjl=True, qjl_ratio=0.5, seed=seed
            )
            self.a_quant = LSQQuantizer(bits=3, per_channel=False)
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
    block_size: int = 32,
    seed: int = 42,
) -> nn.Module:
    """Recursively replace Conv2d/Linear modules with QAT layers (optionally keeping stem layer INT8/FP16)."""
    if mode == "fp32":
        return module

    counter = {"conv": 0, "linear": 0}

    def _recurse(mod: nn.Module) -> None:
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Conv2d):
                idx = counter["conv"]
                counter["conv"] += 1
                # Standard QAT convention: stem RGB conv often kept at 8-bit while deep backbone uses target bit-width
                layer_mode: QuantMode = "int8_qat" if (keep_first_conv_high_prec and idx == 0) else mode
                setattr(mod, name, QATConv2d(child, mode=layer_mode, block_size=block_size, seed=seed + idx))
            elif isinstance(child, nn.Linear):
                idx = counter["linear"]
                counter["linear"] += 1
                setattr(mod, name, QATLinear(child, mode=mode, block_size=block_size, seed=seed + 1000 + idx))
            else:
                _recurse(child)

    _recurse(module)
    return module
