"""Quantized and full-precision vision + multimodal dermatology architectures."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn

from turboq_link.config import CLASS_NAMES
from turboq_link.quantization import (
    LSQQuantizer,
    PolarQJLQuantizer,
    QATConv2d,
    QATLinear,
    QuantMode,
)


def convert_model_quantization(
    backbone: nn.Module,
    mode: QuantMode,
    block_size: int = 32,
    seed: int = 42,
) -> nn.Module:
    """Convert backbone Conv2d and Linear layers into specified quantized variants.

    Depthwise separable kernels (groups > 1 and fan_in_per_group < block_size) retain
    tight LSQ per-channel quantization at the target bit-width to prevent zero-padding bloat,
    while dense pointwise/standard Conv2d and Linear layers receive Polar or TurboQ-Link coding.
    """
    if mode == "fp32":
        return backbone

    idx_counter = {"n": 0}

    def _replace(mod: nn.Module) -> None:
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Conv2d):
                i = idx_counter["n"]
                idx_counter["n"] += 1
                if i == 0:
                    setattr(mod, name, QATConv2d(child, mode="int8_qat", block_size=block_size, seed=seed + i))
                elif child.groups > 1 and (child.weight.numel() // child.out_channels) < block_size:
                    # Depthwise kernel -> compact 3-bit per-channel LSQ
                    dw_mode: QuantMode = "int8_qat" if mode == "int8_qat" else ("int4_qat" if mode == "int4_qat" else "naive_3bit")
                    setattr(mod, name, QATConv2d(child, mode=dw_mode, block_size=block_size, seed=seed + i))
                else:
                    setattr(mod, name, QATConv2d(child, mode=mode, block_size=block_size, seed=seed + i))
            elif isinstance(child, nn.Linear):
                i = idx_counter["n"]
                idx_counter["n"] += 1
                setattr(mod, name, QATLinear(child, mode=mode, block_size=block_size, seed=seed + i))
            else:
                _replace(child)

    _replace(backbone)
    return backbone


class MetadataOnlyMLP(nn.Module):
    """Tabular baseline classifier operating strictly on clinical Age, Sex, and Lesion Location."""

    def __init__(self, meta_dim: int, num_classes: int = len(CLASS_NAMES), hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(meta_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x_img: torch.Tensor, x_meta: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
        return self.net(x_meta)


class TurboQLinkModel(nn.Module):
    """Unified quantized/FP32 dermatology classifier with optional clinical metadata anchoring.

    When multimodal=True, a compact FP16-compatible clinical metadata MLP produces an
    attribute-gated logit residual alongside the (optionally Polar+QJL quantized) visual stream.
    """

    def __init__(
        self,
        backbone_name: str,
        meta_dim: int,
        num_classes: int = len(CLASS_NAMES),
        quant_mode: QuantMode = "fp32",
        multimodal: bool = True,
        pretrained: bool = True,
        dropout: float = 0.25,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.quant_mode = quant_mode
        self.multimodal = multimodal

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        was_training = self.backbone.training
        self.backbone.eval()
        with torch.no_grad():
            feat_dim = int(self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1])
        self.backbone.train(was_training)
        self.backbone = convert_model_quantization(self.backbone, mode=quant_mode, block_size=32, seed=seed)

        self.vis_norm = nn.LayerNorm(feat_dim)
        self.vis_drop = nn.Dropout(dropout)
        self.vis_head = nn.Linear(feat_dim, num_classes)
        # Apply target quantization to classifier linear head when quantized
        if quant_mode != "fp32":
            head_mode: QuantMode = "int8_qat"  # keep final 6-way classifier weights high precision (<8KB)
            self.vis_head = QATLinear(self.vis_head, mode=head_mode, block_size=32, seed=seed + 999)

        if multimodal:
            self.meta_encoder = nn.Sequential(
                nn.Linear(meta_dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.20),
                nn.Linear(64, 64),
                nn.LayerNorm(64),
                nn.GELU(),
            )
            self.gate_net = nn.Sequential(
                nn.Linear(feat_dim + 64, 64),
                nn.GELU(),
                nn.Linear(64, num_classes),
                nn.Sigmoid(),
            )
            self.meta_head = nn.Linear(64, num_classes)
        else:
            self.meta_encoder = None
            self.gate_net = None
            self.meta_head = None

    def extract_visual_features(self, x_img: torch.Tensor) -> torch.Tensor:
        return self.backbone(x_img)

    def forward(self, x_img: torch.Tensor, x_meta: torch.Tensor) -> torch.Tensor:
        f_vis = self.vis_norm(self.extract_visual_features(x_img))
        logits_vis = self.vis_head(self.vis_drop(f_vis))
        if not self.multimodal or self.meta_encoder is None or self.gate_net is None or self.meta_head is None:
            return logits_vis

        f_meta = self.meta_encoder(x_meta)
        gate = self.gate_net(torch.cat([f_vis, f_meta], dim=-1))
        logits_meta = self.meta_head(f_meta)
        return logits_vis + gate * logits_meta


def count_quantized_layers(model: nn.Module) -> dict[str, int]:
    """Summarize module breakdown by quantization type for unit tests and reporting."""
    counts = {"lsq": 0, "polar": 0, "turboq": 0, "fp_linear_or_conv": 0}
    for _, mod in model.named_modules():
        if isinstance(mod, (QATConv2d, QATLinear)):
            if isinstance(mod.w_quant, LSQQuantizer):
                counts["lsq"] += 1
            elif isinstance(mod.w_quant, PolarQJLQuantizer):
                if mod.w_quant.use_qjl:
                    counts["turboq"] += 1
                else:
                    counts["polar"] += 1
        elif isinstance(mod, (nn.Conv2d, nn.Linear)):
            counts["fp_linear_or_conv"] += 1
    return counts
