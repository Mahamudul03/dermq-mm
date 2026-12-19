"""Reproducible nested training loop, temperature scaling calibration, and Grad-CAM attribution."""

from __future__ import annotations

import copy
import random
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from turboq_link.config import IMAGENET_MEAN, IMAGENET_STD
from turboq_link.metrics import compute_multiclass_metrics, fit_temperature, softmax_np
from turboq_link.quantization import LSQQuantizer, PolarQJLQuantizer

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    epochs: int = 16
    warmup_epochs: int = 2
    batch_size: int = 32
    lr_backbone: float = 2.8e-4
    lr_head: float = 1.0e-3
    weight_decay: float = 3e-4
    grad_clip: float = 2.0
    num_workers: int = 0
    seed: int = 42
    loss_type: str = "weighted_ce"  # "weighted_ce" | "focal_cb"
    focal_gamma: float = 1.5
    cb_beta: float = 0.995
    kd_alpha: float = 0.0
    kd_temp: float = 3.0


def compute_mild_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """Square-root inverse class frequency weights (damped to preserve probability calibration)."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw = len(labels) / (float(num_classes) * counts)
    weights = np.clip(np.sqrt(raw), 0.70, 2.50)
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


def compute_effective_class_weights(labels: np.ndarray, num_classes: int, beta: float = 0.995) -> torch.Tensor:
    """Cui et al. effective-number class weighting for long-tail dermatology cohorts."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / np.maximum(effective_num, 1e-8)
    weights = np.clip(weights / np.mean(weights), 0.50, 3.50)
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


class _FocalCrossEntropyLoss(nn.Module):
    """Multi-class class-balanced focal cross-entropy loss."""

    def __init__(self, weight: torch.Tensor, gamma: float = 1.5) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        ce = F.nll_loss(log_probs, targets, reduction="none")
        pt = torch.exp(-ce).clamp(min=1e-6, max=1.0)
        alpha_t = self.weight[targets]
        return (alpha_t * ((1.0 - pt) ** self.gamma) * ce).mean()


def _split_param_groups(model: nn.Module, lr_backbone: float, lr_head: float, wd: float) -> list[dict[str, Any]]:
    bb_params = []
    head_params = []
    no_decay_quant = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "scale" in name:
            no_decay_quant.append(param)
        elif name.startswith("backbone."):
            bb_params.append(param)
        else:
            head_params.append(param)
    groups = []
    if bb_params:
        groups.append({"params": bb_params, "lr": lr_backbone, "weight_decay": wd})
    if head_params:
        groups.append({"params": head_params, "lr": lr_head, "weight_decay": wd})
    if no_decay_quant:
        groups.append({"params": no_decay_quant, "lr": lr_head * 0.5, "weight_decay": 0.0})
    return groups


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Run deterministic inference on loader returning (logits, labels, patient_ids, image_ids)."""
    model.eval()
    all_logits = []
    all_labels = []
    all_pids: list[str] = []
    all_iids: list[str] = []
    for x_img, x_meta, y, pids, iids in loader:
        x_img = x_img.to(device, non_blocking=True)
        x_meta = x_meta.to(device, non_blocking=True)
        logits = model(x_img, x_meta)
        all_logits.append(logits.cpu().numpy())
        all_labels.append(y.numpy())
        all_pids.extend(list(pids))
        all_iids.extend(list(iids))
    return (
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_labels, axis=0),
        all_pids,
        all_iids,
    )


def _init_quantizers_on_batch(model: nn.Module, loader: DataLoader, device: torch.device) -> None:
    """Warm-initialize activation/polar quantizer scales with one clean forward pass before training."""
    has_q = any(isinstance(m, (LSQQuantizer, PolarQJLQuantizer)) for m in model.modules())
    if not has_q:
        return
    model.train()
    for x_img, x_meta, _, _, _ in loader:
        with torch.no_grad():
            _ = model(x_img.to(device), x_meta.to(device))
        break


def train_and_evaluate_fold(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    train_labels: np.ndarray,
    num_classes: int,
    cfg: TrainConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Train model on train_loader, select checkpoint + temperature on val_loader, evaluate test_loader."""
    set_global_seed(cfg.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model = model.to(device)
    _init_quantizers_on_batch(model, train_loader, device)

    cls_weights = compute_mild_class_weights(train_labels, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=cls_weights)

    groups = _split_param_groups(model, cfg.lr_backbone, cfg.lr_head, cfg.weight_decay)
    optimizer = torch.optim.AdamW(groups)

    def lr_lambda(ep: int) -> float:
        if ep < cfg.warmup_epochs:
            return float(ep + 1) / float(max(1, cfg.warmup_epochs))
        progress = float(ep - cfg.warmup_epochs) / float(max(1, cfg.epochs - cfg.warmup_epochs))
        return max(0.02, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_score = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        n_items = 0
        for x_img, x_meta, y, _, _ in train_loader:
            x_img = x_img.to(device, non_blocking=True)
            x_meta = x_meta.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x_img, x_meta)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            bs = y.shape[0]
            total_loss += float(loss.item()) * bs
            n_items += bs

        scheduler.step()
        val_logits, val_y, _, _ = predict_logits(model, val_loader, device)
        val_probs = softmax_np(val_logits)
        val_m = compute_multiclass_metrics(val_probs, val_y, num_classes=num_classes)
        # Composite selection score emphasizing discrimination and rare-class balance
        sel_score = 0.65 * val_m["macro_auroc"] + 0.35 * val_m["macro_f1"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(total_loss / max(1, n_items), 4),
                "val_macro_auroc": val_m["macro_auroc"],
                "val_macro_f1": val_m["macro_f1"],
                "val_bal_acc": val_m["balanced_accuracy"],
                "val_log_loss": val_m["log_loss"],
                "sel_score": round(sel_score, 4),
            }
        )

        # Wait until warmup finishes before checkpointing best state
        if epoch >= min(cfg.warmup_epochs + 1, cfg.epochs) and sel_score > best_score:
            best_score = sel_score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    val_logits, val_y, _, _ = predict_logits(model, val_loader, device)
    temperature = fit_temperature(val_logits, val_y)

    test_logits, test_y, test_pids, test_iids = predict_logits(model, test_loader, device)
    test_probs_raw = softmax_np(test_logits)
    test_probs_cal = softmax_np(test_logits / temperature)

    return {
        "model": model,
        "best_epoch": best_epoch,
        "temperature": round(temperature, 4),
        "history": history,
        "test_logits": test_logits,
        "test_probs_raw": test_probs_raw,
        "test_probs_cal": test_probs_cal,
        "test_labels": test_y,
        "test_patient_ids": test_pids,
        "test_image_ids": test_iids,
        "fold_metrics_raw": compute_multiclass_metrics(test_probs_raw, test_y, num_classes=num_classes),
        "fold_metrics_cal": compute_multiclass_metrics(test_probs_cal, test_y, num_classes=num_classes),
    }


def compute_gradcam_map(
    model: nn.Module,
    target_layer: nn.Module,
    x_img: torch.Tensor,
    x_meta: torch.Tensor,
    class_idx: int,
) -> np.ndarray:
    """Compute normalized [0, 1] Grad-CAM heatmap for a single image+metadata input."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        activations.append(out.detach())

    def bwd_hook(_mod: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
        gradients.append(grad_out[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        logits = model(x_img, x_meta)
        score = logits[0, class_idx]
        score.backward()

        act = activations[0][0]  # (C, H, W)
        grad = gradients[0][0]  # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * act).sum(dim=0))
        cam_np = cam.cpu().numpy()
        mx = float(cam_np.max())
        if mx > 1e-8:
            cam_np = cam_np / mx
        return cam_np
    finally:
        h1.remove()
        h2.remove()


def _build_gpu_transforms(image_size: int = 224) -> tuple[v2.Compose, v2.Compose]:
    """Fast CUDA-native geometric/photometric augmentations avoiding slow PIL/HSV bottlenecks."""
    mean_t = IMAGENET_MEAN
    std_t = IMAGENET_STD

    def _fast_train_aug(x_u8: torch.Tensor) -> torch.Tensor:
        # x_u8: (B, 3, 240, 240) uint8 on CUDA
        b, c, h, w = x_u8.shape
        max_off = max(0, h - image_size)
        if max_off > 0:
            dy = int(torch.randint(0, max_off + 1, (1,)).item())
            dx = int(torch.randint(0, max_off + 1, (1,)).item())
            x = x_u8[:, :, dy : dy + image_size, dx : dx + image_size]
        else:
            x = x_u8
        if torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[-1])
        if torch.rand(1).item() < 0.25:
            x = torch.flip(x, dims=[-2])
        k_rot = int(torch.randint(0, 4, (1,)).item())
        if k_rot > 0:
            x = torch.rot90(x, k=k_rot, dims=(-2, -1))
        x_f = x.float().div_(255.0)
        # Fast mild per-batch brightness & contrast jitter
        if torch.rand(1).item() < 0.8:
            c_gain = 0.88 + 0.24 * float(torch.rand(1).item())
            b_shift = -0.06 + 0.12 * float(torch.rand(1).item())
            x_f = (x_f * c_gain + b_shift).clamp_(0.0, 1.0)
        mean = torch.tensor(mean_t, device=x_f.device).view(1, 3, 1, 1)
        std = torch.tensor(std_t, device=x_f.device).view(1, 3, 1, 1)
        return (x_f - mean) / std

    eval_tf = v2.Compose(
        [
            v2.Resize((image_size, image_size), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=list(mean_t), std=list(std_t)),
        ]
    )
    return _fast_train_aug, eval_tf  # type: ignore[return-value]


@torch.no_grad()
def predict_tensor_logits(
    model: nn.Module,
    imgs_u8: torch.Tensor,
    meta_f32: torch.Tensor,
    idx: np.ndarray,
    eval_tf: v2.Compose,
    batch_size: int,
    device: torch.device,
    is_meta_only: bool = False,
) -> np.ndarray:
    """Fast deterministic batched logit inference directly from tensor storage."""
    model.eval()
    idx_t = torch.as_tensor(idx, dtype=torch.long, device=imgs_u8.device)
    m_t = meta_f32.to(device)
    out_logits = []
    for start in range(0, len(idx_t), batch_size):
        b_idx = idx_t[start : start + batch_size]
        xm = m_t[start : start + batch_size]
        if is_meta_only:
            xi = torch.empty((len(b_idx), 1), device=device, dtype=torch.float32)
        else:
            xi = eval_tf(imgs_u8[b_idx].to(device))
        out_logits.append(model(xi, xm).cpu().numpy())
    return np.concatenate(out_logits, axis=0)


def train_and_evaluate_fold_fast(
    model: nn.Module,
    imgs_u8: torch.Tensor,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    tr_meta: np.ndarray,
    va_meta: np.ndarray,
    te_meta: np.ndarray,
    tr_labels: np.ndarray,
    va_labels: np.ndarray,
    te_labels: np.ndarray,
    te_pids: list[str],
    te_iids: list[str],
    num_classes: int,
    cfg: TrainConfig,
    device: torch.device,
    is_meta_only: bool = False,
    teacher_model: nn.Module | None = None,
) -> dict[str, Any]:
    """GPU-accelerated training loop eliminating PIL CPU bottlenecks while preserving exact protocol."""
    set_global_seed(cfg.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model = model.to(device)
    train_tf, eval_tf = _build_gpu_transforms(image_size=224)

    tr_idx_t = torch.as_tensor(tr_idx, dtype=torch.long, device=imgs_u8.device)
    tr_m_t = torch.as_tensor(np.array(tr_meta, copy=True), dtype=torch.float32, device=device)
    va_m_t = torch.as_tensor(np.array(va_meta, copy=True), dtype=torch.float32, device=device)
    te_m_t = torch.as_tensor(np.array(te_meta, copy=True), dtype=torch.float32, device=device)
    tr_y_t = torch.as_tensor(np.array(tr_labels, copy=True), dtype=torch.long, device=device)

    # Warm-init quantizer ranges cleanly on first batch
    if any(isinstance(m, (LSQQuantizer, PolarQJLQuantizer)) for m in model.modules()):
        model.train()
        with torch.no_grad():
            b0 = tr_idx_t[: min(cfg.batch_size, len(tr_idx_t))]
            xi0 = eval_tf(imgs_u8[b0].to(device)) if not is_meta_only else torch.empty((len(b0), 1), device=device)
            _ = model(xi0, tr_m_t[: len(b0)])

    if cfg.loss_type == "focal_cb":
        cls_weights = compute_effective_class_weights(tr_labels, num_classes, beta=cfg.cb_beta).to(device)
        criterion: nn.Module = _FocalCrossEntropyLoss(weight=cls_weights, gamma=cfg.focal_gamma).to(device)
    else:
        cls_weights = compute_mild_class_weights(tr_labels, num_classes).to(device)
        criterion = nn.CrossEntropyLoss(weight=cls_weights)

    if teacher_model is not None and cfg.kd_alpha > 0.0:
        teacher_model = teacher_model.to(device).eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
    groups = _split_param_groups(model, cfg.lr_backbone, cfg.lr_head, cfg.weight_decay)
    optimizer = torch.optim.AdamW(groups)
    use_amp = (
        (device.type == "cuda")
        and (not is_meta_only)
        and ("1650" not in torch.cuda.get_device_name(device))
        and ("1660" not in torch.cuda.get_device_name(device))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def lr_lambda(ep: int) -> float:
        if ep < cfg.warmup_epochs:
            return float(ep + 1) / float(max(1, cfg.warmup_epochs))
        progress = float(ep - cfg.warmup_epochs) / float(max(1, cfg.epochs - cfg.warmup_epochs))
        return max(0.02, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_score = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, float]] = []
    n_tr = len(tr_idx)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        total_loss = 0.0
        for start in range(0, n_tr, cfg.batch_size):
            p_b = perm[start : start + cfg.batch_size]
            p_b_cpu = p_b.to(imgs_u8.device)
            xm = tr_m_t[p_b]
            y = tr_y_t[p_b]
            if is_meta_only:
                xi = torch.empty((len(p_b), 1), device=device, dtype=torch.float32)
            else:
                xi = train_tf(imgs_u8[tr_idx_t[p_b_cpu]].to(device))

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xi, xm)
                base_loss = criterion(logits, y)
                if teacher_model is not None and cfg.kd_alpha > 0.0:
                    with torch.no_grad():
                        t_logits = teacher_model(xi, xm)
                    t_scale = float(cfg.kd_temp)
                    kd_loss = F.kl_div(
                        F.log_softmax(logits.float() / t_scale, dim=-1),
                        F.softmax(t_logits.float() / t_scale, dim=-1),
                        reduction="batchmean",
                    ) * (t_scale * t_scale)
                    loss = (1.0 - cfg.kd_alpha) * base_loss + cfg.kd_alpha * kd_loss
                else:
                    loss = base_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * len(p_b)

        scheduler.step()
        val_logits = predict_tensor_logits(
            model, imgs_u8, va_m_t, va_idx, eval_tf, cfg.batch_size * 2, device, is_meta_only=is_meta_only
        )
        val_probs = softmax_np(val_logits)
        val_m = compute_multiclass_metrics(val_probs, va_labels, num_classes=num_classes)
        sel_score = 0.65 * val_m["macro_auroc"] + 0.35 * val_m["macro_f1"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(total_loss / max(1, n_tr), 4),
                "val_macro_auroc": val_m["macro_auroc"],
                "val_macro_f1": val_m["macro_f1"],
                "val_bal_acc": val_m["balanced_accuracy"],
                "val_log_loss": val_m["log_loss"],
                "sel_score": round(sel_score, 4),
            }
        )

        if epoch >= min(cfg.warmup_epochs + 1, cfg.epochs) and sel_score > best_score:
            best_score = sel_score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    val_logits = predict_tensor_logits(
        model, imgs_u8, va_m_t, va_idx, eval_tf, cfg.batch_size * 2, device, is_meta_only=is_meta_only
    )
    temperature = fit_temperature(val_logits, va_labels)

    test_logits = predict_tensor_logits(
        model, imgs_u8, te_m_t, te_idx, eval_tf, cfg.batch_size * 2, device, is_meta_only=is_meta_only
    )
    test_probs_raw = softmax_np(test_logits)
    test_probs_cal = softmax_np(test_logits / temperature)

    return {
        "model": model,
        "best_epoch": best_epoch,
        "temperature": round(temperature, 4),
        "history": history,
        "test_logits": test_logits,
        "test_probs_raw": test_probs_raw,
        "test_probs_cal": test_probs_cal,
        "test_labels": te_labels,
        "test_patient_ids": te_pids,
        "test_image_ids": te_iids,
        "fold_metrics_raw": compute_multiclass_metrics(test_probs_raw, te_labels, num_classes=num_classes),
        "fold_metrics_cal": compute_multiclass_metrics(test_probs_cal, te_labels, num_classes=num_classes),
    }
