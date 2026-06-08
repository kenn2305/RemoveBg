"""Tải và quản lý model Robust Video Matting (RVM)."""

from __future__ import annotations

import torch


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_rvm_model(variant: str = "mobilenetv3", device: torch.device | None = None) -> torch.nn.Module:
    """
    Tải RVM qua TorchHub (tự tải weight lần đầu).

    variant: mobilenetv3 (nhanh, khuyến nghị) | resnet50 (chính xác hơn)
    """
    if variant not in ("mobilenetv3", "resnet50"):
        raise ValueError(f"Model không hỗ trợ: {variant}")

    if device is None:
        device = get_device()

    model = torch.hub.load(
        "PeterL1n/RobustVideoMatting",
        variant,
        pretrained=True,
        trust_repo=True,
    )
    return model.eval().to(device)


def auto_downsample_ratio(height: int, width: int, matting_long_side: int = 1024) -> float:
    """Choose RVM downsample ratio while preserving the original output size."""
    if height <= 0 or width <= 0:
        return 1.0
    return min(float(matting_long_side) / float(max(height, width)), 1.0)
