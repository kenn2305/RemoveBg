"""Configuration for SAM 2 object matting pipeline."""

from pathlib import Path

from .config import MODELS_DIR, OUTPUT_DIR

OBJECT_REMOVAL_MODE = "remove_object"  # xóa nền quanh vật thể chọn

SAM2_DIR = MODELS_DIR / "sam2"
SAM2_CHECKPOINTS_DIR = SAM2_DIR / "checkpoints"
PROPAINTER_DIR = MODELS_DIR / "ProPainter"

OBJECT_WORK_DIR_PREFIX = ".object_work_"
DEFAULT_MASK_DILATE = 5
DEFAULT_MASK_FEATHER = 11
DEFAULT_EXPORT_MODE = "green_screen"

SAM2_VARIANTS: dict[str, dict[str, str]] = {
    "large": {
        "label": "Large — chất lượng cao nhất",
        "config": "configs/sam2.1/sam2.1_hiera_l.yaml",
        "checkpoint": "sam2.1_hiera_large.pt",
        "url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
    },
    "base_plus": {
        "label": "Base+ — cân bằng",
        "config": "configs/sam2.1/sam2.1_hiera_b+.yaml",
        "checkpoint": "sam2.1_hiera_base_plus.pt",
        "url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt",
    },
    "small": {
        "label": "Small — nhẹ, khuyến nghị CPU",
        "config": "configs/sam2.1/sam2.1_hiera_s.yaml",
        "checkpoint": "sam2.1_hiera_small.pt",
        "url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
    },
    "tiny": {
        "label": "Tiny — nhanh nhất",
        "config": "configs/sam2.1/sam2.1_hiera_t.yaml",
        "checkpoint": "sam2.1_hiera_tiny.pt",
        "url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
    },
}

DEFAULT_SAM2_VARIANT = "tiny"

OBJECT_EXPORT_MODES = {
    "green_screen": "MP4 nền xanh (chroma key)",
    "transparent_webm": "WebM nền trong suốt (alpha)",
    "transparent_png": "PNG sequence RGBA",
    "custom_bg": "MP4 với ảnh nền tùy chọn",
    "masks_only": "Chỉ xuất mask (debug)",
}

SAM2_CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


def sam2_checkpoint_path(variant: str = DEFAULT_SAM2_VARIANT) -> Path:
    if variant not in SAM2_VARIANTS:
        raise ValueError(f"SAM2 variant không hỗ trợ: {variant}")
    return SAM2_CHECKPOINTS_DIR / SAM2_VARIANTS[variant]["checkpoint"]


def sam2_config_name(variant: str = DEFAULT_SAM2_VARIANT) -> str:
    if variant not in SAM2_VARIANTS:
        raise ValueError(f"SAM2 variant không hỗ trợ: {variant}")
    return SAM2_VARIANTS[variant]["config"]
