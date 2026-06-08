import sys
from pathlib import Path

if getattr(sys, "frozen", False):
    PROJECT_ROOT = Path(sys.executable).resolve().parent
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"
MODELS_DIR = PROJECT_ROOT / "models"

# RVM variants: mobilenetv3 (nhanh) | resnet50 (chính xác hơn)
DEFAULT_MODEL = "mobilenetv3"
SUPPORTED_MODELS = ("mobilenetv3", "resnet50")

# Quality presets keep the input frame size unchanged. They only control how
# much resolution the RVM mask network sees.
DEFAULT_QUALITY = "fast"
QUALITY_PRESETS = {
    "turbo": {
        "label": "Turbo - tốc độ tối đa, chất lượng OK",
        "matting_long_side": 384,
        "mp4_crf": 23,
        "webm_crf": 30,
        "alpha_refine": False,
    },
    "fast": {
        "label": "Fast - faster processing, softer edges",
        "matting_long_side": 512,
        "mp4_crf": 20,
        "webm_crf": 26,
        "alpha_refine": False,
    },
    "balanced": {
        "label": "Balanced - good speed and quality",
        "matting_long_side": 768,
        "mp4_crf": 18,
        "webm_crf": 22,
        "alpha_refine": True,
    },
    "sharp": {
        "label": "Sharp - best local quality, slower",
        "matting_long_side": 1024,
        "mp4_crf": 16,
        "webm_crf": 18,
        "alpha_refine": True,
    },
    "ultra": {
        "label": "Ultra - maximum quality, slowest",
        "matting_long_side": 1536,
        "mp4_crf": 14,
        "webm_crf": 16,
        "alpha_refine": True,
    },
}

# Định dạng video đầu vào
SUPPORTED_INPUT_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

# Chế độ xuất
OUTPUT_MODES = {
    "transparent_webm": "Video WebM nền trong suốt (alpha)",
    "transparent_png": "Chuỗi ảnh PNG RGBA (chất lượng cao nhất)",
    "green_screen": "Video MP4 nền xanh (chroma key)",
    "custom_bg": "Video MP4 với ảnh nền tùy chọn",
    "remove_object": "Xóa nền quanh vật thể chọn (SAM 2)",
}
