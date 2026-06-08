"""ProPainter / LaMa inpainting wrappers."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .object_config import DEFAULT_INPAINT_ENGINE, PROPAINTER_DIR
from .video_io import list_frames, read_frame


def _resolve_torch_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


def _lama_available() -> bool:
    try:
        import simple_lama_inpainting  # noqa: F401
        return True
    except ImportError:
        return False


def _propainter_available() -> bool:
    script = PROPAINTER_DIR / "inference_propainter.py"
    weights = PROPAINTER_DIR / "weights" / "ProPainter.pth"
    return script.exists() and weights.exists()


def validate_engine(engine: str) -> None:
    if engine == "debug":
        return
    if engine == "lama" and not _lama_available():
        raise RuntimeError(
            "LaMa chưa cài. Chạy: scripts\\install_object_removal.bat"
        )
    if engine == "propainter" and not _propainter_available():
        raise RuntimeError(
            f"ProPainter chưa sẵn sàng tại {PROPAINTER_DIR}.\n"
            "Chạy: scripts\\install_object_removal.bat"
        )


def inpaint_video(
    frames_dir: Path,
    masks_dir: Path,
    output_frames_dir: Path,
    *,
    engine: str = DEFAULT_INPAINT_ENGINE,
    chunk_size: int = 50,
    device: str = "auto",
) -> list[Path]:
    validate_engine(engine)
    device = _resolve_torch_device(device)
    output_frames_dir.mkdir(parents=True, exist_ok=True)
    frames = list_frames(frames_dir)
    if not frames:
        raise RuntimeError("Không có frame để inpaint.")

    if engine == "debug":
        return _inpaint_debug(frames_dir, masks_dir, output_frames_dir, frames)
    if engine == "lama":
        return _inpaint_lama(frames_dir, masks_dir, output_frames_dir, frames, device)
    return _inpaint_propainter(frames_dir, masks_dir, output_frames_dir, chunk_size, device)


def _mask_path(masks_dir: Path, idx: int) -> Path:
    return masks_dir / f"mask_{idx:06d}.png"


def _inpaint_debug(
    frames_dir: Path,
    masks_dir: Path,
    output_frames_dir: Path,
    frames: list[Path],
) -> list[Path]:
    paths: list[Path] = []
    for idx, frame_path in enumerate(tqdm(frames, desc="Debug copy", unit="frame")):
        frame = read_frame(frame_path)
        mask = cv2.imread(str(_mask_path(masks_dir, idx)), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            overlay = frame.copy()
            overlay[mask > 127] = (0, 0, 255)
            frame = overlay
        out = output_frames_dir / f"frame_{idx:06d}.png"
        cv2.imwrite(str(out), frame)
        paths.append(out)
    return paths


def _inpaint_lama(
    frames_dir: Path,
    masks_dir: Path,
    output_frames_dir: Path,
    frames: list[Path],
    device: str,
) -> list[Path]:
    from simple_lama_inpainting import SimpleLama

    lama = SimpleLama(torch.device(device))
    paths: list[Path] = []

    for idx, frame_path in enumerate(tqdm(frames, desc="LaMa inpaint", unit="frame")):
        image = Image.open(frame_path).convert("RGB")
        mask_path = _mask_path(masks_dir, idx)
        if not mask_path.exists():
            raise FileNotFoundError(f"Thiếu mask: {mask_path}")
        mask = Image.open(mask_path).convert("L")
        result = lama(image, mask)
        out = output_frames_dir / f"frame_{idx:06d}.png"
        result.save(out)
        paths.append(out)

    return paths


def _inpaint_propainter(
    frames_dir: Path,
    masks_dir: Path,
    output_frames_dir: Path,
    chunk_size: int,
    device: str,
) -> list[Path]:
    script = PROPAINTER_DIR / "inference_propainter.py"
    cmd = [
        sys.executable,
        str(script),
        "--video", str(frames_dir),
        "--mask", str(masks_dir),
        "--output", str(output_frames_dir),
        "--chunk_size", str(chunk_size),
        "--device", device,
    ]
    result = subprocess.run(cmd, cwd=str(PROPAINTER_DIR), capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ProPainter lỗi:\n{result.stdout}\n{result.stderr}")

    paths = list_frames(output_frames_dir)
    if not paths:
        raise RuntimeError("ProPainter không tạo frame đầu ra.")
    return paths
