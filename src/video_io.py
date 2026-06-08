"""Shared video decode/encode helpers for object removal."""

from __future__ import annotations

import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from tqdm import tqdm

from .ffmpeg import find_ffmpeg
from .object_config import OBJECT_WORK_DIR_PREFIX, OUTPUT_DIR


ProgressCallback = Callable[[float, str], None]


def _noop_progress(_pct: float, _msg: str) -> None:
    pass


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int
    has_audio: bool


def probe_video(video_path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    has_audio = False
    ffprobe = find_ffmpeg("ffprobe")
    if ffprobe:
        cmd = [
            ffprobe,
            "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
            str(video_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        has_audio = result.returncode == 0 and "audio" in result.stdout

    return VideoInfo(width, height, fps, frame_count, has_audio)


def create_work_dir(input_path: Path, parent: Path | None = None) -> Path:
    parent = parent or OUTPUT_DIR
    parent.mkdir(parents=True, exist_ok=True)
    work = parent / f".{input_path.stem}{OBJECT_WORK_DIR_PREFIX}{uuid.uuid4().hex[:8]}"
    for sub in ("frames", "masks", "previews", "inpainted"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    return work


# SAM 2 chỉ đọc JPEG đặt tên số: 00000.jpg, 00001.jpg, ...
SAM2_FRAME_PATTERN = "%05d.jpg"


def list_frames(frames_dir: Path) -> list[Path]:
    """Liệt kê frame JPEG theo thứ tự index (tương thích SAM 2)."""
    frames = [
        p
        for p in frames_dir.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg") and p.stem.isdigit()
    ]
    return sorted(frames, key=lambda p: int(p.stem))


def extract_frames(
    video_path: Path,
    frames_dir: Path,
    *,
    progress_callback: ProgressCallback = _noop_progress,
) -> VideoInfo:
    frames_dir.mkdir(parents=True, exist_ok=True)
    info = probe_video(video_path)
    ffmpeg = find_ffmpeg("ffmpeg")

    if ffmpeg:
        progress_callback(0.1, "Đang trích frame bằng FFmpeg (JPEG cho SAM 2)...")
        pattern = str(frames_dir / SAM2_FRAME_PATTERN)
        cmd = [
            ffmpeg, "-y", "-i", str(video_path),
            "-q:v", "2",
            "-start_number", "0",
            pattern,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg extract frames lỗi:\n{result.stderr}")
        progress_callback(0.8, "FFmpeg trích frame xong, đang kiểm tra...")
    else:
        cap = cv2.VideoCapture(str(video_path))
        idx = 0
        pbar = tqdm(total=info.frame_count or None, desc="Extract frames", unit="frame")
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                cv2.imwrite(
                    str(frames_dir / f"{idx:05d}.jpg"),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
                idx += 1
                pbar.update(1)
                if info.frame_count:
                    progress_callback(idx / info.frame_count, f"Trích frame {idx}/{info.frame_count}")
        finally:
            cap.release()
            pbar.close()
        info = VideoInfo(info.width, info.height, info.fps, idx, info.has_audio)

    frames = list_frames(frames_dir)
    if not frames:
        raise RuntimeError(
            "Không trích được frame nào từ video. "
            "SAM 2 cần file JPEG dạng 00000.jpg trong thư mục frames."
        )
    if info.frame_count <= 0:
        info = VideoInfo(info.width, info.height, info.fps, len(frames), info.has_audio)

    progress_callback(1.0, f"Đã trích {len(frames)} frame")
    return info


def read_frame(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Không đọc được frame: {path}")
    return img


def save_matting_preview(frame_bgr: np.ndarray, object_mask: np.ndarray, out_path: Path) -> None:
    """Preview: xanh = vật thể giữ lại, đỏ = nền sẽ xóa."""
    overlay = frame_bgr.astype(np.float32)
    obj_a = (object_mask.astype(np.float32) / 255.0)[:, :, np.newaxis]
    bg_a = 1.0 - obj_a

    green = np.zeros_like(overlay)
    green[:, :, 1] = 255
    red = np.zeros_like(overlay)
    red[:, :, 2] = 255

    blended = (
        overlay * (1.0 - obj_a * 0.45 - bg_a * 0.45)
        + green * obj_a * 0.45
        + red * bg_a * 0.45
    ).clip(0, 255).astype(np.uint8)
    cv2.imwrite(str(out_path), blended)


# Giữ tên cũ cho tương thích
save_overlay_preview = save_matting_preview


def encode_video_from_frames(
    frames_dir: Path,
    output_path: Path,
    *,
    fps: float,
    audio_source: Path | None = None,
    crf: int = 16,
    progress_callback: ProgressCallback = _noop_progress,
) -> Path:
    ffmpeg = find_ffmpeg("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "Cần FFmpeg để encode MP4. Cài: winget install Gyan.FFmpeg"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pattern = str(frames_dir / "frame_%06d.png")

    # Safely check for audio — fallback to no-audio if probe fails
    has_audio = False
    if audio_source:
        try:
            has_audio = probe_video(audio_source).has_audio
        except Exception:
            has_audio = False

    if has_audio:
        cmd = [
            ffmpeg, "-y",
            "-framerate", str(fps),
            "-i", pattern,
            "-i", str(audio_source),
            "-map", "0:v:0",
            "-map", "1:a?",
            "-c:v", "libx264",
            "-crf", str(crf),
            "-preset", "medium",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            str(output_path),
        ]
    else:
        cmd = [
            ffmpeg, "-y",
            "-framerate", str(fps),
            "-i", pattern,
            "-c:v", "libx264",
            "-crf", str(crf),
            "-preset", "medium",
            "-pix_fmt", "yuv420p",
            str(output_path),
        ]

    progress_callback(0.9, "Đang encode MP4...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg encode lỗi:\n{result.stderr}")

    progress_callback(1.0, f"Đã xuất: {output_path}")
    return output_path


def cleanup_work_dir(work_dir: Path) -> None:
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
