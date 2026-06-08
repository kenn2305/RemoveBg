"""FFmpeg discovery helpers."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def find_ffmpeg(command: str = "ffmpeg") -> str | None:
    found = shutil.which(command)
    if found:
        return found

    exe = f"{command}.exe"
    candidates: list[Path] = []

    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        winget_root = Path(local_appdata) / "Microsoft" / "WinGet" / "Packages"
        candidates.extend(winget_root.glob(f"Gyan.FFmpeg_*/*/bin/{exe}"))

    for root in (
        os.environ.get("ProgramFiles"),
        os.environ.get("ProgramFiles(x86)"),
    ):
        if root:
            candidates.extend(Path(root).glob(f"ffmpeg*/bin/{exe}"))
            candidates.extend(Path(root).glob(f"Gyan*/ffmpeg*/bin/{exe}"))

    for path in candidates:
        if path.exists():
            return str(path)

    return None


def ffmpeg_has_encoder(encoder: str) -> bool:
    """Return True when the local FFmpeg build exposes a named encoder."""
    ffmpeg = find_ffmpeg("ffmpeg")
    if ffmpeg is None:
        return False
    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return False
    return result.returncode == 0 and encoder in result.stdout


def preferred_h264_encoder(gpu: str = "auto") -> str:
    """Choose H.264 encoder.

    gpu:
    - auto: use NVENC when the FFmpeg build exposes it, otherwise CPU x264
    - on: require NVENC
    - off: force CPU x264
    """
    if gpu == "off":
        return "libx264"
    if ffmpeg_has_encoder("h264_nvenc"):
        return "h264_nvenc"
    if gpu == "on":
        raise RuntimeError("FFmpeg does not expose h264_nvenc. Use --gpu auto/off or install NVIDIA FFmpeg support.")
    return "libx264"
