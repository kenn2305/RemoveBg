#!/usr/bin/env python3
"""Post-process video after background removal.

This tool favors stable, local processing that works on CPU:
- denoise to reduce compression noise after matting/inpainting
- edge sharpening to recover soft contours
- light contrast/saturation correction
- optional 2x/4x Lanczos upscale
- high-quality H.264 encode while preserving audio when present
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ffmpeg import find_ffmpeg, preferred_h264_encoder  # noqa: E402


PRESETS = {
    "mild": {
        "denoise": "hqdn3d=1.0:1.0:4.0:4.0",
        "sharpen": "unsharp=5:5:0.45:3:3:0.20",
        "color": "eq=contrast=1.025:saturation=1.015:brightness=0.0",
        "crf": "16",
    },
    "balanced": {
        "denoise": "hqdn3d=1.4:1.4:5.5:5.5",
        "sharpen": "unsharp=5:5:0.70:3:3:0.30",
        "color": "eq=contrast=1.045:saturation=1.025:brightness=0.0",
        "crf": "15",
    },
    "strong": {
        "denoise": "hqdn3d=1.8:1.8:7.0:7.0",
        "sharpen": "unsharp=7:7:0.95:5:5:0.40",
        "color": "eq=contrast=1.065:saturation=1.035:brightness=0.0",
        "crf": "14",
    },
}


def build_filter(preset: str, scale: float) -> str:
    parts = [
        PRESETS[preset]["denoise"],
        PRESETS[preset]["sharpen"],
        PRESETS[preset]["color"],
    ]
    if scale != 1:
        parts.append(f"scale=trunc(iw*{scale}/2)*2:trunc(ih*{scale}/2)*2:flags=lanczos")
    return ",".join(parts)


def _build_command(
    ffmpeg: str,
    input_path: Path,
    output_path: Path,
    vf: str,
    encoder: str,
    encode_crf: str,
) -> list[str]:
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_path),
        "-vf",
        vf,
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-c:v",
        encoder,
    ]
    if encoder == "h264_nvenc":
        cmd.extend(["-preset", "p5", "-cq", encode_crf])
    else:
        cmd.extend(["-preset", "slow", "-crf", encode_crf])
    cmd.extend([
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(output_path),
    ])
    return cmd


def enhance_video(
    input_path: Path,
    output_path: Path,
    preset: str,
    scale: float,
    crf: str | None,
    gpu: str,
) -> None:
    ffmpeg = find_ffmpeg("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("FFmpeg was not found. Install FFmpeg first.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    vf = build_filter(preset, scale)
    encode_crf = crf or PRESETS[preset]["crf"]
    encoder = preferred_h264_encoder(gpu)
    print(f"Encoder: {encoder}")

    cmd = _build_command(ffmpeg, input_path, output_path, vf, encoder, encode_crf)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        return

    if gpu == "auto" and encoder == "h264_nvenc":
        print("NVENC failed, retrying with CPU libx264...")
        fallback = _build_command(ffmpeg, input_path, output_path, vf, "libx264", encode_crf)
        subprocess.run(fallback, check=True)
        return

    raise RuntimeError(result.stderr)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enhance video sharpness, contrast, denoise and upscale.")
    parser.add_argument("input", type=Path, help="Input video path")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output MP4 path")
    parser.add_argument("--preset", choices=PRESETS.keys(), default="balanced")
    parser.add_argument("--scale", type=float, choices=(1.0, 2.0, 4.0), default=1.0)
    parser.add_argument("--crf", default=None, help="Override H.264 CRF, e.g. 14")
    parser.add_argument(
        "--gpu",
        choices=("auto", "on", "off"),
        default="auto",
        help="auto uses NVIDIA NVENC when available, otherwise CPU. on requires NVENC. off forces CPU.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    enhance_video(args.input, args.output, args.preset, args.scale, args.crf, args.gpu)
    print(f"Done: {args.output}")


if __name__ == "__main__":
    main()
