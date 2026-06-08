"""Ghép video: giữ vật thể (mask SAM 2), xóa nền xung quanh.

Optimised version — uses FFmpeg stdin pipe for encoding, supports NVENC,
eliminates intermediate PNG files for WebM alpha.
"""

from __future__ import annotations

import shutil
import subprocess
import uuid
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import QUALITY_PRESETS
from .ffmpeg import find_ffmpeg, preferred_h264_encoder
from .video_io import ProgressCallback, list_frames, probe_video, read_frame


GREEN_BGR = np.array([0, 255, 0], dtype=np.uint8)


def mask_path_for_frame(masks_dir: Path, frame_path: Path) -> Path:
    """Tìm mask theo cùng index với frame (00000.jpg → 00000.png)."""
    direct = masks_dir / f"{frame_path.stem}.png"
    if direct.exists():
        return direct
    idx = int(frame_path.stem)
    legacy = masks_dir / f"mask_{idx:06d}.png"
    if legacy.exists():
        return legacy
    raise FileNotFoundError(f"Thiếu mask cho frame {frame_path.name}")


def read_object_mask(masks_dir: Path, frame_path: Path) -> np.ndarray:
    path = mask_path_for_frame(masks_dir, frame_path)
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"Không đọc được mask: {path}")
    return mask


def compose_frame_bgr(
    frame_bgr: np.ndarray,
    object_mask: np.ndarray,
    output_mode: str,
    bg_image: np.ndarray | None = None,
) -> np.ndarray:
    """object_mask: 255 = vật thể giữ lại, 0 = nền xóa."""
    if output_mode == "green_screen":
        keep = (object_mask > 127)[:, :, np.newaxis]
        return np.where(keep, frame_bgr, GREEN_BGR).astype(np.uint8, copy=False)

    alpha = object_mask.astype(np.float32) / 255.0
    alpha_3 = alpha[:, :, np.newaxis]
    frame_f = frame_bgr.astype(np.float32)

    if output_mode == "custom_bg" and bg_image is not None:
        bg = bg_image.astype(np.float32)
    else:
        bg = np.zeros_like(frame_f)

    return (frame_f * alpha_3 + bg * (1.0 - alpha_3)).clip(0, 255).astype(np.uint8)


def compose_frame_rgba(frame_bgr: np.ndarray, object_mask: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return np.dstack([rgb, object_mask])


def _load_background(path: str | Path, width: int, height: int) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh nền: {path}")
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def _has_audio(path: Path) -> bool:
    """Check if video has audio, using ffprobe or PyAV fallback."""
    ffprobe = find_ffmpeg("ffprobe")
    if ffprobe:
        try:
            result = subprocess.run(
                [ffprobe, "-v", "error", "-select_streams", "a:0",
                 "-show_entries", "stream=codec_type", "-of", "csv=p=0",
                 str(path)],
                capture_output=True, text=True, check=False,
            )
            return result.returncode == 0 and "audio" in result.stdout
        except OSError:
            pass
    try:
        import av
        with av.open(str(path)) as container:
            return any(s.type == "audio" for s in container.streams)
    except Exception:
        return False


def _mux_audio(input_path: Path, video_only_path: Path, output_path: Path) -> None:
    ffmpeg = find_ffmpeg("ffmpeg")
    if ffmpeg is None:
        shutil.copy2(video_only_path, output_path)
        return
    cmd = [
        ffmpeg, "-y",
        "-i", str(video_only_path),
        "-i", str(input_path),
        "-map", "0:v:0",
        "-map", "1:a?",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg ghép audio lỗi:\n{result.stderr}")


def compose_video_from_masks(
    frames_dir: Path,
    masks_dir: Path,
    output_path: Path,
    *,
    output_mode: str = "green_screen",
    background_image: str | Path | None = None,
    audio_source: Path | None = None,
    fps: float = 30.0,
    quality: str = "fast",
    progress_callback: ProgressCallback | None = None,
) -> Path:
    """Dùng mask vật thể làm alpha — xóa nền xung quanh, giữ vật thể."""
    if progress_callback is None:
        progress_callback = lambda _p, _m: None

    frames = list_frames(frames_dir)
    if not frames:
        raise RuntimeError("Không có frame để ghép.")

    if output_mode == "custom_bg" and not background_image:
        raise ValueError("Chế độ custom_bg cần ảnh nền.")

    frame0 = read_frame(frames[0])
    height, width = frame0.shape[:2]
    bg_image = _load_background(background_image, width, height) if output_mode == "custom_bg" else None

    preset = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["fast"])
    mp4_crf = int(preset["mp4_crf"])
    webm_crf = int(preset["webm_crf"])

    if output_mode == "transparent_png":
        return _export_png_sequence(
            frames, masks_dir, output_path, progress_callback
        )

    if output_mode == "transparent_webm":
        return _export_webm_pipe(
            frames,
            masks_dir,
            output_path,
            width,
            height,
            audio_source,
            fps,
            webm_crf,
            progress_callback,
        )

    return _export_mp4_pipe(
        frames,
        masks_dir,
        output_path,
        output_mode,
        bg_image,
        width,
        height,
        audio_source,
        fps,
        mp4_crf,
        progress_callback,
    )


def _export_png_sequence(
    frames: list[Path],
    masks_dir: Path,
    output_path: Path,
    progress_callback: ProgressCallback,
) -> Path:
    out_dir = output_path if output_path.suffix == "" else output_path.with_suffix("")
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, frame_path in enumerate(frames):
        frame = read_frame(frame_path)
        mask = read_object_mask(masks_dir, frame_path)
        rgba = compose_frame_rgba(frame, mask)
        Image.fromarray(rgba).save(out_dir / f"frame_{idx:06d}.png")
        progress_callback((idx + 1) / len(frames), f"PNG {idx + 1}/{len(frames)}")

    progress_callback(1.0, f"Đã xuất: {out_dir}")
    return out_dir


# ======================================================================
# MP4 export — FFmpeg pipe with NVENC support
# ======================================================================
def _export_mp4_pipe(
    frames: list[Path],
    masks_dir: Path,
    output_path: Path,
    output_mode: str,
    bg_image: np.ndarray | None,
    width: int,
    height: int,
    audio_source: Path | None,
    fps: float,
    crf: int,
    progress_callback: ProgressCallback,
) -> Path:
    ffmpeg_path = find_ffmpeg("ffmpeg")
    if output_path.suffix.lower() != ".mp4":
        output_path = output_path.with_suffix(".mp4")

    fps_frac = f"{max(round(fps * 1000), 1)}/1000"

    has_audio = audio_source and _has_audio(audio_source)

    # Pick encoder: NVENC or CPU
    encoder = "libx264"
    encode_opts: list[str] = []
    if ffmpeg_path:
        try:
            encoder = preferred_h264_encoder("auto")
        except RuntimeError:
            encoder = "libx264"

    if encoder == "h264_nvenc":
        encode_opts = [
            "-c:v", "h264_nvenc",
            "-preset", "p4",
            "-rc", "vbr",
            "-cq", str(crf),
            "-b:v", "0",
        ]
    else:
        encode_opts = [
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", str(crf),
        ]

    if ffmpeg_path:
        # FFmpeg pipe path (fast)
        needs_audio = has_audio and ffmpeg_path
        video_only = output_path
        if needs_audio:
            video_only = output_path.with_name(f"{output_path.stem}.video_only{output_path.suffix}")

        cmd = [
            ffmpeg_path, "-y",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}",
            "-r", fps_frac,
            "-i", "pipe:0",
        ] + encode_opts + [
            "-pix_fmt", "yuv420p",
            str(video_only),
        ]

        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )

        total = len(frames)
        for idx, frame_path in enumerate(frames):
            frame = read_frame(frame_path)
            mask = read_object_mask(masks_dir, frame_path)
            composed = compose_frame_bgr(frame, mask, output_mode, bg_image)
            proc.stdin.write(composed.tobytes())
            progress_callback((idx + 1) / total * 0.95, f"Ghép frame {idx + 1}/{total}")

        proc.stdin.close()
        stderr = proc.communicate()[1]
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg encode lỗi:\n{stderr.decode(errors='replace')}")

        if needs_audio:
            progress_callback(0.97, "Ghép audio gốc...")
            _mux_audio(audio_source, video_only, output_path)
            video_only.unlink(missing_ok=True)

    else:
        # Fallback: PyAV
        _export_mp4_pyav(
            frames, masks_dir, output_path, output_mode, bg_image,
            width, height, audio_source, fps, crf, progress_callback,
        )

    progress_callback(1.0, f"Đã xuất: {output_path}")
    return output_path


def _export_mp4_pyav(
    frames: list[Path],
    masks_dir: Path,
    output_path: Path,
    output_mode: str,
    bg_image: np.ndarray | None,
    width: int,
    height: int,
    audio_source: Path | None,
    fps: float,
    crf: int,
    progress_callback: ProgressCallback,
) -> None:
    """Fallback encoder when FFmpeg binary is not available."""
    import av

    fps_rate = Fraction(max(round(fps * 1000), 1), 1000)
    container = av.open(str(output_path), mode="w")
    stream = container.add_stream("libx264", rate=fps_rate)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": str(crf), "preset": "veryfast"}

    total = len(frames)
    for idx, frame_path in enumerate(frames):
        frame = read_frame(frame_path)
        mask = read_object_mask(masks_dir, frame_path)
        composed = compose_frame_bgr(frame, mask, output_mode, bg_image)
        av_frame = av.VideoFrame.from_ndarray(composed, format="bgr24")
        for packet in stream.encode(av_frame):
            container.mux(packet)
        progress_callback((idx + 1) / total, f"Ghép frame {idx + 1}/{total}")

    for packet in stream.encode():
        container.mux(packet)
    container.close()


# ======================================================================
# WebM export — pipe RGBA directly to FFmpeg (NO temp PNGs)
# ======================================================================
def _export_webm_pipe(
    frames: list[Path],
    masks_dir: Path,
    output_path: Path,
    width: int,
    height: int,
    audio_source: Path | None,
    fps: float,
    crf: int,
    progress_callback: ProgressCallback,
) -> Path:
    ffmpeg = find_ffmpeg("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Cần FFmpeg để xuất WebM trong suốt.")

    if output_path.suffix.lower() != ".webm":
        output_path = output_path.with_suffix(".webm")

    fps_frac = f"{max(round(fps * 1000), 1)}/1000"
    has_audio = audio_source and _has_audio(audio_source)

    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgba",
        "-s", f"{width}x{height}",
        "-r", fps_frac,
        "-i", "pipe:0",
    ]
    if has_audio:
        cmd += ["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a?"]

    cmd += [
        "-c:v", "libvpx-vp9",
        "-pix_fmt", "yuva420p",
        "-crf", str(crf),
        "-b:v", "0",
        "-row-mt", "1",
        "-auto-alt-ref", "0",
        "-deadline", "realtime",
        "-cpu-used", "8",
    ]
    if has_audio:
        cmd += ["-c:a", "libopus", "-shortest"]
    cmd.append(str(output_path))

    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )

    # Pre-allocate RGBA buffer
    rgba_buf = np.empty((height, width, 4), dtype=np.uint8)

    total = len(frames)
    for idx, frame_path in enumerate(frames):
        frame = read_frame(frame_path)
        mask = read_object_mask(masks_dir, frame_path)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgba_buf[:, :, :3] = rgb
        rgba_buf[:, :, 3] = mask
        proc.stdin.write(rgba_buf.tobytes())
        progress_callback((idx + 1) / total * 0.95, f"Ghép frame {idx + 1}/{total}")

    proc.stdin.close()
    stderr = proc.communicate()[1]
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg WebM lỗi:\n{stderr.decode(errors='replace')}")

    progress_callback(1.0, f"Đã xuất: {output_path}")
    return output_path
