"""Video background removal pipeline powered by Robust Video Matting.

Optimised version — uses FFmpeg stdin pipe for encoding (fast, NVENC-capable),
eliminates intermediate PNG files for WebM alpha, and minimises per-frame
memory allocations.
"""

from __future__ import annotations

import shutil
import subprocess
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch

from .config import DEFAULT_QUALITY, OUTPUT_DIR, QUALITY_PRESETS
from .ffmpeg import find_ffmpeg, preferred_h264_encoder
from .model import auto_downsample_ratio, get_device, load_rvm_model


ProgressCallback = Callable[[float, str], None]


def _default_progress(pct: float, msg: str) -> None:
    pass


class VideoBackgroundRemover:
    """Remove video background with temporal human matting."""

    def __init__(self, model_variant: str = "mobilenetv3", device: torch.device | None = None):
        self.device = device or get_device()
        self.model_variant = model_variant
        self.model = load_rvm_model(model_variant, self.device)
        self._rec: list = [None] * 4

    def reset_state(self) -> None:
        self._rec = [None] * 4

    @torch.inference_mode()
    def _process_frame(
        self,
        frame_bgr: np.ndarray,
        downsample_ratio: float,
        refine_alpha: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        src = torch.from_numpy(frame_rgb).permute(2, 0, 1).float().div(255.0)
        src = src.unsqueeze(0).unsqueeze(0).to(self.device)

        fgr, pha, *self._rec = self.model(src, *self._rec, downsample_ratio)

        fgr_np = (fgr[0, 0].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        pha_np = (pha[0, 0, 0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        if refine_alpha:
            pha_np = _refine_alpha(pha_np, frame_rgb)
        return fgr_np, pha_np

    def process(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        output_mode: str = "transparent_webm",
        background_image: str | Path | None = None,
        downsample_ratio: float | None = None,
        quality: str = DEFAULT_QUALITY,
        progress_callback: ProgressCallback = _default_progress,
    ) -> Path:
        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if not input_path.exists():
            raise FileNotFoundError(f"Video not found: {input_path}")
        if quality not in QUALITY_PRESETS:
            raise ValueError(f"Invalid quality preset: {quality}")

        quality_preset = QUALITY_PRESETS[quality]
        refine_alpha = bool(quality_preset["alpha_refine"])

        self.reset_state()

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {input_path}")

        fps_rate = _read_average_rate(input_path) or _capture_fps_rate(cap)
        fps = float(fps_rate)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        if width <= 0 or height <= 0:
            cap.release()
            raise RuntimeError(f"Cannot read video dimensions: {input_path}")

        if downsample_ratio is None:
            downsample_ratio = auto_downsample_ratio(
                height,
                width,
                int(quality_preset["matting_long_side"]),
            )

        progress_callback(
            0.0,
            (
                f"Processing {width}x{height} @ {fps:.3f}fps | "
                f"model={self.model_variant} | quality={quality}"
            ),
        )

        bg_image = None
        if output_mode == "custom_bg":
            if not background_image:
                raise ValueError("custom_bg mode requires background_image.")
            bg_image = _load_background(background_image, width, height)

        if output_mode == "transparent_png":
            return self._process_png_sequence(
                cap,
                output_path,
                downsample_ratio,
                refine_alpha,
                total_frames,
                progress_callback,
            )

        if output_mode == "transparent_webm":
            return self._process_transparent_webm_pipe(
                cap,
                input_path,
                output_path,
                width,
                height,
                fps_rate,
                downsample_ratio,
                refine_alpha,
                int(quality_preset["webm_crf"]),
                total_frames,
                progress_callback,
            )

        return self._process_composition_ffpipe(
            cap,
            input_path,
            output_path,
            width,
            height,
            fps_rate,
            downsample_ratio,
            refine_alpha,
            int(quality_preset["mp4_crf"]),
            total_frames,
            output_mode,
            bg_image,
            progress_callback,
        )

    # ------------------------------------------------------------------
    # PNG sequence (unchanged — already fast, disk-bound)
    # ------------------------------------------------------------------
    def _process_png_sequence(
        self,
        cap: cv2.VideoCapture,
        output_path: Path,
        downsample_ratio: float,
        refine_alpha: bool,
        total_frames: int,
        progress_callback: ProgressCallback,
    ) -> Path:
        from PIL import Image

        out_dir = output_path if output_path.suffix == "" else output_path.with_suffix("")
        out_dir.mkdir(parents=True, exist_ok=True)

        idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                fgr, pha = self._process_frame(frame, downsample_ratio, refine_alpha)
                rgba = np.dstack([fgr, pha[:, :, np.newaxis]])
                Image.fromarray(rgba).save(out_dir / f"frame_{idx:06d}.png")
                idx += 1
                if total_frames:
                    progress_callback(idx / total_frames, f"Frame {idx}/{total_frames}")
        finally:
            cap.release()

        progress_callback(1.0, f"Done: {idx} frames -> {out_dir}")
        return out_dir

    # ------------------------------------------------------------------
    # WebM transparent — pipe RGBA directly to FFmpeg (NO temp PNGs)
    # ------------------------------------------------------------------
    def _process_transparent_webm_pipe(
        self,
        cap: cv2.VideoCapture,
        input_path: Path,
        output_path: Path,
        width: int,
        height: int,
        fps_rate: Fraction,
        downsample_ratio: float,
        refine_alpha: bool,
        crf: int,
        total_frames: int,
        progress_callback: ProgressCallback,
    ) -> Path:
        ffmpeg_path = find_ffmpeg("ffmpeg")
        if ffmpeg_path is None:
            raise RuntimeError(
                "FFmpeg is required for transparent WebM. Install FFmpeg or use transparent_png/green_screen."
            )

        if output_path.suffix.lower() != ".webm":
            output_path = output_path.with_suffix(".webm")

        has_audio = _has_audio(input_path)

        cmd = [
            ffmpeg_path, "-y",
            # raw RGBA input via pipe
            "-f", "rawvideo",
            "-pix_fmt", "rgba",
            "-s", f"{width}x{height}",
            "-r", _format_fraction(fps_rate),
            "-i", "pipe:0",
        ]
        if has_audio:
            cmd += ["-i", str(input_path), "-map", "0:v:0", "-map", "1:a?"]

        cmd += [
            "-c:v", "libvpx-vp9",
            "-pix_fmt", "yuva420p",
            "-crf", str(crf),
            "-b:v", "0",
            "-row-mt", "1",
            "-auto-alt-ref", "0",
            "-deadline", "realtime",   # fast VP9 encode
            "-cpu-used", "8",          # max speed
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

        idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                fgr, pha = self._process_frame(frame, downsample_ratio, refine_alpha)
                # Fill RGBA buffer in-place
                rgba_buf[:, :, :3] = fgr  # RGB
                rgba_buf[:, :, 3] = pha   # Alpha
                proc.stdin.write(rgba_buf.tobytes())
                idx += 1
                if total_frames:
                    progress_callback(idx / total_frames * 0.95, f"Frame {idx}/{total_frames}")
        finally:
            cap.release()
            proc.stdin.close()
            stderr = proc.communicate()[1]
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg WebM encode failed:\n{stderr.decode(errors='replace')}")

        progress_callback(1.0, f"Done: {output_path}")
        return output_path

    # ------------------------------------------------------------------
    # Green screen / custom bg — pipe BGR to FFmpeg (NVENC or x264)
    # ------------------------------------------------------------------
    def _process_composition_ffpipe(
        self,
        cap: cv2.VideoCapture,
        input_path: Path,
        output_path: Path,
        width: int,
        height: int,
        fps_rate: Fraction,
        downsample_ratio: float,
        refine_alpha: bool,
        crf: int,
        total_frames: int,
        output_mode: str,
        bg_image: np.ndarray | None,
        progress_callback: ProgressCallback,
    ) -> Path:
        ffmpeg_path = find_ffmpeg("ffmpeg")
        if output_path.suffix.lower() != ".mp4":
            output_path = output_path.with_suffix(".mp4")

        has_audio = _has_audio(input_path)

        # Pick encoder: NVENC (GPU) or libx264 (CPU)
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
                "-preset", "p4",       # fast NVENC preset
                "-rc", "vbr",
                "-cq", str(crf),
                "-b:v", "0",
            ]
        else:
            encode_opts = [
                "-c:v", "libx264",
                "-preset", "veryfast",  # much faster than "medium"
                "-crf", str(crf),
            ]

        if ffmpeg_path:
            return self._compose_via_ffpipe(
                cap, input_path, output_path, width, height,
                fps_rate, downsample_ratio, refine_alpha,
                total_frames, output_mode, bg_image,
                ffmpeg_path, encode_opts, has_audio,
                progress_callback,
            )
        else:
            # Fallback: use PyAV if no FFmpeg binary
            return self._compose_via_pyav(
                cap, input_path, output_path, width, height,
                fps_rate, downsample_ratio, refine_alpha, crf,
                total_frames, output_mode, bg_image,
                progress_callback,
            )

    def _compose_via_ffpipe(
        self,
        cap: cv2.VideoCapture,
        input_path: Path,
        output_path: Path,
        width: int,
        height: int,
        fps_rate: Fraction,
        downsample_ratio: float,
        refine_alpha: bool,
        total_frames: int,
        output_mode: str,
        bg_image: np.ndarray | None,
        ffmpeg_path: str,
        encode_opts: list[str],
        has_audio: bool,
        progress_callback: ProgressCallback,
    ) -> Path:
        # Build FFmpeg command: raw BGR pipe → MP4
        video_only = output_path
        if has_audio:
            video_only = output_path.with_name(f"{output_path.stem}.video_only{output_path.suffix}")

        cmd = [
            ffmpeg_path, "-y",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}",
            "-r", _format_fraction(fps_rate),
            "-i", "pipe:0",
        ] + encode_opts + [
            "-pix_fmt", "yuv420p",
            str(video_only),
        ]

        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )

        # Pre-allocate reusable buffers
        green_bgr = np.array([120, 255, 155], dtype=np.float32)
        composed = np.empty((height, width, 3), dtype=np.uint8)
        fgr_f = np.empty((height, width, 3), dtype=np.float32)
        bg_f = np.empty((height, width, 3), dtype=np.float32)

        # Pre-fill background buffer
        if output_mode == "green_screen":
            bg_f[:] = green_bgr
        elif output_mode == "custom_bg" and bg_image is not None:
            np.copyto(bg_f, bg_image.astype(np.float32))
        else:
            bg_f[:] = 0

        idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                fgr, pha = self._process_frame(frame, downsample_ratio, refine_alpha)
                alpha = pha.astype(np.float32) / 255.0
                alpha_3 = alpha[:, :, np.newaxis]

                # In-place compositing
                np.copyto(fgr_f, cv2.cvtColor(fgr, cv2.COLOR_RGB2BGR).astype(np.float32))
                np.multiply(fgr_f, alpha_3, out=fgr_f)
                result = fgr_f + bg_f * (1.0 - alpha_3)
                np.clip(result, 0, 255, out=result)
                np.copyto(composed, result.astype(np.uint8))

                proc.stdin.write(composed.tobytes())
                idx += 1
                if total_frames:
                    progress_callback(idx / total_frames * 0.95, f"Frame {idx}/{total_frames}")
        finally:
            cap.release()
            proc.stdin.close()
            stderr = proc.communicate()[1]
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg encode failed:\n{stderr.decode(errors='replace')}")

        # Mux audio
        if has_audio:
            progress_callback(0.97, "Muxing original audio...")
            _mux_audio(input_path, video_only, output_path)
            video_only.unlink(missing_ok=True)

        progress_callback(1.0, f"Done: {output_path}")
        return output_path

    def _compose_via_pyav(
        self,
        cap: cv2.VideoCapture,
        input_path: Path,
        output_path: Path,
        width: int,
        height: int,
        fps_rate: Fraction,
        downsample_ratio: float,
        refine_alpha: bool,
        crf: int,
        total_frames: int,
        output_mode: str,
        bg_image: np.ndarray | None,
        progress_callback: ProgressCallback,
    ) -> Path:
        """Fallback encoder using PyAV when FFmpeg binary is not available."""
        import av

        needs_audio_mux = False
        video_only_path = output_path

        container = av.open(str(video_only_path), mode="w")
        stream = container.add_stream("libx264", rate=fps_rate)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(crf), "preset": "veryfast"}

        green_bgr = np.array([120, 255, 155], dtype=np.float32)

        idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                fgr, pha = self._process_frame(frame, downsample_ratio, refine_alpha)
                alpha = pha.astype(np.float32) / 255.0
                alpha_3 = alpha[:, :, np.newaxis]
                fgr_bgr = cv2.cvtColor(fgr, cv2.COLOR_RGB2BGR).astype(np.float32)

                if output_mode == "green_screen":
                    bg = np.broadcast_to(green_bgr, fgr_bgr.shape)
                elif output_mode == "custom_bg" and bg_image is not None:
                    bg = bg_image.astype(np.float32)
                else:
                    bg = np.zeros_like(fgr_bgr)

                composed = (fgr_bgr * alpha_3 + bg * (1 - alpha_3)).clip(0, 255).astype(np.uint8)
                av_frame = av.VideoFrame.from_ndarray(composed, format="bgr24")
                for packet in stream.encode(av_frame):
                    container.mux(packet)

                idx += 1
                if total_frames:
                    progress_callback(idx / total_frames, f"Frame {idx}/{total_frames}")
        finally:
            cap.release()
            for packet in stream.encode():
                container.mux(packet)
            container.close()

        progress_callback(1.0, f"Done: {output_path}")
        return output_path


# ======================================================================
# Helpers
# ======================================================================

def _load_background(path: str | Path, width: int, height: int) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Cannot read background image: {path}")
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def _guided_filter(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Guided filter implementation using cv2.boxFilter.
    I: guide image (0.0 to 1.0, single channel float32)
    p: input image (0.0 to 1.0, single channel float32)
    r: radius
    eps: regularization parameter
    """
    ksize = (2 * r + 1, 2 * r + 1)
    mean_I = cv2.boxFilter(I, -1, ksize)
    mean_p = cv2.boxFilter(p, -1, ksize)
    mean_Ip = cv2.boxFilter(I * p, -1, ksize)
    mean_II = cv2.boxFilter(I * I, -1, ksize)
    var_I = mean_II - mean_I * mean_I
    cov_Ip = mean_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, -1, ksize)
    mean_b = cv2.boxFilter(b, -1, ksize)
    return mean_a * I + mean_b


def _refine_alpha(alpha: np.ndarray, guide_rgb: np.ndarray | None = None) -> np.ndarray:
    """Refine alpha matte for sharper, cleaner edges.

    Uses guided filter (when guide frame is available) for edge-preserving
    smoothing, morphological cleanup to remove small noise, and soft
    thresholding to eliminate ghost/semi-transparent artefacts.
    """
    h, w = alpha.shape[:2]

    # Step 1: Guided filter — preserves edges aligned with the source frame
    if guide_rgb is not None:
        guide_gray = cv2.cvtColor(guide_rgb, cv2.COLOR_RGB2GRAY)
        # Resize guide to match alpha if needed (should be same size)
        if guide_gray.shape[:2] != (h, w):
            guide_gray = cv2.resize(guide_gray, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha_f = alpha.astype(np.float32) / 255.0
        guide_f = guide_gray.astype(np.float32) / 255.0
        # Guided filter: radius=4, eps controls smoothness (smaller = sharper)
        alpha_f = _guided_filter(guide_f, alpha_f, r=4, eps=1e-3)
        alpha = (alpha_f * 255).clip(0, 255).astype(np.uint8)
    else:
        # Fallback: bilateral filter on alpha alone
        alpha = cv2.bilateralFilter(alpha, d=5, sigmaColor=20, sigmaSpace=3)

    # Step 2: Morphological cleanup — remove isolated noise pixels
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, kernel, iterations=1)
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Step 3: Soft threshold — push near-0 and near-255 values to clean 0/255
    alpha_f = alpha.astype(np.float32) / 255.0
    alpha_f = np.where(
        alpha_f < 0.1, 0.0,
        np.where(alpha_f > 0.9, 1.0, alpha_f)
    )
    alpha = (alpha_f * 255).clip(0, 255).astype(np.uint8)

    return alpha


def _capture_fps_rate(cap: cv2.VideoCapture) -> Fraction:
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0:
        return Fraction(30, 1)
    return Fraction(max(round(fps * 1000), 1), 1000)


def _read_average_rate(path: Path) -> Fraction | None:
    try:
        import av
        with av.open(str(path)) as container:
            stream = next((s for s in container.streams if s.type == "video"), None)
            if stream and stream.average_rate:
                return Fraction(stream.average_rate)
    except Exception:
        return None
    return None


def _has_audio(path: Path) -> bool:
    """Check if video file has audio stream, using FFprobe or PyAV."""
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
    # Fallback to PyAV
    try:
        import av
        with av.open(str(path)) as container:
            return any(s.type == "audio" for s in container.streams)
    except Exception:
        return False


def _format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _mux_audio(input_path: Path, video_only_path: Path, output_path: Path) -> None:
    ffmpeg_path = find_ffmpeg("ffmpeg")
    if ffmpeg_path is None:
        raise RuntimeError("FFmpeg audio mux failed: ffmpeg was not found.")
    cmd = [
        ffmpeg_path, "-y",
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
    _run_ffmpeg(cmd, "FFmpeg audio mux failed")


def _run_ffmpeg(cmd: list[str], error_title: str) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{error_title}:\n{result.stderr}")


def remove_background(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    model: str = "mobilenetv3",
    output_mode: str = "transparent_webm",
    background_image: str | Path | None = None,
    downsample_ratio: float | None = None,
    quality: str = DEFAULT_QUALITY,
) -> Path:
    """Simple API for removing video background."""
    input_path = Path(input_path)
    if output_path is None:
        OUTPUT_DIR.mkdir(exist_ok=True)
        suffix = ".webm" if output_mode == "transparent_webm" else ("" if output_mode == "transparent_png" else ".mp4")
        output_path = OUTPUT_DIR / f"{input_path.stem}_no_bg{suffix}"

    remover = VideoBackgroundRemover(model_variant=model)
    return remover.process(
        input_path,
        output_path,
        output_mode=output_mode,
        background_image=background_image,
        downsample_ratio=downsample_ratio,
        quality=quality,
    )
