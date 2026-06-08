#!/usr/bin/env python3
"""CLI - Tool xóa nền video & xóa vật thể."""

import sys
from pathlib import Path

import click

from src.config import DEFAULT_MODEL, DEFAULT_QUALITY, OUTPUT_DIR, OUTPUT_MODES, QUALITY_PRESETS, SUPPORTED_MODELS
from src.model import get_device
from src.object_config import (
    DEFAULT_EXPORT_MODE,
    DEFAULT_MASK_DILATE,
    DEFAULT_MASK_FEATHER,
    DEFAULT_SAM2_VARIANT,
    OBJECT_EXPORT_MODES,
)
from src.object_prompt import ObjectPrompt, parse_box, parse_points
from src.object_remover import remove_object_from_video
from src.processor import remove_background

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _resolve_output_path(input_video: str | Path, output: str | Path | None, *, mode: str, export_mode: str | None = None) -> Path | None:
    if output is None:
        return None

    input_path = Path(input_video)
    output_path = Path(output)
    target_mode = export_mode if mode == "remove_object" else mode

    if output_path.exists() and output_path.is_dir():
        if mode == "remove_object":
            if target_mode == "transparent_webm":
                return output_path / f"{input_path.stem}_obj_no_bg.webm"
            if target_mode == "transparent_png":
                return output_path / f"{input_path.stem}_obj_frames"
            if target_mode == "masks_only":
                return output_path / f"{input_path.stem}_masks"
            return output_path / f"{input_path.stem}_obj_no_bg.mp4"
        if target_mode == "transparent_webm":
            return output_path / f"{input_path.stem}_no_bg.webm"
        if target_mode in ("transparent_png", "masks_only"):
            return output_path / (f"{input_path.stem}_masks" if target_mode == "masks_only" else f"{input_path.stem}_frames")
        return output_path / f"{input_path.stem}_no_bg.mp4"

    return output_path


@click.command()
@click.argument("input_video", type=click.Path(exists=True, dir_okay=False))
@click.option("-o", "--output", type=click.Path(file_okay=True, dir_okay=True), default=None, help="Đường dẫn file/folder đầu ra.")
@click.option("-m", "--model", type=click.Choice(SUPPORTED_MODELS), default=DEFAULT_MODEL)
@click.option("--mode", "output_mode", type=click.Choice(list(OUTPUT_MODES.keys())), default="green_screen")
@click.option("--bg", "background_image", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option("--downsample", "downsample_ratio", type=float, default=None)
@click.option("--quality", type=click.Choice(list(QUALITY_PRESETS.keys())), default=DEFAULT_QUALITY)
@click.option("--box", default=None, help="Box vật thể: x1,y1,x2,y2 (mode remove_object)")
@click.option("--prompt-frame", type=int, default=0)
@click.option("--positive-points", default=None, help="Điểm positive: x,y;x,y")
@click.option("--negative-points", default=None, help="Điểm negative: x,y;x,y")
@click.option("--mask-dilate", type=int, default=DEFAULT_MASK_DILATE)
@click.option("--mask-feather", type=int, default=DEFAULT_MASK_FEATHER)
@click.option("--fixed-object", is_flag=True, default=False)
@click.option(
    "--export-mode",
    type=click.Choice(list(OBJECT_EXPORT_MODES.keys())),
    default=DEFAULT_EXPORT_MODE,
    help="Chế độ xuất khi --mode remove_object (giữ vật thể, xóa nền).",
)
@click.option("--sam2-variant", type=click.Choice(["large", "base_plus", "small", "tiny"]), default=DEFAULT_SAM2_VARIANT)
@click.option("--keep-workdir", is_flag=True, default=False)
@click.option("--masks-only", is_flag=True, default=False, help="Chỉ tạo mask (tương đương --export-mode masks_only).")
def cli(
    input_video,
    output,
    model,
    output_mode,
    background_image,
    downsample_ratio,
    quality,
    box,
    prompt_frame,
    positive_points,
    negative_points,
    mask_dilate,
    mask_feather,
    fixed_object,
    export_mode,
    sam2_variant,
    keep_workdir,
    masks_only,
):
    """Xóa nền video (RVM) hoặc xóa nền quanh vật thể chọn (SAM 2)."""
    device = get_device()
    click.echo(f"Thiết bị: {device}")
    output = _resolve_output_path(input_video, output, mode=output_mode, export_mode=export_mode)

    if output_mode == "remove_object":
        if not box and not positive_points:
            raise click.UsageError("--mode remove_object cần --box hoặc --positive-points")
        prompt = ObjectPrompt(
            frame_index=prompt_frame,
            box=parse_box(box) if box else None,
            positive_points=parse_points(positive_points),
            negative_points=parse_points(negative_points),
        )
        if masks_only:
            export_mode = "masks_only"
        if output is None:
            OUTPUT_DIR.mkdir(exist_ok=True)
            stem = Path(input_video).stem
            if export_mode == "transparent_webm":
                output = OUTPUT_DIR / f"{stem}_obj_no_bg.webm"
            elif export_mode == "transparent_png":
                output = OUTPUT_DIR / f"{stem}_obj_frames"
            elif export_mode == "masks_only":
                output = OUTPUT_DIR / f"{stem}_masks"
            else:
                output = OUTPUT_DIR / f"{stem}_obj_no_bg.mp4"
        if export_mode == "custom_bg" and not background_image:
            raise click.UsageError("--export-mode custom_bg cần --bg <ảnh_nền>")
        result = remove_object_from_video(
            input_video,
            output,
            prompt,
            sam2_variant=sam2_variant,
            export_mode=export_mode,
            background_image=background_image,
            mask_dilate=mask_dilate,
            mask_feather=mask_feather,
            fixed_object_mode=fixed_object,
            keep_workdir=keep_workdir,
            masks_only=export_mode == "masks_only",
            quality=quality,
        )
        click.echo(f"✓ Xong: {result}")
        return

    click.echo(f"Model: {model} | Chế độ: {OUTPUT_MODES[output_mode]} | Quality: {quality}")
    if output_mode == "custom_bg" and not background_image:
        raise click.UsageError("--mode custom_bg cần --bg <ảnh_nền>")
    result = remove_background(
        input_video,
        output,
        model=model,
        output_mode=output_mode,
        background_image=background_image,
        downsample_ratio=downsample_ratio,
        quality=quality,
    )
    click.echo(f"✓ Xong: {result}")


if __name__ == "__main__":
    cli()
