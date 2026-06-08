"""Pipeline xóa nền quanh vật thể: SAM 2 mask + ghép alpha."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Callable

from .config import DEFAULT_QUALITY
from .object_compose import compose_video_from_masks
from .object_config import (
    DEFAULT_EXPORT_MODE,
    DEFAULT_MASK_DILATE,
    DEFAULT_MASK_FEATHER,
    DEFAULT_SAM2_VARIANT,
)
from .object_mask import preview_prompt_mask, propagate_object_masks
from .object_prompt import ObjectPrompt
from .video_io import (
    cleanup_work_dir,
    create_work_dir,
    extract_frames,
    probe_video,
)


ProgressCallback = Callable[[float, str], None]


def _noop(_pct: float, _msg: str) -> None:
    pass


def _stage_progress(callback: ProgressCallback, start: float, end: float) -> ProgressCallback:
    span = max(0.0, end - start)

    def _emit(pct: float, msg: str) -> None:
        callback(start + max(0.0, min(1.0, pct)) * span, msg)

    return _emit


class ObjectRemover:
    """Chọn vật thể → SAM 2 track → giữ vật thể, xóa nền xung quanh."""

    def preview_mask(
        self,
        input_path: str | Path,
        prompt: ObjectPrompt,
        preview_output: str | Path,
        *,
        sam2_variant: str = DEFAULT_SAM2_VARIANT,
        mask_dilate: int = DEFAULT_MASK_DILATE,
        work_parent: Path | None = None,
        keep_workdir: bool = True,
        progress_callback: ProgressCallback = _noop,
    ) -> Path:
        input_path = Path(input_path)
        preview_output = Path(preview_output)
        preview_output.parent.mkdir(parents=True, exist_ok=True)

        work_dir = create_work_dir(input_path, work_parent)
        try:
            progress_callback(0.05, "Trích frame...")
            info = extract_frames(
                input_path,
                work_dir / "frames",
                progress_callback=_stage_progress(progress_callback, 0.05, 0.35),
            )
            prompt = prompt.clamp(info.width, info.height)
            prompt.validate(info.width, info.height, info.frame_count)

            progress_callback(0.35, "Tạo mask preview (SAM 2)...")
            preview_prompt_mask(
                work_dir / "frames",
                prompt,
                preview_output,
                sam2_variant=sam2_variant,
                mask_dilate=mask_dilate,
            )
            progress_callback(1.0, f"Preview: {preview_output}")
            return preview_output
        finally:
            if not keep_workdir:
                cleanup_work_dir(work_dir)

    def remove_background_around_object(
        self,
        input_path: str | Path,
        output_path: str | Path,
        prompt: ObjectPrompt,
        *,
        sam2_variant: str = DEFAULT_SAM2_VARIANT,
        export_mode: str = DEFAULT_EXPORT_MODE,
        background_image: str | Path | None = None,
        mask_dilate: int = DEFAULT_MASK_DILATE,
        mask_feather: int = DEFAULT_MASK_FEATHER,
        fixed_object_mode: bool = False,
        correction_prompts: Sequence[ObjectPrompt] = (),
        keep_workdir: bool = False,
        masks_only: bool = False,
        quality: str = DEFAULT_QUALITY,
        progress_callback: ProgressCallback = _noop,
    ) -> Path:
        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if export_mode == "custom_bg" and not background_image:
            raise ValueError("Chế độ custom_bg cần ảnh nền.")
        if export_mode == "masks_only":
            masks_only = True

        info = probe_video(input_path)
        prompt = prompt.clamp(info.width, info.height)
        prompt.validate(info.width, info.height, max(info.frame_count, 1))

        work_dir = create_work_dir(input_path, output_path.parent)
        try:
            progress_callback(0.05, "Bước 1/3: Trích frame...")
            info = extract_frames(
                input_path,
                work_dir / "frames",
                progress_callback=_stage_progress(progress_callback, 0.05, 0.25),
            )

            progress_callback(0.25, "Bước 2/3: Track vật thể (SAM 2)...")
            propagate_object_masks(
                work_dir / "frames",
                prompt,
                work_dir / "masks",
                sam2_variant=sam2_variant,
                mask_dilate=mask_dilate,
                mask_feather=mask_feather,
                fixed_object_mode=fixed_object_mode,
                correction_prompts=correction_prompts,
                progress_callback=_stage_progress(progress_callback, 0.25, 0.55),
            )

            if masks_only:
                progress_callback(1.0, f"Masks: {work_dir / 'masks'}")
                return work_dir / "masks"

            progress_callback(0.55, f"Bước 3/3: Xóa nền xung quanh ({export_mode})...")
            result = compose_video_from_masks(
                work_dir / "frames",
                work_dir / "masks",
                output_path,
                output_mode=export_mode,
                background_image=background_image,
                audio_source=input_path,
                fps=info.fps,
                quality=quality,
                progress_callback=_stage_progress(progress_callback, 0.55, 1.0),
            )
            return result
        finally:
            if not keep_workdir and not masks_only:
                cleanup_work_dir(work_dir)

    def remove_object(self, *args, **kwargs) -> Path:
        """Alias tương thích — inpaint_engine=debug → masks_only."""
        engine = kwargs.pop("inpaint_engine", None)
        if engine == "debug":
            kwargs["masks_only"] = True
        kwargs.setdefault("export_mode", DEFAULT_EXPORT_MODE)
        return self.remove_background_around_object(*args, **kwargs)


def remove_object_from_video(
    input_path: str | Path,
    output_path: str | Path,
    prompt: ObjectPrompt,
    **kwargs,
) -> Path:
    return ObjectRemover().remove_background_around_object(input_path, output_path, prompt, **kwargs)
