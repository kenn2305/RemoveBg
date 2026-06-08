"""SAM 2 mask creation and video propagation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch

from .model import get_device
from .object_config import DEFAULT_SAM2_VARIANT, sam2_checkpoint_path, sam2_config_name
from .object_prompt import ObjectPrompt
from .video_io import list_frames, read_frame, save_overlay_preview


SAM2_MIN_VRAM_BY_VARIANT_GB = {
    "tiny": 3.5,
    "small": 4.0,
    "base_plus": 6.0,
    "large": 8.0,
}


def _require_sam2():
    try:
        from sam2.build_sam import build_sam2_video_predictor
    except ImportError as exc:
        raise RuntimeError(
            "SAM 2 chưa được cài. Chạy: scripts\\install_object_removal.bat"
        ) from exc
    return build_sam2_video_predictor


def _checkpoint_missing_message(variant: str) -> str:
    path = sam2_checkpoint_path(variant)
    return (
        f"Thiếu checkpoint SAM 2: {path}\n"
        "Chạy: scripts\\install_object_removal.bat"
    )


def _load_predictor(variant: str = DEFAULT_SAM2_VARIANT, device: torch.device | None = None):
    build_sam2_video_predictor = _require_sam2()
    checkpoint = sam2_checkpoint_path(variant)
    if not checkpoint.exists():
        raise FileNotFoundError(_checkpoint_missing_message(variant))

    config = sam2_config_name(variant)
    device = device or get_device()
    _verify_sam2_device(device, variant)
    predictor = build_sam2_video_predictor(
        config,
        str(checkpoint),
        device=str(device),
    )
    return predictor.eval()


def _verify_sam2_device(device: torch.device, variant: str) -> None:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "SAM 2 video mode can nhanh can NVIDIA GPU/CUDA. "
            "Hay cai PyTorch CUDA hoac dung may co GPU NVIDIA."
        )
    props = torch.cuda.get_device_properties(device)
    total_gb = props.total_memory / (1024 ** 3)
    min_vram = SAM2_MIN_VRAM_BY_VARIANT_GB.get(variant, 8.0)
    if total_gb < min_vram:
        raise RuntimeError(
            f"SAM 2 model {variant} can khoang {min_vram:.1f}GB VRAM; "
            f"GPU hien tai chi co {total_gb:.1f}GB. Hay chon model tiny de chay nhe hon."
        )
    if variant == "large" and total_gb < 8.0:
        raise RuntimeError(
            f"Model large can nhieu VRAM hon. GPU hien tai {total_gb:.1f}GB; "
            "hay chon tiny/small de xu ly nhanh va nhe."
        )


def _autocast_context(device: torch.device):
    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else torch.no_grad()


def _mask_from_logits(mask_tensor: torch.Tensor) -> np.ndarray:
    if mask_tensor.ndim == 3:
        mask_tensor = mask_tensor[0]
    mask = (mask_tensor > 0.0).detach().cpu().numpy().astype(np.uint8) * 255
    return mask


def _postprocess_mask(mask: np.ndarray, dilate: int, feather: int) -> np.ndarray:
    result = mask.copy()
    if dilate > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate | 1, dilate | 1))
        result = cv2.dilate(result, kernel, iterations=1)
    if feather > 0:
        k = feather | 1
        result = cv2.GaussianBlur(result, (k, k), 0)
    return result


def _prompt_arrays(prompt: ObjectPrompt) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    box = np.array(prompt.box, dtype=np.float32) if prompt.box else None
    points_list = list(prompt.positive_points) + list(prompt.negative_points)
    points = np.array(points_list, dtype=np.float32) if points_list else None
    labels = None
    if points is not None:
        labels = np.array(
            [1] * len(prompt.positive_points) + [0] * len(prompt.negative_points),
            dtype=np.int32,
        )
    return box, points, labels


def _apply_prompt_to_state(predictor, state, prompt: ObjectPrompt):
    """Khởi tạo mask trên prompt frame bằng box/points hoặc mask tô tay."""
    if prompt.manual_mask is not None:
        mask_bool = prompt.manual_mask > 0
        return predictor.add_new_mask(
            inference_state=state,
            frame_idx=prompt.frame_index,
            obj_id=1,
            mask=mask_bool,
        )
    box, points, labels = _prompt_arrays(prompt)
    return predictor.add_new_points_or_box(
        inference_state=state,
        frame_idx=prompt.frame_index,
        obj_id=1,
        box=box,
        points=points,
        labels=labels,
    )


def create_prompt_mask(
    frames_dir: Path,
    prompt: ObjectPrompt,
    *,
    sam2_variant: str = DEFAULT_SAM2_VARIANT,
    device: torch.device | None = None,
    mask_dilate: int = 0,
    mask_feather: int = 0,
) -> np.ndarray:
    """Tạo mask trên prompt frame bằng SAM 2."""
    frames = list_frames(frames_dir)
    if not frames:
        raise RuntimeError("Không có frame trong thư mục làm việc.")

    frame_path = frames[prompt.frame_index]
    frame = read_frame(frame_path)
    height, width = frame.shape[:2]
    prompt = prompt.clamp(width, height)
    prompt.validate(width, height, len(frames))

    predictor = _load_predictor(sam2_variant, device)
    device = device or get_device()

    with torch.inference_mode():
        with _autocast_context(device):
            state = predictor.init_state(video_path=str(frames_dir))
            _, _, masks = _apply_prompt_to_state(predictor, state, prompt)
            mask = _mask_from_logits(masks[0])

    return _postprocess_mask(mask, mask_dilate, mask_feather)


def preview_prompt_mask(
    frames_dir: Path,
    prompt: ObjectPrompt,
    preview_path: Path,
    *,
    sam2_variant: str = DEFAULT_SAM2_VARIANT,
    mask_dilate: int = 0,
    device: torch.device | None = None,
) -> np.ndarray:
    mask = create_prompt_mask(
        frames_dir,
        prompt,
        sam2_variant=sam2_variant,
        device=device,
        mask_dilate=mask_dilate,
        mask_feather=0,
    )
    frames = list_frames(frames_dir)
    frame = read_frame(frames[prompt.frame_index])
    save_overlay_preview(frame, mask, preview_path)
    raw_mask_path = preview_path.with_name(preview_path.stem + "_raw.png")
    cv2.imwrite(str(raw_mask_path), mask)
    return mask


def propagate_object_masks(
    frames_dir: Path,
    prompt: ObjectPrompt,
    masks_dir: Path,
    *,
    sam2_variant: str = DEFAULT_SAM2_VARIANT,
    device: torch.device | None = None,
    mask_dilate: int = 9,
    mask_feather: int = 5,
    fixed_object_mode: bool = False,
    preview_every: int = 0,
    correction_prompts: Sequence[ObjectPrompt] = (),
    progress_callback=None,
) -> list[Path]:
    """Lan truyền mask qua toàn bộ video."""
    frames = list_frames(frames_dir)
    if not frames:
        raise RuntimeError("Không có frame.")

    frame0 = read_frame(frames[0])
    height, width = frame0.shape[:2]
    prompt = prompt.clamp(width, height)
    prompt.validate(width, height, len(frames))
    corrections = []
    for correction in correction_prompts:
        item = correction.clamp(width, height)
        item.validate(width, height, len(frames))
        corrections.append(item)

    masks_dir.mkdir(parents=True, exist_ok=True)
    previews_dir = masks_dir.parent / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    if fixed_object_mode:
        base_mask = create_prompt_mask(
            frames_dir,
            prompt,
            sam2_variant=sam2_variant,
            device=device,
            mask_dilate=mask_dilate,
            mask_feather=mask_feather,
        )
        paths: list[Path] = []
        for idx, frame_path in enumerate(frames):
            out = masks_dir / f"{frame_path.stem}.png"
            cv2.imwrite(str(out), base_mask)
            paths.append(out)
            if progress_callback is not None:
                progress_callback((idx + 1) / len(frames), f"SAM2 fixed mask {idx + 1}/{len(frames)}")
            if preview_every > 0 and idx % preview_every == 0:
                save_overlay_preview(read_frame(frame_path), base_mask, previews_dir / f"preview_{frame_path.stem}.png")
        return paths

    predictor = _load_predictor(sam2_variant, device)
    device = device or get_device()
    paths = []
    total = len(frames)

    with torch.inference_mode():
        with _autocast_context(device):
            state = predictor.init_state(video_path=str(frames_dir))
            _apply_prompt_to_state(predictor, state, prompt)
            for correction in corrections:
                _apply_prompt_to_state(predictor, state, correction)

            for frame_idx, _obj_ids, masks in predictor.propagate_in_video(state):
                mask = _postprocess_mask(
                    _mask_from_logits(masks[0]),
                    mask_dilate,
                    mask_feather,
                )
                stem = frames[frame_idx].stem
                out = masks_dir / f"{stem}.png"
                cv2.imwrite(str(out), mask)
                paths.append(out)
                if progress_callback is not None:
                    progress_callback((frame_idx + 1) / total, f"SAM2 tracking {frame_idx + 1}/{total}")
                if preview_every > 0 and frame_idx % preview_every == 0:
                    save_overlay_preview(
                        read_frame(frames[frame_idx]),
                        mask,
                        previews_dir / f"preview_{stem}.png",
                    )

    return sorted(paths)
