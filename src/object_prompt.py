"""Prompt types and parsers for object removal."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ObjectPrompt:
    frame_index: int = 0
    box: tuple[int, int, int, int] | None = None
    positive_points: tuple[tuple[int, int], ...] = ()
    negative_points: tuple[tuple[int, int], ...] = ()
    manual_mask: np.ndarray | None = field(default=None, compare=False, hash=False)

    def validate(self, width: int, height: int, frame_count: int) -> None:
        if frame_count <= 0:
            raise ValueError("Video không có frame hợp lệ.")
        if self.frame_index < 0 or self.frame_index >= frame_count:
            raise ValueError(f"frame_index phải trong [0, {frame_count - 1}].")
        if not self.box and not self.positive_points and self.manual_mask is None:
            raise ValueError("Cần ít nhất box, positive_points hoặc vùng tô tay.")

        if self.manual_mask is not None:
            if self.manual_mask.shape[:2] != (height, width):
                raise ValueError(
                    f"Mask tô tay phải cùng kích thước khung hình ({width}x{height})."
                )
            if not np.any(self.manual_mask > 0):
                raise ValueError("Vùng tô tay trống — hãy tô vùng cần giữ trên preview.")

        if self.box is not None:
            x1, y1, x2, y2 = self.box
            if x2 <= x1 or y2 <= y1:
                raise ValueError("Box phải thỏa x2 > x1 và y2 > y1.")
            if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                raise ValueError(f"Box nằm ngoài khung hình {width}x{height}.")

        for label, points in (("positive", self.positive_points), ("negative", self.negative_points)):
            for x, y in points:
                if x < 0 or x >= width or y < 0 or y >= height:
                    raise ValueError(f"Điểm {label} ({x},{y}) nằm ngoài khung hình.")

    def clamp(self, width: int, height: int) -> "ObjectPrompt":
        box = None
        if self.box is not None:
            x1, y1, x2, y2 = self.box
            box = (
                max(0, min(x1, width - 1)),
                max(0, min(y1, height - 1)),
                max(1, min(x2, width)),
                max(1, min(y2, height)),
            )
            if box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError("Box sau khi clamp không hợp lệ.")

        def clamp_points(points: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
            return tuple(
                (max(0, min(x, width - 1)), max(0, min(y, height - 1)))
                for x, y in points
            )

        manual_mask = None
        if self.manual_mask is not None:
            manual_mask = np.ascontiguousarray(self.manual_mask[:height, :width])

        return ObjectPrompt(
            frame_index=self.frame_index,
            box=box,
            positive_points=clamp_points(self.positive_points),
            negative_points=clamp_points(self.negative_points),
            manual_mask=manual_mask,
        )


def parse_box(text: str) -> tuple[int, int, int, int]:
    parts = [int(p.strip()) for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError("Box phải có dạng x1,y1,x2,y2")
    return tuple(parts)  # type: ignore[return-value]


def parse_points(text: str | None) -> tuple[tuple[int, int], ...]:
    if not text or not text.strip():
        return ()
    points: list[tuple[int, int]] = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [int(p.strip()) for p in chunk.split(",")]
        if len(parts) != 2:
            raise ValueError("Điểm phải có dạng x,y hoặc x,y;x,y")
        points.append((parts[0], parts[1]))
    return tuple(points)
