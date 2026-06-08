"""PySide6 tab for user-guided object removal."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import numpy as np

from PySide6.QtCore import QPoint, QPointF, QRect, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .ui_scroll import wrap_in_scroll_area

from .config import OUTPUT_DIR, SUPPORTED_INPUT_EXT
from .ffmpeg import find_ffmpeg
from .object_config import DEFAULT_EXPORT_MODE, DEFAULT_MASK_DILATE, DEFAULT_MASK_FEATHER, DEFAULT_SAM2_VARIANT, OBJECT_EXPORT_MODES, SAM2_VARIANTS
from .object_prompt import ObjectPrompt, parse_box
from .object_remover import ObjectRemover
from .video_io import probe_video


# ---------------------------------------------------------------------------
# Subclasses that ignore mouse-wheel events when not focused.
# Without these, scrolling the page while the cursor hovers over a slider,
# spinbox or combobox changes its value instead of scrolling the scroll area.
# ---------------------------------------------------------------------------

class NoScrollSlider(QSlider):
    """QSlider that only responds to the mouse wheel when it has focus."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class NoScrollSpinBox(QSpinBox):
    """QSpinBox that only responds to the mouse wheel when it has focus."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class NoScrollComboBox(QComboBox):
    """QComboBox that only responds to the mouse wheel when it has focus."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


PREVIEW_MAX_HEIGHT = 560
PREVIEW_MIN_HEIGHT = 240
PREVIEW_PIXMAP_MAX_SIDE = 1280
PREVIEW_ZOOM_MIN = 0.25
PREVIEW_ZOOM_MAX = 6.0
PREVIEW_ZOOM_STEP = 1.25


class FramePreview(QWidget):
    """Preview frame; kéo chuột vẽ box hoặc tô/chỉnh mask trên preview."""

    box_drawn = Signal(int, int, int, int)
    zoom_changed = Signal(int)
    InteractionMode = Literal["box", "brush"]

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(PREVIEW_MIN_HEIGHT)
        self.setMaximumHeight(PREVIEW_MAX_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet("background:#222; border:1px solid #555;")
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._orig_w = 0
        self._orig_h = 0
        self._pixmap: QPixmap | None = None
        self._drag_start_orig: tuple[int, int] | None = None
        self._drag_current_orig: tuple[int, int] | None = None
        self._box_orig: tuple[int, int, int, int] | None = None
        self._last_layout_w = 0
        self._interaction_mode: FramePreview.InteractionMode = "box"
        self._brush_radius = 20
        self._eraser = False
        self._painting = False
        self._panning = False
        self._pan_anchor = QPointF()
        self._pan_x = 0
        self._pan_y = 0
        self._zoom = 1.0
        self._review_mask: np.ndarray | None = None
        self._edit_mask: np.ndarray | None = None
        self.setFixedHeight(PREVIEW_MIN_HEIGHT)

    def _scale_pixmap(self, pix: QPixmap) -> QPixmap:
        if pix.width() <= PREVIEW_PIXMAP_MAX_SIDE and pix.height() <= PREVIEW_PIXMAP_MAX_SIDE:
            return pix
        return pix.scaled(
            PREVIEW_PIXMAP_MAX_SIDE,
            PREVIEW_PIXMAP_MAX_SIDE,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

    def _reset_view(self) -> None:
        self._zoom = 1.0
        self._pan_x = 0
        self._pan_y = 0
        self._emit_zoom_changed()

    def _emit_zoom_changed(self) -> None:
        self.zoom_changed.emit(int(round(self._zoom * 100)))

    def _apply_pixmap(self, pix: QPixmap, orig_w: int, orig_h: int, *, reset_view: bool = True) -> None:
        self._orig_w = orig_w
        self._orig_h = orig_h
        self._pixmap = self._scale_pixmap(pix)
        self._box_orig = None
        self._drag_start_orig = None
        self._drag_current_orig = None
        self._review_mask = None
        self._edit_mask = None
        if reset_view:
            self._reset_view()
        self._sync_height()
        self.update()

    def _sync_height(self) -> None:
        """Chiều cao cố định theo tỉ lệ khung hình — tránh preview phình ra."""
        if self._orig_w <= 0 or self._orig_h <= 0:
            self.setFixedHeight(PREVIEW_MIN_HEIGHT)
            return
        avail_w = max(self.width(), 320)
        h = int(avail_w * self._orig_h / self._orig_w)
        h = max(PREVIEW_MIN_HEIGHT, min(h, PREVIEW_MAX_HEIGHT))
        self.setFixedHeight(h)

    def set_frame(self, frame_bgr, max_side: int = PREVIEW_PIXMAP_MAX_SIDE) -> None:
        import cv2

        h, w = frame_bgr.shape[:2]
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            frame_bgr = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)))
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        qh, qw, _ = rgb.shape
        image = QImage(rgb.data, qw, qh, qw * 3, QImage.Format.Format_RGB888)
        self._apply_pixmap(QPixmap.fromImage(image.copy()), w, h)

    def set_preview_image(self, path: Path) -> None:
        pix = QPixmap(str(path))
        if pix.isNull():
            return
        self._apply_pixmap(pix, pix.width(), pix.height())

    def apply_review_mask(self, mask: np.ndarray | Path) -> None:
        """Nạp mask từ SAM preview — có thể tô/tẩy ghi đè lên sau đó."""
        import cv2

        if isinstance(mask, Path):
            arr = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
        else:
            arr = mask
        if arr is None or arr.size == 0:
            return
        if self._orig_w <= 0 or self._orig_h <= 0:
            return
        if arr.shape[:2] != (self._orig_h, self._orig_w):
            arr = cv2.resize(
                arr,
                (self._orig_w, self._orig_h),
                interpolation=cv2.INTER_NEAREST,
            )
        self._review_mask = arr.astype(np.uint8)
        self._edit_mask = self._review_mask.copy()
        self.update()

    def clear_preview(self) -> None:
        self._pixmap = None
        self._box_orig = None
        self._drag_start_orig = None
        self._drag_current_orig = None
        self._review_mask = None
        self._edit_mask = None
        self._reset_view()
        self.setFixedHeight(PREVIEW_MIN_HEIGHT)
        self.update()

    def set_interaction_mode(self, mode: InteractionMode) -> None:
        self._interaction_mode = mode
        self._painting = False
        self._panning = False
        self.update()

    def set_brush_radius(self, radius: int) -> None:
        self._brush_radius = max(1, radius)

    def set_eraser(self, enabled: bool) -> None:
        self._eraser = enabled

    def clear_manual_mask(self) -> None:
        """Xóa chỉnh sửa tay — quay về mask preview nếu có."""
        if self._review_mask is not None:
            self._edit_mask = self._review_mask.copy()
        else:
            self._edit_mask = None
        self.update()

    def zoom_in(self) -> None:
        self._zoom_at(PREVIEW_ZOOM_STEP, QPoint(self.width() // 2, self.height() // 2))

    def zoom_out(self) -> None:
        self._zoom_at(1.0 / PREVIEW_ZOOM_STEP, QPoint(self.width() // 2, self.height() // 2))

    def reset_zoom_fit(self) -> None:
        self._reset_view()
        self.update()

    def _active_mask(self) -> np.ndarray | None:
        return self._edit_mask if self._edit_mask is not None else self._review_mask

    def has_manual_mask(self) -> bool:
        mask = self._active_mask()
        return mask is not None and bool(np.any(mask > 0))

    def get_manual_mask(self) -> np.ndarray | None:
        mask = self._active_mask()
        if mask is None or not np.any(mask > 0):
            return None
        return mask.copy()

    def _ensure_edit_mask(self) -> np.ndarray:
        if self._edit_mask is None or self._edit_mask.shape != (self._orig_h, self._orig_w):
            if self._review_mask is not None:
                self._edit_mask = self._review_mask.copy()
            else:
                self._edit_mask = np.zeros((self._orig_h, self._orig_w), dtype=np.uint8)
        return self._edit_mask

    def _paint_at(self, ox: int, oy: int) -> None:
        if self._orig_w <= 0 or self._orig_h <= 0:
            return
        import cv2

        mask = self._ensure_edit_mask()
        color = 0 if self._eraser else 255
        cv2.circle(mask, (ox, oy), self._brush_radius, int(color), -1)
        self.update()

    def _content_scale(self) -> float:
        if not self._pixmap:
            return 1.0
        pw, ph = self._pixmap.width(), self._pixmap.height()
        lw, lh = self.width(), self.height()
        if pw <= 0 or ph <= 0:
            return 1.0
        fit = min(lw / pw, lh / ph)
        return fit * self._zoom

    def _widget_to_orig(self, p: QPoint) -> tuple[int, int]:
        if not self._pixmap or self._orig_w <= 0:
            return p.x(), p.y()
        disp = self._display_rect()
        if disp.width() <= 0 or disp.height() <= 0:
            return p.x(), p.y()
        x = int((p.x() - disp.x()) / disp.width() * self._orig_w)
        y = int((p.y() - disp.y()) / disp.height() * self._orig_h)
        return (
            max(0, min(x, self._orig_w - 1)),
            max(0, min(y, self._orig_h - 1)),
        )

    def _orig_to_widget(self, ox: int, oy: int) -> QPoint:
        """Convert original image coordinates to widget coordinates."""
        if not self._pixmap or self._orig_w <= 0:
            return QPoint(ox, oy)
        disp = self._display_rect()
        if disp.width() <= 0 or disp.height() <= 0:
            return QPoint(ox, oy)
        wx = int(ox / self._orig_w * disp.width()) + disp.x()
        wy = int(oy / self._orig_h * disp.height()) + disp.y()
        return QPoint(wx, wy)

    def _display_rect(self) -> QRect:
        if not self._pixmap:
            return QRect()
        pw, ph = self._pixmap.width(), self._pixmap.height()
        scale = self._content_scale()
        dw, dh = int(pw * scale), int(ph * scale)
        ox = (self.width() - dw) // 2 + self._pan_x
        oy = (self.height() - dh) // 2 + self._pan_y
        return QRect(ox, oy, dw, dh)

    def _zoom_at(self, factor: float, anchor: QPoint) -> None:
        if not self._pixmap:
            return
        before = self._widget_to_orig(anchor)
        self._zoom = max(PREVIEW_ZOOM_MIN, min(PREVIEW_ZOOM_MAX, self._zoom * factor))
        after = self._orig_to_widget(*before)
        self._pan_x += anchor.x() - after.x()
        self._pan_y += anchor.y() - after.y()
        self._emit_zoom_changed()
        self.update()

    def _box_widget_rect(self) -> QRect | None:
        if self._drag_start_orig and self._drag_current_orig:
            p1 = self._orig_to_widget(*self._drag_start_orig)
            p2 = self._orig_to_widget(*self._drag_current_orig)
            return QRect(p1, p2).normalized()
        if self._box_orig:
            x1, y1, x2, y2 = self._box_orig
            p1 = self._orig_to_widget(x1, y1)
            p2 = self._orig_to_widget(x2, y2)
            return QRect(p1, p2).normalized()
        return None

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(34, 34, 34))
        if not self._pixmap or self._pixmap.isNull():
            painter.setPen(QColor(180, 180, 180))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Chọn video để xem frame mẫu")
            return
        disp = self._display_rect()
        scaled = self._pixmap.scaled(
            disp.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        painter.drawPixmap(disp.topLeft(), scaled)
        mask = self._active_mask()
        if mask is not None:
            self._draw_matting_overlay(painter, disp, mask)
        box_rect = self._box_widget_rect()
        if box_rect and self._interaction_mode == "box":
            painter.setPen(QPen(Qt.GlobalColor.green, 2, Qt.PenStyle.SolidLine))
            painter.drawRect(box_rect)

    def _draw_matting_overlay(self, painter: QPainter, disp: QRect, mask: np.ndarray) -> None:
        h, w = mask.shape[:2]
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        keep = mask > 0
        rgba[keep] = (0, 255, 0, 115)
        rgba[~keep] = (255, 0, 0, 90)
        qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888)
        overlay = QPixmap.fromImage(qimg.copy())
        scaled = overlay.scaled(
            disp.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        painter.drawPixmap(disp.topLeft(), scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        w = event.size().width()
        if self._pixmap and not self._pixmap.isNull() and w != self._last_layout_w:
            self._last_layout_w = w
            old_h = self.height()
            self._sync_height()
            if self.height() != old_h:
                self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y()
            if delta == 0:
                event.ignore()
                return
            factor = PREVIEW_ZOOM_STEP if delta > 0 else 1.0 / PREVIEW_ZOOM_STEP
            self._zoom_at(factor, event.position().toPoint())
            event.accept()
            return
        event.ignore()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if not self._pixmap:
            return
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_anchor = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._interaction_mode == "brush":
            self._painting = True
            ox, oy = self._widget_to_orig(event.position().toPoint())
            self._paint_at(ox, oy)
            return
        self._drag_start_orig = self._widget_to_orig(event.position().toPoint())
        self._drag_current_orig = self._drag_start_orig
        self._box_orig = None
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._pixmap:
            return
        if self._panning:
            delta = event.position() - self._pan_anchor
            self._pan_x += int(delta.x())
            self._pan_y += int(delta.y())
            self._pan_anchor = event.position()
            self.update()
            return
        if self._interaction_mode == "brush" and self._painting:
            ox, oy = self._widget_to_orig(event.position().toPoint())
            self._paint_at(ox, oy)
            return
        if self._drag_start_orig:
            self._drag_current_orig = self._widget_to_orig(event.position().toPoint())
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        if self._interaction_mode == "brush":
            if event.button() == Qt.MouseButton.LeftButton:
                self._painting = False
            return
        if event.button() == Qt.MouseButton.LeftButton and self._drag_start_orig and self._drag_current_orig:
            x1, y1 = self._drag_start_orig
            x2, y2 = self._drag_current_orig
            bx1, by1 = min(x1, x2), min(y1, y2)
            bx2, by2 = max(x1, x2), max(y1, y2)
            self._box_orig = (bx1, by1, bx2, by2)
            self._drag_start_orig = None
            self._drag_current_orig = None
            self.update()
            if abs(bx2 - bx1) > 4 and abs(by2 - by1) > 4:
                self.box_drawn.emit(bx1, by1, bx2, by2)

    def get_box_orig(self) -> tuple[int, int, int, int] | None:
        return self._box_orig


class BrushCanvas(QWidget):
    """Canvas vẽ mask chất lượng cao, mượt mà và hỗ trợ zoom/pan."""
    zoom_changed = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        
        self._orig_w = 0
        self._orig_h = 0
        self._bg_pixmap: QPixmap | None = None
        self._mask_image: QImage | None = None
        
        self._zoom = 1.0
        self._pan_x = 0
        self._pan_y = 0
        self._brush_radius = 20
        self._eraser = False
        self._painting = False
        self._panning = False
        self._space_pan_active = False
        self._pan_anchor = QPointF()
        self._last_paint_point = QPoint()
        self._mouse_pos = QPoint(-1000, -1000)
        
        # Undo/Redo Stacks
        self._undo_stack: list[QImage] = []
        self._redo_stack: list[QImage] = []
        self._max_history = 30

    def init_canvas(self, frame_bgr: np.ndarray, mask: np.ndarray | None = None) -> None:
        import cv2
        self._orig_h, self._orig_w = frame_bgr.shape[:2]
        
        # Convert BGR frame to QPixmap
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        qh, qw, _ = rgb.shape
        qimg = QImage(rgb.data, qw, qh, qw * 3, QImage.Format.Format_RGB888)
        self._bg_pixmap = QPixmap.fromImage(qimg.copy())
        
        # Setup Mask Image
        if mask is not None and mask.size > 0:
            h, w = mask.shape[:2]
            if (h, w) != (self._orig_h, self._orig_w):
                mask = cv2.resize(mask, (self._orig_w, self._orig_h), interpolation=cv2.INTER_NEAREST)
            rgba = np.zeros((self._orig_h, self._orig_w, 4), dtype=np.uint8)
            rgba[mask > 0] = (0, 255, 0, 115)       # Keep region: semi-transparent green
            rgba[mask == 0] = (255, 0, 0, 90)       # Delete region: semi-transparent red
            self._mask_image = QImage(rgba.data, self._orig_w, self._orig_h, self._orig_w * 4, QImage.Format.Format_RGBA8888).copy()
        else:
            self._mask_image = QImage(self._orig_w, self._orig_h, QImage.Format.Format_RGBA8888)
            self._mask_image.fill(QColor(255, 0, 0, 90)) # Initial red overlay
            
        self._undo_stack.clear()
        self._redo_stack.clear()
        
        self._reset_view()
        self.update()

    def _reset_view(self) -> None:
        self._zoom = 1.0
        self._pan_x = 0
        self._pan_y = 0
        self.zoom_changed.emit(100)

    def set_brush_radius(self, r: int) -> None:
        self._brush_radius = max(1, r)
        self.update()

    def set_eraser(self, enabled: bool) -> None:
        self._eraser = enabled

    def clear_canvas(self) -> None:
        if self._mask_image:
            self._save_state()
            self._mask_image.fill(QColor(255, 0, 0, 90))
            self.update()

    def _save_state(self) -> None:
        if self._mask_image:
            self._undo_stack.append(self._mask_image.copy())
            if len(self._undo_stack) > self._max_history:
                self._undo_stack.pop(0)
            self._redo_stack.clear()

    def undo(self) -> None:
        if self._undo_stack:
            self._redo_stack.append(self._mask_image.copy())
            self._mask_image = self._undo_stack.pop()
            self.update()

    def redo(self) -> None:
        if self._redo_stack:
            self._undo_stack.append(self._mask_image.copy())
            self._mask_image = self._redo_stack.pop()
            self.update()

    def get_mask_numpy(self) -> np.ndarray | None:
        if self._mask_image is None:
            return None
        h, w = self._mask_image.height(), self._mask_image.width()
        ptr = self._mask_image.bits()
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, w, 4))
        mask_np = np.where(arr[:, :, 1] > 0, 255, 0).astype(np.uint8)
        return mask_np

    def zoom_in(self) -> None:
        self._zoom_at(1.25, QPoint(self.width() // 2, self.height() // 2))

    def zoom_out(self) -> None:
        self._zoom_at(1.0 / 1.25, QPoint(self.width() // 2, self.height() // 2))

    def zoom_fit(self) -> None:
        self._reset_view()
        self.update()

    def _content_scale(self) -> float:
        if not self._bg_pixmap:
            return 1.0
        pw, ph = self._bg_pixmap.width(), self._bg_pixmap.height()
        lw, lh = self.width(), self.height()
        if pw <= 0 or ph <= 0:
            return 1.0
        fit = min(lw / pw, lh / ph)
        return fit * self._zoom

    def _display_rect(self) -> QRect:
        if not self._bg_pixmap:
            return QRect()
        pw, ph = self._bg_pixmap.width(), self._bg_pixmap.height()
        scale = self._content_scale()
        dw, dh = int(pw * scale), int(ph * scale)
        ox = (self.width() - dw) // 2 + self._pan_x
        oy = (self.height() - dh) // 2 + self._pan_y
        return QRect(ox, oy, dw, dh)

    def _widget_to_orig(self, p: QPoint) -> tuple[int, int]:
        if not self._bg_pixmap or self._orig_w <= 0:
            return p.x(), p.y()
        disp = self._display_rect()
        if disp.width() <= 0 or disp.height() <= 0:
            return p.x(), p.y()
        x = int((p.x() - disp.x()) / disp.width() * self._orig_w)
        y = int((p.y() - disp.y()) / disp.height() * self._orig_h)
        return (
            max(0, min(x, self._orig_w - 1)),
            max(0, min(y, self._orig_h - 1)),
        )

    def _orig_to_widget(self, ox: int, oy: int) -> QPoint:
        if not self._bg_pixmap or self._orig_w <= 0:
            return QPoint(ox, oy)
        disp = self._display_rect()
        if disp.width() <= 0 or disp.height() <= 0:
            return QPoint(ox, oy)
        wx = int(ox / self._orig_w * disp.width()) + disp.x()
        wy = int(oy / self._orig_h * disp.height()) + disp.y()
        return QPoint(wx, wy)

    def _zoom_at(self, factor: float, anchor: QPoint) -> None:
        if not self._bg_pixmap:
            return
        before = self._widget_to_orig(anchor)
        self._zoom = max(0.25, min(10.0, self._zoom * factor))
        after = self._orig_to_widget(*before)
        self._pan_x += anchor.x() - after.x()
        self._pan_y += anchor.y() - after.y()
        self.zoom_changed.emit(int(round(self._zoom * 100)))
        self.update()

    def _paint_at(self, widget_p: QPoint) -> None:
        if self._mask_image is None:
            return
        curr_p = QPoint(*self._widget_to_orig(widget_p))
        
        painter = QPainter(self._mask_image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        
        if self._eraser:
            color = QColor(255, 0, 0, 90) # Paint red (delete)
        else:
            color = QColor(0, 255, 0, 115) # Paint green (keep)
            
        pen = QPen(color, self._brush_radius * 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.drawLine(self._last_paint_point, curr_p)
        painter.end()
        
        self._last_paint_point = curr_p
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(28, 28, 28))
        
        if not self._bg_pixmap or self._bg_pixmap.isNull():
            painter.setPen(QColor(180, 180, 180))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Không có hình ảnh hiển thị")
            return
            
        disp = self._display_rect()
        
        # 1. Draw frame background
        painter.drawPixmap(disp, self._bg_pixmap)
        
        # 2. Draw mask overlay
        painter.drawImage(disp, self._mask_image)
        
        # 3. Draw brush size outline cursor
        if self.rect().contains(self._mouse_pos) and self._mouse_pos.x() >= -500:
            scale = self._content_scale()
            screen_radius = self._brush_radius * scale
            
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(Qt.GlobalColor.black, 1.5, Qt.PenStyle.SolidLine))
            painter.drawEllipse(self._mouse_pos, screen_radius, screen_radius)
            painter.setPen(QPen(Qt.GlobalColor.white, 1.0, Qt.PenStyle.DashLine))
            painter.drawEllipse(self._mouse_pos, screen_radius, screen_radius)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y()
            if delta == 0:
                event.ignore()
                return
            factor = 1.25 if delta > 0 else 1.0 / 1.25
            self._zoom_at(factor, event.position().toPoint())
            event.accept()
            return
        event.ignore()

    def set_space_pan(self, active: bool) -> None:
        self._space_pan_active = active
        if active:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if not self._bg_pixmap:
            return
        if event.button() == Qt.MouseButton.MiddleButton or self._space_pan_active or (event.button() == Qt.MouseButton.LeftButton and QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier):
            self._panning = True
            self._pan_anchor = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
            
        self._painting = True
        self._save_state()
        self._last_paint_point = QPoint(*self._widget_to_orig(event.position().toPoint()))
        self._paint_at(event.position().toPoint())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._mouse_pos = event.position().toPoint()
        if not self._bg_pixmap:
            return
        if self._panning:
            delta = event.position() - self._pan_anchor
            self._pan_x += int(delta.x())
            self._pan_y += int(delta.y())
            self._pan_anchor = event.position()
            self.update()
            return
        if self._painting:
            self._paint_at(event.position().toPoint())
        else:
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton or self._panning:
            self._panning = False
            if self._space_pan_active:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._painting = False

    def leaveEvent(self, event) -> None:
        self._mouse_pos = QPoint(-1000, -1000)
        self.update()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space:
            if not event.isAutoRepeat():
                self.set_space_pan(True)
                event.accept()
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space:
            if not event.isAutoRepeat():
                self.set_space_pan(False)
                event.accept()
                return
        super().keyReleaseEvent(event)


class BrushMaskDialog(QDialog):
    """Cửa sổ riêng cho phép vẽ/tô mask với độ phân giải gốc cao nhất."""
    def __init__(self, parent: QWidget, frame_bgr: np.ndarray, mask: np.ndarray | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Cửa sổ vẽ Mask thủ công — Độ phân giải gốc")
        self.resize(1100, 800)
        self.setModal(True)
        
        # Premium dark mode stylesheet
        self.setStyleSheet("""
            QDialog {
                background-color: #1a1a1a;
                color: #e0e0e0;
            }
            QLabel {
                color: #e0e0e0;
                font-family: 'Segoe UI', Arial;
            }
            QPushButton {
                background-color: #2e2e2e;
                border: 1px solid #444444;
                border-radius: 4px;
                color: #e0e0e0;
                padding: 6px 14px;
                min-width: 80px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #3e3e3e;
                border-color: #555555;
            }
            QPushButton:pressed {
                background-color: #1e1e1e;
            }
            QPushButton#ok_btn {
                background-color: #007acc;
                border: 1px solid #0098ff;
                color: white;
            }
            QPushButton#ok_btn:hover {
                background-color: #008be5;
            }
            QPushButton#ok_btn:pressed {
                background-color: #0066aa;
            }
            QPushButton#cancel_btn {
                background-color: #442222;
                border: 1px solid #aa3333;
            }
            QPushButton#cancel_btn:hover {
                background-color: #553333;
            }
            QSlider::groove:horizontal {
                height: 6px;
                background: #333;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #007acc;
                width: 14px;
                margin-top: -4px;
                margin-bottom: -4px;
                border-radius: 7px;
            }
            QSlider::handle:horizontal:hover {
                background: #0098ff;
            }
            QCheckBox {
                color: #e0e0e0;
            }
            QCheckBox::indicator {
                width: 16px;
                height: 16px;
                background-color: #333;
                border: 1px solid #555;
                border-radius: 3px;
            }
            QCheckBox::indicator:checked {
                background-color: #007acc;
            }
        """)
        
        # Layouts
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        
        toolbar = QHBoxLayout()
        toolbar.setSpacing(12)
        
        # Brush size
        toolbar.addWidget(QLabel("Cỡ cọ:"))
        self.brush_slider = QSlider(Qt.Orientation.Horizontal)
        self.brush_slider.setRange(2, 120)
        self.brush_slider.setValue(20)
        self.brush_slider.setFixedWidth(150)
        toolbar.addWidget(self.brush_slider)
        
        self.brush_spin = QSpinBox()
        self.brush_spin.setRange(2, 120)
        self.brush_spin.setValue(20)
        self.brush_spin.setSuffix(" px")
        self.brush_spin.setStyleSheet("background: #2b2b2b; color: #e0e0e0; border: 1px solid #555; border-radius: 4px; padding: 2px;")
        toolbar.addWidget(self.brush_spin)
        
        self.brush_slider.valueChanged.connect(self.brush_spin.setValue)
        self.brush_spin.valueChanged.connect(self.brush_slider.setValue)
        
        # Eraser
        self.eraser_chk = QCheckBox("Tẩy")
        toolbar.addWidget(self.eraser_chk)
        
        toolbar.addSpacing(10)
        
        # Undo / Redo
        self.undo_btn = QPushButton("Undo (Ctrl+Z)")
        self.redo_btn = QPushButton("Redo (Ctrl+Y)")
        toolbar.addWidget(self.undo_btn)
        toolbar.addWidget(self.redo_btn)
        
        # Clear
        self.clear_btn = QPushButton("Đặt lại")
        self.clear_btn.setToolTip("Xóa toàn bộ mask thủ công")
        toolbar.addWidget(self.clear_btn)
        
        toolbar.addSpacing(10)
        
        # Zoom fit & label
        self.zoom_fit_btn = QPushButton("Vừa khung")
        self.zoom_label = QLabel("100%")
        self.zoom_label.setFixedWidth(45)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        toolbar.addWidget(self.zoom_fit_btn)
        toolbar.addWidget(self.zoom_label)
        
        toolbar.addStretch()
        
        # OK & Cancel
        self.ok_btn = QPushButton("Xác nhận")
        self.ok_btn.setObjectName("ok_btn")
        self.cancel_btn = QPushButton("Hủy")
        self.cancel_btn.setObjectName("cancel_btn")
        toolbar.addWidget(self.ok_btn)
        toolbar.addWidget(self.cancel_btn)
        
        layout.addLayout(toolbar)
        
        # Canvas
        self.canvas = BrushCanvas(self)
        layout.addWidget(self.canvas, stretch=1)
        
        # Info bar
        info_label = QLabel(
            "Phím tắt: [Ctrl+Z]: Hoàn tác | [Ctrl+Y]: Làm lại | "
            "Phím [[ / ]]: Giảm / tăng cỡ cọ | [Ctrl + Lăn chuột]: Zoom | "
            "[Giữ chuột giữa hoặc Space + Kéo chuột]: Di chuyển hình ảnh. "
            "Màu XANH: Giữ vật thể | Màu ĐỎ: Xóa bỏ nền."
        )
        info_label.setStyleSheet("color: #8c8c8c; font-size: 11px;")
        layout.addWidget(info_label)
        
        # Connect Canvas and dialog elements
        self.brush_slider.valueChanged.connect(self.canvas.set_brush_radius)
        self.eraser_chk.toggled.connect(self.canvas.set_eraser)
        self.undo_btn.clicked.connect(self.canvas.undo)
        self.redo_btn.clicked.connect(self.canvas.redo)
        self.clear_btn.clicked.connect(self.canvas.clear_canvas)
        self.zoom_fit_btn.clicked.connect(self.canvas.zoom_fit)
        
        self.canvas.zoom_changed.connect(self._on_zoom_changed)
        
        self.ok_btn.clicked.connect(self.accept)
        self.cancel_btn.clicked.connect(self.reject)
        
        # Init
        self.canvas.init_canvas(frame_bgr, mask)
        self.canvas.set_brush_radius(self.brush_slider.value())

    def _on_zoom_changed(self, val: int) -> None:
        self.zoom_label.setText(f"{val}%")

    def get_final_mask(self) -> np.ndarray | None:
        return self.canvas.get_mask_numpy()

    def keyPressEvent(self, event) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier and event.key() == Qt.Key.Key_Z:
            self.canvas.undo()
            event.accept()
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier and event.key() == Qt.Key.Key_Y:
            self.canvas.redo()
            event.accept()
            return
        if event.key() == Qt.Key.Key_BracketLeft:
            new_val = max(self.brush_slider.minimum(), self.brush_slider.value() - 2)
            self.brush_slider.setValue(new_val)
            event.accept()
            return
        if event.key() == Qt.Key.Key_BracketRight:
            new_val = min(self.brush_slider.maximum(), self.brush_slider.value() + 2)
            self.brush_slider.setValue(new_val)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Space:
            self.canvas.keyPressEvent(event)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space:
            self.canvas.keyReleaseEvent(event)
            event.accept()
            return
        super().keyReleaseEvent(event)


class ObjectRemovalWorker(QThread):
    """Single-video worker for preview actions."""
    progress_changed = Signal(float, str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, job: dict[str, Any]) -> None:
        super().__init__()
        self.job = job

    def run(self) -> None:
        try:
            remover = ObjectRemover()

            def on_progress(pct: float, msg: str) -> None:
                self.progress_changed.emit(max(0.0, min(100.0, pct * 100.0)), msg)

            action = self.job["action"]
            prompt: ObjectPrompt = self.job["prompt"]

            if action == "preview":
                result = remover.preview_mask(
                    self.job["input_path"],
                    prompt,
                    self.job["preview_path"],
                    sam2_variant=self.job["sam2_variant"],
                    mask_dilate=self.job["mask_dilate"],
                    keep_workdir=False,
                    progress_callback=on_progress,
                )
            else:
                result = remover.remove_background_around_object(
                    self.job["input_path"],
                    self.job["output_path"],
                    prompt,
                    sam2_variant=self.job["sam2_variant"],
                    export_mode=self.job["export_mode"],
                    background_image=self.job.get("background"),
                    mask_dilate=self.job["mask_dilate"],
                    mask_feather=self.job["mask_feather"],
                    fixed_object_mode=self.job["fixed_object"],
                    keep_workdir=self.job["keep_workdir"],
                    masks_only=self.job["export_mode"] == "masks_only",
                    progress_callback=on_progress,
                )
            self.finished_ok.emit(str(result))
        except Exception as exc:
            self.failed.emit(str(exc))


# ======================================================================
# Queue Worker — processes multiple object removal jobs sequentially
# ======================================================================
STATUS_OBJ_WAITING = "⏳ Chờ"
STATUS_OBJ_PROCESSING = "⚙️ Đang xử lý..."
STATUS_OBJ_DONE = "✅ Xong"
STATUS_OBJ_ERROR = "❌ Lỗi"


class ObjectQueueWorker(QThread):
    """Process a list of object-removal jobs one by one."""
    # (job_index, percent, message)
    progress_changed = Signal(int, float, str)
    log_changed = Signal(str)
    # (job_index, status_text)
    job_status_changed = Signal(int, str)
    # (job_index, output_path)
    job_finished_ok = Signal(int, str)
    # (job_index, error_message)
    job_failed = Signal(int, str)
    all_done = Signal()

    def __init__(self, jobs: list[dict[str, Any]]) -> None:
        super().__init__()
        self.jobs = jobs
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        remover = ObjectRemover()
        self.log_changed.emit(f"Bắt đầu hàng chờ ({len(self.jobs)} video)...")

        for idx, job in enumerate(self.jobs):
            if self._cancel:
                for remaining in range(idx, len(self.jobs)):
                    self.job_status_changed.emit(remaining, "⛔ Đã hủy")
                break

            self.job_status_changed.emit(idx, STATUS_OBJ_PROCESSING)
            self.log_changed.emit(f"\n--- Video {idx + 1}/{len(self.jobs)}: {job['input_path'].name} ---")

            def on_progress(pct: float, msg: str, _idx=idx) -> None:
                self.progress_changed.emit(_idx, max(0.0, min(100.0, pct * 100.0)), msg)

            try:
                result = remover.remove_background_around_object(
                    job["input_path"],
                    job["output_path"],
                    job["prompt"],
                    sam2_variant=job["sam2_variant"],
                    export_mode=job["export_mode"],
                    background_image=job.get("background"),
                    mask_dilate=job["mask_dilate"],
                    mask_feather=job["mask_feather"],
                    fixed_object_mode=job["fixed_object"],
                    keep_workdir=job["keep_workdir"],
                    masks_only=job["export_mode"] == "masks_only",
                    progress_callback=on_progress,
                )
                self.job_finished_ok.emit(idx, str(result))
                self.job_status_changed.emit(idx, STATUS_OBJ_DONE)
            except Exception as exc:
                self.job_failed.emit(idx, str(exc))
                self.job_status_changed.emit(idx, STATUS_OBJ_ERROR)

        self.all_done.emit()


class ObjectRemovalTab(QWidget):
    """Tab xóa nền quanh vật thể — hỗ trợ hàng chờ nhiều video."""

    log_message = Signal(str)
    progress_changed = Signal(float, str)
    job_started = Signal()
    job_finished = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.worker: ObjectRemovalWorker | None = None
        self.queue_worker: ObjectQueueWorker | None = None
        self.frame_count = 0
        self.last_preview: Path | None = None
        self.last_output: Path | None = None
        self.output_is_auto = True

        # Queue data: list of dicts with {path, prompt, ...}
        self._queue: list[dict[str, Any]] = []
        self._current_queue_idx: int = -1  # which queue item is selected for editing

        self.background_edit = QLineEdit()
        self.box_edit = QLineEdit()
        self.box_edit.setPlaceholderText("x1,y1,x2,y2 — hoặc kéo chuột trên preview")

        self.frame_slider = NoScrollSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setMinimum(0)
        self.frame_slider.setMaximum(0)
        self.frame_spin = NoScrollSpinBox()
        self.frame_spin.setMinimum(0)

        self.sam2_combo = NoScrollComboBox()
        for key, meta in SAM2_VARIANTS.items():
            self.sam2_combo.addItem(f"{key} — {meta['label']}", key)
        self.sam2_combo.setCurrentIndex(list(SAM2_VARIANTS).index(DEFAULT_SAM2_VARIANT))

        self.export_combo = NoScrollComboBox()
        for key, label in OBJECT_EXPORT_MODES.items():
            self.export_combo.addItem(label, key)
        self.export_combo.setCurrentIndex(list(OBJECT_EXPORT_MODES).index(DEFAULT_EXPORT_MODE))
        self.export_combo.currentIndexChanged.connect(self._on_export_changed)

        self.dilate_spin = NoScrollSpinBox()
        self.dilate_spin.setRange(0, 64)
        self.dilate_spin.setValue(DEFAULT_MASK_DILATE)
        self.feather_spin = NoScrollSpinBox()
        self.feather_spin.setRange(0, 51)
        self.feather_spin.setValue(DEFAULT_MASK_FEATHER)
        self.path_label = QLabel("Video: -")
        self.path_label.setWordWrap(True)
        self.output_path_label = QLabel(f"Thu muc xuat: {OUTPUT_DIR}")
        self.output_path_label.setWordWrap(True)
        self.cache_label = QLabel("Cache tam se tu xoa sau khi xuat xong.")
        self.cache_label.setWordWrap(True)
        self.fixed_chk = QCheckBox("Vật thể cố định / camera tĩnh")
        self.keep_workdir_chk = QCheckBox("Giữ thư mục làm việc (debug)")

        self.mode_box_radio = QRadioButton("Box (AI tự mask)")
        self.mode_brush_radio = QRadioButton("Tô vùng (chủ động)")
        self.mode_box_radio.setChecked(True)
        self.mode_group = QButtonGroup(self)
        self.mode_group.addButton(self.mode_box_radio)
        self.mode_group.addButton(self.mode_brush_radio)

        self.brush_size_spin = NoScrollSpinBox()
        self.brush_size_spin.setRange(3, 120)
        self.brush_size_spin.setValue(20)
        self.brush_size_spin.setSuffix(" px")
        self.eraser_chk = QCheckBox("Tẩy")
        self.clear_paint_btn = QPushButton("Đặt lại mask")
        self.clear_paint_btn.setToolTip("Xóa chỉnh sửa tay, quay về mask preview gốc (nếu có)")
        self.open_brush_dialog_btn = QPushButton("Mở cửa sổ vẽ mask 🖌️")
        self.open_brush_dialog_btn.setStyleSheet("font-weight: bold; background-color: #007acc; color: white;")
        self.open_brush_dialog_btn.setToolTip("Mở cửa sổ vẽ mask riêng biệt với độ phân giải cao nhất và cọ vẽ mượt mà")

        self.zoom_out_btn = QPushButton("−")
        self.zoom_out_btn.setFixedWidth(36)
        self.zoom_in_btn = QPushButton("+")
        self.zoom_in_btn.setFixedWidth(36)
        self.zoom_fit_btn = QPushButton("Vừa khung")
        self.zoom_label = QLabel("100%")
        self.zoom_label.setMinimumWidth(44)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.preview = FramePreview()
        self.preview.box_drawn.connect(self._on_box_drawn)
        self.preview.zoom_changed.connect(self._on_zoom_changed)
        self.mode_box_radio.toggled.connect(self._on_selection_mode_changed)
        self.brush_size_spin.valueChanged.connect(self.preview.set_brush_radius)
        self.eraser_chk.toggled.connect(self.preview.set_eraser)
        self.clear_paint_btn.clicked.connect(self.preview.clear_manual_mask)
        self.zoom_out_btn.clicked.connect(self.preview.zoom_out)
        self.zoom_in_btn.clicked.connect(self.preview.zoom_in)
        self.zoom_fit_btn.clicked.connect(self.preview.reset_zoom_fit)
        self.open_brush_dialog_btn.clicked.connect(self._open_brush_mask_dialog)
        self.preview.set_brush_radius(self.brush_size_spin.value())

        # Queue table
        from PySide6.QtWidgets import QTableWidget, QTableWidgetItem, QHeaderView
        self.queue_table = QTableWidget(0, 3)
        self.queue_table.setHorizontalHeaderLabels(["Video", "Prompt", "Trạng thái"])
        self.queue_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.queue_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.queue_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.queue_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.queue_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.queue_table.setMinimumHeight(100)
        self.queue_table.itemSelectionChanged.connect(self._on_queue_selection_changed)

        # Queue buttons
        self.add_queue_btn = QPushButton("➕ Thêm video")
        self.add_queue_btn.clicked.connect(self._add_videos_to_queue)
        self.remove_queue_btn = QPushButton("➖ Xóa chọn")
        self.remove_queue_btn.clicked.connect(self._remove_selected_from_queue)
        self.clear_queue_btn = QPushButton("🗑️ Xóa tất cả")
        self.clear_queue_btn.clicked.connect(self._clear_queue)

        # Action buttons
        self.preview_btn = QPushButton("👁️ Xem trước mask")
        self.save_prompt_btn = QPushButton("💾 Lưu prompt video này")
        self.save_prompt_btn.setToolTip("Lưu box/mask cho video đang chọn trong hàng chờ")
        self.save_prompt_btn.clicked.connect(self._save_current_prompt)
        self.remove_btn = QPushButton("🚀 Xóa nền tất cả (hàng chờ)")
        self.remove_btn.setToolTip("Xử lý lần lượt tất cả video trong hàng chờ")
        self.cancel_btn = QPushButton("⛔ Hủy")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_queue)
        self.preview_btn.clicked.connect(self._preview_mask)
        self.remove_btn.clicked.connect(self._remove_object_queue)
        self.advanced_btn = QPushButton("Tuy chon nang cao")
        self.advanced_btn.setCheckable(True)

        self._build_ui()
        self._sync_frame_controls()
        self._on_export_changed()
        self._update_selection_ui()

    def _build_ui(self) -> None:
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(4, 4, 12, 12)
        layout.setSpacing(10)

        intro = QLabel(
            "Thêm video → chọn video → vẽ box/mask → lưu prompt → xử lý tất cả. "
            "Xanh = giữ, đỏ = xóa. Ctrl + lăn chuột: zoom; giữ chuột giữa: kéo view."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color:#444;")
        layout.addWidget(intro)
        layout.addWidget(self.path_label)
        layout.addWidget(self.output_path_label)
        layout.addWidget(self.cache_label)

        # --- Queue section ---
        queue_box = QGroupBox("Hàng chờ video")
        queue_layout = QVBoxLayout(queue_box)
        q_btn_row = QHBoxLayout()
        q_btn_row.addWidget(self.add_queue_btn)
        q_btn_row.addWidget(self.remove_queue_btn)
        q_btn_row.addWidget(self.clear_queue_btn)
        q_btn_row.addStretch(1)
        queue_layout.addLayout(q_btn_row)
        queue_layout.addWidget(self.queue_table)
        layout.addWidget(queue_box)

        # --- Prompt editing for selected video ---
        prompt_box = QGroupBox("Chỉnh sửa prompt cho video đang chọn")
        prompt_layout = QVBoxLayout(prompt_box)

        frame_row = QHBoxLayout()
        frame_row.addWidget(QLabel("Frame gợi ý:"))
        frame_row.addWidget(self.frame_slider, stretch=1)
        frame_row.addWidget(self.frame_spin)
        self.frame_slider.valueChanged.connect(self.frame_spin.setValue)
        self.frame_spin.valueChanged.connect(self.frame_slider.setValue)
        self.frame_spin.valueChanged.connect(self._load_prompt_frame)
        prompt_layout.addLayout(frame_row)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Cách chọn:"))
        mode_row.addWidget(self.mode_box_radio)
        mode_row.addWidget(self.mode_brush_radio)
        mode_row.addStretch()
        prompt_layout.addLayout(mode_row)

        brush_row = QHBoxLayout()
        brush_row.addWidget(QLabel("Cỡ cọ:"))
        brush_row.addWidget(self.brush_size_spin)
        brush_row.addWidget(self.eraser_chk)
        brush_row.addWidget(self.clear_paint_btn)
        brush_row.addWidget(self.open_brush_dialog_btn)
        brush_row.addStretch()
        self.brush_row_widget = QWidget()
        self.brush_row_widget.setLayout(brush_row)
        prompt_layout.addWidget(self.brush_row_widget)

        zoom_row = QHBoxLayout()
        zoom_row.addWidget(QLabel("Zoom:"))
        zoom_row.addWidget(self.zoom_out_btn)
        zoom_row.addWidget(self.zoom_label)
        zoom_row.addWidget(self.zoom_in_btn)
        zoom_row.addWidget(self.zoom_fit_btn)
        zoom_row.addStretch()
        prompt_layout.addLayout(zoom_row)

        prompt_layout.addWidget(self.preview)
        self.box_label = QLabel("Box (x1,y1,x2,y2):")
        prompt_layout.addWidget(self.box_label)
        prompt_layout.addWidget(self.box_edit)

        save_row = QHBoxLayout()
        save_row.addWidget(self.preview_btn)
        save_row.addWidget(self.save_prompt_btn)
        save_row.addStretch()
        prompt_layout.addLayout(save_row)

        layout.addWidget(prompt_box)

        # --- Options ---
        opt_box = QGroupBox("Tùy chọn chung")
        opt_form = QFormLayout(opt_box)
        opt_form.addRow("Ảnh nền (custom_bg)", self._browse_row(self.background_edit, self._choose_background))
        opt_form.addRow("SAM 2 model", self.sam2_combo)
        opt_form.addRow("Chế độ xuất", self.export_combo)
        opt_form.addRow("Mask dilate (px)", self.dilate_spin)
        opt_form.addRow("Mask feather (px)", self.feather_spin)
        opt_form.addRow("", self.fixed_chk)
        opt_form.addRow("", self.keep_workdir_chk)
        layout.addWidget(opt_box)
        opt_box.setVisible(False)

        simple_opt_box = QGroupBox("Xuat")
        simple_opt_form = QFormLayout(simple_opt_box)
        self.background_row = self._browse_row(self.background_edit, self._choose_background)
        simple_opt_form.addRow("Che do", self.export_combo)
        simple_opt_form.addRow("Anh nen", self.background_row)
        layout.addWidget(simple_opt_box)

        self.advanced_box = QGroupBox("Nang cao")
        adv_form = QFormLayout(self.advanced_box)
        adv_form.addRow("SAM 2", self.sam2_combo)
        adv_form.addRow("Dilate", self.dilate_spin)
        adv_form.addRow("Feather", self.feather_spin)
        adv_form.addRow("", self.fixed_chk)
        adv_form.addRow("", self.keep_workdir_chk)
        self.advanced_box.setVisible(False)
        self.advanced_btn.toggled.connect(self.advanced_box.setVisible)
        layout.addWidget(self.advanced_btn)
        layout.addWidget(self.advanced_box)

        btn_row = QHBoxLayout()
        btn_row.addWidget(self.remove_btn)
        btn_row.addWidget(self.cancel_btn)
        layout.addLayout(btn_row)

        ffmpeg = find_ffmpeg("ffmpeg")
        hint = "FFmpeg: đã có — NVENC + audio" if ffmpeg else "FFmpeg: chưa có — cần để encode MP4 + audio"
        layout.addWidget(QLabel(hint))

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self._scroll = wrap_in_scroll_area(inner)
        outer.addWidget(self._scroll)

    def _browse_row(self, edit: QLineEdit, callback) -> QWidget:
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(edit, stretch=1)
        btn = QPushButton("Chọn")
        btn.clicked.connect(callback)
        h.addWidget(btn)
        return row

    def _default_output_path(self, input_path: Path) -> Path:
        OUTPUT_DIR.mkdir(exist_ok=True)
        mode = self.export_combo.currentData()
        stem = input_path.stem
        if mode == "transparent_webm":
            return OUTPUT_DIR / f"{stem}_obj_no_bg.webm"
        if mode == "transparent_png":
            return OUTPUT_DIR / f"{stem}_obj_frames"
        if mode == "masks_only":
            return OUTPUT_DIR / f"{stem}_masks"
        return OUTPUT_DIR / f"{stem}_obj_no_bg.mp4"

    # ------------------------------------------------------------------
    # Queue management
    # ------------------------------------------------------------------
    def _add_videos_to_queue(self) -> None:
        patterns = " ".join(f"*{e}" for e in sorted(SUPPORTED_INPUT_EXT))
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Chọn video", "", f"Video ({patterns});;Tất cả file (*)"
        )
        from PySide6.QtWidgets import QTableWidgetItem
        for p in paths:
            path = Path(p)
            # Avoid duplicates
            if any(q["input_path"] == path for q in self._queue):
                continue
            self._queue.append({
                "input_path": path,
                "prompt": None,  # will be set when user edits
                "frame_index": 0,
                "box_text": "",
                "manual_mask": None,
            })
            row = self.queue_table.rowCount()
            self.queue_table.insertRow(row)
            self.queue_table.setItem(row, 0, QTableWidgetItem(path.name))
            self.queue_table.setItem(row, 1, QTableWidgetItem("❓ Chưa chọn"))
            self.queue_table.setItem(row, 2, QTableWidgetItem(STATUS_OBJ_WAITING))

        # Auto-select last added
        if self._queue:
            last = self.queue_table.rowCount() - 1
            self.queue_table.selectRow(last)

    def _remove_selected_from_queue(self) -> None:
        rows = sorted(set(idx.row() for idx in self.queue_table.selectedIndexes()), reverse=True)
        for r in rows:
            if 0 <= r < len(self._queue):
                self._queue.pop(r)
                self.queue_table.removeRow(r)
        self._current_queue_idx = -1
        self.preview.clear_preview()
        self._update_path_labels()

    def _clear_queue(self) -> None:
        self._queue.clear()
        self.queue_table.setRowCount(0)
        self._current_queue_idx = -1
        self.preview.clear_preview()
        self._update_path_labels()

    def _on_queue_selection_changed(self) -> None:
        """When user clicks a different video in the queue, load its frame and prompt."""
        rows = set(idx.row() for idx in self.queue_table.selectedIndexes())
        if not rows:
            return
        row = min(rows)
        if row == self._current_queue_idx:
            return

        # Save current prompt before switching
        if 0 <= self._current_queue_idx < len(self._queue):
            self._save_prompt_for_index(self._current_queue_idx)

        self._current_queue_idx = row
        if 0 <= row < len(self._queue):
            item = self._queue[row]
            path = item["input_path"]
            self._update_path_labels()
            self._load_video_meta(path)
            # Restore saved prompt
            self.box_edit.setText(item.get("box_text", ""))
            fi = item.get("frame_index", 0)
            self.frame_spin.setValue(fi)
            if item.get("manual_mask") is not None:
                self.preview.apply_review_mask(item["manual_mask"])

    def _save_prompt_for_index(self, idx: int) -> None:
        """Save the current prompt state to queue item at given index."""
        if idx < 0 or idx >= len(self._queue):
            return
        item = self._queue[idx]
        item["frame_index"] = self.frame_spin.value()
        item["box_text"] = self.box_edit.text().strip()
        mask = self.preview.get_manual_mask()
        if mask is not None:
            item["manual_mask"] = mask.copy()

    def _save_current_prompt(self) -> None:
        """Save button clicked — save prompt for currently selected video."""
        if self._current_queue_idx < 0 or self._current_queue_idx >= len(self._queue):
            QMessageBox.warning(self, "Chưa chọn video", "Chọn video trong hàng chờ trước.")
            return

        self._save_prompt_for_index(self._current_queue_idx)

        # Build and validate prompt
        try:
            prompt = self._read_prompt()
            self._queue[self._current_queue_idx]["prompt"] = prompt
            from PySide6.QtWidgets import QTableWidgetItem
            self.queue_table.setItem(self._current_queue_idx, 1, QTableWidgetItem("✅ Đã chọn"))
            self.log_message.emit(f"Đã lưu prompt cho video: {self._queue[self._current_queue_idx]['input_path'].name}")
        except ValueError as exc:
            QMessageBox.warning(self, "Thiếu thông tin", str(exc))

    # ------------------------------------------------------------------
    # File choosers / UI
    # ------------------------------------------------------------------
    def _choose_background(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn ảnh nền",
            "",
            "Ảnh (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if path:
            self.background_edit.setText(path)

    def _on_export_changed(self, *_args) -> None:
        mode = self.export_combo.currentData()
        self.background_edit.setEnabled(mode == "custom_bg")
        if hasattr(self, "background_row"):
            self.background_row.setVisible(mode == "custom_bg")
        self._update_path_labels()

    def _update_path_labels(self) -> None:
        if not hasattr(self, "path_label"):
            return
        if self._current_queue_idx < 0 or self._current_queue_idx >= len(self._queue):
            self.path_label.setText("Video: -")
            self.output_path_label.setText(f"Thu muc xuat: {OUTPUT_DIR}")
            return
        input_path = self._queue[self._current_queue_idx]["input_path"]
        output_path = self._default_output_path(input_path)
        self.path_label.setText(f"Video: {input_path}")
        self.output_path_label.setText(f"Xuat ra: {output_path}")

    def _load_video_meta(self, path: Path) -> None:
        try:
            info = probe_video(path)
            self.frame_count = max(info.frame_count, 1)
            self.frame_slider.setMaximum(max(0, self.frame_count - 1))
            self.frame_spin.setMaximum(max(0, self.frame_count - 1))
            self._load_prompt_frame(self.frame_spin.value())
        except Exception as exc:
            QMessageBox.warning(self, "Lỗi", str(exc))

    def _on_zoom_changed(self, percent: int) -> None:
        self.zoom_label.setText(f"{percent}%")

    def _read_frame_at(self, index: int):
        if self._current_queue_idx < 0 or self._current_queue_idx >= len(self._queue):
            return None
        input_path = str(self._queue[self._current_queue_idx]["input_path"])
        if not input_path:
            return None
        import cv2
        cap = cv2.VideoCapture(input_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ret, frame = cap.read()
        cap.release()
        return frame if ret else None

    def _load_prompt_frame(self, index: int) -> None:
        if self._current_queue_idx < 0:
            return
        scroll_bar = self._scroll.verticalScrollBar()
        scroll_pos = scroll_bar.value()
        try:
            frame = self._read_frame_at(index)
            if frame is not None:
                self.preview.set_frame(frame)
                scroll_bar.setValue(scroll_pos)
        except Exception as exc:
            self.log_message.emit(f"Lỗi load frame: {exc}")

    def _sync_frame_controls(self) -> None:
        """Prevent signal loops: slider ↔ spin use blockSignals."""
        self.frame_slider.valueChanged.disconnect(self.frame_spin.setValue)
        self.frame_spin.valueChanged.disconnect(self.frame_slider.setValue)
        self.frame_spin.valueChanged.disconnect(self._load_prompt_frame)

        def slider_to_spin(v: int) -> None:
            self.frame_spin.blockSignals(True)
            self.frame_spin.setValue(v)
            self.frame_spin.blockSignals(False)

        def spin_to_slider(v: int) -> None:
            self.frame_slider.blockSignals(True)
            self.frame_slider.setValue(v)
            self.frame_slider.blockSignals(False)

        self.frame_slider.valueChanged.connect(slider_to_spin)
        self.frame_slider.valueChanged.connect(self._load_prompt_frame)
        self.frame_spin.valueChanged.connect(spin_to_slider)
        self.frame_spin.valueChanged.connect(self._load_prompt_frame)

    def _is_brush_mode(self) -> bool:
        return self.mode_brush_radio.isChecked()

    def _on_selection_mode_changed(self, *_args) -> None:
        self._update_selection_ui()
        if self.mode_brush_radio.isChecked():
            self._open_brush_mask_dialog()

    def _update_selection_ui(self) -> None:
        brush_mode = self._is_brush_mode()
        self.preview.set_interaction_mode("brush" if brush_mode else "box")
        self.brush_row_widget.setVisible(brush_mode)
        self.box_label.setVisible(not brush_mode)
        self.box_edit.setVisible(not brush_mode)

    def _open_brush_mask_dialog(self) -> None:
        if self._current_queue_idx < 0:
            QMessageBox.warning(self, "Chưa chọn video", "Thêm video vào hàng chờ và chọn video trước.")
            self.mode_box_radio.setChecked(True)
            return

        frame_idx = self.frame_spin.value()
        frame = self._read_frame_at(frame_idx)
        if frame is None:
            QMessageBox.warning(self, "Lỗi", "Không thể đọc frame từ video.")
            self.mode_box_radio.setChecked(True)
            return

        current_mask = self.preview.get_manual_mask()
        dialog = BrushMaskDialog(self, frame, current_mask)
        dialog.brush_slider.setValue(self.brush_size_spin.value())
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.brush_size_spin.setValue(dialog.brush_slider.value())
            edited_mask = dialog.get_final_mask()
            if edited_mask is not None:
                self.preview.apply_review_mask(edited_mask)
                self.log_message.emit("Đã áp dụng mask vẽ tay từ cửa sổ riêng.")

    def _on_box_drawn(self, x1: int, y1: int, x2: int, y2: int) -> None:
        self.box_edit.setText(f"{x1},{y1},{x2},{y2}")

    def _read_prompt(self) -> ObjectPrompt:
        frame_index = self.frame_spin.value()
        if self._is_brush_mode() or self.preview.has_manual_mask():
            mask = self.preview.get_manual_mask()
            if mask is None:
                if self._is_brush_mode():
                    raise ValueError("Vui lòng tô vùng cần giữ trên preview (giữ chuột trái và kéo).")
                raise ValueError("Chưa có mask — vui lòng xem trước mask hoặc tô vùng cần giữ.")
            return ObjectPrompt(frame_index=frame_index, manual_mask=mask)

        box_text = self.box_edit.text().strip()
        if not box_text:
            drawn = self.preview.get_box_orig()
            if drawn:
                box = drawn
            else:
                raise ValueError("Vui lòng vẽ box hoặc nhập x1,y1,x2,y2.")
        else:
            box = parse_box(box_text)
        return ObjectPrompt(frame_index=frame_index, box=box)

    # ------------------------------------------------------------------
    # Preview (single video)
    # ------------------------------------------------------------------
    def _read_job_for_preview(self) -> dict[str, Any]:
        if self._current_queue_idx < 0 or self._current_queue_idx >= len(self._queue):
            raise ValueError("Chọn video trong hàng chờ trước.")
        item = self._queue[self._current_queue_idx]
        input_path = item["input_path"]
        if not input_path.exists():
            raise ValueError("Video không tồn tại.")

        prompt = self._read_prompt()
        info = probe_video(input_path)
        prompt = prompt.clamp(info.width, info.height)
        prompt.validate(info.width, info.height, max(info.frame_count, 1))

        preview_path = OUTPUT_DIR / f"{input_path.stem}_mask_preview.png"
        preview_path.parent.mkdir(exist_ok=True)

        return {
            "action": "preview",
            "input_path": input_path,
            "output_path": self._default_output_path(input_path),
            "preview_path": preview_path,
            "prompt": prompt,
            "sam2_variant": self.sam2_combo.currentData(),
            "export_mode": self.export_combo.currentData(),
            "background": self.background_edit.text().strip() or None,
            "mask_dilate": self.dilate_spin.value(),
            "mask_feather": self.feather_spin.value(),
            "fixed_object": self.fixed_chk.isChecked(),
            "keep_workdir": self.keep_workdir_chk.isChecked(),
        }

    def _preview_mask(self) -> None:
        if self.worker and self.worker.isRunning():
            return
        try:
            job = self._read_job_for_preview()
        except ValueError as exc:
            QMessageBox.warning(self, "Thiếu thông tin", str(exc))
            return

        self.preview_btn.setEnabled(False)
        self.remove_btn.setEnabled(False)
        self.job_started.emit()

        self.worker = ObjectRemovalWorker(job)
        self.worker.progress_changed.connect(self.progress_changed.emit)
        self.worker.progress_changed.connect(lambda _p, m: self.log_message.emit(m))
        self.worker.finished_ok.connect(lambda r: self._on_preview_done(r))
        self.worker.failed.connect(self._on_error)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.start()

    def _on_preview_done(self, result: str) -> None:
        path = Path(result)
        self.last_preview = path
        scroll_pos = self._scroll.verticalScrollBar().value()
        raw_mask_path = path.with_name(path.stem + "_raw.png")
        frame = self._read_frame_at(self.frame_spin.value())
        if frame is not None:
            self.preview.set_frame(frame)
        if raw_mask_path.exists():
            self.preview.apply_review_mask(raw_mask_path)
        else:
            self.preview.set_preview_image(path)
        self._scroll.verticalScrollBar().setValue(scroll_pos)
        self.log_message.emit(f"Mask preview: {path}")
        QMessageBox.information(
            self,
            "Preview mask",
            f"Đã tạo preview:\n{path}\n\n"
            "Tô thêm/tẩy nếu cần, rồi bấm「💾 Lưu prompt video này」.",
        )

    # ------------------------------------------------------------------
    # Queue processing (all videos)
    # ------------------------------------------------------------------
    def _remove_object_queue(self) -> None:
        if self.queue_worker and self.queue_worker.isRunning():
            return

        if not self._queue:
            QMessageBox.warning(self, "Chưa có video", "Thêm ít nhất 1 video vào hàng chờ.")
            return

        # Save current prompt
        if 0 <= self._current_queue_idx < len(self._queue):
            self._save_prompt_for_index(self._current_queue_idx)

        # Check all have prompts
        missing = []
        for i, item in enumerate(self._queue):
            if item.get("prompt") is None:
                missing.append(i + 1)
        if missing:
            QMessageBox.warning(
                self,
                "Thiếu prompt",
                f"Video {', '.join(str(m) for m in missing)} chưa có prompt.\n"
                "Chọn từng video → vẽ box/mask → bấm「💾 Lưu prompt video này」.",
            )
            return

        export_mode = self.export_combo.currentData()
        background = self.background_edit.text().strip() or None

        if export_mode == "custom_bg" and not background:
            QMessageBox.warning(self, "Thiếu thông tin", "Chế độ custom_bg cần chọn ảnh nền.")
            return

        # Build jobs
        jobs = []
        for item in self._queue:
            input_path = item["input_path"]
            jobs.append({
                "input_path": input_path,
                "output_path": self._default_output_path(input_path),
                "prompt": item["prompt"],
                "sam2_variant": self.sam2_combo.currentData(),
                "export_mode": export_mode,
                "background": background,
                "mask_dilate": self.dilate_spin.value(),
                "mask_feather": self.feather_spin.value(),
                "fixed_object": self.fixed_chk.isChecked(),
                "keep_workdir": self.keep_workdir_chk.isChecked(),
            })

        self._set_queue_running(True)
        self.job_started.emit()

        # Reset statuses
        from PySide6.QtWidgets import QTableWidgetItem
        for i in range(self.queue_table.rowCount()):
            self.queue_table.setItem(i, 2, QTableWidgetItem(STATUS_OBJ_WAITING))

        self.queue_worker = ObjectQueueWorker(jobs)
        self.queue_worker.progress_changed.connect(self._on_queue_progress)
        self.queue_worker.log_changed.connect(lambda m: self.log_message.emit(m))
        self.queue_worker.job_status_changed.connect(self._on_queue_job_status)
        self.queue_worker.job_finished_ok.connect(self._on_queue_job_done)
        self.queue_worker.job_failed.connect(self._on_queue_job_error)
        self.queue_worker.all_done.connect(self._on_queue_all_done)
        self.queue_worker.start()

    def _cancel_queue(self) -> None:
        if self.queue_worker and self.queue_worker.isRunning():
            self.queue_worker.cancel()
            self.log_message.emit("Đang hủy sau khi video hiện tại hoàn thành...")

    def _on_queue_progress(self, job_idx: int, pct: float, msg: str) -> None:
        total = len(self._queue)
        overall = ((job_idx + pct / 100.0) / total) * 100.0
        self.progress_changed.emit(overall, f"[{job_idx + 1}/{total}] {msg}")

    def _on_queue_job_status(self, job_idx: int, status: str) -> None:
        from PySide6.QtWidgets import QTableWidgetItem
        if 0 <= job_idx < self.queue_table.rowCount():
            self.queue_table.setItem(job_idx, 2, QTableWidgetItem(status))

    def _on_queue_job_done(self, job_idx: int, result: str) -> None:
        self.last_output = Path(result)
        self.log_message.emit(f"✅ Video {job_idx + 1} xong: {result}")

    def _on_queue_job_error(self, job_idx: int, message: str) -> None:
        self.log_message.emit(f"❌ Video {job_idx + 1} lỗi: {message}")

    def _on_queue_all_done(self) -> None:
        self._set_queue_running(False)
        self.job_finished.emit()
        self.progress_changed.emit(100.0, "Hoàn thành tất cả!")
        QMessageBox.information(self, "Hoàn thành", "Đã xử lý xong tất cả video trong hàng chờ!")

    def _set_queue_running(self, running: bool) -> None:
        self.preview_btn.setEnabled(not running)
        self.remove_btn.setEnabled(not running)
        self.add_queue_btn.setEnabled(not running)
        self.remove_queue_btn.setEnabled(not running)
        self.clear_queue_btn.setEnabled(not running)
        self.save_prompt_btn.setEnabled(not running)
        self.cancel_btn.setEnabled(running)

    def _on_error(self, message: str) -> None:
        self.log_message.emit(f"Lỗi: {message}")
        QMessageBox.critical(self, "Lỗi", message)

    def _on_worker_finished(self) -> None:
        self.preview_btn.setEnabled(True)
        self.remove_btn.setEnabled(True)
        self.job_finished.emit()

    def open_output_folder(self) -> None:
        path = self.last_output or OUTPUT_DIR
        folder = path if path.is_dir() else path.parent
        folder.mkdir(parents=True, exist_ok=True)
        os.startfile(folder)
