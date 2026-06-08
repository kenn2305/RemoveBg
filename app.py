#!/usr/bin/env python3
"""Desktop Qt app for the video background remover — with batch queue."""

from __future__ import annotations

import os
import sys

# PyInstaller noconsole redirects stdout/stderr to None, causing crash in tqdm/urllib/torch
if sys.stdout is None:
    try:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    except Exception:
        class DummyStream:
            def write(self, *a, **k): pass
            def flush(self, *a, **k): pass
            def reconfigure(self, *a, **k): pass
            def isatty(self): return False
        sys.stdout = DummyStream()

if sys.stderr is None:
    try:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    except Exception:
        class DummyStream:
            def write(self, *a, **k): pass
            def flush(self, *a, **k): pass
            def reconfigure(self, *a, **k): pass
            def isatty(self): return False
        sys.stderr = DummyStream()

from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QPlainTextEdit,
    QSizePolicy,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.config import DEFAULT_MODEL, DEFAULT_QUALITY, OUTPUT_DIR, OUTPUT_MODES, QUALITY_PRESETS, SUPPORTED_INPUT_EXT
from src.ffmpeg import find_ffmpeg
from src.model import get_device
from src.object_removal_ui import ObjectRemovalTab
from src.processor import VideoBackgroundRemover
from src.ui_scroll import wrap_in_scroll_area


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


MODE_LABELS = {
    "transparent_webm": "WebM trong suốt (alpha)",
    "transparent_png": "PNG sequence RGBA",
    "green_screen": "MP4 nền xanh chroma key",
    "custom_bg": "MP4 với ảnh nền tùy chọn",
}


# ======================================================================
# Queue item status
# ======================================================================
STATUS_WAITING = "⏳ Chờ"
STATUS_PROCESSING = "⚙️ Đang xử lý..."
STATUS_DONE = "✅ Xong"
STATUS_ERROR = "❌ Lỗi"


# ======================================================================
# Queue Worker — processes multiple videos sequentially, single model load
# ======================================================================
class QueueWorker(QThread):
    """Process a list of jobs one by one. Model is loaded ONCE."""

    # (job_index, percent, message)
    progress_changed = Signal(int, float, str)
    log_changed = Signal(str)
    # (job_index, status_text)
    job_status_changed = Signal(int, str)
    # (job_index, output_path)
    job_finished_ok = Signal(int, str)
    # (job_index, error_message)
    job_failed = Signal(int, str)
    # all done
    all_done = Signal()

    def __init__(self, jobs: list[dict[str, Any]]) -> None:
        super().__init__()
        self.jobs = jobs
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        model_name = str(self.jobs[0]["model"]) if self.jobs else "mobilenetv3"

        # Load model ONCE
        self.log_changed.emit(f"Đang tải model {model_name}...")
        try:
            remover = VideoBackgroundRemover(model_variant=model_name)
        except Exception as exc:
            for i in range(len(self.jobs)):
                self.job_failed.emit(i, f"Lỗi tải model: {exc}")
            self.all_done.emit()
            return

        self.log_changed.emit(f"Model {model_name} sẵn sàng. Bắt đầu hàng chờ ({len(self.jobs)} video)...")

        for idx, job in enumerate(self.jobs):
            if self._cancel:
                for remaining in range(idx, len(self.jobs)):
                    self.job_status_changed.emit(remaining, "⛔ Đã hủy")
                break

            self.job_status_changed.emit(idx, STATUS_PROCESSING)
            self.log_changed.emit(f"\n--- Video {idx + 1}/{len(self.jobs)}: {job['input_path'].name} ---")

            def on_progress(pct: float, msg: str, _idx=idx) -> None:
                self.progress_changed.emit(_idx, max(0.0, min(100.0, pct * 100.0)), msg)

            try:
                remover.reset_state()
                result = remover.process(
                    job["input_path"],
                    job["output_path"],
                    output_mode=str(job["mode"]),
                    background_image=job["background"],
                    downsample_ratio=job["downsample"],
                    quality=str(job["quality"]),
                    progress_callback=on_progress,
                )
                self.job_finished_ok.emit(idx, str(result))
                self.job_status_changed.emit(idx, STATUS_DONE)
            except Exception as exc:
                self.job_failed.emit(idx, str(exc))
                self.job_status_changed.emit(idx, STATUS_ERROR)

        self.all_done.emit()


# ======================================================================
# Background Remover Tab (with Queue)
# ======================================================================
class BackgroundRemoverTab(QWidget):
    def __init__(self, parent_window: "MainWindow") -> None:
        super().__init__()
        self._window = parent_window
        self.worker: QueueWorker | None = None
        self.last_output: Path | None = None
        self._ffmpeg_cache: str | None = "__unset__"  # lazy cache

        # Queue data: list of Path
        self._queue: list[Path] = []

        # --- Widgets ---
        self.background_edit = QLineEdit()
        self.downsample_edit = QLineEdit()

        self.model_combo = QComboBox()
        self.model_combo.addItems(("mobilenetv3", "resnet50"))
        self.model_combo.setCurrentText(DEFAULT_MODEL)

        self.quality_combo = QComboBox()
        self.quality_combo.addItems(tuple(QUALITY_PRESETS.keys()))
        self.quality_combo.setCurrentText(DEFAULT_QUALITY)

        self.mode_combo = QComboBox()
        bg_modes = [k for k in OUTPUT_MODES if k != "remove_object"]
        self.mode_combo.addItems(bg_modes)
        self.mode_combo.setCurrentText("green_screen")
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)

        self.mode_hint = QLabel()
        self.ffmpeg_hint = QLabel()

        # Queue table
        self.queue_table = QTableWidget(0, 3)
        self.queue_table.setHorizontalHeaderLabels(["Video", "Trạng thái", "Output"])
        self.queue_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.queue_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.queue_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.queue_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.queue_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.queue_table.setMinimumHeight(120)

        # Buttons
        self.add_btn = QPushButton("➕ Thêm video")
        self.add_btn.clicked.connect(self._add_videos)
        self.remove_btn = QPushButton("➖ Xóa chọn")
        self.remove_btn.clicked.connect(self._remove_selected)
        self.clear_btn = QPushButton("🗑️ Xóa tất cả")
        self.clear_btn.clicked.connect(self._clear_queue)

        self.start_btn = QPushButton("🚀 Bắt đầu xử lý")
        self.start_btn.clicked.connect(self._start)
        self.cancel_btn = QPushButton("⛔ Hủy")
        self.cancel_btn.clicked.connect(self._cancel)
        self.cancel_btn.setEnabled(False)
        self.open_btn = QPushButton("📂 Mở thư mục kết quả")
        self.open_btn.clicked.connect(self._open_output_folder)

        self._build_ui()
        self._on_mode_changed(self.mode_combo.currentText())

    def _build_ui(self) -> None:
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(4, 4, 12, 12)
        layout.setSpacing(10)

        subtitle = QLabel("Xóa nền người bằng RVM — hỗ trợ hàng chờ nhiều video.")
        subtitle.setStyleSheet("color: #444;")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        # --- Queue section ---
        queue_box = QGroupBox("Hàng chờ video")
        queue_layout = QVBoxLayout(queue_box)

        btn_row = QHBoxLayout()
        btn_row.addWidget(self.add_btn)
        btn_row.addWidget(self.remove_btn)
        btn_row.addWidget(self.clear_btn)
        btn_row.addStretch(1)
        queue_layout.addLayout(btn_row)

        queue_layout.addWidget(self.queue_table)
        layout.addWidget(queue_box)

        # --- Options ---
        file_box = QGroupBox("Tùy chọn chung (áp dụng cho tất cả video)")
        file_form = QFormLayout(file_box)
        file_form.addRow("Ảnh nền (custom_bg)", self._browse_row(self.background_edit, self._choose_background))
        file_form.addRow("Model AI", self.model_combo)
        file_form.addRow("Chất lượng", self.quality_combo)
        file_form.addRow("Chế độ xuất", self.mode_combo)
        file_form.addRow("", self.mode_hint)
        file_form.addRow("FFmpeg", self.ffmpeg_hint)
        self.downsample_edit.setPlaceholderText("Để trống để tự động, ví dụ 0.75")
        file_form.addRow("Downsample", self.downsample_edit)
        layout.addWidget(file_box)

        # --- Action buttons ---
        button_row = QHBoxLayout()
        button_row.addWidget(self.start_btn)
        button_row.addWidget(self.cancel_btn)
        button_row.addWidget(self.open_btn)
        button_row.addStretch(1)
        layout.addLayout(button_row)
        layout.addStretch(1)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(wrap_in_scroll_area(inner))

    def _browse_row(self, edit: QLineEdit, callback) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit, stretch=1)
        button = QPushButton("Chọn")
        button.clicked.connect(callback)
        layout.addWidget(button)
        return row

    # ------------------------------------------------------------------
    # Queue management
    # ------------------------------------------------------------------
    def _add_videos(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_INPUT_EXT))
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Chọn video đầu vào", "", f"Video ({patterns});;Tất cả file (*)"
        )
        for p in paths:
            path = Path(p)
            if path not in self._queue:
                self._queue.append(path)
                row = self.queue_table.rowCount()
                self.queue_table.insertRow(row)
                self.queue_table.setItem(row, 0, QTableWidgetItem(path.name))
                self.queue_table.setItem(row, 1, QTableWidgetItem(STATUS_WAITING))
                out = self._default_output_path(path)
                self.queue_table.setItem(row, 2, QTableWidgetItem(str(out)))

    def _remove_selected(self) -> None:
        rows = sorted(set(idx.row() for idx in self.queue_table.selectedIndexes()), reverse=True)
        for r in rows:
            if 0 <= r < len(self._queue):
                self._queue.pop(r)
                self.queue_table.removeRow(r)

    def _clear_queue(self) -> None:
        self._queue.clear()
        self.queue_table.setRowCount(0)

    def _default_output_path(self, input_path: Path) -> Path:
        OUTPUT_DIR.mkdir(exist_ok=True)
        mode = self.mode_combo.currentText()
        suffix = ".webm" if mode == "transparent_webm" else ("" if mode == "transparent_png" else ".mp4")
        return OUTPUT_DIR / f"{input_path.stem}_no_bg{suffix}"

    # ------------------------------------------------------------------
    # File choosers
    # ------------------------------------------------------------------
    def _choose_background(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn ảnh nền",
            "",
            "Ảnh (*.png *.jpg *.jpeg *.webp *.bmp);;Tất cả file (*)",
        )
        if path:
            self.background_edit.setText(path)

    def _on_mode_changed(self, mode: str) -> None:
        self.mode_hint.setText(MODE_LABELS.get(mode, mode))
        self.background_edit.setEnabled(mode == "custom_bg")
        # Cache FFmpeg lookup
        if self._ffmpeg_cache == "__unset__":
            self._ffmpeg_cache = find_ffmpeg("ffmpeg")
        if self._ffmpeg_cache:
            self.ffmpeg_hint.setText("Đã có — hỗ trợ WebM alpha, NVENC, và ghép audio gốc.")
        else:
            self.ffmpeg_hint.setText("Chưa có — WebM alpha/audio gốc cần cài FFmpeg.")
        # Update output paths in queue table
        for i, p in enumerate(self._queue):
            out = self._default_output_path(p)
            self.queue_table.setItem(i, 2, QTableWidgetItem(str(out)))

    # ------------------------------------------------------------------
    # Start / Cancel
    # ------------------------------------------------------------------
    def _start(self) -> None:
        if self.worker and self.worker.isRunning():
            return

        if not self._queue:
            QMessageBox.warning(self, "Chưa có video", "Vui lòng thêm ít nhất 1 video vào hàng chờ.")
            return

        try:
            jobs = self._build_jobs()
        except ValueError as exc:
            QMessageBox.warning(self, "Thiếu thông tin", str(exc))
            return

        self._set_running(True)
        self._window.reset_progress(f"Bắt đầu xử lý {len(jobs)} video...")

        # Reset statuses
        for i in range(self.queue_table.rowCount()):
            self.queue_table.setItem(i, 1, QTableWidgetItem(STATUS_WAITING))

        self.worker = QueueWorker(jobs)
        self.worker.progress_changed.connect(self._on_progress)
        self.worker.log_changed.connect(self._append_log)
        self.worker.job_status_changed.connect(self._on_job_status)
        self.worker.job_finished_ok.connect(self._on_job_done)
        self.worker.job_failed.connect(self._on_job_error)
        self.worker.all_done.connect(self._on_all_done)
        self.worker.start()

    def _cancel(self) -> None:
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self._append_log("Đang hủy sau khi video hiện tại hoàn thành...")

    def _build_jobs(self) -> list[dict[str, Any]]:
        mode = self.mode_combo.currentText()
        background = self.background_edit.text().strip() or None

        if mode == "custom_bg" and not background:
            raise ValueError("Chế độ ảnh nền tùy chọn cần chọn ảnh nền.")
        if mode == "transparent_webm" and find_ffmpeg("ffmpeg") is None:
            raise ValueError("Chế độ WebM trong suốt cần FFmpeg.")

        downsample_text = self.downsample_edit.text().strip()
        downsample = None
        if downsample_text:
            try:
                downsample = float(downsample_text)
            except ValueError as exc:
                raise ValueError("Downsample phải là số, ví dụ 0.75.") from exc
            if downsample <= 0 or downsample > 1:
                raise ValueError("Downsample phải nằm trong khoảng 0-1.")

        jobs = []
        for i, input_path in enumerate(self._queue):
            if not input_path.exists():
                raise ValueError(f"Video không tồn tại: {input_path}")
            output_path = self._default_output_path(input_path)
            jobs.append({
                "input_path": input_path,
                "output_path": output_path,
                "mode": mode,
                "background": background,
                "model": self.model_combo.currentText(),
                "quality": self.quality_combo.currentText(),
                "downsample": downsample,
            })
        return jobs

    # ------------------------------------------------------------------
    # Signals from worker
    # ------------------------------------------------------------------
    def _on_progress(self, job_idx: int, pct: float, msg: str) -> None:
        total = len(self._queue)
        overall = ((job_idx + pct / 100.0) / total) * 100.0
        self._window.set_progress(overall, f"[{job_idx + 1}/{total}] {msg}")

    def _on_job_status(self, job_idx: int, status: str) -> None:
        if 0 <= job_idx < self.queue_table.rowCount():
            self.queue_table.setItem(job_idx, 1, QTableWidgetItem(status))

    def _on_job_done(self, job_idx: int, result: str) -> None:
        self.last_output = Path(result)
        self._append_log(f"✅ Video {job_idx + 1} xong: {result}")

    def _on_job_error(self, job_idx: int, message: str) -> None:
        self._append_log(f"❌ Video {job_idx + 1} lỗi: {message}")

    def _on_all_done(self) -> None:
        self._set_running(False)
        self._window.set_progress(100, "Hoàn thành tất cả!")
        QMessageBox.information(self, "Hoàn thành", "Đã xử lý xong tất cả video trong hàng chờ!")

    def _set_running(self, running: bool) -> None:
        self.start_btn.setEnabled(not running)
        self.add_btn.setEnabled(not running)
        self.remove_btn.setEnabled(not running)
        self.clear_btn.setEnabled(not running)
        self.cancel_btn.setEnabled(running)
        self._window.set_busy(running)

    def _append_log(self, text: str) -> None:
        self._window.append_log(text)

    def _open_output_folder(self) -> None:
        path = self.last_output or OUTPUT_DIR
        folder = path if path.is_dir() else path.parent
        folder.mkdir(parents=True, exist_ok=True)
        os.startfile(folder)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Tool Video — Xóa Nền & Xóa Vật Thể")
        self.resize(960, 750)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(80)
        self.log.setMaximumHeight(160)
        self.status_label = QLabel(f"Sẵn sàng — thiết bị: {get_device()}")
        self.status_label.setWordWrap(True)

        self.bg_tab = BackgroundRemoverTab(self)
        self.object_tab = ObjectRemovalTab()

        self.tabs = QTabWidget()
        self.tabs.addTab(self.bg_tab, "Xóa nền (RVM)")
        self.tabs.addTab(self.object_tab, "Xóa nền quanh vật thể (SAM 2)")

        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)

        title = QLabel("Tool Video AI")
        title.setStyleSheet("font-size: 22px; font-weight: 700;")
        layout.addWidget(title)
        self.tabs.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.tabs, stretch=1)

        status_box = QGroupBox("Tiến trình chung")
        status_layout = QVBoxLayout(status_box)
        status_layout.addWidget(self.progress)
        status_layout.addWidget(self.log)
        layout.addWidget(status_box)
        layout.addWidget(self.status_label)

        self.setCentralWidget(root)

        self.object_tab.log_message.connect(self.append_log)
        self.object_tab.progress_changed.connect(self._on_object_progress)
        self.object_tab.job_started.connect(lambda: self.set_busy(True))
        self.object_tab.job_finished.connect(lambda: self.set_busy(False))

        open_btn = QPushButton("Mở thư mục kết quả")
        open_btn.clicked.connect(self._open_output_folder)
        layout.addWidget(open_btn)

    def append_log(self, text: str) -> None:
        self.log.appendPlainText(text)
        bar = self.log.verticalScrollBar()
        bar.setValue(bar.maximum())

    def reset_progress(self, msg: str) -> None:
        self.progress.setValue(0)
        self.status_label.setText(msg)
        self.log.clear()
        self.append_log(msg)

    def _on_object_progress(self, pct: float, msg: str) -> None:
        self.set_progress(pct, msg)

    def set_progress(self, pct: float, msg: str) -> None:
        self.progress.setValue(int(round(pct)))
        self.status_label.setText(msg)
        self.append_log(msg)

    def set_busy(self, busy: bool) -> None:
        try:
            self.bg_tab.start_btn.setEnabled(not busy)
            self.object_tab.preview_btn.setEnabled(not busy)
            self.object_tab.remove_btn.setEnabled(not busy)
        except (AttributeError, RuntimeError):
            pass  # Widget may be deleted or restructured

    def _open_output_folder(self) -> None:
        idx = self.tabs.currentIndex()
        if idx == 1:
            self.object_tab.open_output_folder()
        else:
            self.bg_tab._open_output_folder()


def main() -> int:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
