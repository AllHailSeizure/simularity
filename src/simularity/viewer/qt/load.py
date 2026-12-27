"""Load mode: open archives, switch instruments, ND visor and pixel inspector."""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtGui import QImage, QMouseEvent, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from simularity.instruments.eye.nd import ND_MAX, ND_MIN
from simularity.launcher import LOG_NAME, read_run_status
from simularity.manifest import (
    FIELDS_ARCHIVE_NAME,
    STATUS_NAME,
    LoadedArchive,
    ManifestError,
    load_archive,
)
from simularity.viewer.inspector import inspect_pixel
from simularity.viewer.qt.display import format_inspection, projection_rgb8
from simularity.viewer.registry import list_views, render_view
from simularity.viewer.sequence import (
    SEQUENCE_LOG_NAME, SEQUENCE_STATUS_NAME, SequenceDirectory, SequencePlayback, live_eye_params,
)

_PLAYBACK_INTERVAL_MS = 42  # Approximately 24 frames per second; display only.
_ND_SLIDER_STEPS = 80
_RENDER_ERRORS = (ManifestError, ValueError, RuntimeError, OSError)


class ImageView(QLabel):
    """Scaled image label that reports integer pixel clicks."""

    pixel_clicked = Signal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("imageView")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(256, 256)
        self.setStyleSheet("background: #111; color: #ddd;")
        self._rgb = None
        self._shape = None
        self.setText("Open a finished .npz archive or a run directory")

    def set_rgb(self, rgb: np.ndarray) -> None:
        buffer = np.ascontiguousarray(rgb, dtype=np.uint8)
        height, width, _ = buffer.shape
        image = QImage(
            buffer.data, width, height, 3 * width, QImage.Format.Format_RGB888
        ).copy()
        self._rgb = buffer
        self._shape = (height, width)
        self.setPixmap(
            QPixmap.fromImage(image).scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
        )

    def clear_image(self, message: str) -> None:
        self._rgb = None
        self._shape = None
        self.setPixmap(QPixmap())
        self.setText(message)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._rgb is not None:
            self.set_rgb(self._rgb)

    def pixel_at(self, pos) -> tuple[int, int] | None:
        if self._shape is None or self.pixmap() is None or self.pixmap().isNull():
            return None
        height, width = self._shape
        pix = self.pixmap()
        x0 = (self.width() - pix.width()) / 2.0
        y0 = (self.height() - pix.height()) / 2.0
        x = pos.x() - x0
        y = pos.y() - y0
        if not (0 <= x < pix.width() and 0 <= y < pix.height()):
            return None
        column = min(width - 1, max(0, int(x * width / pix.width())))
        row = min(height - 1, max(0, int(y * height / pix.height())))
        return column, row

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pixel = self.pixel_at(event.position().toPoint())
            if pixel is not None:
                self.pixel_clicked.emit(*pixel)
        super().mousePressEvent(event)


def _read_text(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


class LoadPanel(QWidget):
    """Open finished archives or browse a detached run directory."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("loadPanel")
        self.archive: LoadedArchive | None = None
        self.current_view_id: str | None = None
        self.current_rgb: np.ndarray | None = None
        self.last_inspection = None
        self.run_directory: Path | None = None
        self.sequence: SequencePlayback | None = None

        self.open_archive_button = QPushButton("Open .npz")
        self.open_archive_button.setObjectName("openArchiveButton")
        self.open_directory_button = QPushButton("Open run / sequence")
        self.open_directory_button.setObjectName("openDirectoryButton")
        self.path_label = QLabel("No archive loaded")
        self.path_label.setObjectName("loadPathLabel")
        self.path_label.setWordWrap(True)

        self.instrument_combo = QComboBox()
        self.instrument_combo.setObjectName("instrumentCombo")
        self.nd_label = QLabel("ND 0")
        self.nd_label.setObjectName("ndLabel")
        self.nd_slider = QSlider(Qt.Orientation.Horizontal)
        self.nd_slider.setObjectName("ndSlider")
        self.nd_slider.setRange(0, _ND_SLIDER_STEPS)
        self.nd_slider.setValue(0)
        self.nd_slider.setTickInterval(10)
        self.nd_slider.setTickPosition(QSlider.TickPosition.TicksBelow)

        self.timeline_slider = QSlider(Qt.Orientation.Horizontal)
        self.timeline_slider.setObjectName("sequenceTimeline")
        self.timeline_slider.setRange(0, 0)
        self.timeline_slider.setEnabled(False)
        self.play_button = QPushButton("Play")
        self.play_button.setObjectName("sequencePlayButton")
        self.play_button.setEnabled(False)
        self.frame_label = QLabel("Single frame")
        self.frame_label.setObjectName("sequenceFrameLabel")
        self.playback_timer = QTimer(self)
        self.playback_timer.setInterval(_PLAYBACK_INTERVAL_MS)

        self.image = ImageView()
        self.inspector = QPlainTextEdit()
        self.inspector.setObjectName("inspectorText")
        self.inspector.setReadOnly(True)
        self.inspector.setPlaceholderText("Click a pixel to inspect its traced ray")
        self.status = QPlainTextEdit()
        self.status.setObjectName("runStatusText")
        self.status.setReadOnly(True)
        self.status.setPlaceholderText("Detached run status")
        self.log = QPlainTextEdit()
        self.log.setObjectName("runLogText")
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Detached run log")

        controls = QHBoxLayout()
        controls.addWidget(self.open_archive_button)
        controls.addWidget(self.open_directory_button)
        controls.addWidget(QLabel("Instrument"))
        controls.addWidget(self.instrument_combo, 1)
        controls.addWidget(QLabel("ND 0-8"))
        controls.addWidget(self.nd_slider, 1)
        controls.addWidget(self.nd_label)

        timeline = QHBoxLayout()
        timeline.addWidget(self.play_button)
        timeline.addWidget(self.timeline_slider, 1)
        timeline.addWidget(self.frame_label)

        side = QWidget()
        side_layout = QVBoxLayout(side)
        side_layout.addWidget(QLabel("Pixel inspector"))
        side_layout.addWidget(self.inspector, 2)
        side_layout.addWidget(QLabel("Run status"))
        side_layout.addWidget(self.status, 1)
        side_layout.addWidget(QLabel("Run log"))
        side_layout.addWidget(self.log, 1)

        splitter = QSplitter()
        splitter.addWidget(self.image)
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addWidget(self.path_label)
        layout.addLayout(timeline)
        layout.addWidget(splitter, 1)

        self.open_archive_button.clicked.connect(self._browse_archive)
        self.open_directory_button.clicked.connect(self._browse_directory)
        self.instrument_combo.currentIndexChanged.connect(self._on_instrument_changed)
        self.nd_slider.valueChanged.connect(self._on_nd_changed)
        self.image.pixel_clicked.connect(self.inspect_at)
        self.timeline_slider.valueChanged.connect(self._on_timeline_changed)
        self.play_button.clicked.connect(self.toggle_playback)
        self.playback_timer.timeout.connect(self._advance_sequence)

    def nd_value(self) -> float:
        return ND_MIN + (ND_MAX - ND_MIN) * (self.nd_slider.value() / _ND_SLIDER_STEPS)

    def set_nd(self, nd: float) -> None:
        value = float(nd)
        if value < ND_MIN or value > ND_MAX:
            raise ValueError("ND must lie between 0 and 8")
        step = int(round((value - ND_MIN) / (ND_MAX - ND_MIN) * _ND_SLIDER_STEPS))
        self.nd_slider.setValue(step)

    def _browse_archive(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open archive", "", "NumPy archive (*.npz)")
        if path:
            self.load_path(path)

    def _browse_directory(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Open run or sequence directory")
        if path:
            self.load_path(path)

    def load_path(self, path: str | Path) -> None:
        target = Path(path)
        self._reset_timeline()
        # The inspector and the rendered view are specific to the old archive.
        # Clear both before any file I/O, even if the new load fails.
        self.archive = None
        self.current_view_id = None
        self.current_rgb = None
        self.last_inspection = None
        self.instrument_combo.clear()
        self.inspector.clear()
        self.image.clear_image("No compatible view")
        self.path_label.setText(str(target))
        self.run_directory = target if target.is_dir() else target.parent
        if target.is_dir() and (target / SEQUENCE_STATUS_NAME).is_file():
            self._open_sequence(target)
            return
        self._refresh_run_browse()
        archive_path = target if target.suffix == ".npz" else target / FIELDS_ARCHIVE_NAME
        if target.is_dir() and not archive_path.is_file():
            self.image.clear_image("Run has no finished fields.npz yet")
            return
        try:
            loaded = load_archive(target)
        except (ManifestError, OSError, ValueError, BadZipFile, EOFError) as exc:
            self.image.clear_image(str(exc))
            self.path_label.setText(str(exc))
            return
        self.archive = loaded
        self.path_label.setText(str(loaded.path))
        self._populate_instruments()
        self._show_initial_view()

    def _stop_playback(self) -> None:
        self.playback_timer.stop()
        self.play_button.setText("Play")

    def _reset_timeline(self) -> None:
        self._stop_playback()
        self.sequence = None
        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setRange(0, 0)
        self.timeline_slider.setValue(0)
        self.timeline_slider.blockSignals(False)
        self.timeline_slider.setEnabled(False)
        self.play_button.setEnabled(False)
        self.frame_label.setText("Single frame")

    def _open_sequence(self, directory: Path) -> None:
        self.status.clear()
        self.log.clear()
        try:
            sequence = SequenceDirectory.open(directory)
            self.sequence = SequencePlayback(sequence)
            self.status.setPlainText(json.dumps(sequence.status, indent=2))
            try:
                log_text = _read_text(directory / SEQUENCE_LOG_NAME)
            except OSError as exc:
                self.log.setPlainText(str(exc))
            else:
                self.log.setPlainText(log_text or "No sequence.log in this directory")
            count = len(sequence.frames)
            if not count:
                self.frame_label.setText(f"0 / {sequence.status['n_frames']} completed")
                self.image.clear_image("Sequence has no completed frames yet")
                return
            self.archive = self.sequence.seek(0)
        except (OSError, ValueError, RuntimeError) as exc:
            self._reset_timeline()
            self.archive = None
            self.image.clear_image(str(exc))
            self.path_label.setText(str(exc))
            return
        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setRange(0, count - 1)
        self.timeline_slider.setValue(0)
        self.timeline_slider.blockSignals(False)
        self.timeline_slider.setEnabled(count > 1)
        self.play_button.setEnabled(count > 1)
        self._update_sequence_label()
        self._populate_instruments()
        self._show_initial_view()

    def _update_sequence_label(self) -> None:
        sequence = self.sequence
        if sequence is None:
            return
        self.frame_label.setText(
            f"Frame {sequence.frame_index + 1} / {sequence.sequence.status['n_frames']} "
            f"({len(sequence.sequence.frames)} ready)"
        )
        self.path_label.setText(str(self.archive.path))

    def _on_timeline_changed(self, position: int) -> None:
        if self.sequence is None or not self.sequence.sequence.frames:
            return
        self.last_inspection = None
        self.inspector.clear()
        self.archive = None
        self.current_rgb = None
        try:
            self.archive = self.sequence.seek(position)
        except (ValueError, OSError, RuntimeError) as exc:
            self._stop_playback()
            self.image.clear_image(str(exc))
            self.path_label.setText(str(exc))
            return
        self._update_sequence_label()
        if not self.refresh_view():
            self._stop_playback()

    def toggle_playback(self) -> None:
        if self.playback_timer.isActive():
            self._stop_playback()
            return
        if self.sequence is None or len(self.sequence.sequence.frames) < 2:
            return
        if self.timeline_slider.value() == self.timeline_slider.maximum():
            self.timeline_slider.setValue(0)
        if self.archive is None or self.current_rgb is None:
            return
        self.play_button.setText("Pause")
        self.playback_timer.start()

    def _advance_sequence(self) -> None:
        if self.sequence is None or self.timeline_slider.value() >= self.timeline_slider.maximum():
            self._stop_playback()
            return
        self.timeline_slider.setValue(self.timeline_slider.value() + 1)
        if self.timeline_slider.value() >= self.timeline_slider.maximum():
            self._stop_playback()

    def _show_initial_view(self) -> None:
        if not self.refresh_view():
            self._fallback_usable_view()

    def _refresh_run_browse(self) -> None:
        directory = self.run_directory
        if directory is None:
            self.status.clear()
            self.log.clear()
            return
        status_path = directory / STATUS_NAME
        if status_path.is_file():
            try:
                payload = read_run_status(directory)
                self.status.setPlainText(json.dumps(payload, indent=2))
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                self.status.setPlainText(str(exc))
        else:
            self.status.setPlainText("No run_status.json in this directory")
        try:
            log_text = _read_text(directory / LOG_NAME)
        except OSError as exc:
            self.log.setPlainText(str(exc))
        else:
            self.log.setPlainText(log_text if log_text else "No run.log in this directory")

    def _view_infos(self):
        if self.sequence is not None:
            return self.sequence.sequence.views
        return () if self.archive is None else list_views(self.archive)

    def _populate_instruments(self) -> None:
        self.instrument_combo.blockSignals(True)
        self.instrument_combo.clear()
        first_compatible = None
        if self.archive is not None:
            for info in self._view_infos():
                label = info.title if info.compatible else f"{info.title} (unavailable)"
                self.instrument_combo.addItem(label, info.view_id)
                index = self.instrument_combo.count() - 1
                self.instrument_combo.model().item(index).setEnabled(info.compatible)
                if info.compatible and first_compatible is None:
                    first_compatible = index
                if not info.compatible:
                    self.instrument_combo.setItemData(
                        index, info.reason or "incompatible", Qt.ItemDataRole.ToolTipRole
                    )
        if first_compatible is not None:
            self.instrument_combo.setCurrentIndex(first_compatible)
            self.current_view_id = self.instrument_combo.currentData()
        self.instrument_combo.blockSignals(False)

    def set_instrument(self, view_id: str) -> None:
        index = self.instrument_combo.findData(view_id)
        if index < 0:
            raise ValueError(f"unknown view: {view_id}")
        self.instrument_combo.blockSignals(True)
        self.instrument_combo.setCurrentIndex(index)
        self.instrument_combo.blockSignals(False)
        self.current_view_id = view_id
        self.refresh_view()

    def _on_instrument_changed(self, _index: int) -> None:
        view_id = self.instrument_combo.currentData()
        if view_id:
            self.current_view_id = view_id
            self.refresh_view()

    def _on_nd_changed(self, _value: int) -> None:
        self.nd_label.setText(f"ND {self.nd_value():g}")
        self.refresh_view()

    def refresh_view(self) -> bool:
        if self.archive is None or not self.current_view_id:
            return False
        try:
            if self.sequence is not None:
                rgb = self.sequence.render(self.current_view_id, nd=self.nd_value())
            else:
                params = {"nd": self.nd_value()}
                if self.current_view_id == "human_eye":
                    params.update(live_eye_params(self.archive))
                result = render_view(self.current_view_id, self.archive, **params)
                rgb = projection_rgb8(result)
        except _RENDER_ERRORS as exc:
            self.current_rgb = None
            self.image.clear_image(str(exc))
            return False
        self.current_rgb = rgb
        self.image.set_rgb(rgb)
        return True

    def _fallback_usable_view(self) -> None:
        """Keep the window open by selecting a diagnostic that actually renders."""
        if self.archive is None:
            return
        failed = self.current_view_id
        message = self.image.text()
        for info in self._view_infos():
            if not info.compatible or info.view_id == failed:
                continue
            index = self.instrument_combo.findData(info.view_id)
            if index < 0:
                continue
            self.instrument_combo.blockSignals(True)
            self.instrument_combo.setCurrentIndex(index)
            self.instrument_combo.blockSignals(False)
            self.current_view_id = info.view_id
            if self.refresh_view():
                return
        if failed:
            index = self.instrument_combo.findData(failed)
            if index >= 0:
                self.instrument_combo.blockSignals(True)
                self.instrument_combo.setCurrentIndex(index)
                self.instrument_combo.blockSignals(False)
                self.current_view_id = failed
            if message:
                self.image.clear_image(message)

    def inspect_at(self, column: int, row: int) -> None:
        if self.archive is None:
            return
        try:
            inspection = inspect_pixel(self.archive, (int(column), int(row)))
        except (ManifestError, ValueError, RuntimeError) as exc:
            self.last_inspection = None
            self.inspector.setPlainText(str(exc))
            return
        self.last_inspection = inspection
        self.inspector.setPlainText(format_inspection(inspection))
