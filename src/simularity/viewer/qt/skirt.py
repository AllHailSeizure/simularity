"""Design an independent SKIRT experiment, then view native spectral output."""

from pathlib import Path

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QFormLayout, QScrollArea, QVBoxLayout, QHBoxLayout, QLineEdit,
    QLabel, QPushButton, QFileDialog, QSlider,
)

from simularity.experiments.grite import json_bytes
from simularity.experiments.skirt import (
    FIELDS, SKIRT_REVISION, export_experiment, make_draft, read_draft
)
from simularity.experiments.skirt_products import import_cube, BUNIT, SED_UNIT
from simularity.viewer.display import projection_rgb8
from simularity.viewer.qt.load import ImageView


class SkirtPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("skirtExperimentPanel")
        self.cube = None
        self.edits = {}
        root = QHBoxLayout(self)
        design = QVBoxLayout()
        root.addLayout(design, 1)
        title = QLabel(f"SKIRT 9 / {SKIRT_REVISION[:7]} | Core resources 8\n"
                       "Optical/near-IR stellar disk + dust extinction. "
                       "No thermal dust re-emission. Design only.")
        title.setWordWrap(True)
        design.addWidget(title)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        form_widget = QWidget()
        form = QFormLayout(form_widget)
        for field in FIELDS:
            edit = QLineEdit("" if field.default is None else str(field.default))
            edit.setObjectName("skirt_" + field.name)
            if field.default is None:
                edit.setPlaceholderText("required")
            self.edits[field.name] = edit
            form.addRow(f"{field.name} [{field.unit}]", edit)
        scroll.setWidget(form_widget)
        design.addWidget(scroll, 1)
        buttons = QHBoxLayout()
        for text, method in (("Save draft", self._save), ("Open draft", self._open),
                             ("Export .ski bundle", self._export)):
            button = QPushButton(text)
            button.clicked.connect(method)
            buttons.addWidget(button)
        design.addLayout(buttons)
        self.status = QLabel("Choose explicit packet count, simulation grid and spectral image size.")
        self.status.setObjectName("skirtExperimentStatus")
        self.status.setWordWrap(True)
        design.addWidget(self.status)

        observe = QVBoxLayout()
        root.addLayout(observe, 1)
        observe.addWidget(QLabel("Native SKIRT wavelength-density surface brightness"))
        self.image = ImageView()
        self.image.clear_image("Import a total FITS cube")
        observe.addWidget(self.image, 1)
        self.wavelength = QSlider(Qt.Orientation.Horizontal)
        self.wavelength.setRange(0, 0)
        self.wavelength.valueChanged.connect(self._seek)
        observe.addWidget(self.wavelength)
        self.caption = QLabel("No imported spectral data")
        self.caption.setWordWrap(True)
        observe.addWidget(self.caption)
        buttons = QHBoxLayout()
        for text, method in (("Import FITS / SED", self._import), ("Export plane PNG", self._png)):
            button = QPushButton(text)
            button.clicked.connect(method)
            buttons.addWidget(button)
        observe.addLayout(buttons)

    def _params(self, *, strict):
        result = {}
        for field in FIELDS:
            text = self.edits[field.name].text().strip()
            try:
                value = int(text) if field.integer else float(text)
                json_bytes(value)
            except (OverflowError, ValueError):
                if strict:
                    raise ValueError(f"{field.name}: enter a valid finite number")
                value = text
            result[field.name] = value
        return result

    def save_draft(self, path):
        Path(path).write_bytes(json_bytes(make_draft(self._params(strict=False))))

    def open_draft(self, path):
        draft = read_draft(path)
        for field in FIELDS:
            val = draft["parameters"][field.name]
            self.edits[field.name].setText("" if val is None else str(val))

    def export(self, directory):
        path = export_experiment(self._params(strict=True), directory)
        self.status.setText(f"Exported {path}. Move the folder and run independently: skirt galaxy.ski")
        return path

    def import_result(self, path, *, sed=None, experiment=None):
        cube = import_cube(path, sed=sed, experiment=experiment)
        self.cube = cube
        self.bounds = (0.0, float(cube.surface_brightness.max()))
        self.wavelength.blockSignals(True)
        self.wavelength.setRange(0, len(cube.wavelength_micron) - 1)
        self.wavelength.setValue(0)
        self.wavelength.blockSignals(False)
        self._seek(0)

    def _render(self, i):
        return projection_rgb8(self.cube.project(i), bounds=self.bounds)

    def _seek(self, i):
        if self.cube is None:
            return
        self.image.set_rgb(self._render(i))
        c = self.cube
        text = (f"λ = {c.wavelength_micron[i]:.6g} micron | shared grayscale range [0, "
                f"{self.bounds[1]:.4g}] {BUNIT}\n"
                f"Aperture: {c.aperture_flux_density[i]:.6g} {SED_UNIT}")
        if c.total_flux_density is not None:
            text += f" | whole-source SED: {c.total_flux_density[i]:.6g} {SED_UNIT}"
        text += (f"\nNative raster, pixel {c.pixel_width_arcsec:.4g} × "
                 f"{c.pixel_height_arcsec:.4g} arcsec; "
                 "input-compatible, execution unverified" if c.compatible_input_sha256 else
                 f"\nNative raster, pixel {c.pixel_width_arcsec:.4g} × "
                 f"{c.pixel_height_arcsec:.4g} arcsec; unpaired output")
        self.caption.setText(text)

    def export_png(self, path):
        if self.cube is None:
            raise ValueError("import a cube first")
        Image.fromarray(self._render(self.wavelength.value())).save(path, format="PNG")

    def _attempt(self, callback, success=None):
        try:
            callback()
            if success:
                self.status.setText(success)
        except (ValueError, OSError, RuntimeError, TypeError, OverflowError) as exc:
            self.status.setText(str(exc))

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save SKIRT draft", filter="JSON (*.json)")
        if path:
            self._attempt(lambda: self.save_draft(path), "Draft saved")

    def _open(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open SKIRT draft", filter="JSON (*.json)")
        if path:
            self._attempt(lambda: self.open_draft(path), "Draft loaded")

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(self, "New export folder (must not exist)")
        if path:
            self._attempt(lambda: self.export(path))

    def _import(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose native observer total FITS", filter="FITS (*.fits)")
        if not path:
            return
        sed, _ = QFileDialog.getOpenFileName(self, "Optional native total-only SED", filter="DAT (*.dat)")
        experiment, _ = QFileDialog.getOpenFileName(self, "Optional skirt-experiment.json", filter="JSON (*.json)")
        self._attempt(lambda: self.import_result(path, sed=sed or None, experiment=experiment or None), "Spectral cube imported")

    def _png(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export wavelength plane", filter="PNG (*.png)")
        if path:
            self._attempt(lambda: self.export_png(path), "PNG exported")
