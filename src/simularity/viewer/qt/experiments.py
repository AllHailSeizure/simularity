"""Visual authoring and observation of independently executed experiments."""

from __future__ import annotations

from pathlib import Path
import json

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QLabel,
    QLineEdit,
    QComboBox,
    QPushButton,
    QFileDialog,
    QScrollArea,
    QSlider,
)

from simularity.experiments.grite import (
    ENGINE_VERSION,
    SUPPORTED_RUNFILE_REVISION,
    FIELDS,
    fields,
    make_draft,
    read_draft,
    json_bytes,
    export_experiment,
)
from simularity.experiments.observables import import_grite_result
from simularity.experiments.playback import (
    ImportedFrame,
    ImportedPlayback,
    assemble_imported,
)
from simularity.viewer.qt.load import ImageView


class ExperimentPanel(QWidget):
    """Design native run files; users execute them independently on another machine."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("experimentPanel")
        self.edits = {}
        self.last_export = None
        self.playback = None
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        root.addLayout(left, 1)
        left.addWidget(
            QLabel(f"GRITE {ENGINE_VERSION} / native run-file schema 1. Design only.")
        )
        self.command = QComboBox()
        self.command.setObjectName("experimentCommand")
        self.command.addItems(list(FIELDS))
        left.addWidget(self.command)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        left.addWidget(self.scroll, 1)
        self.revision = QLineEdit(SUPPORTED_RUNFILE_REVISION)
        self.revision.setPlaceholderText(
            "Tested exact revision; blank explicitly permits other compatible v1 revisions"
        )
        self.distance = QLineEdit()
        self.distance.setPlaceholderText(
            "Optional observer distance (cm), for observation"
        )
        self.snapshot = QLineEdit()
        self.snapshot.setPlaceholderText("GRITE-SNAPSHOT-1 text asset, GRMHD only")
        asset = QHBoxLayout()
        asset.addWidget(self.snapshot)
        browse = QPushButton("Browse")
        browse.clicked.connect(self._browse_snapshot)
        asset.addWidget(browse)
        left.addWidget(self.revision)
        left.addWidget(self.distance)
        left.addLayout(asset)
        buttons = QHBoxLayout()
        for text, callback in (
            ("Save draft", self._save),
            ("Open draft", self._open),
            ("Export run file", self._export),
        ):
            b = QPushButton(text)
            b.clicked.connect(callback)
            buttons.addWidget(b)
        left.addLayout(buttons)
        self.status = QLabel(
            "Set an explicit image size. Export to a new folder, then run GRITE separately."
        )
        self.status.setObjectName("experimentStatus")
        self.status.setWordWrap(True)
        left.addWidget(self.status)
        right = QVBoxLayout()
        root.addLayout(right, 1)
        right.addWidget(
            QLabel("Imported scalar result | physical intensity (not detector counts)")
        )
        self.view = QComboBox()
        self.view.addItem("Raw Stokes I", "imported_intensity")
        self.view.currentIndexChanged.connect(
            lambda _: self._seek(self.timeline.value()) if self.playback else None
        )
        right.addWidget(self.view)
        self.image = ImageView()
        right.addWidget(self.image, 1)
        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setRange(0, 0)
        self.timeline.valueChanged.connect(self._seek)
        right.addWidget(self.timeline)
        self.frame_label = QLabel("No imported result")
        self.frame_label.setWordWrap(True)
        right.addWidget(self.frame_label)
        buttons = QHBoxLayout()
        for text, callback in (
            ("Import result(s)", self._import),
            ("Export PNG sequence", self._png),
            ("Export video", self._video),
        ):
            b = QPushButton(text)
            b.clicked.connect(callback)
            buttons.addWidget(b)
        right.addLayout(buttons)
        self.command.currentTextChanged.connect(self._form)
        self._form(self.command.currentText())

    def _form(self, command):
        panel = QWidget()
        form = QFormLayout(panel)
        self.edits = {}
        for f in fields(command):
            if f.choices:
                edit = QComboBox()
                edit.addItems(list(f.choices))
                edit.setCurrentText(f.default)
            else:
                edit = QLineEdit("" if f.default is None else str(f.default))
                if f.default is None:
                    edit.setPlaceholderText("required")
            edit.setObjectName("experiment_" + f.name)
            self.edits[f.name] = edit
            form.addRow(f"{f.name} [{f.unit}]", edit)
        self.scroll.setWidget(panel)
        self.snapshot.setEnabled(command == "grmhd")

    def _params(self, *, strict):
        values = {}
        for f in fields(self.command.currentText()):
            edit = self.edits[f.name]
            text = edit.currentText() if f.choices else edit.text().strip()
            if f.choices:
                values[f.name] = text
                continue
            try:
                values[f.name] = int(text) if f.integer else float(text)
                if not strict:
                    # JSON drafts cannot store nonfinite values; keep the raw text.
                    json.dumps(values[f.name], allow_nan=False)
            except ValueError:
                if strict:
                    raise ValueError(f"{f.name}: enter a valid number")
                values[f.name] = text
        return values

    def _distance(self, strict=True):
        value = self.distance.text().strip()
        if not value:
            return None
        try:
            number = float(value)
            json.dumps(number, allow_nan=False)
            return number
        except ValueError:
            if strict:
                raise ValueError("distance must be a finite number in cm")
            return value

    def save_draft(self, path):
        d = make_draft(
            self.command.currentText(),
            self._params(strict=False),
            revision=self.revision.text().strip() or None,
            snapshot=self.snapshot.text().strip() or None,
            distance_cm=self._distance(strict=False),
        )
        Path(path).write_bytes(json_bytes(d))

    def open_draft(self, path):
        d = read_draft(path)
        self.command.setCurrentText(d["command"])
        self._form(d["command"])
        for f in fields(d["command"]):
            value = d["parameters"][f.name]
            edit = self.edits[f.name]
            if f.choices:
                if value not in f.choices:
                    raise ValueError(f"unsupported draft choice {f.name}")
                edit.setCurrentText(value)
            else:
                edit.setText("" if value is None else str(value))
        self.revision.setText(d["engine_revision"] or "")
        self.snapshot.setText(d["snapshot"] or "")
        self.distance.setText("" if d["distance_cm"] is None else str(d["distance_cm"]))

    def export(self, directory):
        command = self.command.currentText()
        path = export_experiment(
            command,
            self._params(strict=True),
            directory,
            revision=self.revision.text().strip() or None,
            snapshot=(self.snapshot.text().strip() or None)
            if command == "grmhd"
            else None,
            distance_cm=self._distance(),
        )
        self.last_export = path
        self.status.setText(
            f"Exported {path}. Copy the folder and execute independently: grite run run.json > result.json"
        )
        return path

    def import_results(self, paths, *, run_file=None, experiment=None):
        # A paired run is explicitly selected for a single result only. For an
        # imported collection without run files, the provenance remains unpaired.
        if not paths or (
            (run_file is not None or experiment is not None) and len(paths) != 1
        ):
            raise ValueError(
                "select one result for a paired run, or a collection of unpaired results"
            )
        results = [
            import_grite_result(
                path,
                run_file=run_file,
                experiment=experiment,
                distance_cm=self._distance(),
            )
            for path in paths
        ]
        playback = ImportedPlayback(
            [ImportedFrame(result, i) for i, result in enumerate(results)]
        )
        self.playback = playback
        self.view.blockSignals(True)
        self.view.clear()
        self.view.addItem("Raw Stokes I", "imported_intensity")
        if all(
            r.frequency_hz == 2.3e11
            and r.distance_cm is not None
            and r.radius_m / r.mass_geom >= 100
            for r in results
        ):
            self.view.addItem("EHT nominal 20 uas restoring beam", "imported_eht")
        self.view.blockSignals(False)
        self.timeline.setRange(0, len(results) - 1)
        self.timeline.setValue(0)
        self._seek(0)

    def _seek(self, index):
        if self.playback is None:
            return
        result = self.playback.seek(index)
        self.image.set_rgb(self.playback.render(self.view.currentData()))
        provenance = (
            "matched input file" if result.matched_run else "unpaired run digest"
        )
        self.frame_label.setText(
            f"Camera sweep {index + 1}/{len(self.playback.frames)} | {result.frequency_hz:g} Hz | {provenance}"
        )

    def _browse_snapshot(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose native snapshot")
        if path:
            self.snapshot.setText(path)

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save draft", filter="JSON (*.json)"
        )
        if path:
            self._attempt(lambda: self.save_draft(path), "Draft saved")

    def _open(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open draft", filter="JSON (*.json)"
        )
        if path:
            self._attempt(lambda: self.open_draft(path), "Draft loaded")

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "New export folder (must not exist)"
        )
        if path:
            self._attempt(lambda: self.export(path))

    def _import(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Import results in camera sweep order", filter="JSON (*.json)"
        )
        if not paths:
            return
        run = None
        if len(paths) == 1:
            run, _ = QFileDialog.getOpenFileName(
                self,
                "Optional experiment.json or native run file (cancel for unpaired)",
                filter="JSON (*.json)",
            )
        experiment = run if run and Path(run).name == "experiment.json" else None
        self._attempt(
            lambda: self.import_results(
                paths,
                run_file=None if experiment else run or None,
                experiment=experiment,
            )
        )

    def _png(self):
        if self.playback is None:
            self.status.setText("Import results first")
            return
        path, _ = QFileDialog.getSaveFileName(self, "New PNG folder (must not exist)")
        if path:
            self._attempt(
                lambda: assemble_imported(
                    self.playback, path, view_id=self.view.currentData()
                ),
                "PNG sequence exported",
            )

    def _video(self):
        if self.playback is None:
            self.status.setText("Import results first")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export video", filter="MP4 (*.mp4);;WebM (*.webm)"
        )
        if path:
            self._attempt(
                lambda: assemble_imported(
                    self.playback,
                    str(Path(path).with_suffix("")) + "_frames",
                    video=path,
                    view_id=self.view.currentData(),
                ),
                "Video exported",
            )

    def _attempt(self, callback, success=None):
        try:
            callback()
            if success:
                self.status.setText(success)
        except (ValueError, OSError, RuntimeError, TypeError, OverflowError) as exc:
            self.status.setText(str(exc))
