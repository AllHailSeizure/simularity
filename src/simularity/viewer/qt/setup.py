"""Setup mode: validate a scene config and spawn a detached run."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from simularity.cli import DEFAULTS, SCHEMA_VERSION, _validate
from simularity.ks.backend import BACKENDS
from simularity.ks.camera import MODELS
from simularity.launcher import DetachedRun, launch_detached_run


def _spin(minimum, maximum, value, *, decimals=6, step=0.1) -> QDoubleSpinBox:
    widget = QDoubleSpinBox()
    widget.setRange(minimum, maximum)
    widget.setDecimals(decimals)
    widget.setSingleStep(step)
    widget.setValue(value)
    return widget


class SetupPanel(QWidget):
    """Build and validate ``config.json``, then launch ``simularity run``."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("setupPanel")
        self.last_run: DetachedRun | None = None
        self.last_config: dict | None = None

        self.spin = _spin(-0.999999, 0.999999, DEFAULTS["spin"])
        self.charge = _spin(-2.0, 2.0, DEFAULTS["charge"])
        self.radius = _spin(0.1, 1.0e6, DEFAULTS["r"], decimals=4, step=0.5)
        self.theta = _spin(0.0, 180.0, DEFAULTS["theta"], decimals=4, step=1.0)
        self.phi = _spin(-360.0, 360.0, DEFAULTS["phi"], decimals=4, step=1.0)
        self.observer = QComboBox()
        self.observer.addItems(MODELS)
        self.observer.setCurrentText(DEFAULTS["observer"])
        self.beta_r = _spin(-0.999, 0.999, 0.0)
        self.beta_theta = _spin(-0.999, 0.999, 0.0)
        self.beta_phi = _spin(-0.999, 0.999, 0.0)
        self.size = QSpinBox()
        self.size.setRange(1, 4096)
        self.size.setValue(DEFAULTS["size"])
        self.fov = _spin(0.1, 179.9, DEFAULTS["fov"], decimals=4, step=1.0)
        self.yaw = _spin(-360.0, 360.0, DEFAULTS["yaw"], decimals=4, step=1.0)
        self.disc = QCheckBox("thin disc")
        self.disc.setChecked(bool(DEFAULTS["disc"]))
        self.disc_r_out = _spin(0.1, 1.0e6, DEFAULTS["disc_r_out"], decimals=4, step=0.5)
        self.backend = QComboBox()
        self.backend.addItems(BACKENDS)
        self.backend.setCurrentText(DEFAULTS["backend"])
        self.rtol = QLineEdit(f"{DEFAULTS['rtol']:.3e}")
        self.atol = QLineEdit(f"{DEFAULTS['atol']:.3e}")
        self.workers = QSpinBox()
        self.workers.setRange(1, 256)
        self.workers.setValue(DEFAULTS["workers"])
        self.output_dir = QLineEdit(str(Path.cwd() / "runs"))
        self.output_dir.setObjectName("setupOutputDir")
        browse = QPushButton("Browse")
        browse.clicked.connect(self._browse_output)

        for widget, name in (
            (self.spin, "setupSpin"),
            (self.charge, "setupCharge"),
            (self.radius, "setupRadius"),
            (self.theta, "setupTheta"),
            (self.phi, "setupPhi"),
            (self.observer, "setupObserver"),
            (self.size, "setupSize"),
            (self.fov, "setupFov"),
            (self.yaw, "setupYaw"),
            (self.disc, "setupDisc"),
            (self.backend, "setupBackend"),
            (self.workers, "setupWorkers"),
        ):
            widget.setObjectName(name)

        form = QFormLayout()
        form.addRow("spin a/M", self.spin)
        form.addRow("charge Q/M", self.charge)
        form.addRow("r / M", self.radius)
        form.addRow("theta (deg)", self.theta)
        form.addRow("phi (deg)", self.phi)
        form.addRow("observer", self.observer)
        form.addRow("beta r", self.beta_r)
        form.addRow("beta theta", self.beta_theta)
        form.addRow("beta phi", self.beta_phi)
        form.addRow("size", self.size)
        form.addRow("fov (deg)", self.fov)
        form.addRow("yaw (deg)", self.yaw)
        form.addRow(self.disc)
        form.addRow("disc r_out / M", self.disc_r_out)
        form.addRow("backend", self.backend)
        form.addRow("rtol", self.rtol)
        form.addRow("atol", self.atol)
        form.addRow("workers", self.workers)
        output_row = QHBoxLayout()
        output_row.addWidget(self.output_dir, 1)
        output_row.addWidget(browse)
        form.addRow("output parent", output_row)

        self.validate_button = QPushButton("Validate config")
        self.validate_button.setObjectName("validateButton")
        self.launch_button = QPushButton("Launch detached run")
        self.launch_button.setObjectName("launchButton")
        buttons = QHBoxLayout()
        buttons.addWidget(self.validate_button)
        buttons.addWidget(self.launch_button)
        buttons.addStretch(1)

        self.preview = QPlainTextEdit()
        self.preview.setObjectName("setupConfigPreview")
        self.preview.setReadOnly(True)
        self.status = QLabel("Configure a scene, validate it, then launch a detached run.")
        self.status.setObjectName("setupStatus")
        self.status.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addLayout(buttons)
        layout.addWidget(self.preview, 1)
        layout.addWidget(self.status)

        self.validate_button.clicked.connect(self.validate)
        self.launch_button.clicked.connect(self.launch)
        self.observer.currentTextChanged.connect(self._sync_beta_enabled)
        self._sync_beta_enabled(self.observer.currentText())

    def _sync_beta_enabled(self, model: str) -> None:
        enabled = model == "boost"
        for widget in (self.beta_r, self.beta_theta, self.beta_phi):
            widget.setEnabled(enabled)

    def _browse_output(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose run parent directory")
        if path:
            self.output_dir.setText(path)

    def build_config(self) -> dict:
        observer = self.observer.currentText()
        beta = None
        if observer == "boost":
            beta = [self.beta_r.value(), self.beta_theta.value(), self.beta_phi.value()]
        return {
            "schema_version": SCHEMA_VERSION,
            "spin": float(self.spin.value()),
            "charge": float(self.charge.value()),
            "r": float(self.radius.value()),
            "theta": float(self.theta.value()),
            "phi": float(self.phi.value()),
            "observer": observer,
            "beta": beta,
            "size": int(self.size.value()),
            "fov": float(self.fov.value()),
            "yaw": float(self.yaw.value()),
            "disc": bool(self.disc.isChecked()),
            "disc_r_out": float(self.disc_r_out.value()),
            "backend": self.backend.currentText(),
            "rtol": float(self.rtol.text()),
            "atol": float(self.atol.text()),
            "workers": int(self.workers.value()),
        }

    def validate(self) -> dict | None:
        try:
            config = self.build_config()
            checked = dict(config)
            checked.pop("schema_version")
            _validate(checked)
        except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
            self.last_config = None
            self.preview.clear()
            self.status.setText(f"Invalid config: {exc}")
            return None
        self.last_config = config
        self.preview.setPlainText(json.dumps(config, indent=2) + "\n")
        self.status.setText("Config is valid.")
        return config

    def launch(self) -> DetachedRun | None:
        config = self.validate()
        if config is None:
            self.last_run = None
            return None
        parent = Path(self.output_dir.text()).expanduser()
        try:
            launched = launch_detached_run(config, parent_dir=parent)
        except (OSError, ValueError) as exc:
            self.last_run = None
            self.status.setText(f"Launch failed: {exc}")
            return None
        self.last_run = launched
        self.status.setText(
            f"Detached run {launched.run_id} pid {launched.pid} in {launched.directory}"
        )
        return launched
