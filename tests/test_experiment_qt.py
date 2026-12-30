import os
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication
from simularity.viewer.qt.experiments import ExperimentPanel
from simularity.experiments.grite import export_experiment, read_json_bytes, defaults


def test_experiment_designer_matches_headless(tmp_path):
    app = QApplication.instance() or QApplication([])
    panel = ExperimentPanel()
    app.processEvents()
    assert panel.command.currentText() == "gold"
    with pytest.raises(ValueError):
        panel.export(tmp_path / "bad")
    panel.edits["size"].setText("2")
    panel.save_draft(tmp_path / "draft.json")
    panel.command.setCurrentText("riaf")
    assert "r-g-cm" in panel.edits
    panel.open_draft(tmp_path / "draft.json")
    assert panel.command.currentText() == "gold"
    gui = panel.export(tmp_path / "gui")
    headless = export_experiment(
        "gold", dict(defaults("gold"), size=2), tmp_path / "headless"
    )
    assert read_json_bytes(gui.read_bytes()) == read_json_bytes(headless.read_bytes())
    panel.close()


def test_installed_gui_to_native_to_observatory(tmp_path):
    import subprocess
    from pathlib import Path
    import numpy as np

    exe = os.environ.get("GRITE_EXE")
    if not exe:
        pytest.skip("required standalone matrix provides GRITE_EXE")
    exe = str(Path(exe).resolve(strict=True))
    from simularity.viewer.qt.window import ViewerWindow

    app = QApplication.instance() or QApplication([])
    window = ViewerWindow()
    window.show()
    panel = window.experiment_panel
    window.tabs.setCurrentWidget(panel)
    panel.edits["size"].setText("2")
    panel.distance.setText("2.4e22")
    if os.environ.get("GRITE_EXPECTED_REVISION"):
        panel.revision.setText(os.environ["GRITE_EXPECTED_REVISION"])
    bundle = panel.export(tmp_path / "gui")
    result = subprocess.run(
        [exe, "run", "run.json"], cwd=bundle.parent, check=True, capture_output=True
    )
    output = tmp_path / "returned-result.json"
    output.write_bytes(result.stdout)
    panel.import_results([output], experiment=bundle.parent / "experiment.json")
    app.processEvents()
    assert panel.playback.frames[0].image.matched_run
    assert panel.image._rgb.shape == (2, 2, 3)
    assert panel.view.count() == 2
    panel.view.setCurrentIndex(1)
    app.processEvents()
    assert np.isfinite(panel.image._rgb).all()
    window.close()
