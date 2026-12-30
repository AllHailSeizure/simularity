import os
import pytest
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication
from simularity.viewer.qt.experiments import ExperimentPanel
from simularity.experiments.grite import export_experiment, read_json_bytes, defaults


def test_experiment_designer_matches_headless(tmp_path):
    app=QApplication.instance() or QApplication([])
    panel=ExperimentPanel()
    assert panel.command.currentText()=="gold"
    with pytest.raises(ValueError):panel.export(tmp_path/"bad")
    panel.edits["size"].setText("2")
    panel.save_draft(tmp_path/"draft.json")
    panel.command.setCurrentText("riaf")
    assert "r-g-cm" in panel.edits
    panel.open_draft(tmp_path/"draft.json")
    assert panel.command.currentText()=="gold"
    gui=panel.export(tmp_path/"gui")
    headless=export_experiment("gold",dict(defaults("gold"),size=2),tmp_path/"headless")
    assert read_json_bytes(gui.read_bytes())==read_json_bytes(headless.read_bytes())
    panel.close()

