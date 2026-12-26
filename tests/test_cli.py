import json

import numpy as np
import pytest

from simularity.cli import main


def test_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "run" in capsys.readouterr().out


def test_config_round_trip_and_default_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["run", "--backend", "python", "--size", "1", "--yaw", "180"]) == 0
    original = json.loads((tmp_path / "config.json").read_text())
    assert original["schema_version"] == 1
    assert original["provenance"]["package"] == "simularity"
    assert original["yaw"] == 180.0
    assert main(["run", "--config", "config.json", "--output-dir", "replay"]) == 0
    assert (tmp_path / "config.json").read_bytes() == (tmp_path / "replay/config.json").read_bytes()
    with np.load("fields.npz", allow_pickle=False) as first, np.load(
        "replay/fields.npz", allow_pickle=False
    ) as replay:
        assert first.files == replay.files
        assert first["ray_class"].item() == "escaped"
        assert "manifest_json" in first.files
        manifest = json.loads(str(first["manifest_json"]))
        assert manifest["schema_version"] == 1
        assert manifest["capabilities"] == ["geodesic"]
        for key in first.files:
            np.testing.assert_array_equal(first[key], replay[key])

    assert main(["run", "--config", "config.json", "--size", "2", "--output-dir", "override"]) == 0
    overridden = json.loads((tmp_path / "override/config.json").read_text())
    assert overridden == {**original, "size": 2}


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--spin", "1"], "spin"),
        (["--spin", "0.9", "--charge", "0.9"], "extremal bound"),
        (["--r", "2"], "outer horizon"),
        (["--theta", "181"], "theta"),
        (["--fov", "180"], "fov"),
        (["--observer", "boost"], "beta"),
        (["--observer", "boost", "--beta", "1", "0", "0"], "subluminal"),
        (["--observer", "static", "--r", "1.8", "--spin", "0.9"], "static observer"),
        (["--disc", "--charge", "0.2"], "charge == 0"),
        (["--disc", "--disc-r-out", "5"], "ISCO"),
        (["--workers", "0"], "workers"),
        (["--atol", "nan"], "finite"),
    ],
)
def test_invalid_physics(args, message, tmp_path, capsys):
    output = tmp_path / "invalid"
    with pytest.raises(SystemExit) as exc:
        main(["run", "--output-dir", str(output), *args])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"schema_version": 2}, "schema_version"),
        ({"schema_version": 1, "workers": True}, "workers"),
        ({"schema_version": 1, "fvo": 30}, "unknown config fields"),
    ],
)
def test_invalid_config(config, message, tmp_path, capsys):
    path = tmp_path / "input.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["run", "--config", str(path)])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_disc_archive(tmp_path):
    assert main([
        "run", "--backend", "python", "--size", "1", "--disc", "--theta", "60",
        "--yaw", "10", "--output-dir", str(tmp_path),
    ]) == 0
    with np.load(tmp_path / "fields.npz", allow_pickle=False) as archive:
        assert archive["hit"].shape == (1, 1)
        assert archive["g"].shape == (1, 1)
        assert archive["delta_omega"].item() > 0
        manifest = json.loads(str(archive["manifest_json"]))
        assert manifest["capabilities"] == ["thin_disc"]
        assert "M_solar" not in manifest.get("physical_scale", {})
