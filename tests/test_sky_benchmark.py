"""Exercise the native-only sky benchmark's public entry point."""
import json

import pytest

from simularity.sky import benchmark
from simularity.sky.backend import native_available


def test_benchmark_fails_without_native(monkeypatch):
    monkeypatch.setattr(benchmark, "native_available", lambda: False)
    with pytest.raises(RuntimeError, match="native sky backend"):
        benchmark.run_benchmark(size=8)
    with pytest.raises(ValueError, match="standalone GRITE"):
        benchmark.run_benchmark(size=8, include_python=True)


@pytest.mark.skipif(not native_available(), reason="native extension is required")
@pytest.mark.parametrize("extra", [[], ["--cpp-only"]])
def test_default_sky_benchmark_cli(extra, tmp_path, capsys):
    output = tmp_path / "benchmark.json"
    assert benchmark.main(["--benchmark", "--size", "8", "--stars", "1000",
                           "--json", str(output), *extra]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["cpp"]["backend"] == "cpp"
    assert report["cpp"]["wall_time_s"] >= 0
    assert report["cpp"]["integrated_star_flux"] > 0
    assert "python" not in report and "speedup" not in report
    assert "cpp wall time" in capsys.readouterr().out
