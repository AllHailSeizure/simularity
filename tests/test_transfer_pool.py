"""Python image workers initialize the medium once; pixel jobs remain small."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from multiprocessing.reduction import ForkingPickler

import numpy as np
import pytest

from simularity.ks.geometry import Geometry
from simularity.transfer import camera
from simularity.transfer.fluid import FluidState, TransferCoefficients
from simularity.transfer.grmhd.coords import CoordinateMap
from simularity.transfer.grmhd.hdf5 import GrmhdDump
from simularity.transfer.grmhd.medium import GrmhdMedium, GrmhdPlasma


def test_grid_context_serialized_only_at_startup(monkeypatch):
    # A non-trivial primitive array is the same object in every pixel job.
    primitive_grid = np.zeros((32, 32, 32, 8), dtype=np.float64)
    medium = (primitive_grid,)
    observer = "observer"
    jobs = [(observer, medium, float(i), float(-i), 1.0, 43e9, 25.0, 1e-8, 1e-10) for i in range(16)]
    init_calls = []
    pixel_payloads = []

    class RecordingPool:
        def __init__(self, *, max_workers, initializer, initargs):
            assert max_workers == 2
            init_calls.append((initializer, initargs))
            self.initializer = initializer
            self.initargs = initargs

        def __enter__(self):
            # Simulate independent worker startup by round-tripping the context.
            self.initializer(*ForkingPickler.loads(ForkingPickler.dumps(self.initargs)))
            return self

        def __exit__(self, *args):
            camera._WORKER_TRANSFER_CONTEXT = None

        def map(self, fn, iterable, *, chunksize):
            assert chunksize == 1
            for pixel in iterable:
                payload = ForkingPickler.dumps(pixel)
                pixel_payloads.append(len(payload))
                yield fn(ForkingPickler.loads(payload))

    def fake_trace(payload):
        actual_observer, actual_medium, x, y, *options = payload
        assert actual_observer == observer
        np.testing.assert_array_equal(actual_medium[0], primitive_grid)
        assert options == list(jobs[0][4:])
        return x, y

    monkeypatch.setattr(camera, "ProcessPoolExecutor", RecordingPool)
    monkeypatch.setattr(camera, "_trace_pixel", fake_trace)
    monkeypatch.setattr(camera, "_WORKER_TRANSFER_CONTEXT", None)
    assert camera._trace_python_pixels(jobs, 2) == [(float(i), float(-i)) for i in range(16)]
    assert len(init_calls) == 1
    assert len(ForkingPickler.dumps(init_calls[0][1])) >= primitive_grid.nbytes
    assert len(pixel_payloads) == 16
    assert max(pixel_payloads) < 64


def test_serial_does_not_initialize_process_pool(monkeypatch):
    monkeypatch.setattr(camera, "ProcessPoolExecutor", lambda **kw: pytest.fail("serial pool created"))
    monkeypatch.setattr(camera, "_trace_pixel", lambda job: job[2:4])
    jobs = [(None, None, 0.1, -0.1), (None, None, 0.2, -0.2)]
    assert camera._trace_python_pixels(jobs, 1) == [(0.1, -0.1), (0.2, -0.2)]
    assert camera._trace_python_pixels(jobs[:1], 2) == [(0.1, -0.1)]


class _SpatialElectronDistribution:
    """Nonzero toy emission that depends on both sampled GRMHD fluid and frequency."""

    def __init__(self, pickle_log):
        self.pickle_log = pickle_log

    def __getstate__(self):
        # The evaluator lives inside the medium, so this counts how often the
        # complete ray context is serialized under spawn, not just job tuples.
        with open(self.pickle_log, "a", encoding="utf-8") as handle:
            handle.write("serialized\n")
        return self.__dict__

    def coefficients(self, fluid: FluidState, k_cov, nu_hz):
        return TransferCoefficients(fluid.n_e * (1 + abs(fluid.z)) * (43e9 / nu_hz) * 1e-31,
                                    fluid.n_e * 1e-19)


def test_spawn_workers_match_python_grmhd_serial(monkeypatch, tmp_path):
    geometry = Geometry(1.0, 0.5)
    start = (np.log(1.9), 0.0, 0.0)
    n = (8, 8, 8)
    dx = ((np.log(12.0) - start[0]) / n[0], 1.0 / n[1], 2*np.pi / n[2])
    primitives = np.broadcast_to(np.array([1., 0.1, 0.1, 0., 0., 0.01, 0., 0.]), (*n, 8)).copy()
    primitives[..., 0] *= np.linspace(0.5, 1.5, n[1])[None, :, None]
    dump = GrmhdDump(primitives, CoordinateMap("mks", 0.5, 0.3), *n, start, dx, 1.9, 12.0, 4.0/3.0)
    pickle_log = tmp_path / "medium-pickles.txt"
    medium = GrmhdMedium(GrmhdPlasma(dump, geometry, m_unit_g=1e24), emission=_SpatialElectronDistribution(pickle_log))
    observer = camera.far_field_observer(geometry, 100.0, 70.0)
    kwargs = dict(size=2, fov_m=12., r_g_cm=1e14, distance_cm=1e25, nu_obs_hz=43e9, backend="python")
    serial = camera.render_medium_image(observer, medium, workers=1, **kwargs)
    # Use spawn on Linux as well, to exercise the Windows-pickling contract.
    monkeypatch.setattr(camera, "ProcessPoolExecutor", partial(ProcessPoolExecutor, mp_context=get_context("spawn")))
    parallel = camera.render_medium_image(observer, medium, workers=2, **kwargs)
    assert np.max(serial.intensity_nu) > 0.0
    assert np.ptp(serial.intensity_nu) > 0.0
    np.testing.assert_array_equal(parallel.intensity_nu, serial.intensity_nu)
    np.testing.assert_array_equal(parallel.optical_depth, serial.optical_depth)
    assert parallel.flux_jy == serial.flux_jy
    assert pickle_log.read_text(encoding="utf-8").splitlines() == ["serialized"] * 2
