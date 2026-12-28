"""Application hit-map and XMM cache must reject unresolved native rays."""
from math import pi
import numpy as np
import pytest
from simularity.disc.disc import ThinDisc
from simularity.disc.observables import DiscHitMap, trace_disc_image, require_resolved_hit_map
from simularity.ks.camera import CartesianObserver
from simularity.ks.backend import native_module, native_observer
from simularity.bl.observer.observer import Event
from simularity.xmm.fit import HitMapCache

pytest.importorskip("simularity.ks._native")

def _disc_camera(theta=pi / 2, r=40.0):
    return CartesianObserver.from_bl(Event(1.0, 0.0, r, theta, 0.0), "static")

def test_disc_hit_map_and_cache_surface_unresolved(tmp_path, monkeypatch):
    backend = "cpp"
    disc = ThinDisc(1.0, 0.0, 20.0)
    camera = _disc_camera(theta=pi / 6, r=40.0)
    hit_map = trace_disc_image(camera, disc, 2, 2, pi / 3.2, backend=backend)
    assert hit_map.status is not None
    assert hit_map.status.shape == hit_map.hit.shape
    assert hit_map.unresolved_count() == 0
    require_resolved_hit_map(hit_map)

    native = native_module()
    directions = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    batch = native.trace_disc_batch(
        native_observer(camera),
        directions,
        disc.M,
        disc.a_star,
        disc.r_out,
        lam_max=1.0,
    )
    assert "status" in batch
    assert any(status != "miss" and status != "hit" for status in batch["status"])

    unresolved = DiscHitMap(
        hit=np.zeros((1, 1), dtype=bool),
        r=np.full((1, 1), np.nan),
        phi=np.full((1, 1), np.nan),
        g=np.full((1, 1), np.nan),
        mu_em=np.full((1, 1), np.nan),
        order=np.zeros((1, 1), dtype=int),
        x=np.zeros((1, 1)),
        y=np.zeros((1, 1)),
        delta_omega=np.ones((1, 1)),
        fov=0.1,
        status=np.array([["affine_limit"]], dtype="U16"),
    )
    with pytest.raises(RuntimeError, match="unresolved"):
        require_resolved_hit_map(unresolved)

    cache = HitMapCache(tmp_path / "hitmaps", r_o=40.0, size=2, half_width=8.0, backend=backend)

    def fake_trace(*_args, **_kwargs):
        return unresolved

    monkeypatch.setattr("simularity.xmm.fit.trace_disc_image", fake_trace)
    with pytest.raises(RuntimeError, match="unresolved"):
        cache.get(0.0, 30.0)
