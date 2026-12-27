"""Gold angular momentum must be independent of geometric mass units."""

import math

import numpy as np
import pytest

from simularity.ks.geometry import Geometry, metric
from simularity.ks.trace import bl_colatitude
from simularity.transfer.gold2020 import gold_four_velocity_ks


@pytest.mark.parametrize("mass", [1.0, 2.0, 0.5, 0.1])
@pytest.mark.parametrize("spin", [0.0, 0.9])
@pytest.mark.parametrize("ell0", [0.0, 1.0])
def test_gold_velocity_mass_invariance(mass, spin, ell0):
    point = np.array([6.0, 0.0, 1.0])
    g = Geometry(mass, spin * mass)
    x, y, z = point * mass
    u = gold_four_velocity_ks(g, x, y, z, ell0)
    p = metric(g, x, y, z) @ u
    reference = gold_four_velocity_ks(Geometry(1.0, spin), *point, ell0)
    r, theta, _ = bl_colatitude(g, x, y, z)
    R = r * math.sin(theta) / mass
    expected = ell0 * R**1.5 / (1 + R)
    assert -(x * p[2] - y * p[1]) / p[0] / mass == pytest.approx(expected, abs=1e-12)
    np.testing.assert_allclose(u, reference, rtol=1e-12, atol=1e-12)
    assert u @ p == pytest.approx(-1.0, abs=1e-12)


def test_gold_velocity_requires_positive_mass():
    with pytest.raises(ValueError, match="positive geometric mass"):
        gold_four_velocity_ks(Geometry(0.0), 6.0, 0.0, 0.0, 1.0)
