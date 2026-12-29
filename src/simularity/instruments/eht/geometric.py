"""Analytic geometric visibility controls for the compact-source fit."""
from __future__ import annotations

import math
import numpy as np
from scipy.special import j0, j1


def asymmetric_ring_visibility(u_lambda, v_lambda, *, flux_jy, radius_rad,
                               width_sigma_rad, asymmetry_east, asymmetry_north):
    """Thin ring with first azimuthal harmonic, convolved with circular Gaussian.

    The brightness angular weight is 1 + a_E sin(phi) + a_N cos(phi),
    phi measured East of North. The unit disk in (a_E,a_N) keeps it
    nonnegative. Width is Gaussian sigma in radians, not ring FWHM.
    """
    if (not all(math.isfinite(x) for x in (flux_jy,radius_rad,width_sigma_rad,
                                          asymmetry_east,asymmetry_north))
            or flux_jy <= 0 or radius_rad <= 0 or width_sigma_rad < 0
            or math.hypot(asymmetry_east,asymmetry_north) > 1):
        raise ValueError("invalid nonnegative geometric ring parameters")
    u,v = np.broadcast_arrays(np.asarray(u_lambda,float),np.asarray(v_lambda,float))
    if not np.all(np.isfinite(u)) or not np.all(np.isfinite(v)):
        raise ValueError("finite baselines required")
    q = np.hypot(u,v)
    projection = np.divide(asymmetry_east*u+asymmetry_north*v,q,
                           out=np.zeros_like(q),where=q!=0)
    z = 2*np.pi*radius_rad*q
    return flux_jy*np.exp(-2*(np.pi*width_sigma_rad*q)**2)*(j0(z)-1j*projection*j1(z))
