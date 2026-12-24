"""Physical-units bridge ``(M, D_L, z)`` for dimensionless disc hit maps.

The ray tracer stays in geometric ``G = c = 1`` units at a finite camera
radius ``r_o``. Geometric lengths may be expressed with any mass
``M > 0``; conversion uses the dimensionless ratios ``r / M`` and
``r_o / M``. No rays are integrated across Mpc of empty space. This
module carries a traced
:class:`simularity.disc.observables.DiscHitMap` to physical astrophysical
photon flux ``N(E)`` (``photons s^-1 cm^-2 keV^-1``) and energy flux
``F(E)`` for real instruments, starting with XMM-Newton and preparing
the same interface for a human-eye camera.

Each hit already carries the exact Kerr asymptotic Killing redshift

    g_inf = E / (-k_mu u^mu_em),   E = -p_T (conserved),

with no finite-``r_o`` observer factor stripped. Cosmological redshift
folds into the total shift ``g_tot = g_inf / (1 + z)`` **inside** the
Liouville ``g^3`` (photon count) and ``g^4`` (energy) factors.

Unit conversion and the finite-camera map are separate. After reducing
lengths by the geometric mass, physical solid angles rescale by
``((r_o / M) r_g / D_A)^2`` with ``r_g = G M_phys / c^2`` and
``D_A = D_L / (1 + z)^2``. Absolute flux is therefore invariant under a
uniform rescaling of geometric lengths at fixed physical mass,
distance, redshift, emission normalization and dimensionless geometry.
Physical mass still enters through ``r_g``.

    F_bolo = ((r_o / M) r_g / D_A)^2 ∫ g_tot^4 I_em dΩ
           = ((r_o / M) r_g / D_L)^2 ∫ g_inf^4 I_em dΩ
    N_rate = ((r_o / M) r_g / D_A)^2 ∫ g_tot^3 N_em dΩ
           = (1 + z) ((r_o / M) r_g / D_L)^2 ∫ g_inf^3 N_em dΩ

The disc's angular area on the simulation sky scales as ``1 / (r_o / M)^2``,
so the camera-radius factor cancels exactly in the distant-camera
limit: the bolometric energy flux reduces to ``1 / D_L^2`` and the
photon rate to ``(1 + z) / D_L^2`` at any redshift.

The finite-camera approximation is independent of that unit conversion.
Pinhole coordinates store ``x = tan α``, with ``α`` the angle from the
optical axis. A ray through pixel radius ``x`` is assigned the distant
impact parameter ``b ≈ (r_o / M) x``. For a static Schwarzschild
observer the conserved impact parameter is instead

    b = (r_o / M) sin α / sqrt(1 - 2 M / r_o).

The relative error of the pinhole assignment is

    b_true / ((r_o / M) tan α) = cos α / sqrt(1 - 2 M / r_o).

At ``r_o = 40 M`` and a half-width of ``15 M`` the edge angle is
``α = arctan(15/40)``, so the impact-parameter ratio is about 0.961
and the solid-angle scale is off by about 8 percent. Production maps
at ``r_o ≥ 100 M`` keep that ratio within a few percent; the residual
camera-radius dependence is bounded separately from the unit conversion.

The rendered disc image stays full-frame in impact-parameter units of
``r_g``; the distance only scales each pixel's physical solid angle
``ΔΩ_phys = ΔΩ ((r_o / M) r_g / D_A)^2`` without zooming out.

Degeneracy note: for a power-law Fe Kα emissivity ``ε ∝ (r / M)^{-q}``
the emitted line normalization and the ``(r_g / D_A)^2`` pixel scale are
a single multiplicative constant, so ``(M, D_L)`` collapse into one free
line-flux normalization. Absolute thermal continua (Page–Thorne with a
physical ``(M, Ṁ)``) and angular-size / radiometric instruments use
``(M, D_L)`` separately, which is why the bridge keeps them explicit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad

from simularity.disc.observables import (
    DiscHitMap,
    angular_emission_factor,
    line_emissivity,
    resolve_geometric_mass,
)

# CODATA / IAU constants in cgs. c and the eV are exact SI definitions.
C_CM_S = 2.99792458e10
G_CGS = 6.6743e-8
M_SUN_G = 1.98847e33
PC_CM = 3.0856775814913673e18
MPC_CM = 1.0e6 * PC_CM
KEV_ERG = 1.602176634e-9

FE_KA_REST_KEV = 6.4


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("bridge parameters must be finite")


def gravitational_radius_cm(mass_msun: float) -> float:
    """``r_g = G M / c^2`` in cm for a mass in solar masses."""
    _finite(mass_msun)
    if mass_msun <= 0.0:
        raise ValueError("mass must be positive")
    return G_CGS * mass_msun * M_SUN_G / (C_CM_S * C_CM_S)


def static_schwarzschild_impact_parameter(
    camera_radius_over_m: float,
    alpha: float,
) -> float:
    """Conserved impact parameter ``b = (r_o / M) sin α / sqrt(1 - 2 M / r_o)``.

    ``alpha`` is the local angle from the optical axis at a static
    Schwarzschild observer. Lengths are already reduced by the geometric
    mass, so the result is in units of ``M``.
    """
    _finite(camera_radius_over_m, alpha)
    if camera_radius_over_m <= 2.0:
        raise ValueError("static Schwarzschild camera must sit outside r = 2 M")
    if not 0.0 <= alpha < 0.5 * math.pi:
        raise ValueError("pinhole angle must lie in [0, pi/2)")
    lapse = math.sqrt(1.0 - 2.0 / camera_radius_over_m)
    return camera_radius_over_m * math.sin(alpha) / lapse


def pinhole_impact_parameter(camera_radius_over_m: float, alpha: float) -> float:
    """Distant pinhole assignment ``b ≈ (r_o / M) tan α``."""
    _finite(camera_radius_over_m, alpha)
    if camera_radius_over_m <= 0.0:
        raise ValueError("camera radius must be positive")
    if not 0.0 <= alpha < 0.5 * math.pi:
        raise ValueError("pinhole angle must lie in [0, pi/2)")
    return camera_radius_over_m * math.tan(alpha)


def distant_camera_impact_ratio(camera_radius_over_m: float, alpha: float) -> float:
    """``b_true / b_pinhole = cos α / sqrt(1 - 2 M / r_o)``."""
    pinhole = pinhole_impact_parameter(camera_radius_over_m, alpha)
    if pinhole == 0.0:
        return 1.0 / math.sqrt(1.0 - 2.0 / camera_radius_over_m)
    return static_schwarzschild_impact_parameter(camera_radius_over_m, alpha) / pinhole


def luminosity_distance_mpc(
    redshift: float,
    *,
    h0_km_s_mpc: float = 70.0,
    omega_m: float = 0.3,
) -> float:
    """Flat-ΛCDM luminosity distance in Mpc.

    ``D_L = (1 + z) (c / H_0) ∫_0^z dz' / sqrt(Ω_m (1 + z')^3 + 1 - Ω_m)``.
    """
    _finite(redshift, h0_km_s_mpc, omega_m)
    if redshift < 0.0:
        raise ValueError("redshift must be non-negative")
    if h0_km_s_mpc <= 0.0 or not 0.0 < omega_m <= 1.0:
        raise ValueError("require H_0 > 0 and 0 < Ω_m <= 1")
    if redshift == 0.0:
        return 0.0
    omega_l = 1.0 - omega_m
    integral, _ = quad(
        lambda zp: 1.0 / math.sqrt(omega_m * (1.0 + zp) ** 3 + omega_l),
        0.0,
        redshift,
        epsabs=1.0e-14,
        epsrel=1.0e-12,
        limit=200,
    )
    hubble_mpc = (C_CM_S / 1.0e5) / h0_km_s_mpc
    return (1.0 + redshift) * hubble_mpc * integral


@dataclass(frozen=True)
class PhysicalBridge:
    """Explicit ``(M, D_L, z)`` bridge to physical photon and energy fluxes.

    ``mass_msun`` is the black-hole mass in solar masses, ``distance_l_mpc``
    the luminosity distance in Mpc, and ``redshift`` the cosmological
    redshift ``z``. All three stay explicit even though a power-law line
    emissivity collapses ``(M, D_L)`` into a single line-flux
    normalization (see the module docstring).
    """

    mass_msun: float
    distance_l_mpc: float
    redshift: float

    def __post_init__(self) -> None:
        _finite(self.mass_msun, self.distance_l_mpc, self.redshift)
        if self.mass_msun <= 0.0:
            raise ValueError("mass must be positive")
        if self.distance_l_mpc <= 0.0 and self.redshift != 0.0:
            raise ValueError("luminosity distance must be positive at z != 0")
        if self.distance_l_mpc < 0.0:
            raise ValueError("luminosity distance must be non-negative")
        if self.redshift < 0.0:
            raise ValueError("redshift must be non-negative")

    @property
    def r_g_cm(self) -> float:
        return gravitational_radius_cm(self.mass_msun)

    @property
    def distance_l_cm(self) -> float:
        return self.distance_l_mpc * MPC_CM

    @property
    def distance_a_cm(self) -> float:
        """Angular-diameter distance ``D_A = D_L / (1 + z)^2`` in cm."""
        return self.distance_l_cm / (1.0 + self.redshift) ** 2

    def solid_angle_scale(self, camera_radius_over_m: float) -> float:
        """``((r_o / M) r_g / D_A)^2`` converting pinhole ``ΔΩ`` to physical sr.

        ``camera_radius_over_m`` is the dimensionless camera radius
        ``r_o / M``. Its square cancels the ``1 / (r_o / M)^2`` of the
        disc's angular area on the simulation sky in the distant-camera
        limit. The finite-camera impact-parameter error is documented
        separately in the module docstring.
        """
        _finite(camera_radius_over_m)
        if camera_radius_over_m <= 0.0:
            raise ValueError("camera radius must be positive")
        if self.distance_a_cm == 0.0:
            raise ValueError("angular-diameter distance vanishes at z = 0 with D_L = 0")
        return (camera_radius_over_m * self.r_g_cm / self.distance_a_cm) ** 2

    def total_shift(self, g_inf):
        """Total shift ``g_tot = g_inf / (1 + z)``."""
        return np.asarray(g_inf, dtype=float) / (1.0 + self.redshift)

    def physical_solid_angle(self, delta_omega, camera_radius_over_m: float):
        """Physical pixel solid angle ``ΔΩ ((r_o / M) r_g / D_A)^2`` in sr."""
        return np.asarray(delta_omega, dtype=float) * self.solid_angle_scale(camera_radius_over_m)

    def observed_line_energy(self, g_inf, rest_energy: float = FE_KA_REST_KEV):
        """Observed line-photon energy ``g_inf E_rest / (1 + z)`` in keV."""
        _finite(rest_energy)
        if rest_energy <= 0.0:
            raise ValueError("rest energy must be positive")
        return self.total_shift(g_inf) * rest_energy

    def _line_emission(self, hit_map: DiscHitMap, q: float, angular_law: str):
        """Per-pixel ``(g_tot, ε f(μ), ΔΩ_phys)`` on disc hits."""
        if hit_map.g_inf is None:
            raise ValueError("hit map lacks g_inf; re-trace with an M6-aware backend")
        if hit_map.camera_radius is None:
            raise ValueError("hit map lacks camera_radius; re-trace with an M6-aware tracer")
        mass = resolve_geometric_mass(hit_map)
        camera_radius_over_m = float(hit_map.camera_radius) / mass
        _finite(q, camera_radius_over_m)
        hit = hit_map.hit & np.isfinite(hit_map.g_inf)
        g_tot = self.total_shift(hit_map.g_inf[hit])
        emissivity = line_emissivity(hit_map.r[hit] / mass, q) * angular_emission_factor(
            hit_map.mu_em[hit], angular_law
        )
        omega = self.physical_solid_angle(hit_map.delta_omega[hit], camera_radius_over_m)
        return hit, g_tot, emissivity, omega

    def line_photon_weights(
        self,
        hit_map: DiscHitMap,
        *,
        q: float = 3.0,
        angular_law: str = "isotropic",
        rest_energy: float = FE_KA_REST_KEV,
        emitted_norm: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-hit ``(E_obs, photon flux)`` for a delta line.

        Returns observed energies in keV and photon fluxes in
        ``photons s^-1 cm^-2`` per hit: ``g_tot^3 ε f(μ) ΔΩ_phys`` times
        ``emitted_norm`` (emitted photons ``s^-1 sr^-1``). ``g_tot`` enters
        inside the Liouville ``g^3`` photon-count factor.
        """
        _finite(emitted_norm)
        hit, g_tot, emissivity, omega = self._line_emission(hit_map, q, angular_law)
        centres = g_tot * rest_energy
        weights = emitted_norm * np.power(g_tot, 3) * emissivity * omega
        return centres, weights

    def line_energy_weights(
        self,
        hit_map: DiscHitMap,
        *,
        q: float = 3.0,
        angular_law: str = "isotropic",
        rest_energy: float = FE_KA_REST_KEV,
        emitted_norm: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-hit ``(E_obs, energy flux)`` for a delta line.

        Energy fluxes in ``keV s^-1 cm^-2`` per hit: ``g_tot^4 ε f(μ)
        ΔΩ_phys`` times ``emitted_norm`` (emitted ``keV s^-1 sr^-1``).
        ``g_tot`` enters inside the Liouville ``g^4`` energy factor.
        """
        _finite(emitted_norm)
        hit, g_tot, emissivity, omega = self._line_emission(hit_map, q, angular_law)
        centres = g_tot * rest_energy
        weights = emitted_norm * np.power(g_tot, 4) * emissivity * omega
        return centres, weights

    def binned_line_photon_flux(
        self,
        hit_map: DiscHitMap,
        energy_edges,
        *,
        q: float = 3.0,
        angular_law: str = "isotropic",
        rest_energy: float = FE_KA_REST_KEV,
        emitted_norm: float = 1.0,
    ) -> np.ndarray:
        """Line photon flux binned on ``energy_edges`` (``photons s^-1 cm^-2``).

        Every sharp line photon is deposited in the single bin containing
        its observed energy; bin midpoints are never sampled.
        """
        edges = _energy_edges(energy_edges)
        centres, weights = self.line_photon_weights(
            hit_map,
            q=q,
            angular_law=angular_law,
            rest_energy=rest_energy,
            emitted_norm=emitted_norm,
        )
        return _bin_delta_weights(edges, centres, weights)

    def binned_line_energy_flux(
        self,
        hit_map: DiscHitMap,
        energy_edges,
        *,
        q: float = 3.0,
        angular_law: str = "isotropic",
        rest_energy: float = FE_KA_REST_KEV,
        emitted_norm: float = 1.0,
    ) -> np.ndarray:
        """Line energy flux binned on ``energy_edges`` (``keV s^-1 cm^-2``)."""
        edges = _energy_edges(energy_edges)
        centres, weights = self.line_energy_weights(
            hit_map,
            q=q,
            angular_law=angular_law,
            rest_energy=rest_energy,
            emitted_norm=emitted_norm,
        )
        return _bin_delta_weights(edges, centres, weights)

    def bolometric_line_energy_flux(
        self,
        hit_map: DiscHitMap,
        *,
        q: float = 3.0,
        angular_law: str = "isotropic",
        emitted_norm: float = 1.0,
    ) -> float:
        """Bolometric observed line energy flux (``keV s^-1 cm^-2``)."""
        _, weights = self.line_energy_weights(
            hit_map, q=q, angular_law=angular_law, emitted_norm=emitted_norm
        )
        return float(np.sum(weights))

    def total_line_photon_rate(
        self,
        hit_map: DiscHitMap,
        *,
        q: float = 3.0,
        angular_law: str = "isotropic",
        emitted_norm: float = 1.0,
    ) -> float:
        """Bolometric observed line photon rate (``photons s^-1 cm^-2``)."""
        _, weights = self.line_photon_weights(
            hit_map, q=q, angular_law=angular_law, emitted_norm=emitted_norm
        )
        return float(np.sum(weights))


def _energy_edges(energy_edges) -> np.ndarray:
    edges = np.asarray(energy_edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2:
        raise ValueError("energy edges must be a one-dimensional array of length >= 2")
    if np.any(~np.isfinite(edges)) or np.any(edges <= 0.0) or np.any(np.diff(edges) <= 0.0):
        raise ValueError("energy edges must be finite, positive and strictly increasing")
    return edges


def _bin_delta_weights(edges: np.ndarray, centres: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Bin delta-like ``(centre, weight)`` pairs; out-of-range centres drop."""
    out = np.zeros(edges.size - 1, dtype=float)
    if centres.size == 0:
        return out
    in_range = (centres >= edges[0]) & (centres < edges[-1])
    if not np.any(in_range):
        return out
    index = np.searchsorted(edges, centres[in_range], side="right") - 1
    index = np.clip(index, 0, out.size - 1)
    np.add.at(out, index, weights[in_range])
    return out
