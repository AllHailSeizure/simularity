"""Physical cameras in Cartesian Kerr–Schild coordinates.

A local direction points toward the apparent source. The future-directed
photon momentum is opposite that direction and is normalised to unit
energy measured by the observer, ``-p · u_obs = 1``.

Off-axis observers reuse :class:`simularity.bl.observer.observer.Observer` and push the
resulting tetrad through the chart Jacobian, so static, ZAMO, boosted,
infalling and circular launches match the Boyer–Lindquist camera. On the
spin axis the Cartesian chart supplies a regular orthonormal basis. The
default north-pole basis is the ``θ_o → 0⁺`` limit of the ``φ_o = 0``
Boyer–Lindquist tetrad. At infinity, and for zero spin, that limit puts
image ``+x`` along ``+ŷ`` and image ``+y`` along ``-x̂``. Circular
prograde and retrograde orbits do not exist on the axis. Static and ZAMO
observers coincide there because ``ω = 0``. An optional camera roll rotates
the spatial triad around the optical axis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simularity.bl.geodesic.metric import check_exterior, metric_at
from simularity.bl.observer.observer import Event, Observer, boost
from simularity.ks.charts import (
    BLEvent,
    KSEvent,
    bl_to_ks,
    bl_embedding,
    jacobian_bl_to_ks,
    ks_to_bl,
    transform_vector_bl_to_ks,
)
from simularity.ks.geometry import (
    Geometry,
    axial_angular_momentum,
    delta_phi,
    inverse_metric,
    kerr_radius,
    killing_energy,
    metric,
    principal_null_covector,
    time_shift,
)


MODELS = ("zamo", "static", "infall", "prograde", "retrograde", "boost")


def pinhole_view(x: float, y: float, *, outward: bool = False, yaw: float = 0.0) -> np.ndarray:
    """Unit source direction, with yaw in radians toward +e_phi about image +y."""
    sign = 1.0 if outward else -1.0
    radial, azimuthal = sign, -sign * x
    if yaw:
        angle = math.remainder(yaw, math.tau)
        c, s = (-1.0, 0.0) if abs(angle) == math.pi else (math.cos(angle), math.sin(angle))
        radial, azimuthal = c * radial + s * azimuthal, c * azimuthal - s * radial
    direction = np.array([radial, -y, azimuthal], dtype=float)
    return direction / np.linalg.norm(direction)


@dataclass(frozen=True)
class LocalLaunch:
    """Future photon at the camera, with ``-p · u_obs = 1``."""

    p_cov: np.ndarray
    p_up: np.ndarray
    E: float
    Lz: float
    bl_momentum: np.ndarray | None = None


def _on_axis(x: float, y: float) -> bool:
    return x == 0.0 and y == 0.0


def direction_in_unrolled_frame(direction, roll: float) -> np.ndarray:
    """Express a rolled camera direction in the unrolled tetrad.

    ``CartesianObserver`` stores the rolled frame, so a local direction is
    measured against the rolled ``e_θ`` and ``e_φ``. The Boyer–Lindquist
    camera has no roll. This inverse rotation is the same physical ray in
    that unrolled basis:

        n_θ' = n_θ cos(roll) − n_φ sin(roll)
        n_φ' = n_θ sin(roll) + n_φ cos(roll)
    """
    n = np.asarray(direction, dtype=float)
    if n.shape != (3,):
        raise ValueError("expected a three-component local direction")
    if roll == 0.0:
        return n
    cosine = math.cos(roll)
    sine = math.sin(roll)
    return np.array(
        [n[0], n[1] * cosine - n[2] * sine, n[1] * sine + n[2] * cosine],
        dtype=float,
    )


def _roll_frame(frame: np.ndarray, roll: float) -> np.ndarray:
    """Rotate ``e_θ`` and ``e_φ`` around the optical axis ``e_r``.

    Positive roll turns image ``+x`` toward image ``+y``. The optical axis
    itself is unchanged, so a circular shadow stays circular.
    """
    cosine = math.cos(roll)
    sine = math.sin(roll)
    rolled = np.array(frame, dtype=float, copy=True)
    e_theta = rolled[2].copy()
    e_phi = rolled[3].copy()
    rolled[2] = cosine * e_theta + sine * e_phi
    rolled[3] = -sine * e_theta + cosine * e_phi
    return rolled


def _project_orthogonal(metric_cov: np.ndarray, vector: np.ndarray, axis: np.ndarray) -> np.ndarray:
    denom = axis @ metric_cov @ axis
    return vector - (vector @ metric_cov @ axis) / denom * axis


def _orthonormalize_spatial(
    metric_cov: np.ndarray, u: np.ndarray, seeds: list[np.ndarray]
) -> list[np.ndarray]:
    basis: list[np.ndarray] = []
    for seed in seeds:
        vector = _project_orthogonal(metric_cov, np.asarray(seed, dtype=float), u)
        for previous in basis:
            vector = vector - (vector @ metric_cov @ previous) * previous
        norm2 = vector @ metric_cov @ vector
        if norm2 <= 0.0:
            raise RuntimeError("spatial seed is not spacelike after projection")
        basis.append(vector / math.sqrt(norm2))
    return basis


def axis_limit_seeds(geometry: Geometry, r: float, z: float) -> list[np.ndarray]:
    """Coordinate seeds for the ``φ_o = 0`` Boyer–Lindquist tetrad on the axis.

    As ``θ_o → 0⁺`` the spatial directions of ``∂_θ`` and ``∂_φ`` approach a
    definite pair in the ``xy`` plane. At infinity, and whenever ``a = 0``,
    that pair is ``+x̂`` and ``+ŷ``, so image ``+x`` lies along ``+ŷ`` and
    image ``+y`` along ``-x̂``. At finite Kerr radius the ingoing embedding
    rotates the pair by ``O(a/r)``. Using the rotated limit keeps the C7
    camera continuous, with zero roll offset as ``θ_o → 0``.
    """
    psi = 0.0 if geometry.flat else -delta_phi(geometry, r)
    dx = r * math.cos(psi) - geometry.a * math.sin(psi)
    dy = r * math.sin(psi) + geometry.a * math.cos(psi)
    if z >= 0.0:
        # North pole, θ → 0⁺: e_r along +z, e_θ along (dx, dy), e_φ along (-dy, dx).
        return [
            np.array([0.0, 0.0, 0.0, 1.0]),
            np.array([0.0, dx, dy, 0.0]),
            np.array([0.0, -dy, dx, 0.0]),
        ]
    # South pole, θ → π⁻: e_r along -z and e_θ reverses with cos θ.
    return [
        np.array([0.0, 0.0, 0.0, -1.0]),
        np.array([0.0, -dx, -dy, 0.0]),
        np.array([0.0, -dy, dx, 0.0]),
    ]


def _static_zamo_velocity(geometry: Geometry, r: float, theta: float) -> tuple[np.ndarray, float, float]:
    """ZAMO 4-velocity in BL components, plus lapse and ω. Valid on the axis."""
    sin_th = math.sin(theta)
    cos_th = math.cos(theta)
    if theta == 0.0 or theta == math.pi or sin_th == 0.0:
        # Axis: g_tφ = g_φφ = 0, ω = 0, u^t = sqrt(Σ / Δ).
        sigma = r * r + geometry.a * geometry.a
        delta = geometry.delta(r) if not geometry.flat else 1.0
        if geometry.flat:
            return np.array([1.0, 0.0, 0.0, 0.0]), 1.0, 0.0
        lapse = math.sqrt(delta / sigma)
        return np.array([1.0 / lapse, 0.0, 0.0, 0.0]), lapse, 0.0
    g = metric_at(geometry.M, geometry.a, r, sin_th, cos_th, geometry.charge)
    lapse = math.sqrt(-1.0 / g.gtt)
    omega = -g.g_tphi / g.g_phph
    return np.array([1.0 / lapse, 0.0, 0.0, omega / lapse]), lapse, omega


def _regular_infall_frame(geometry, r, theta, phi):
    """Push the E=1, Lz=0 infalling ZAMO-boost frame into regular KS.

    Write P=r²+a², D=2Mr-Q², B=√(DP), Σ=r²+a²cos²θ,
    A=B²+ΔΣ. In ingoing KS, u^T=(A-DB)/(ΣΔ) and
    u^ψ=a(D-B)/(ΣΔ). Cancel Δ analytically using
    B-D=DΔ/(B+D); the same cancellation applies to e_r.
    """
    a = geometry.a
    sine = math.sin(theta) if 0.0 < theta < math.pi else 0.0
    cosine = math.cos(theta)
    x, y, _, psi = bl_embedding(geometry, r, theta, phi)
    cp, sp = math.cos(psi), math.sin(psi)
    p = r*r + a*a
    d = 2.0*geometry.M*r - geometry.charge**2
    sigma = r*r + a*a*cosine*cosine
    b = math.sqrt(d*p)
    delta = geometry.delta(r)
    w = math.sqrt(b*b + delta*sigma)
    ratio = d / (sigma*(b+d))
    ut = 1.0 + b*ratio
    er = np.array([sine*cp, sine*sp, cosine])
    ephi = np.array([-y, x, 0.0])
    e_theta = np.array([(r*cp-a*sp)*cosine, (r*sp+a*cp)*cosine, -r*sine])
    # Divide out sin θ analytically; this also gives the exact-axis limit.
    e_phi_over_sin = np.array([-(r*sp+a*cp), r*cp-a*sp, 0.0])
    frame = np.array([
        np.r_[ut, -b/sigma*er - a*ratio*ephi],
        np.r_[-w*ratio, w/sigma*er + a*ut/w*ephi],
        np.r_[0.0, e_theta/math.sqrt(sigma)],
        np.r_[0.0, e_phi_over_sin*math.sqrt(sigma)/w],
    ])
    return frame, np.array([-b/w, 0.0, 0.0]), math.sqrt(delta*sigma)/w


class CartesianObserver:
    """Observer and camera triad in ingoing Cartesian Kerr–Schild coordinates.

    ``direction`` arguments to :meth:`launch` are unit source directions in
    the local ``(e_r, e_θ, e_φ)`` triad, matching :meth:`simularity.bl.observer.observer.Observer.launch`.
    """

    def __init__(
        self,
        geometry: Geometry,
        x: float,
        y: float,
        z: float,
        model: str = "zamo",
        beta=None,
        T: float = 0.0,
        bl_event: Event | None = None,
        roll: float = 0.0,
    ):
        self.geometry = geometry
        self.model = model
        self.roll = float(roll)
        if not math.isfinite(self.roll):
            raise ValueError("camera roll must be finite")
        self.event = KSEvent(T, float(x), float(y), float(z))
        r = kerr_radius(x, y, z, geometry.a)
        if geometry.flat:
            if r <= 0.0:
                raise ValueError("observer must be exterior to the outer horizon")
        else:
            check_exterior(geometry.M, geometry.a, r, geometry.charge)
        if model not in MODELS:
            raise ValueError("unknown observer model")
        if model != "boost" and beta is not None:
            raise ValueError("explicit beta requires model='boost'")
        self.r = r
        self.metric = metric(geometry, x, y, z)
        self.inverse_metric = inverse_metric(geometry, x, y, z)
        if _on_axis(x, y):
            self._init_axis(model, beta)
        else:
            self._init_from_bl(model, beta, bl_event)
        if self.roll != 0.0:
            self.frame = _roll_frame(self.frame, self.roll)
        gram = self.frame @ self.metric @ self.frame.T
        if np.max(np.abs(gram - np.diag([-1.0, 1.0, 1.0, 1.0]))) > 1e-10:
            raise RuntimeError("Cartesian camera frame is not orthonormal")
        self.u = self.frame[0]
        self.stored_ks = False

    @classmethod
    def from_ks(
        cls,
        geometry: Geometry,
        x: float,
        y: float,
        z: float,
        frame,
        T: float = 0.0,
        *,
        interior_margin: float | None = None,
    ) -> CartesianObserver:
        """Restore a camera from a pure ingoing KS event and orthonormal tetrad.

        The frame rows are ``(u, e1, e2, e3)`` in Cartesian KS components,
        for example from a parallel-transported infalling worldline. No BL
        chart conversion or exterior observer prescription is applied. The
        between-horizons region is supported, but the Cauchy horizon and
        the extremal interior are outside this camera's domain.
        """
        observer = cls.__new__(cls)
        observer.geometry = geometry
        observer.model = "ks"
        observer.roll = 0.0
        observer.stored_ks = True
        observer.event = KSEvent(float(T), float(x), float(y), float(z))
        if not math.isfinite(observer.event.T):
            raise ValueError("camera time must be finite")
        r = kerr_radius(observer.event.x, observer.event.y, observer.event.z, geometry.a)
        if geometry.flat:
            if r <= 0.0:
                raise ValueError("stored camera requires a nonzero radius")
            observer.interior_stop = None
        else:
            r_plus, r_minus = geometry.horizons()
            gap = r_plus - r_minus
            margin = min(1e-3 * geometry.M, 0.25 * gap) if interior_margin is None else float(interior_margin)
            if interior_margin is not None and (not math.isfinite(margin) or margin <= 0.0):
                raise ValueError("interior margin must be positive and finite")
            observer.interior_stop = r_minus + margin
            if r <= r_plus and (gap <= 0.0 or not r_minus < observer.interior_stop < r_plus or r <= observer.interior_stop):
                raise ValueError("stored camera must stay outside the inner-horizon stop radius")
        observer.r = r
        observer.metric = metric(geometry, observer.event.x, observer.event.y, observer.event.z)
        observer.inverse_metric = inverse_metric(
            geometry, observer.event.x, observer.event.y, observer.event.z
        )
        tetrad = np.array(frame, dtype=float, copy=True)
        if tetrad.shape != (4, 4) or not np.isfinite(tetrad).all():
            raise ValueError("stored Kerr-Schild tetrad must be a finite 4x4 matrix")
        observer.frame = tetrad
        gram = observer.frame @ observer.metric @ observer.frame.T
        if not np.isfinite(gram).all() or np.max(np.abs(gram - np.diag([-1.0, 1.0, 1.0, 1.0]))) > 1e-10:
            raise RuntimeError("Cartesian camera frame is not orthonormal")
        observer.u = observer.frame[0]
        orientation = (
            observer.u[0] if geometry.flat else float(
                principal_null_covector(geometry, observer.event.x, observer.event.y, observer.event.z) @ observer.u
            )
        )
        if not math.isfinite(orientation) or orientation <= 0.0:
            raise ValueError("stored Kerr-Schild four-velocity must be future-directed")
        observer.beta = np.zeros(3, dtype=float)
        observer.stable = None
        observer.jacobian = None
        observer.bl_event = None
        observer.on_axis = _on_axis(observer.event.x, observer.event.y)
        observer.lapse = None
        return observer

    @classmethod
    def from_bl(
        cls,
        event: Event,
        model: str = "zamo",
        beta=None,
        t: float = 0.0,
        roll: float = 0.0,
    ) -> CartesianObserver:
        """Build the Cartesian camera that matches a Boyer–Lindquist event."""
        geometry = Geometry(event.M, event.a, event.charge)
        if event.theta == 0.0 or event.theta == math.pi:
            # sin(π) is not exactly zero, so pin the axis before the embedding.
            z = event.r if event.theta == 0.0 else -event.r
            T = t + time_shift(geometry, event.r)
            observer = cls(geometry, 0.0, 0.0, z, model, beta, T=T, roll=roll)
            observer.bl_event = event
            return observer
        ks = bl_to_ks(geometry, BLEvent(t, event.r, event.theta, event.phi))
        observer = cls(geometry, ks.x, ks.y, ks.z, model, beta, T=ks.T, bl_event=event, roll=roll)
        observer.bl_event = event
        return observer

    def _init_from_bl(self, model: str, beta, bl_event: Event | None = None) -> None:
        if bl_event is None:
            bl = ks_to_bl(self.geometry, self.event)
            bl_event = Event(
                self.geometry.M, self.geometry.a, bl.r, bl.theta, bl.phi, self.geometry.charge
            )
        self.bl_event = bl_event
        jac = jacobian_bl_to_ks(
            self.geometry, self.bl_event.r, self.bl_event.theta, self.bl_event.phi
        )
        self.jacobian = jac
        if model == "infall" and not self.geometry.flat:
            self.frame, self.beta, self.lapse = _regular_infall_frame(
                self.geometry, self.bl_event.r, self.bl_event.theta, self.bl_event.phi
            )
            self.stable = None
        else:
            source = Observer(self.bl_event, model, beta)
            self.beta = np.array(source.beta, dtype=float)
            self.stable = source.stable
            self.frame = np.vstack(
                [transform_vector_bl_to_ks(jac, source.frame[i]) for i in range(4)]
            )
        self.on_axis = False

    def _init_axis(self, model: str, beta) -> None:
        if model in ("prograde", "retrograde"):
            raise ValueError(
                "prograde and retrograde circular orbits do not exist on the spin axis"
            )
        theta = 0.0 if self.event.z >= 0.0 else math.pi
        if model == "infall" and not self.geometry.flat:
            self.frame, self.beta, self.lapse = _regular_infall_frame(
                self.geometry, self.r, theta, 0.0
            )
            self.stable = None
            self.jacobian = None
            self.bl_event = None
            self.on_axis = True
            return
        zamo_bl, lapse, omega = _static_zamo_velocity(self.geometry, self.r, theta)
        if omega != 0.0:
            raise RuntimeError("axisymmetric frame dragging must vanish on the spin axis")
        g = self.metric
        # u = ∂_T / sqrt(-g_TT) on the axis, matching the Boyer–Lindquist ZAMO.
        u = np.array([zamo_bl[0], 0.0, 0.0, 0.0])
        spatial = _orthonormalize_spatial(g, u, axis_limit_seeds(self.geometry, self.r, self.event.z))
        zamo = np.vstack([u, *spatial])
        if model == "static":
            # On the axis ω = 0, so a static observer is the ZAMO.
            beta = (0.0, 0.0, 0.0)
        elif model == "zamo":
            beta = (0.0, 0.0, 0.0)
        elif model == "infall":
            if self.geometry.flat:
                raise ValueError("infall requires a black hole")
        elif model == "boost":
            if beta is None:
                raise ValueError("boost model requires beta")
        self.beta = np.asarray(beta, dtype=float)
        self.frame = boost(self.beta) @ zamo
        self.stable = None
        self.jacobian = None
        self.bl_event = None
        self.on_axis = True
        self.lapse = lapse

    def launch(self, direction) -> LocalLaunch:
        """Future photon opposite the unit source direction, with ``-p·u = 1``."""
        n = np.asarray(direction, dtype=float)
        if n.shape != (3,) or not np.isfinite(n).all() or abs(n @ n - 1.0) > 1e-12:
            raise ValueError("expected unit viewing direction")
        p_up = self.u - n @ self.frame[1:]
        p_cov = self.metric @ p_up
        if abs(p_cov @ self.u + 1.0) > 1e-12:
            # Re-impose the observer normalisation against roundoff.
            p_cov = p_cov / (-p_cov @ self.u)
            p_up = self.inverse_metric @ p_cov
        E = killing_energy(p_cov)
        Lz = axial_angular_momentum(p_cov, self.event.x, self.event.y)
        bl_momentum = None
        if self.jacobian is not None:
            bl_momentum = self.jacobian.T @ p_cov
        return LocalLaunch(p_cov=p_cov, p_up=p_up, E=E, Lz=Lz, bl_momentum=bl_momentum)

    def pointing(self, *, outward: bool = False) -> np.ndarray:
        """Unit source direction along the local radial axis."""
        sign = 1.0 if outward else -1.0
        return np.array([sign, 0.0, 0.0])
