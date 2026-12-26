"""Interferometric and other instrument layers on calibrated sky images.

``simularity.instruments.eht`` samples complex Fourier visibilities, closure
phases and a nominal restoring beam for 230 GHz VLBI comparisons.
``simularity.instruments.eye`` is the finite-observer human-eye radiometric
camera.
"""

from simularity.instruments import eht, eye

__all__ = ["eht", "eye"]
