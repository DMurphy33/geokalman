"""Error-ellipse <-> 2x2 covariance conversions.

Orientation is a bearing: degrees clockwise from North, giving the direction of
the semi-major axis. In the ENU frame used by this package the axis unit vectors
are therefore::

    u = [sin(beta), cos(beta)]     # semi-major
    v = [cos(beta), -sin(beta)]    # semi-minor

Ellipse lengths carry a confidence level. A p-confidence 2D ellipse has axes
``k`` times the 1-sigma axes, with ``k = sqrt(-2 ln(1 - p))``; covariance is
built from the 1-sigma values, so lengths are divided by ``k`` going in and
multiplied by it coming back out.
"""

from __future__ import annotations

import math

import numpy as np

_SIGMA_ALIASES = {"sigma", "1-sigma", "1sigma", "std", "stddev"}


def confidence_scale(confidence):
    """Factor ``k`` relating stated ellipse axes to 1-sigma axes.

    ``confidence="sigma"`` gives 1.0; a probability such as ``0.95`` gives
    ``sqrt(-2 ln(1 - p))``.
    """
    if isinstance(confidence, str):
        if confidence.lower() in _SIGMA_ALIASES:
            return 1.0
        raise ValueError(
            f"unknown confidence {confidence!r}; use 'sigma' or a probability in (0, 1)"
        )
    p = float(confidence)
    if not 0.0 < p < 1.0:
        raise ValueError(f"confidence probability must be in (0, 1), got {p}")
    return math.sqrt(-2.0 * math.log(1.0 - p))


def ellipse_to_cov(semi_major, semi_minor, orientation_deg, scale=1.0):
    """Ellipse parameters to ``(..., 2, 2)`` covariance matrices in ENU meters."""
    a = np.asarray(semi_major, dtype=float) / scale
    b = np.asarray(semi_minor, dtype=float) / scale
    beta = np.radians(np.asarray(orientation_deg, dtype=float))

    sin_b, cos_b = np.sin(beta), np.cos(beta)
    a2, b2 = a**2, b**2

    cov = np.empty(np.broadcast(a2, b2, beta).shape + (2, 2), dtype=float)
    cov[..., 0, 0] = a2 * sin_b**2 + b2 * cos_b**2
    cov[..., 1, 1] = a2 * cos_b**2 + b2 * sin_b**2
    cov[..., 0, 1] = cov[..., 1, 0] = (a2 - b2) * sin_b * cos_b
    return cov


def cov_to_ellipse(cov, scale=1.0):
    """Inverse of :func:`ellipse_to_cov`.

    Returns ``(semi_major, semi_minor, orientation_deg)`` with orientation as a
    bearing in ``[0, 180)`` -- the axis is undirected, so the two antipodal
    bearings are equivalent and the lower one is reported.
    """
    cov = np.asarray(cov, dtype=float)
    # eigh returns ascending eigenvalues for symmetric input.
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.clip(eigvals, 0.0, None)

    semi_minor = np.sqrt(eigvals[..., 0]) * scale
    semi_major = np.sqrt(eigvals[..., 1]) * scale

    east = eigvecs[..., 0, 1]
    north = eigvecs[..., 1, 1]
    orientation = np.degrees(np.arctan2(east, north)) % 180.0
    return semi_major, semi_minor, orientation
