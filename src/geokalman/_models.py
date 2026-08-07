"""Constant-velocity motion model with continuous white-noise acceleration.

State vector is ``[east, north, v_east, v_north]`` in meters and meters/second.

The process noise is the exact discretization of a continuous-time model whose
acceleration is white noise with power spectral density ``q`` (m^2/s^3):

    Q(dt) = q * [[dt^3/3,      0, dt^2/2,      0],
                 [     0, dt^3/3,      0, dt^2/2],
                 [dt^2/2,      0,     dt,      0],
                 [     0, dt^2/2,      0,     dt]]

Because this is closed-form in ``dt``, irregular sampling needs no special
handling: a long gap inflates uncertainty by exactly the right amount.
"""

from __future__ import annotations

import numpy as np


def transition(dt):
    """State transition matrices ``F(dt)``, shape ``(..., 4, 4)``."""
    dt = np.asarray(dt, dtype=float)
    f = np.zeros(dt.shape + (4, 4), dtype=float)
    idx = np.arange(4)
    f[..., idx, idx] = 1.0
    f[..., 0, 2] = dt
    f[..., 1, 3] = dt
    return f


def process_noise(dt, q):
    """Discrete process noise ``Q(dt, q)``, shape ``(..., 4, 4)``."""
    dt = np.asarray(dt, dtype=float)
    q = float(q)
    if q < 0.0:
        raise ValueError(f"process noise q must be non-negative, got {q}")

    dt2 = dt * dt
    dt3 = dt2 * dt

    qm = np.zeros(dt.shape + (4, 4), dtype=float)
    pos = q * dt3 / 3.0
    cross = q * dt2 / 2.0
    vel = q * dt

    qm[..., 0, 0] = qm[..., 1, 1] = pos
    qm[..., 2, 2] = qm[..., 3, 3] = vel
    qm[..., 0, 2] = qm[..., 2, 0] = cross
    qm[..., 1, 3] = qm[..., 3, 1] = cross
    return qm
