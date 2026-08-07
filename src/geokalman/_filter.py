"""Forward Kalman filter pass over an irregular time grid.

Grid points may be measurement-free (``has_meas[k] == False``); those are pure
prediction steps, which is how query-time resampling is implemented.

The filter starts from a diffuse prior rather than seeding from the first
measurement, so that the first posit's covariance is used exactly once and grid
points preceding the first measurement are handled uniformly.
"""

from __future__ import annotations

import math

import numpy as np

from . import _models

_LOG_2PI = math.log(2.0 * math.pi)
_H = np.zeros((2, 4))
_H[0, 0] = 1.0
_H[1, 1] = 1.0


def _symmetrize(p):
    return 0.5 * (p + p.T)


class ForwardPass:
    """Stored quantities from the forward pass, consumed by the RTS smoother."""

    __slots__ = ("t", "x_prior", "p_prior", "x_post", "p_post", "f", "loglik", "gated")

    def __init__(self, t, x_prior, p_prior, x_post, p_post, f, loglik, gated):
        self.t = t
        self.x_prior = x_prior
        self.p_prior = p_prior
        self.x_post = x_post
        self.p_post = p_post
        self.f = f
        self.loglik = loglik
        self.gated = gated


def forward(
    t,
    z,
    r,
    has_meas,
    q,
    initial_speed_std=50.0,
    initial_position_std=1.0e6,
    gate=None,
):
    """Run the forward filter.

    Parameters
    ----------
    t : (n,) float array of strictly increasing times in seconds.
    z : (n, 2) measured east/north in meters (ignored where ``has_meas`` is False).
    r : (n, 2, 2) measurement covariances in meters^2.
    has_meas : (n,) bool array.
    q : acceleration PSD in m^2/s^3.
    gate : optional chi-square threshold on the squared Mahalanobis distance
        (2 dof). Measurements exceeding it are skipped and flagged.
    """
    t = np.asarray(t, dtype=float)
    z = np.asarray(z, dtype=float)
    r = np.asarray(r, dtype=float)
    has_meas = np.asarray(has_meas, dtype=bool)
    n = t.shape[0]

    x_prior = np.zeros((n, 4))
    p_prior = np.zeros((n, 4, 4))
    x_post = np.zeros((n, 4))
    p_post = np.zeros((n, 4, 4))
    f_all = np.zeros((n, 4, 4))
    gated = np.zeros(n, dtype=bool)
    f_all[0] = np.eye(4)

    # Diffuse prior: position essentially unknown, speed bounded by a prior std.
    x = np.zeros(4)
    p = np.diag(
        [
            initial_position_std**2,
            initial_position_std**2,
            initial_speed_std**2,
            initial_speed_std**2,
        ]
    )

    dt = np.diff(t)
    f_steps = _models.transition(dt)
    q_steps = _models.process_noise(dt, q)

    loglik = 0.0
    eye4 = np.eye(4)

    for k in range(n):
        if k > 0:
            fk = f_steps[k - 1]
            x = fk @ x
            p = _symmetrize(fk @ p @ fk.T + q_steps[k - 1])
            f_all[k] = fk

        x_prior[k] = x
        p_prior[k] = p

        if has_meas[k]:
            y = z[k] - _H @ x
            s = _H @ p @ _H.T + r[k]
            s = _symmetrize(s)

            try:
                s_chol = np.linalg.cholesky(s)
            except np.linalg.LinAlgError as exc:  # pragma: no cover - defensive
                raise np.linalg.LinAlgError(
                    f"innovation covariance not positive definite at index {k}"
                ) from exc

            alpha = np.linalg.solve(s_chol, y)
            mahal = float(alpha @ alpha)

            if gate is not None and mahal > gate:
                gated[k] = True
            else:
                log_det = 2.0 * float(np.sum(np.log(np.diag(s_chol))))
                loglik += -0.5 * (2.0 * _LOG_2PI + log_det + mahal)

                s_inv = np.linalg.inv(s)
                gain = p @ _H.T @ s_inv
                x = x + gain @ y
                # Joseph form: stable under eccentric R and diffuse priors.
                imkh = eye4 - gain @ _H
                p = _symmetrize(imkh @ p @ imkh.T + gain @ r[k] @ gain.T)

        x_post[k] = x
        p_post[k] = p

    return ForwardPass(t, x_prior, p_prior, x_post, p_post, f_all, loglik, gated)
