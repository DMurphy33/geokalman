"""Rauch-Tung-Striebel backward smoothing recursion."""

from __future__ import annotations

import numpy as np


def _symmetrize(p):
    return 0.5 * (p + p.T)


def rts(fp):
    """Smooth a :class:`~geokalman._filter.ForwardPass`.

    Returns ``(x_smooth, p_smooth)`` with shapes ``(n, 4)`` and ``(n, 4, 4)``.

    The gain is formed as ``C = P_post F' P_prior^-1``, evaluated via a solve on
    the symmetric prior covariance rather than an explicit inverse.
    """
    n = fp.t.shape[0]
    xs = np.array(fp.x_post, dtype=float, copy=True)
    ps = np.array(fp.p_post, dtype=float, copy=True)

    for k in range(n - 2, -1, -1):
        f_next = fp.f[k + 1]
        p_pred = fp.p_prior[k + 1]

        # C' = P_pred^-1 F P_post  (both covariances symmetric)
        gain = np.linalg.solve(p_pred, f_next @ fp.p_post[k]).T

        xs[k] = fp.x_post[k] + gain @ (xs[k + 1] - fp.x_prior[k + 1])
        ps[k] = _symmetrize(
            fp.p_post[k] + gain @ (ps[k + 1] - p_pred) @ gain.T
        )

    return xs, ps
