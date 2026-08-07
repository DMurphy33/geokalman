"""Public entry points: :func:`filter` and :func:`smooth`."""

from __future__ import annotations

import numpy as np

from . import _ellipse, _frames, _smoother
from ._filter import forward
from ._result import Result

_TIME_TOL = 1.0e-9


def _fuse_duplicates(t, z, r):
    """Merge posits sharing a timestamp by covariance-weighted (information) fusion.

    Two simultaneous fixes are real information, so they are combined rather
    than one being discarded.
    """
    uniq, inverse = np.unique(t, return_inverse=True)
    if uniq.size == t.size:
        return t, z, r

    inverse = inverse.ravel()
    r_inv = np.linalg.inv(r)
    info = np.zeros((uniq.size, 2, 2))
    info_vec = np.zeros((uniq.size, 2))
    np.add.at(info, inverse, r_inv)
    np.add.at(info_vec, inverse, np.einsum("nij,nj->ni", r_inv, z))

    r_fused = np.linalg.inv(info)
    z_fused = np.einsum("mij,mj->mi", r_fused, info_vec)
    return uniq, z_fused, r_fused


def _snap(query, t, tol=_TIME_TOL):
    """Snap query times onto sample times when they coincide to within ``tol``."""
    if t.size == 0:
        return query
    hi = np.clip(np.searchsorted(t, query), 0, t.size - 1)
    lo = np.clip(hi - 1, 0, t.size - 1)
    nearest = np.where(np.abs(t[hi] - query) <= np.abs(t[lo] - query), hi, lo)
    coincident = np.abs(t[nearest] - query) <= tol
    return np.where(coincident, t[nearest], query)


def _build_grid(t, z, r, seconds):
    """Merge measurement-free query times into the sample grid."""
    snapped = _snap(seconds, t)
    extra = np.unique(snapped[~np.isin(snapped, t)])
    grid = np.sort(np.concatenate([t, extra]))

    at_sample = np.searchsorted(grid, t)
    has_meas = np.zeros(grid.size, dtype=bool)
    has_meas[at_sample] = True

    z_grid = np.zeros((grid.size, 2))
    z_grid[at_sample] = z
    r_grid = np.tile(np.eye(2), (grid.size, 1, 1))
    r_grid[at_sample] = r

    return grid, z_grid, r_grid, has_meas, np.searchsorted(grid, snapped)


def _run(track, q, at, do_smooth, gate, initial_speed_std):
    lat0, lon0 = track.origin()
    east, north = _frames.geodetic_to_enu(track.lat, track.lon, lat0, lon0)
    z = np.column_stack([np.atleast_1d(east), np.atleast_1d(north)])

    scale = _ellipse.confidence_scale(track.confidence)
    r = _ellipse.ellipse_to_cov(
        track.semi_major, track.semi_minor, track.orientation, scale
    )

    t, z, r = _fuse_duplicates(track.seconds, z, r)

    if at is None:
        grid, z_grid, r_grid = t, z, r
        has_meas = np.ones(t.size, dtype=bool)
        select = None
        out_time = track.time_axis.from_seconds(grid)
    else:
        at_arr = np.asarray(at).ravel()
        if at_arr.size == 0:
            raise ValueError("'at' is empty; omit it to evaluate at the sample times")
        seconds = np.atleast_1d(track.time_axis.to_seconds(at_arr)).astype(float)
        if not np.all(np.isfinite(seconds)):
            raise ValueError("'at' contains non-finite times")
        grid, z_grid, r_grid, has_meas, select = _build_grid(t, z, r, seconds)
        out_time = at_arr

    fp = forward(
        grid,
        z_grid,
        r_grid,
        has_meas,
        q,
        initial_speed_std=initial_speed_std,
        gate=gate,
    )

    if do_smooth:
        states, covs = _smoother.rts(fp)
    else:
        states, covs = fp.x_post, fp.p_post

    gated = fp.gated
    if select is not None:
        states = states[select]
        covs = covs[select]
        gated = gated[select]

    semi_major, semi_minor, orientation = _ellipse.cov_to_ellipse(
        covs[:, :2, :2], scale
    )
    lat, lon = _frames.enu_to_geodetic(states[:, 0], states[:, 1], lat0, lon0)

    return Result(
        time=out_time,
        lat=np.atleast_1d(lat),
        lon=np.atleast_1d(lon),
        semi_major=semi_major,
        semi_minor=semi_minor,
        orientation=orientation,
        speed=np.hypot(states[:, 2], states[:, 3]),
        course=np.degrees(np.arctan2(states[:, 2], states[:, 3])) % 360.0,
        loglik=fp.loglik,
        gated=gated,
        east=states[:, 0],
        north=states[:, 1],
        state=states,
        covariance=covs,
        smoothed=do_smooth,
    )


def smooth(track, q=1.0, at=None, gate=None, initial_speed_std=50.0):
    """Fixed-interval (RTS) smoothing of a track.

    Parameters
    ----------
    track : :class:`~geokalman.Track`.
    q : acceleration power spectral density, m^2/s^3. This is the single tuning
        knob: roughly the square of the typical unmodeled acceleration. Around
        0.01-0.1 for vessels or aircraft in cruise, 1-5 for road vehicles.
    at : optional times at which to report estimates. They are merged into the
        filter's time grid as measurement-free steps, so the returned mean and
        covariance are the exact posterior at those instants rather than an
        interpolation between neighboring estimates. Must use the same time
        representation as the track.
    gate : optional chi-square threshold (2 dof) on squared Mahalanobis
        distance; measurements beyond it are rejected and flagged in
        ``Result.gated``. ``13.8`` corresponds to p = 0.999.
    initial_speed_std : prior standard deviation on each velocity component,
        m/s, used to seed the diffuse initial state.
    """
    return _run(track, q, at, True, gate, initial_speed_std)


def filter(track, q=1.0, at=None, gate=None, initial_speed_std=50.0):
    """Causal (forward-only) filtering of a track.

    Same arguments as :func:`smooth`. Each estimate uses only measurements up to
    and including its own time, which is what you want for anything simulating
    real-time behavior; otherwise prefer :func:`smooth`.
    """
    return _run(track, q, at, False, gate, initial_speed_std)
