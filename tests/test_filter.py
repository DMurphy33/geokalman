import numpy as np
import pytest

import geokalman as gk
from geokalman import _frames

ORIGIN = (37.5, -122.0)


def make_track(
    n=200,
    speed_e=8.0,
    speed_n=-3.0,
    sigma=50.0,
    seed=0,
    duration=4000.0,
    times=None,
):
    """Synthetic constant-velocity track sampled at irregular intervals."""
    rng = np.random.default_rng(seed)
    if times is None:
        times = np.sort(rng.uniform(0.0, duration, n))
        times[0] = 0.0
    times = np.asarray(times, dtype=float)

    true_e = speed_e * times
    true_n = speed_n * times
    obs_e = true_e + rng.normal(0.0, sigma, times.size)
    obs_n = true_n + rng.normal(0.0, sigma, times.size)

    lat, lon = _frames.enu_to_geodetic(obs_e, obs_n, *ORIGIN)
    true_lat, true_lon = _frames.enu_to_geodetic(true_e, true_n, *ORIGIN)
    track = gk.Track(
        lat=lat,
        lon=lon,
        time=times,
        semi_major=np.full(times.size, sigma),
        semi_minor=np.full(times.size, sigma),
        orientation=np.zeros(times.size),
        confidence="sigma",
    )
    return track, true_lat, true_lon


def position_error(res, true_lat, true_lon):
    """Distance in meters between estimate and truth, in a shared ENU frame.

    ``Result.east``/``north`` are relative to the track's own origin, so truth
    has to be projected into the same frame rather than compared directly.
    """
    origin = (float(np.mean(true_lat)), float(np.mean(true_lon)))
    est_e, est_n = _frames.geodetic_to_enu(res.lat, res.lon, *origin)
    ref_e, ref_n = _frames.geodetic_to_enu(true_lat, true_lon, *origin)
    return np.hypot(est_e - ref_e, est_n - ref_n)


def test_recovers_constant_velocity_track():
    track, true_lat, true_lon = make_track(sigma=50.0)
    res = gk.GeoKalman(q=1e-4).smooth(track)

    err = position_error(res, true_lat, true_lon)
    assert np.sqrt(np.mean(err**2)) < 20.0

    # Velocity should converge on the truth.
    assert np.median(res.speed) == pytest.approx(np.hypot(8.0, -3.0), rel=0.05)
    expected_course = np.degrees(np.arctan2(8.0, -3.0)) % 360.0
    assert np.median(res.course) == pytest.approx(expected_course, abs=2.0)


def test_smoothing_beats_filtering():
    track, true_lat, true_lon = make_track(sigma=50.0)
    smoothed = gk.GeoKalman(q=1e-4).smooth(track)
    filtered = gk.GeoKalman(q=1e-4).filter(track)

    def rmse(res):
        return np.sqrt(np.mean(position_error(res, true_lat, true_lon) ** 2))

    assert rmse(smoothed) < rmse(filtered)


def test_smoother_variance_never_exceeds_filter_variance():
    track, _, _ = make_track(n=80)
    smoothed = gk.GeoKalman(q=0.01).smooth(track)
    filtered = gk.GeoKalman(q=0.01).filter(track)

    var_s = np.diagonal(smoothed.covariance, axis1=1, axis2=2)
    var_f = np.diagonal(filtered.covariance, axis1=1, axis2=2)
    assert np.all(var_s <= var_f + 1e-6)


def test_posterior_is_tighter_than_measurements():
    track, _, _ = make_track(sigma=50.0)
    res = gk.GeoKalman(q=1e-4).smooth(track)
    assert np.all(res.semi_major < 50.0)


def test_covariances_are_positive_definite():
    track, _, _ = make_track(n=50)
    res = gk.GeoKalman(q=0.1).smooth(track)
    for cov in res.covariance:
        assert np.all(np.linalg.eigvalsh(cov) > 0.0)


def test_loglik_is_finite_and_prefers_correct_q():
    track, _, _ = make_track(n=120, sigma=30.0)
    # Truth is very nearly constant velocity, so a small q should fit better
    # than a wildly large one.
    good = gk.GeoKalman(q=1e-3).filter(track).loglik
    bad = gk.GeoKalman(q=1e4).filter(track).loglik
    assert np.isfinite(good) and np.isfinite(bad)
    assert good > bad


def test_smoother_covariance_is_statistically_calibrated():
    """Simulate from the exact model and check reported uncertainty is honest.

    If F, Q, R, the Joseph update, the RTS gain and the frame conversions are
    mutually consistent, the squared Mahalanobis distance of the position error
    against its reported covariance is chi-square with 2 dof: mean 2.
    """
    from geokalman import _models

    q_true, sigma = 0.05, 40.0
    stats = []

    for seed in range(20):
        rng = np.random.default_rng(seed)
        n = 120
        t = np.cumsum(rng.uniform(2.0, 60.0, n))
        t -= t[0]

        f = _models.transition(np.diff(t))
        qm = _models.process_noise(np.diff(t), q_true)

        state = np.array([0.0, 0.0, 5.0, -2.0])
        truth = [state.copy()]
        for k in range(n - 1):
            chol = np.linalg.cholesky(qm[k] + 1e-12 * np.eye(4))
            state = f[k] @ state + chol @ rng.standard_normal(4)
            truth.append(state.copy())
        truth = np.array(truth)

        obs = truth[:, :2] + rng.normal(0.0, sigma, (n, 2))
        lat, lon = _frames.enu_to_geodetic(obs[:, 0], obs[:, 1], *ORIGIN)
        true_lat, true_lon = _frames.enu_to_geodetic(truth[:, 0], truth[:, 1], *ORIGIN)

        track = gk.Track(
            lat=lat, lon=lon, time=t,
            semi_major=np.full(n, sigma), semi_minor=np.full(n, sigma),
            orientation=np.zeros(n), confidence="sigma",
        )
        res = gk.GeoKalman(q=q_true).smooth(track)

        origin = track.origin()
        ref_e, ref_n = _frames.geodetic_to_enu(true_lat, true_lon, *origin)
        err = np.column_stack([res.east - ref_e, res.north - ref_n])
        cov = res.covariance[:, :2, :2]
        stats.append(np.einsum("ni,nij,nj->n", err, np.linalg.inv(cov), err))

    nees = np.concatenate(stats)
    assert nees.mean() == pytest.approx(2.0, abs=0.2)
    # chi2(2) quantiles: 2.279 at 68%, 5.991 at 95%.
    assert (nees <= 2.279).mean() == pytest.approx(0.68, abs=0.04)
    assert (nees <= 5.991).mean() == pytest.approx(0.95, abs=0.03)


def test_single_posit_track():
    track = gk.Track(
        lat=[37.5], lon=[-122.0], time=[0.0],
        semi_major=[100.0], semi_minor=[50.0], orientation=[30.0],
        confidence="sigma",
    )
    res = gk.GeoKalman(q=1.0).smooth(track)
    assert len(res) == 1
    assert res.semi_major[0] == pytest.approx(100.0, rel=1e-6)
    assert res.semi_minor[0] == pytest.approx(50.0, rel=1e-6)
    assert res.orientation[0] == pytest.approx(30.0, abs=1e-6)


def test_ellipse_orientation_survives_round_trip_through_filter():
    # A single posit's posterior should reproduce its own error ellipse.
    track = gk.Track(
        lat=[10.0], lon=[20.0], time=[0.0],
        semi_major=[400.0], semi_minor=[25.0], orientation=[115.0],
        confidence=0.95,
    )
    res = gk.GeoKalman(q=1.0).smooth(track)
    assert res.semi_major[0] == pytest.approx(400.0, rel=1e-6)
    assert res.orientation[0] == pytest.approx(115.0, abs=1e-6)
