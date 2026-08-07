import numpy as np
import pytest

import geokalman as gk

from test_filter import make_track


def test_at_sample_times_reproduces_plain_smooth():
    track, _, _ = make_track(n=60)
    plain = gk.GeoKalman(q=0.01).smooth(track)
    queried = gk.GeoKalman(q=0.01).smooth(track, at=track.time)

    assert np.allclose(queried.lat, plain.lat, atol=1e-12)
    assert np.allclose(queried.lon, plain.lon, atol=1e-12)
    assert np.allclose(queried.covariance, plain.covariance)


def test_at_resamples_to_a_regular_grid():
    track, _, _ = make_track(n=100, duration=1000.0)
    grid = np.arange(0.0, 1000.0, 25.0)
    res = gk.GeoKalman(q=0.01).smooth(track, at=grid)

    assert len(res) == grid.size
    assert np.array_equal(res.time, grid)
    assert np.all(np.isfinite(res.lat)) and np.all(np.isfinite(res.lon))


def test_at_preserves_query_order():
    track, _, _ = make_track(n=40, duration=400.0)
    unordered = np.array([300.0, 50.0, 200.0])
    res = gk.GeoKalman(q=0.01).smooth(track, at=unordered)
    ordered = gk.GeoKalman(q=0.01).smooth(track, at=np.sort(unordered))

    assert np.array_equal(res.time, unordered)
    # Same instants, just reported in the caller's order.
    assert res.lat[1] == pytest.approx(ordered.lat[0])
    assert res.lat[2] == pytest.approx(ordered.lat[1])
    assert res.lat[0] == pytest.approx(ordered.lat[2])


def test_uncertainty_inflates_across_a_gap():
    # Dense sampling, then a 3000 s hole, then dense again.
    times = np.concatenate([np.arange(0.0, 500.0, 10.0), np.arange(3500.0, 4000.0, 10.0)])
    track, _, _ = make_track(times=times, sigma=20.0)

    mid_gap = gk.GeoKalman(q=0.05).smooth(track, at=np.array([2000.0]))
    at_sample = gk.GeoKalman(q=0.05).smooth(track, at=np.array([250.0]))

    assert mid_gap.semi_major[0] > 5.0 * at_sample.semi_major[0]


def test_uncertainty_peaks_in_the_middle_of_a_gap():
    times = np.concatenate([np.arange(0.0, 500.0, 10.0), np.arange(3500.0, 4000.0, 10.0)])
    track, _, _ = make_track(times=times, sigma=20.0)

    probe = np.array([600.0, 1200.0, 2000.0, 2800.0, 3400.0])
    res = gk.GeoKalman(q=0.05).smooth(track, at=probe)
    assert np.argmax(res.semi_major) == 2


def test_duplicate_timestamps_are_fused_not_dropped():
    times = np.array([0.0, 100.0, 100.0, 200.0])
    lat = np.array([37.5, 37.51, 37.51, 37.52])
    lon = np.full(4, -122.0)
    kwargs = dict(
        lat=lat, lon=lon, time=times,
        semi_minor=np.full(4, 100.0), orientation=np.zeros(4),
        confidence="sigma",
    )
    dup = gk.Track(semi_major=np.full(4, 100.0), **kwargs)
    res_dup = gk.GeoKalman(q=0.01).smooth(dup)

    single = gk.Track(
        lat=lat[[0, 1, 3]], lon=lon[[0, 1, 3]], time=times[[0, 1, 3]],
        semi_major=np.full(3, 100.0), semi_minor=np.full(3, 100.0),
        orientation=np.zeros(3), confidence="sigma",
    )
    res_single = gk.GeoKalman(q=0.01).smooth(single)

    # Fusing two independent 100 m fixes must beat using just one of them.
    assert len(res_dup) == 3
    assert res_dup.semi_major[1] < res_single.semi_major[1]


def test_gating_rejects_an_outlier():
    times = np.arange(0.0, 600.0, 10.0)
    track, _, _ = make_track(times=times, sigma=10.0, seed=3)
    # Displace one posit by roughly 2 km.
    track.lat[30] += 0.018

    ungated = gk.GeoKalman(q=1e-3).smooth(track)
    gated = gk.GeoKalman(q=1e-3, gate=13.8).smooth(track)

    assert gated.gated.any()
    assert not ungated.gated.any()
    # The rejected posit should no longer drag the estimate toward itself.
    assert abs(gated.lat[30] - track.lat[30]) > abs(ungated.lat[30] - track.lat[30])


def test_datetime64_times_round_trip():
    base = np.datetime64("2026-08-07T00:00:00", "s")
    offsets = np.array([0, 30, 90, 150, 400])
    times = base + offsets.astype("timedelta64[s]")
    track = gk.Track(
        lat=np.linspace(37.5, 37.52, 5), lon=np.full(5, -122.0), time=times,
        semi_major=np.full(5, 50.0), semi_minor=np.full(5, 50.0),
        orientation=np.zeros(5), confidence="sigma",
    )
    res = gk.GeoKalman(q=0.01).smooth(track)
    assert np.issubdtype(np.asarray(res.time).dtype, np.datetime64)
    assert np.array_equal(res.time.astype("datetime64[s]"), times)

    query = base + np.array([45, 200]).astype("timedelta64[s]")
    resampled = gk.GeoKalman(q=0.01).smooth(track, at=query)
    assert len(resampled) == 2


def test_mismatched_time_representation_raises():
    base = np.datetime64("2026-08-07T00:00:00", "s")
    times = base + np.arange(5).astype("timedelta64[s]")
    track = gk.Track(
        lat=np.linspace(37.5, 37.52, 5), lon=np.full(5, -122.0), time=times,
        semi_major=np.full(5, 50.0), semi_minor=np.full(5, 50.0),
        orientation=np.zeros(5), confidence="sigma",
    )
    with pytest.raises(TypeError):
        gk.GeoKalman(q=0.01).smooth(track, at=np.array([1.0, 2.0]))


def test_unsorted_input_is_sorted():
    times = np.array([100.0, 0.0, 50.0])
    track = gk.Track(
        lat=np.array([37.52, 37.50, 37.51]), lon=np.full(3, -122.0), time=times,
        semi_major=np.full(3, 50.0), semi_minor=np.full(3, 50.0),
        orientation=np.zeros(3), confidence="sigma",
    )
    assert np.array_equal(track.seconds, np.array([0.0, 50.0, 100.0]))
    assert track.lat[0] == pytest.approx(37.50)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        (dict(semi_major=[10.0, 10.0], semi_minor=[20.0, 20.0]), "semi_minor exceeds"),
        (dict(semi_major=[10.0, -1.0]), "positive"),
        (dict(lat=[91.0, 37.5]), "latitude"),
        (dict(confidence=1.5), "probability"),
    ],
)
def test_validation_errors(kwargs, message):
    base = dict(
        lat=[37.5, 37.6], lon=[-122.0, -122.0], time=[0.0, 10.0],
        semi_major=[10.0, 10.0], semi_minor=[5.0, 5.0], orientation=[0.0, 0.0],
        confidence="sigma",
    )
    base.update(kwargs)
    with pytest.raises(ValueError, match=message):
        gk.Track(**base)


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="same length"):
        gk.Track(
            lat=[37.5, 37.6], lon=[-122.0], time=[0.0, 10.0],
            semi_major=[10.0, 10.0], semi_minor=[5.0, 5.0], orientation=[0.0, 0.0],
        )


def test_frame_helpers_are_public():
    east, north = gk.geodetic_to_enu(37.51, -122.0, 37.5, -122.0)
    lat, lon = gk.enu_to_geodetic(east, north, 37.5, -122.0)
    assert float(lat) == pytest.approx(37.51, abs=1e-9)
    assert float(lon) == pytest.approx(-122.0, abs=1e-9)


def test_estimator_is_reusable_across_tracks():
    est = gk.GeoKalman(q=0.02)
    first, _, _ = make_track(n=30, seed=1)
    second, _, _ = make_track(n=30, seed=2)
    assert len(est.smooth(first)) == 30
    assert len(est.smooth(second)) == 30
    # Config is unchanged by use.
    assert est.q == 0.02 and est.gate is None


def test_estimator_config_is_visible_and_replaceable():
    import dataclasses

    est = gk.GeoKalman(q=0.5, gate=13.8)
    assert "q=0.5" in repr(est)
    strict = dataclasses.replace(est, gate=4.0)
    assert strict.gate == 4.0 and est.gate == 13.8


def test_no_module_level_filter_shadowing_the_builtin():
    assert not hasattr(gk, "filter")
    assert not hasattr(gk, "smooth")


@pytest.mark.parametrize(
    "kwargs,message",
    [
        (dict(q=-1.0), "non-negative"),
        (dict(gate=0.0), "positive"),
        (dict(initial_speed_std=-5.0), "positive"),
    ],
)
def test_estimator_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        gk.GeoKalman(**kwargs)
