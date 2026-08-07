import numpy as np
import polars as pl
import pytest

import geokalman as gk


def make_df(n=50):
    rng = np.random.default_rng(7)
    times = np.sort(rng.uniform(0.0, 1000.0, n))
    return pl.DataFrame(
        {
            "time": times,
            "lat": 37.5 + 1e-4 * times / 10.0 + rng.normal(0, 1e-4, n),
            "lon": -122.0 + 1e-4 * times / 20.0 + rng.normal(0, 1e-4, n),
            "semi_major": np.full(n, 60.0),
            "semi_minor": np.full(n, 30.0),
            "orientation": np.full(n, 45.0),
        }
    )


def test_from_polars_and_back():
    df = make_df()
    track = gk.Track.from_polars(df, confidence=0.95)
    assert len(track) == df.height

    out = gk.GeoKalman(q=0.05).smooth(track).to_polars()
    assert isinstance(out, pl.DataFrame)
    assert out.height == df.height
    assert set(out.columns) == {
        "time", "lat", "lon", "semi_major", "semi_minor",
        "orientation", "speed", "course", "gated",
    }
    assert out["lat"].is_finite().all()


def test_from_polars_with_datetime_column():
    df = make_df().with_columns(
        (
            pl.lit(np.datetime64("2026-08-07T00:00:00", "us"))
            + pl.duration(seconds=pl.col("time"))
        ).alias("time")
    )
    track = gk.Track.from_polars(df, confidence=0.95)
    out = gk.GeoKalman(q=0.05).smooth(track).to_polars()
    assert out.schema["time"] == pl.Datetime("us")


def test_custom_column_names():
    df = make_df().rename({"lat": "latitude", "lon": "longitude", "time": "ts"})
    track = gk.Track.from_polars(df, lat="latitude", lon="longitude", time="ts")
    assert len(track) == df.height


def test_missing_column_error_lists_available():
    df = make_df().drop("semi_minor")
    with pytest.raises(ValueError, match="semi_minor"):
        gk.Track.from_polars(df)


def test_lazyframe_is_collected():
    track = gk.Track.from_polars(make_df().lazy())
    assert len(track) == 50


def test_resampling_round_trip_through_polars():
    track = gk.Track.from_polars(make_df())
    grid = np.arange(0.0, 1000.0, 50.0)
    out = gk.GeoKalman(q=0.05).smooth(track, at=grid).to_polars()
    assert out.height == grid.size
    assert np.allclose(out["time"].to_numpy(), grid)
