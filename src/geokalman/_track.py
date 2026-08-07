"""Input container: validated, time-sorted trajectory samples."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import _ellipse

_FIELDS = ("lat", "lon", "semi_major", "semi_minor", "orientation")


class TimeAxis:
    """Converts between the user's time representation and float seconds.

    Supports numpy ``datetime64`` (any unit) and plain numeric seconds, so that
    results can be handed back in whatever the caller supplied.
    """

    __slots__ = ("epoch", "is_datetime", "unit")

    def __init__(self, values):
        arr = np.asarray(values)
        self.is_datetime = np.issubdtype(arr.dtype, np.datetime64)
        self.epoch = arr.astype("datetime64[ns]").min() if self.is_datetime else None
        # Remember the caller's resolution so results come back in it.
        self.unit = np.datetime_data(arr.dtype)[0] if self.is_datetime else None

    def to_seconds(self, values):
        arr = np.asarray(values)
        if self.is_datetime:
            if not np.issubdtype(arr.dtype, np.datetime64):
                raise TypeError(
                    "track times are datetime64, so query times must be too"
                )
            delta = arr.astype("datetime64[ns]") - self.epoch
            return delta.astype("int64").astype(float) / 1.0e9
        if np.issubdtype(arr.dtype, np.datetime64):
            raise TypeError("track times are numeric, so query times must be too")
        return arr.astype(float)

    def from_seconds(self, seconds):
        seconds = np.asarray(seconds, dtype=float)
        if self.is_datetime:
            ns = np.round(seconds * 1.0e9).astype("int64")
            stamps = self.epoch + ns.astype("timedelta64[ns]")
            return stamps.astype(f"datetime64[{self.unit}]")
        return seconds


@dataclass
class Track:
    """A geospatial trajectory with per-posit error ellipses.

    Parameters
    ----------
    lat, lon : WGS84 degrees.
    time : numeric seconds or numpy ``datetime64``.
    semi_major, semi_minor : ellipse axis lengths in meters.
    orientation : bearing of the semi-major axis, degrees clockwise from North.
    confidence : confidence level of the axis lengths; ``0.95`` by default, or
        ``"sigma"`` if they are already standard deviations.

    Samples are sorted by time on construction.
    """

    lat: np.ndarray
    lon: np.ndarray
    time: np.ndarray
    semi_major: np.ndarray
    semi_minor: np.ndarray
    orientation: np.ndarray
    confidence: float | str = 0.95
    time_axis: TimeAxis = field(init=False, repr=False)
    seconds: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.lat = np.asarray(self.lat, dtype=float).ravel()
        self.lon = np.asarray(self.lon, dtype=float).ravel()
        self.semi_major = np.asarray(self.semi_major, dtype=float).ravel()
        self.semi_minor = np.asarray(self.semi_minor, dtype=float).ravel()
        self.orientation = np.asarray(self.orientation, dtype=float).ravel()
        self.time = np.asarray(self.time).ravel()

        n = self.lat.size
        for name in _FIELDS + ("time",):
            size = getattr(self, name).size
            if size != n:
                raise ValueError(
                    f"all inputs must be the same length; lat has {n} but "
                    f"{name} has {size}"
                )
        if n == 0:
            raise ValueError("track is empty")

        if np.any(np.abs(self.lat) > 90.0):
            raise ValueError("latitude must be within [-90, 90] degrees")
        if not np.all(np.isfinite(self.lat) & np.isfinite(self.lon)):
            raise ValueError("lat/lon contain non-finite values")
        if np.any(self.semi_minor <= 0.0) or np.any(self.semi_major <= 0.0):
            raise ValueError("ellipse axis lengths must be positive")
        if np.any(self.semi_minor > self.semi_major):
            raise ValueError(
                "semi_minor exceeds semi_major for at least one posit; check "
                "that the columns are not swapped"
            )

        # Validate confidence eagerly so bad input fails at construction.
        _ellipse.confidence_scale(self.confidence)

        self.time_axis = TimeAxis(self.time)
        seconds = self.time_axis.to_seconds(self.time)
        if not np.all(np.isfinite(seconds)):
            raise ValueError("time contains non-finite values")

        order = np.argsort(seconds, kind="stable")
        if not np.array_equal(order, np.arange(n)):
            self.time = self.time[order]
            for name in _FIELDS:
                setattr(self, name, getattr(self, name)[order])
            seconds = seconds[order]
        self.seconds = seconds

    def __len__(self):
        return self.lat.size

    def origin(self):
        """Reference lat/lon for the ENU tangent plane: the track's mean position."""
        return float(np.mean(self.lat)), float(_mean_longitude(self.lon))

    @classmethod
    def from_polars(
        cls,
        df,
        lat="lat",
        lon="lon",
        time="time",
        semi_major="semi_major",
        semi_minor="semi_minor",
        orientation="orientation",
        confidence=0.95,
    ):
        """Build a :class:`Track` from a polars DataFrame. Requires the ``polars`` extra."""
        from ._polars import track_from_polars

        return track_from_polars(
            cls,
            df,
            lat=lat,
            lon=lon,
            time=time,
            semi_major=semi_major,
            semi_minor=semi_minor,
            orientation=orientation,
            confidence=confidence,
        )


def _mean_longitude(lon):
    """Circular mean, so tracks spanning the antimeridian get a sane origin."""
    rad = np.radians(lon)
    return np.degrees(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad))))
