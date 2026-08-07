"""Optional polars adapter.

Imported lazily by ``Track.from_polars`` and ``Result.to_polars`` so that polars
is never required to use the package.
"""

from __future__ import annotations

import numpy as np


def _require_polars():
    try:
        import polars as pl
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise ModuleNotFoundError(
            "polars is required for DataFrame conversion; install with "
            "'pip install geokalman[polars]'"
        ) from exc
    return pl


def track_from_polars(track_cls, df, **columns):
    pl = _require_polars()
    if not isinstance(df, pl.DataFrame):
        if isinstance(df, pl.LazyFrame):
            df = df.collect()
        else:
            raise TypeError(f"expected a polars DataFrame, got {type(df).__name__}")

    confidence = columns.pop("confidence")
    missing = [name for name in columns.values() if name not in df.columns]
    if missing:
        raise ValueError(
            f"columns not found in DataFrame: {missing}; available: {df.columns}"
        )

    arrays = {key: df[name].to_numpy() for key, name in columns.items()}
    return track_cls(confidence=confidence, **arrays)


def result_to_polars(result):
    pl = _require_polars()
    return pl.DataFrame(
        {
            "time": result.time,
            "lat": result.lat,
            "lon": result.lon,
            "semi_major": result.semi_major,
            "semi_minor": result.semi_minor,
            "orientation": result.orientation,
            "speed": result.speed,
            "course": result.course,
            "gated": np.asarray(result.gated, dtype=bool),
        }
    )
