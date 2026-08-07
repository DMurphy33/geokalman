"""Output container: estimated states mapped back to geodetic coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Result:
    """Filtered or smoothed trajectory estimates.

    Attributes
    ----------
    time : output times, in the same representation the track used.
    lat, lon : estimated position, WGS84 degrees.
    semi_major, semi_minor, orientation : posterior position uncertainty as an
        error ellipse, in the same convention and confidence level as the input.
    speed : m/s. course : degrees clockwise from North.
    loglik : forward-pass log-likelihood, summed over applied measurements.
    gated : bool array, True where a measurement was rejected by the gate.
    east, north, state, covariance : the raw ENU quantities, for callers that
        want the full 4-vector state or its covariance.
    """

    time: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    semi_major: np.ndarray
    semi_minor: np.ndarray
    orientation: np.ndarray
    speed: np.ndarray
    course: np.ndarray
    loglik: float
    gated: np.ndarray
    east: np.ndarray
    north: np.ndarray
    state: np.ndarray
    covariance: np.ndarray
    smoothed: bool

    def __len__(self):
        return self.lat.size

    def to_polars(self):
        """Export the main columns to a polars DataFrame. Requires the ``polars`` extra."""
        from ._polars import result_to_polars

        return result_to_polars(self)
