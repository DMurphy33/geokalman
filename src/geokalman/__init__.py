"""Kalman filtering and smoothing for irregularly-sampled geospatial trajectories.

Conventions used throughout this package:

* Positions are WGS84 latitude/longitude in degrees, projected internally to a
  local ENU (east/north/up) tangent plane in meters about a reference origin.
* Times are seconds (float) or numpy datetime64; internally seconds since the
  first posit.
* Error ellipses are given by ``semi_major`` and ``semi_minor`` lengths in
  meters and an ``orientation`` in degrees measured **clockwise from North**
  (i.e. a bearing), describing the direction of the semi-major axis.
* Ellipse lengths are interpreted as a **95% confidence** ellipse by default and
  rescaled to 1-sigma internally by ``k = sqrt(-2 * ln(1 - p))``. Override with
  ``confidence="sigma"`` or ``confidence=0.5`` etc.
* The motion model is constant-velocity with continuous white-noise
  acceleration, parameterized by ``q``, the acceleration power spectral density
  in m^2/s^3. Irregular sample spacing is handled exactly via the closed-form
  discrete-time process noise for each interval.
"""

from ._api import GeoKalman
from ._ellipse import confidence_scale, cov_to_ellipse, ellipse_to_cov
from ._frames import enu_to_geodetic, geodetic_to_enu
from ._result import Result
from ._track import Track

__version__ = "0.1.0"

__all__ = [
    "GeoKalman",
    "Track",
    "Result",
    "ellipse_to_cov",
    "cov_to_ellipse",
    "confidence_scale",
    "geodetic_to_enu",
    "enu_to_geodetic",
]
