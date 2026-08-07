"""WGS84 geodetic <-> local ENU tangent-plane conversions.

The public pair here, :func:`geodetic_to_enu` and :func:`enu_to_geodetic`, is an
exactly invertible 2D map. The forward direction assumes the input points sit on
the ellipsoid (h = 0) and discards the resulting up component; the inverse
recovers that up component by solving for the value that places the point back
on the ellipsoid. Round-tripping is therefore exact to solver tolerance.
"""

from __future__ import annotations

import numpy as np

# WGS84 defining parameters.
_A = 6378137.0
_F = 1.0 / 298.257223563
_E2 = _F * (2.0 - _F)


def geodetic_to_ecef(lat_deg, lon_deg, h=0.0):
    """Geodetic latitude/longitude (degrees) and height (m) to ECEF x/y/z (m)."""
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    lon = np.radians(np.asarray(lon_deg, dtype=float))
    h = np.asarray(h, dtype=float)

    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)

    n = _A / np.sqrt(1.0 - _E2 * sin_lat**2)
    x = (n + h) * cos_lat * cos_lon
    y = (n + h) * cos_lat * sin_lon
    z = (n * (1.0 - _E2) + h) * sin_lat
    return x, y, z


def ecef_to_geodetic(x, y, z, iterations=6):
    """ECEF x/y/z (m) to geodetic latitude/longitude (degrees) and height (m).

    Uses the standard fixed-point iteration on latitude, which converges to well
    below millimeter level in a handful of steps for near-surface points.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    p = np.hypot(x, y)
    lon = np.arctan2(y, x)
    lat = np.arctan2(z, p * (1.0 - _E2))
    h = np.zeros(np.broadcast(p, z).shape, dtype=float)

    for _ in range(iterations):
        sin_lat = np.sin(lat)
        cos_lat = np.cos(lat)
        n = _A / np.sqrt(1.0 - _E2 * sin_lat**2)

        # Away from the poles p/cos(lat) is well conditioned; near them fall back
        # to the z/sin(lat) form.
        near_pole = np.abs(sin_lat) > 0.7071067811865476
        safe_cos = np.where(near_pole, 1.0, cos_lat)
        safe_sin = np.where(near_pole, sin_lat, 1.0)
        h = np.where(
            near_pole,
            z / safe_sin - n * (1.0 - _E2),
            p / safe_cos - n,
        )
        lat = np.arctan2(z, p * (1.0 - _E2 * n / (n + h)))

    return np.degrees(lat), np.degrees(lon), h


def _basis(lat0_deg, lon0_deg):
    lat0 = np.radians(float(lat0_deg))
    lon0 = np.radians(float(lon0_deg))
    return np.sin(lat0), np.cos(lat0), np.sin(lon0), np.cos(lon0)


def geodetic_to_enu(lat_deg, lon_deg, lat0_deg, lon0_deg):
    """Project on-ellipsoid lat/lon onto the ENU tangent plane at the origin.

    Returns ``(east, north)`` in meters. The up component is discarded; see the
    module docstring for why that remains invertible.
    """
    sb, cb, sl, cl = _basis(lat0_deg, lon0_deg)
    x0, y0, z0 = geodetic_to_ecef(lat0_deg, lon0_deg, 0.0)
    x, y, z = geodetic_to_ecef(lat_deg, lon_deg, 0.0)

    dx, dy, dz = x - x0, y - y0, z - z0
    east = -sl * dx + cl * dy
    north = -sb * cl * dx - sb * sl * dy + cb * dz
    return east, north


def enu_to_ecef(east, north, up, lat0_deg, lon0_deg):
    """Local ENU offsets (m) to absolute ECEF x/y/z (m)."""
    sb, cb, sl, cl = _basis(lat0_deg, lon0_deg)
    x0, y0, z0 = geodetic_to_ecef(lat0_deg, lon0_deg, 0.0)

    dx = -sl * east - sb * cl * north + cb * cl * up
    dy = cl * east - sb * sl * north + cb * sl * up
    dz = cb * north + sb * up
    return x0 + dx, y0 + dy, z0 + dz


def enu_to_geodetic(east, north, lat0_deg, lon0_deg, iterations=4):
    """Inverse of :func:`geodetic_to_enu`; returns ``(lat_deg, lon_deg)``.

    Solves for the up component that puts the point back on the ellipsoid. Each
    iteration corrects ``up`` by the residual height, which converges rapidly
    because d(height)/d(up) is very close to 1.
    """
    east = np.asarray(east, dtype=float)
    north = np.asarray(north, dtype=float)

    up = np.zeros(np.broadcast(east, north).shape, dtype=float)
    lat = lon = None
    for _ in range(iterations):
        x, y, z = enu_to_ecef(east, north, up, lat0_deg, lon0_deg)
        lat, lon, h = ecef_to_geodetic(x, y, z)
        up = up - h
    return lat, lon
