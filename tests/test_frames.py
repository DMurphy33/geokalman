import numpy as np
import pytest

from geokalman import _frames


@pytest.mark.parametrize(
    "lat0,lon0",
    [(0.0, 0.0), (37.7749, -122.4194), (-33.87, 151.21), (78.2, 15.6)],
)
def test_enu_roundtrip_submillimeter(lat0, lon0):
    rng = np.random.default_rng(0)
    # Offsets out to ~50 km in each direction.
    lat = lat0 + rng.uniform(-0.45, 0.45, 200)
    lon = lon0 + rng.uniform(-0.45, 0.45, 200)

    east, north = _frames.geodetic_to_enu(lat, lon, lat0, lon0)
    lat_rt, lon_rt = _frames.enu_to_geodetic(east, north, lat0, lon0)

    # 1e-9 degrees of latitude is about 0.1 mm.
    assert np.max(np.abs(lat_rt - lat)) < 1e-9
    assert np.max(np.abs(lon_rt - lon)) < 1e-9


def test_ecef_roundtrip():
    lat = np.array([0.0, 45.0, -60.0, 89.0])
    lon = np.array([0.0, -122.0, 151.0, 15.0])
    h = np.array([0.0, 100.0, -50.0, 1000.0])

    x, y, z = _frames.geodetic_to_ecef(lat, lon, h)
    lat_rt, lon_rt, h_rt = _frames.ecef_to_geodetic(x, y, z)

    assert np.allclose(lat_rt, lat, atol=1e-10)
    assert np.allclose(lon_rt, lon, atol=1e-10)
    assert np.allclose(h_rt, h, atol=1e-6)


def test_origin_maps_to_zero():
    east, north = _frames.geodetic_to_enu(37.5, -122.0, 37.5, -122.0)
    assert abs(float(east)) < 1e-9
    assert abs(float(north)) < 1e-9


def test_enu_axes_point_the_right_way():
    lat0, lon0 = 37.5, -122.0
    east, north = _frames.geodetic_to_enu(lat0 + 0.01, lon0, lat0, lon0)
    assert float(north) > 1000.0 and abs(float(east)) < 1e-6

    east, north = _frames.geodetic_to_enu(lat0, lon0 + 0.01, lat0, lon0)
    assert float(east) > 800.0 and abs(float(north)) < 1.0


def test_enu_distance_matches_great_circle_locally():
    lat0, lon0 = 10.0, 20.0
    east, north = _frames.geodetic_to_enu(lat0 + 0.09, lon0, lat0, lon0)
    # ~10 km north; meridional arc length at this latitude.
    assert abs(float(np.hypot(east, north)) - 9946.0) < 50.0
