import math

import numpy as np
import pytest

from geokalman import _ellipse


def test_confidence_scale_values():
    assert _ellipse.confidence_scale("sigma") == 1.0
    assert _ellipse.confidence_scale(0.95) == pytest.approx(2.4477468, rel=1e-6)
    assert _ellipse.confidence_scale(0.5) == pytest.approx(1.1774100, rel=1e-6)


def test_confidence_scale_rejects_bad_input():
    with pytest.raises(ValueError):
        _ellipse.confidence_scale(1.5)
    with pytest.raises(ValueError):
        _ellipse.confidence_scale("ninety-five")


def test_roundtrip_with_95_percent_rescale():
    rng = np.random.default_rng(1)
    n = 500
    semi_major = rng.uniform(5.0, 500.0, n)
    semi_minor = semi_major * rng.uniform(0.05, 1.0, n)
    orientation = rng.uniform(0.0, 180.0, n)

    scale = _ellipse.confidence_scale(0.95)
    cov = _ellipse.ellipse_to_cov(semi_major, semi_minor, orientation, scale)
    a, b, beta = _ellipse.cov_to_ellipse(cov, scale)

    assert np.allclose(a, semi_major)
    assert np.allclose(b, semi_minor)
    # Orientation is only meaningful when the ellipse is not near-circular.
    eccentric = semi_minor < 0.98 * semi_major
    assert np.allclose(beta[eccentric], orientation[eccentric], atol=1e-6)


def test_95_percent_axes_are_larger_than_sigma_axes():
    cov_sigma = _ellipse.ellipse_to_cov(100.0, 50.0, 30.0, 1.0)
    cov_95 = _ellipse.ellipse_to_cov(100.0, 50.0, 30.0, _ellipse.confidence_scale(0.95))
    # Same stated axes at 95% imply a tighter underlying distribution.
    assert cov_95[0, 0] < cov_sigma[0, 0]
    assert cov_95[0, 0] == pytest.approx(cov_sigma[0, 0] / 2.4477468**2, rel=1e-6)


def test_orientation_is_bearing_from_north():
    # Bearing 0 => semi-major along North => larger variance in the north row.
    cov = _ellipse.ellipse_to_cov(100.0, 10.0, 0.0, 1.0)
    assert cov[1, 1] == pytest.approx(10000.0)
    assert cov[0, 0] == pytest.approx(100.0)
    assert cov[0, 1] == pytest.approx(0.0, abs=1e-9)

    # Bearing 90 => semi-major along East.
    cov = _ellipse.ellipse_to_cov(100.0, 10.0, 90.0, 1.0)
    assert cov[0, 0] == pytest.approx(10000.0)
    assert cov[1, 1] == pytest.approx(100.0)

    # Bearing 45 => positive east/north correlation.
    cov = _ellipse.ellipse_to_cov(100.0, 10.0, 45.0, 1.0)
    assert cov[0, 1] > 0.0


def test_covariance_is_symmetric_positive_definite():
    cov = _ellipse.ellipse_to_cov(80.0, 3.0, 123.0, 1.0)
    assert cov[0, 1] == cov[1, 0]
    assert np.all(np.linalg.eigvalsh(cov) > 0.0)


def test_circular_ellipse_is_isotropic():
    cov = _ellipse.ellipse_to_cov(25.0, 25.0, 77.0, 1.0)
    assert np.allclose(cov, 625.0 * np.eye(2))


def test_vectorizes_over_arrays():
    cov = _ellipse.ellipse_to_cov(
        np.full(7, 10.0), np.full(7, 5.0), np.linspace(0, 170, 7), 1.0
    )
    assert cov.shape == (7, 2, 2)
