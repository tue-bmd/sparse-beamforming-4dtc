import numpy as np
import pytest

from sparse_us import metrics
from sparse_us.doppler import axial_velocity


def test_phase_of_zero_filled_pixels_is_zero():
    ref = np.full((2, 2, 2), np.exp(0.5j), np.complex64)
    mask = np.zeros(ref.shape, bool)
    for zero in (complex(0.0, 0.0), complex(-0.0, 0.0), complex(-0.0, -0.0)):
        assert metrics.phase_error(ref, np.full(ref.shape, zero, np.complex64), mask) == pytest.approx(0.5)


def test_phase_error_is_wrapped():
    ref, rec = np.array([np.exp(3.1j)]), np.array([np.exp(-3.1j)])
    assert metrics.phase_error_map(ref, rec)[0] == pytest.approx(2 * np.pi - 6.2)


def test_phase_error_ignores_beamformed_and_outside_pixels():
    ref = np.array([1, 1, 0, 1], np.complex64).reshape(1, 2, 2)
    rec = np.array([-1, 1j, -1, 1j], np.complex64).reshape(1, 2, 2)
    mask = np.array([True, False, False, False]).reshape(1, 2, 2)
    assert metrics.phase_error(ref, rec, mask) == pytest.approx(np.pi / 2)


def test_psnr():
    ref = np.ones((4, 4, 4), np.complex64)
    assert metrics.psnr_iq(ref, ref * 0.9) == pytest.approx(20, abs=1e-4)


def test_doppler_velocity_and_sign():
    """Scatterers approaching the probe at v advance the phase by 4 pi f0 v / (c PRF) per volume."""
    c, f0, rate, v = 1540.0, 3e6, 1000.0, 0.05
    iq = np.exp(1j * 4 * np.pi * f0 * v / (c * rate) * np.arange(20)) * np.ones((2, 2, 2, 1))
    assert np.allclose(axial_velocity(iq, c, f0, rate)[0], v, atol=1e-5)


def test_doppler_kernel():
    """The window averages the noise but keeps a uniform velocity, also at the edges."""
    c, f0, rate, v = 1540.0, 3e6, 1000.0, 0.05
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((8, 8, 8, 20)) + 1j * rng.standard_normal((8, 8, 8, 20))
    clean = np.exp(1j * 4 * np.pi * f0 * v / (c * rate) * np.arange(20)) * np.ones((8, 8, 8, 1))
    assert np.allclose(axial_velocity(clean, c, f0, rate, (5, 3, 3))[0], v, atol=1e-5)
    noisy = clean + 0.5 * noise
    error = [np.std(axial_velocity(noisy, c, f0, rate, k)[0] - v) for k in ((1, 1, 1), (5, 3, 3))]
    assert error[1] < 0.5 * error[0]
