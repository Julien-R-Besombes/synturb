import numpy as np
import pytest

from synturb.noise import gaussian_white_noise, gaussian_white_noise_ft

SEED = 12345

def test_noise_mean():
    """The white noise has zero mean."""
    rng = np.random.default_rng(SEED)
    dx = 0.1
    w = gaussian_white_noise((64, 64), dx, rng=rng)
    assert np.mean(w) == pytest.approx(0, abs=0.5)

def test_noise_variance():
    """The white noise has variance 1 / dx^d."""
    rng = np.random.default_rng(SEED)
    dx = 0.1
    w = gaussian_white_noise((64, 64), dx, rng=rng)
    assert np.var(w) == pytest.approx(1 / dx**2, rel=0.05)


def test_noise_fourier_modes_variance():
    """The Fourier modes have variance L_tot^d."""
    rng = np.random.default_rng(SEED)
    n, dx = 16, 0.1
    w_hat = gaussian_white_noise_ft((n, n), dx, n_samples=2000, rng=rng)
    assert np.mean(np.abs(w_hat) ** 2) == pytest.approx((n * dx) ** 2,
                                                        rel=0.02)
