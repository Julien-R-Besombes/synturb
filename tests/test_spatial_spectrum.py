import numpy as np
import pytest

from synturb.fourier import wavenumber_norm
from synturb.spatial_spectrum import gaussian_field, psd_power_law

SEED = 12345


def test_psd_check_power_law():
    """S(2k) / S(k) = 2^(-(2h + d)) for the pure power law."""
    h = 1 / 3
    psd = psd_power_law(np.array([1.0, 2.0]), h=h, dim=2)
    assert psd[1] / psd[0] == pytest.approx(2 ** (-(2 * h + 2)))


def test_psd_zero_mode_is_zero():
    """S(0) = 0, so the field has zero mean."""
    k = np.array([0.0, 1.0])
    assert psd_power_law(k)[0] == 0
    assert psd_power_law(k, integral_scale=1.0)[0] == 0


def test_field_variance():
    """The field variance is the discrete sum of S(k_m) dk^d."""
    rng = np.random.default_rng(SEED)
    n, dx = 32, 1 / 32
    dk = 1 / (n * dx)
    psd = psd_power_law(wavenumber_norm((n, n), dx), integral_scale=0.2)
    u = gaussian_field(psd, dx, n_samples=200, rng=rng)
    assert np.var(u) == pytest.approx(np.sum(psd) * dk**2, rel=0.05)
