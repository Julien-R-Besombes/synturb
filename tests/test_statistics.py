import numpy as np
import pytest

from synturb.fourier import wavenumber_norm
from synturb.spatial_spectrum import gaussian_field, psd_power_law
from synturb.statistics import (
    energy_spectrum,
    power_spectrum,
    structure_function,
    time_structure_function,
)

SEED = 12345


def test_spectra_parseval():
    """Both spectra sum to the spatial mean of u^2."""
    rng = np.random.default_rng(SEED)
    n, dx = 32, 0.05
    dk = 1 / (n * dx)
    u = rng.standard_normal((n, n))
    _, spectrum = energy_spectrum(u, dx)
    assert np.sum(power_spectrum(u, dx)) * dk**2 == pytest.approx(
        np.mean(u**2))
    assert np.sum(spectrum) * dk == pytest.approx(np.mean(u**2))


def test_power_spectrum_of_gaussian_field():
    """The estimated S(k) of many samples matches the input PSD."""
    rng = np.random.default_rng(SEED)
    n, dx = 16, 1 / 16
    psd = psd_power_law(wavenumber_norm((n, n), dx), integral_scale=0.5)
    u = gaussian_field(psd, dx, n_samples=2000, rng=rng)
    mask = psd > 0
    ratio = power_spectrum(u, dx)[mask] / psd[mask]
    assert np.mean(ratio) == pytest.approx(1, rel=0.02)


def test_structure_function_of_sine():
    """u = sin(2 pi x) gives S_2(r) = 1 - cos(2 pi r) exactly."""
    n, dx = 64, 1 / 64
    u = np.sin(2 * np.pi * np.arange(n) * dx)
    r, s2 = structure_function(u, dx, lags=np.arange(1, 10))
    assert np.allclose(s2, 1 - np.cos(2 * np.pi * r))


def test_structure_function_with_max_points():
    """A subset of the points gives nearly the same S_2."""
    n, dx = 64, 1 / 64
    u = np.sin(2 * np.pi * np.arange(n) * dx) * np.ones((n, 1))
    r, s2 = structure_function(u, dx, lags=np.arange(1, 10),
                               max_points=2000)
    assert np.allclose(s2, 1 - np.cos(2 * np.pi * r), rtol=0.1)


def test_kolmogorov_scaling():
    """E(k) ~ k^-(2h+1) and S_2(r) ~ r^(2h) for a pure power law."""
    rng = np.random.default_rng(SEED)
    h, n, dx = 1 / 3, 256, 1 / 256
    psd = psd_power_law(wavenumber_norm((n, n), dx), h=h)
    u = gaussian_field(psd, dx, n_samples=8, rng=rng)

    k, spectrum = energy_spectrum(u, dx)
    k, spectrum = k[4:n // 4], spectrum[4:n // 4]
    slope = np.polyfit(np.log(k), np.log(spectrum), 1)[0]
    assert slope == pytest.approx(-(2 * h + 1), abs=0.1)

    # On a grid, S_2 ~ r^(2h) only for roughly 8 dx < r < L_tot / 8.
    r, s2 = structure_function(u, dx, lags=np.arange(8, n // 8 + 1))
    slope = np.polyfit(np.log(r), np.log(s2), 1)[0]
    assert slope == pytest.approx(2 * h, abs=0.1)


def test_time_structure_function_of_linear_signal():
    """u(t, x) = t at every point gives S_2(tau) = tau^2."""
    dt = 0.1
    u = np.arange(50)[:, None, None] * dt * np.ones((1, 4, 4))
    tau, s2 = time_structure_function(u, dt, lags=[1, 5, 20], max_points=5)
    assert np.allclose(s2, tau**2)
