import numpy as np
import pytest

from synturb.fourier import wavenumber_norm
from synturb.spatial_spectrum import gaussian_field_ft, psd_power_law
from synturb.time_evolution import (
    ou_evolution,
    ou_step,
    time_scales_power_law,
)

SEED = 12345


def test_time_scales():
    """T_k = 1 / (d3 k^(2 beta)), and T_k is infinite at k = 0."""
    t_k = time_scales_power_law(np.array([0.0, 1.0, 4.0]), beta=1 / 2, d3=2.0)
    assert t_k[0] == np.inf
    assert t_k[1] == pytest.approx(1 / 2)
    assert t_k[2] == pytest.approx(1 / 8)


def test_ou_step_correlation():
    """The correlation between t and t + dt is exp(-dt / T_k)."""
    rng = np.random.default_rng(SEED)
    n, dx, dt = 8, 0.25, 0.3
    k = wavenumber_norm((n, n), dx)
    psd = psd_power_law(k, integral_scale=1.0)
    t_k = time_scales_power_law(k, integral_scale=1.0)
    u0 = gaussian_field_ft(psd, dx, n_samples=4000, rng=rng)
    u1 = ou_step(u0, psd, t_k, dt, dx, rng)
    mask = psd > 0
    corr = np.mean(u1 * np.conj(u0), axis=0).real[mask]
    var = np.mean(np.abs(u0) ** 2, axis=0)[mask]
    assert np.allclose(corr / var, np.exp(-dt / t_k[mask]), atol=0.1)


def test_ou_step_preserves_variance():
    """After several steps, the modes still have variance L_tot^d S(k)."""
    rng = np.random.default_rng(SEED)
    n, dx, dt = 8, 0.25, 0.3
    k = wavenumber_norm((n, n), dx)
    psd = psd_power_law(k, integral_scale=1.0)
    t_k = time_scales_power_law(k, integral_scale=1.0)
    u_hat = gaussian_field_ft(psd, dx, n_samples=4000, rng=rng)
    for _ in range(5):
        u_hat = ou_step(u_hat, psd, t_k, dt, dx, rng)
    mask = psd > 0
    var = np.mean(np.abs(u_hat) ** 2, axis=0)[mask]
    assert np.allclose(var / ((n * dx) ** 2 * psd[mask]), 1, atol=0.1)


def test_ou_evolution():
    """It yields n_steps + 1 fields of variance sum_k S(k) dk^d."""
    rng = np.random.default_rng(SEED)
    n, dx = 16, 1 / 16
    dk = 1 / (n * dx)
    k = wavenumber_norm((n, n), dx)
    psd = psd_power_law(k, integral_scale=0.2)
    t_k = time_scales_power_law(k, integral_scale=0.2)
    fields = list(ou_evolution(psd, t_k, 0.1, 5, dx, n_samples=1000, rng=rng))
    assert len(fields) == 6
    for u in fields:
        assert np.var(u) == pytest.approx(np.sum(psd) * dk**2, rel=0.05)
