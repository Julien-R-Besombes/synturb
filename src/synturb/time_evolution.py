"""Temporal evolution of the Fourier modes.

Ornstein-Uhlenbeck evolution for the scalar field::

    d u_hat(t, k) = -u_hat/T_k dt + sqrt(2 S(k) / T_k) dW_hat(t, k)

integrated with the exact-in-law exponential scheme::

    u_hat_{m+1} = a_k u_hat_m + sqrt(S(k) (1 - a_k^2)) W_hat_{m+1},
    a_k = exp(-dt / T_k)
"""

import numpy as np

from .fourier import inverse_dft
from .noise import gaussian_white_noise_ft
from .spatial_spectrum import gaussian_field_ft, regularised_norm


def time_scales_power_law(k, beta=1 / 2, d3=1.0, integral_scale=None):
    """Compute the characteristic time scale of each Fourier mode.

    ``T_k = 1 / (d3 * |k|_{1/L}^{2 beta})``.

    Parameters
    ----------
    k : numpy.ndarray
        Wavenumber norms ``|k|``.
    beta : float, optional
        Temporal exponent. Default is 1/2.
    d3 : float, optional
        Constant setting the velocity scale. Default is 1.
    integral_scale : float or None, optional
        Large scale ``L`` regularising ``|k|``. If None, ``|k|`` is used.

    Returns
    -------
    numpy.ndarray
        Time scales ``T_k``, same shape as ``k``.
    """
    rate = d3 * regularised_norm(k, integral_scale) ** (2 * beta)
    t_k = np.full_like(rate, np.inf)
    np.divide(1.0, rate, out=t_k, where=rate > 0)
    return t_k


def ou_step(u_hat, psd, t_k, dt, dx, rng=None):
    """Advance the Fourier modes by one exponential-scheme step.

    Parameters
    ----------
    u_hat : numpy.ndarray
        Fourier modes at time ``t_m``. The last ``psd.ndim`` axes are
        spectral; leading axes are independent samples.
    psd : numpy.ndarray
        PSD ``S(k)`` on the DFT grid.
    t_k : numpy.ndarray
        Time scales ``T_k`` on the DFT grid.
    dt : float
        Time step.
    dx : float
        Grid spacing.
    rng : numpy.random.Generator or None, optional
        Random number generator.

    Returns
    -------
    numpy.ndarray
        Fourier modes at time ``t_m + dt``.
    """
    n_points = psd.shape
    n_samples = u_hat.shape[0] if u_hat.ndim > psd.ndim else None
    a_k = np.exp(-dt / t_k)
    w_hat = gaussian_white_noise_ft(n_points, dx, n_samples, rng)
    return a_k * u_hat + np.sqrt(psd * (1 - a_k**2)) * w_hat


def ou_evolution(psd, t_k, dt, n_steps, dx, n_samples=None, rng=None,
                 u_hat0=None):
    """Simulate the one-layer Ornstein-Uhlenbeck field in time.

    By default the initial condition is drawn from the stationary
    distribution (fractional Gaussian field of PSD ``S``), so the simulated
    field is statistically stationary at all times.

    Parameters
    ----------
    psd : numpy.ndarray
        PSD ``S(k)`` on the DFT grid.
    t_k : numpy.ndarray
        Time scales ``T_k`` on the DFT grid.
    dt : float
        Time step.
    n_steps : int
        Number of time steps.
    dx : float
        Grid spacing.
    n_samples : int or None, optional
        Number of independent samples (leading axis), or None for one field.
    rng : numpy.random.Generator or None, optional
        Random number generator.
    u_hat0 : numpy.ndarray or None, optional
        Initial Fourier modes. If None, sampled from the stationary law.

    Yields
    ------
    numpy.ndarray
        Real field at times ``0, dt, ..., n_steps * dt`` (``n_steps + 1``
        fields).
    """
    rng = np.random.default_rng() if rng is None else rng
    if u_hat0 is None:
        u_hat = gaussian_field_ft(psd, dx, n_samples, rng)
    else:
        u_hat = u_hat0
    yield inverse_dft(u_hat, dx, psd.ndim)
    for _ in range(n_steps):
        u_hat = ou_step(u_hat, psd, t_k, dt, dx, rng)
        yield inverse_dft(u_hat, dx, psd.ndim)

