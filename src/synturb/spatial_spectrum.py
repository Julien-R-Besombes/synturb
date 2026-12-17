"""Spatial power spectral density and fractional Gaussian field synthesis."""

import numpy as np

from .fourier import inverse_dft
from .noise import gaussian_white_noise_ft


def regularised_norm(k, integral_scale=None):
    """Return the regularized norm ``|k|_{1/L} = sqrt(|k|^2 + L^-2)``.

    Parameters
    ----------
    k : numpy.ndarray
        Wavenumber norms ``|k|``.
    integral_scale : float or None, optional
        Large scale ``L`` regularising the norm. If None, ``|k|`` is returned.

    Returns
    -------
    numpy.ndarray
        Regularised norm, same shape as ``k``.
    """
    k = np.asarray(k, dtype=float)
    if integral_scale is None:
        return k
    return np.sqrt(k**2 + integral_scale ** (-2))


def psd_power_law(k, h=1 / 3, dim=2, amplitude=1.0, integral_scale=None,
                  eta=0.0):
    """Compute the d-dimensional power spectral density of the field.

    ``S(k) = amplitude * |k|_{1/L}^{-(2h + dim)} * exp(-eta |k|)``.
    The ``k = 0`` mode is set to zero so the field has zero mean.

    Parameters
    ----------
    k : numpy.ndarray
        Wavenumber norms ``|k|``, any shape.
    h : float, optional
        Hurst exponent, ``0 < h < 1``. Default is 1/3 (Kolmogorov).
    dim : int, optional
        Spatial dimension. Default is 2.
    amplitude : float, optional
        Kolmogorov constant. Default is 1.
    integral_scale : float or None, optional
        Large scale ``L`` regularising the spectrum at small ``k``. If None,
        the pure power law is used.
    eta : float, optional
        Dissipative length scale of the exponential cutoff. Default is 0
        (no cutoff).

    Returns
    -------
    numpy.ndarray
        PSD ``S(k)``, same shape as ``k``.
    """
    k = np.asarray(k, dtype=float)
    k_reg = regularised_norm(k, integral_scale)
    psd = np.zeros_like(k)
    mask = k > 0
    psd[mask] = (amplitude * k_reg[mask] ** (-(2 * h + dim))
                 * np.exp(-eta * k[mask]))
    return psd


def gaussian_field_ft(psd, dx, n_samples=None, rng=None):
    """Sample the Fourier modes of a stationary Gaussian field of given PSD.

    ``Take u_hat(k) = sqrt(S(k)) W_hat(k)``, so that ``E[|u_hat(k)|^2] = L_tot**d S(k)``.

    Parameters
    ----------
    psd : numpy.ndarray
        PSD ``S(k)`` evaluated on the DFT grid, shape ``n_points``.
    dx : float
        Grid spacing.
    n_samples : int or None, optional
        Number of independent samples (leading axis), or None for one field.
    rng : numpy.random.Generator or None, optional
        Random number generator.

    Returns
    -------
    numpy.ndarray
        Complex Fourier modes of the field.
    """
    w_hat = gaussian_white_noise_ft(psd.shape, dx, n_samples, rng)
    return np.sqrt(psd) * w_hat


def gaussian_field(psd, dx, n_samples=None, rng=None):
    """Sample a real stationary Gaussian field of given PSD on the grid.

    Parameters
    ----------
    psd : numpy.ndarray
        PSD ``S(k)`` evaluated on the DFT grid, shape ``n_points``.
    dx : float
        Grid spacing.
    n_samples : int or None, optional
        Number of independent samples (leading axis), or None for one field.
    rng : numpy.random.Generator or None, optional
        Random number generator.

    Returns
    -------
    numpy.ndarray
        Real field(s) of shape ``psd.shape`` or ``(n_samples, *psd.shape)``.
    """
    u_hat = gaussian_field_ft(psd, dx, n_samples, rng)
    return inverse_dft(u_hat, dx, psd.ndim)
