"""Gaussian white noise on a periodic grid, in real and Fourier space."""

import numpy as np

from .fourier import forward_dft


def gaussian_white_noise(n_points, dx, n_samples=None, rng=None):
    """Generate a discrete Gaussian white noise on a periodic grid.

    The discrete white noise ``W(x)``, is defined as a centered Gaussian field
    of covariance ``E[W(x) W(y)] = delta(x - y)/dx**d``.
    
    Parameters
    ----------
    n_points : sequence of int
        Number of points in each direction, e.g. ``(N_x, N_y)``.
    dx : float
        Grid spacing.
    n_samples : int or None, optional
        Number of independent samples. If None (default), a single field of
        shape ``n_points`` is returned; otherwise the shape is
        ``(n_samples, *n_points)``.
    rng : numpy.random.Generator or None, optional
        The random number generator (the seed). A default generator is used if None.

    Returns
    -------
    numpy.ndarray
        White noise samples.
    """
    rng = np.random.default_rng() if rng is None else rng
    n_points = tuple(n_points)
    d = len(n_points)
    shape = n_points if n_samples is None else (n_samples, *n_points)
    return rng.standard_normal(shape) / dx ** (d / 2)


def gaussian_white_noise_ft(n_points, dx, n_samples=None, rng=None):
    """Generate the Fourier modes of a discrete Gaussian white noise.

    The modes satisfy ``E[|W_hat(k)|^2] = L_tot**d``.

    Parameters
    ----------
    n_points : sequence of int
        Number of points in each direction.
    dx : float
        Grid spacing.
    n_samples : int or None, optional
        Number of independent samples, see :func:`gaussian_white_noise`.
    rng : numpy.random.Generator or None, optional
        Random number generator (the seed). A default generator is used if None.

    Returns
    -------
    numpy.ndarray
        Complex Fourier modes, same shape as the real-space noise.
    """
    w = gaussian_white_noise(n_points, dx, n_samples, rng)
    return forward_dft(w, dx, len(tuple(n_points)))
