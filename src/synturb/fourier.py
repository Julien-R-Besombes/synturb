"""Discrete Fourier transform conventions on a periodic box.

For a general dimension ``d``, we choose the following convention for the 
discrete Fourier transform. On a periodic box of side ``L_tot``,
discretised with ``N`` points per axes (``dx = L_tot / N``), the
wavevectors are ``k_m = m / L_tot`` in cycles per unit length. The transforms
are::

    f_hat(k_m) = sum_n exp(-2 i pi k_m . x_n) f(x_n) dx^d
    f(x_n)     = sum_m exp(+2 i pi k_m . x_n) f_hat(k_m) dk^d,  dk = 1/L_tot

All functions act on the last ``dim`` axes, so leading axes can be used
for independent samples or time steps.
"""

import numpy as np


def _spatial_axes(dim):
    """Return the tuple of the last ``dim`` axes."""
    return tuple(range(-dim, 0))


def forward_dft(f, dx, dim):
    """Compute the Fourier modes of a real-space field.

    Parameters
    ----------
    f : numpy.ndarray
        Field sampled on the grid, the last ``dim`` axes are spatial.
    dx : float
        Grid spacing.
    dim : int
        Number of spatial dimensions.

    Returns
    -------
    numpy.ndarray
        Complex Fourier modes ``fft(f) * dx**dim``.
    """
    return np.fft.fftn(f, axes=_spatial_axes(dim)) * dx**dim


def inverse_dft(f_hat, dx, dim):
    """Compute the real-space field from its Fourier modes.

    Inverse of :func:`forward_dft`. The imaginary part is dropped: it is at
    machine precision when ``f_hat`` is Hermitian symmetric.

    Parameters
    ----------
    f_hat : numpy.ndarray
        Fourier modes, the last ``dim`` axes are spectral.
    dx : float
        Grid spacing.
    dim : int
        Number of spatial dimensions.

    Returns
    -------
    numpy.ndarray
        Real field ``ifft(f_hat) / dx**dim``.
    """
    return np.fft.ifftn(f_hat, axes=_spatial_axes(dim)).real / dx**dim


def wavevectors(n_points, dx):
    """Build the grid of wavevectors associated with the DFT.

    Parameters
    ----------
    n_points : sequence of int
        Number of points in each direction, e.g. ``(N_x, N_y)``.
    dx : float
        Grid spacing.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(dim, *n_points)``; ``k[i]`` is the i-th component
        of the wavevector (in cycles per unit length, ``fftfreq`` order).
    """
    k1d = [np.fft.fftfreq(n, d=dx) for n in n_points]
    return np.array(np.meshgrid(*k1d, indexing="ij"))


def wavenumber_norm(n_points, dx):
    """Return the norm ``|k|`` of the wavevectors on the DFT grid.

    Parameters
    ----------
    n_points : sequence of int
        Number of points in each direction.
    dx : float
        Grid spacing.

    Returns
    -------
    numpy.ndarray
        Array of shape ``n_points`` containing ``|k|``.
    """
    return np.sqrt(np.sum(wavevectors(n_points, dx) ** 2, axis=0))
