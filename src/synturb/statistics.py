"""Spatial statistics of a field: power spectra and structure functions.

The box is assumed square, of side ``L_tot = N dx``, with ``dk = 1 / L_tot``.
Leading axes (before the last ``dim`` ones) hold independent samples and are
averaged. Dimension is 2 by default.
"""

import numpy as np

from .fourier import forward_dft, wavenumber_norm


def power_spectrum(u, dx, dim=2):
    """Estimate the power spectral density ``S(k)`` on the DFT grid.

    ``S(k) = <|u_hat(k)|^2> / L_tot**d``, the average running over the
    samples. It is the estimator of the PSD used to synthesise the field, so
    that ``sum_k S(k) dk**d`` equals the spatial mean of ``u**2``.

    Parameters
    ----------
    u : numpy.ndarray
        Real field(s); the last ``dim`` axes are spatial.
    dx : float
        Grid spacing.
    dim : int, optional
        Spatial dimension. Default is 2.

    Returns
    -------
    numpy.ndarray
        Estimated ``S(k)``, of shape ``u.shape[-dim:]``, in ``fftfreq``
        order.
    """
    n_points = u.shape[-dim:]
    box_size = n_points[0] * dx
    power = np.abs(forward_dft(u, dx, dim)) ** 2 / box_size**dim
    return power.reshape(-1, *n_points).mean(axis=0)


def energy_spectrum(u, dx, dim=2):
    """Estimate the shell-integrated (isotropic) spectrum ``E(k)``.

    ``E(k_j) = sum_{|k| in shell j} S(k) dk**(d-1)``, with shells of width
    ``dk`` centred on ``k_j = j dk``. For an isotropic field in 2D,
    ``E(k) = 2 pi k S(k)``, and ``sum_j E(k_j) dk`` equals the spatial mean
    of ``u**2``.

    Parameters
    ----------
    u : numpy.ndarray
        Real field(s); the last ``dim`` axes are spatial.
    dx : float
        Grid spacing.
    dim : int, optional
        Spatial dimension. Default is 2.

    Returns
    -------
    k_shells : numpy.ndarray
        Shell centres ``k_j``.
    spectrum : numpy.ndarray
        Estimated ``E(k_j)``.
    """
    n_points = u.shape[-dim:]
    dk = 1 / (n_points[0] * dx)
    psd = power_spectrum(u, dx, dim)
    shell = np.rint(wavenumber_norm(n_points, dx) / dk).astype(int)
    spectrum = np.bincount(shell.ravel(), weights=psd.ravel())
    spectrum *= dk ** (dim - 1)
    k_shells = np.arange(spectrum.size) * dk
    return k_shells, spectrum


def structure_function(u, dx, lags, order=2, axis=-1):
    """Estimate the structure function of increments along one axis.

    ``S_p(l) = < |u(x + l e) - u(x)|^p >``, averaged over all points (and
    samples), using periodicity.

    Parameters
    ----------
    u : numpy.ndarray
        Real field(s).
    dx : float
        Grid spacing.
    lags : sequence of int
        Lags in number of grid points.
    order : float, optional
        Order ``p``. Default is 2.
    axis : int, optional
        Axis along which increments are taken. Default is the last one.

    Returns
    -------
    r : numpy.ndarray
        Lags in physical units ``l * dx``.
    s_p : numpy.ndarray
        Estimated structure function at each lag.
    """
    lags = np.asarray(lags)
    s_p = [np.mean(np.abs(np.roll(u, -lag, axis=axis) - u) ** order)
           for lag in lags]
    return lags * dx, np.array(s_p)
