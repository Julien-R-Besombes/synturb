"""Spatial statistics of a field: power spectra and structure functions.

The box is assumed square, of side ``L_tot = N dx``, with ``dk = 1 / L_tot``.
Leading axes (before the last ``dim`` ones) hold independent samples and are
averaged. Dimension is 2 by default.
"""

import math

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


def structure_function(u, dx, lags, order=2, axis=-1, max_points=None):
    """Estimate the structure function of increments along one axis.

    ``S_p(l) = < |u(x + l e) - u(x)|^p >``, averaged over all points (and
    samples), or over ``max_points`` of them at most, using periodicity.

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
    max_points : int or None, optional
        Maximum number of points averaged, evenly spaced in the array. If
        None (default), all points.

    Returns
    -------
    r : numpy.ndarray
        Lags in physical units ``l * dx``.
    s_p : numpy.ndarray
        Estimated structure function at each lag.
    """
    lags = np.asarray(lags)
    step = 1 if max_points is None else math.ceil(u.size / max_points)
    s_p = []
    for lag in lags:
        increments = np.roll(u, -lag, axis=axis) - u
        increments = increments.ravel()[::step]  # keep one point in step
        s_p.append(np.mean(np.abs(increments) ** order))
    return lags * dx, np.array(s_p)

# ____ Temporal statistics ____

def time_structure_function(u, dt, lags, order=2, max_points=None):
    """Estimate the structure function of increments in time.

    ``S_p(tau) = < |u(t + tau, x) - u(t, x)|^p >``, averaged over all times
    ``t`` and all points of space, or over ``max_points`` of them at most.
    The field is assumed statistically stationary.

    Parameters
    ----------
    u : numpy.ndarray
        Fields at successive times; axis 0 is time.
    dt : float
        Time between two fields.
    lags : sequence of int
        Time lags in number of steps, from 1 to ``len(u) - 1``.
    order : float, optional
        Order ``p``. Default is 2.
    max_points : int or None, optional
        Maximum number of points of space used, evenly spaced in the array.
        If None (default), all points.

    Returns
    -------
    tau : numpy.ndarray
        Lags in physical units ``lags * dt``.
    s_p : numpy.ndarray
        Estimated structure function at each lag.
    """
    lags = np.asarray(lags)
    series = u.reshape(len(u), -1)
    n_points = series.shape[1]
    step = 1 if max_points is None else math.ceil(n_points / max_points)
    series = series[:, ::step]  # keep one point in step
    s_p = []
    for lag in lags:
        increments = series[lag:] - series[:-lag]
        s_p.append(np.mean(np.abs(increments) ** order))
    return lags * dt, np.array(s_p)
