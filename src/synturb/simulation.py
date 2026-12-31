"""Simulate the time evolution of a field and save the run."""

import numpy as np

from .fourier import wavenumber_norm
from .spatial_spectrum import psd_power_law
from .storage import save_evolution
from .time_evolution import ou_evolution, time_scales_power_law


def simulate(folder, n=256, dim=2, dt=0.01, n_steps=200, box_size=1.0,
             integral_scale=1.0, eta=0.0, h=1 / 3, beta=1 / 2, d3=1.0,
             seed=0):
    """Simulate a d-dimensional Gaussian field in time and save it in a folder.

    Parameters
    ----------
    folder : str or pathlib.Path
        Folder of the run. It must not exist yet.
    n : int, optional
        Number of points per direction. Default is 256. The total number of points is ``n**dim``.
    dim : int, optional
        Dimension of the field. 2 by default.
    dt : float, optional
        Time between two saved fields. Default is 0.01.
    n_steps : int, optional
        Number of time steps. Default is 200.
    box_size : float, optional
        Size ``L_tot`` of one side of the periodic box. Default is 1.
    integral_scale : float, optional
        Large scale ``L`` of the spectrum and of the time scales. Default is 1.
    eta : float, optional
        Dissipative length scale. Default is 0 (no cutoff).
    h : float, optional
        Hurst exponent. Default is 1/3 (Kolmogorov).
    beta : float, optional
        Temporal exponent. Default is 1/2 (sweeping).
    d3 : float, optional
        Constant setting the velocity scale. Default is 1.
    seed : int, optional
        Seed of the random number generator. Default is 0.
    """
    params = {"n": n, "dim": dim, "dt": dt, "n_steps": n_steps,
              "box_size": box_size, "integral_scale": integral_scale,
              "eta": eta, "h": h, "beta": beta, "d3": d3, "seed": seed}
    dx = box_size / n
    k = wavenumber_norm((n,) * dim, dx)
    psd = psd_power_law(k, h=h, dim=dim, integral_scale=integral_scale,
                        eta=eta)
    t_k = time_scales_power_law(k, beta, d3, integral_scale)
    rng = np.random.default_rng(seed)
    frames = ou_evolution(psd, t_k, dt, n_steps, dx, rng=rng)
    save_evolution(folder, frames, n_steps + 1, params)