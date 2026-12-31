"""Compute the statistics of a saved run and write them to CSV files."""

from pathlib import Path

import numpy as np

from .statistics import (
    energy_spectrum,
    structure_function,
    time_structure_function,
)
from .storage import load_evolution, save_csv


def analyze(folder, space_orders=(2,), time_orders=(2,), max_points=None,
            every=1):
    """Compute the statistics of a run and write them in its folder.

    Three files are written:

    - ``spectrum.csv``: ``k`` and ``E(k)``;
    - ``structure_functions.csv``: ``l`` and one column ``S_p(l)`` per order p;
    - ``time_structure_functions.csv``: ``tau`` and one column ``S_p(tau)`` per
      order p.

    Parameters
    ----------
    folder : str or pathlib.Path
        Folder of the run.
    space_orders : sequence of float, optional
        Orders ``p`` of the structure functions in space. Default is 2 only.
    time_orders : sequence of float, optional
        Orders ``p`` of the structure functions in time. Default is 2 only.
    max_points : int or None, optional
        Maximum number of points used in each field by the structure
        functions for the average. If None (default), all points.
    every : int, optional
        One field in ``every`` timesteps is used to compute the space statistics 
        (structure functions and energy spectrum). Default is 1.
    """
    folder = Path(folder)
    fields, params = load_evolution(folder)
    n = params["n"]
    dx = params["box_size"] / n
    snapshots = fields[::every]

    spectra = []
    for u in snapshots:
        k, spectrum = energy_spectrum(u, dx, params["dim"])
        spectra.append(spectrum)
    save_csv(folder / "spectrum.csv", {"k": k, "E": np.mean(spectra, axis=0)})

    lags = np.unique(np.geomspace(1, n // 2, 25).astype(int))
    columns = {}
    for p in space_orders:
        s_p = []
        for u in snapshots:
            r, s_p_field = structure_function(u, dx, lags, order=p,
                                              max_points=max_points)
            s_p.append(s_p_field)
        columns["l"] = r
        columns[f"S_{p:g}"] = np.mean(s_p, axis=0)
    save_csv(folder / "structure_functions.csv", columns)

    lags = np.unique(np.geomspace(1, len(fields) - 1, 25).astype(int))
    columns = {}
    for p in time_orders:
        columns["tau"], columns[f"S_{p:g}"] = time_structure_function(
            fields, params["dt"], lags, order=p, max_points=max_points)
    save_csv(folder / "time_structure_functions.csv", columns)
