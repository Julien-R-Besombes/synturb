"""Save and load functions for the simulation."""

import json
from pathlib import Path

import numpy as np


def save_evolution(folder, frames, n_frames, params):
    """Write fields and the simulation parameters to a folder.

    Parameters
    ----------
    folder : str or pathlib.Path
        Folder of the run. Must not already exist, otherwise raises FileExistsError.
    frames : iterator of numpy.ndarray
        Fields at successive times, e.g. the generator ``ou_evolution``.
    n_frames : int
        Number of fields to write.
    params : dict
        Parameters of the simulation.

    Raises
    ------
    FileExistsError
        If the folder already exists, so that no run is ever overwritten.
    """
    folder = Path(folder)
    folder.mkdir(parents=True)
    (folder / "params.json").write_text(json.dumps(params, indent=4))
    first = next(frames)
    data = np.lib.format.open_memmap(
        folder / "field.npy", mode="w+", dtype=np.float32,
        shape=(n_frames, *first.shape))
    data[0] = first
    for i in range(1, n_frames):
        data[i] = next(frames)
    data.flush()


def load_evolution(folder):
    """Load a run written by ``save_evolution``.

    Parameters
    ----------
    folder : str or pathlib.Path
        Folder of the run.

    Returns
    -------
    fields : numpy.ndarray
        Fields, shape ``(n_frames, ...)``. They are memory-mapped: only the
        parts that are used are read from the disk.
    params : dict
        Parameters of the simulation.
    """
    folder = Path(folder)
    fields = np.load(folder / "field.npy", mmap_mode="r")
    params = json.loads((folder / "params.json").read_text())
    return fields, params


def save_csv(path, columns):
    """Write columns of numbers to a CSV file.

    Parameters
    ----------
    path : str or pathlib.Path
        File to write.
    columns : dict
        Name of each column and its values, all of the same length.
    """
    np.savetxt(path, np.column_stack(list(columns.values())), delimiter=",",
               fmt="%.8g", header=",".join(columns), comments="")
