"""Synthetic random fields reproducing the main statistics of turbulence."""

from importlib.metadata import version

__version__ = version("synturb") # read from pyproject.toml

# With these lines we can import as st and use st.statstics.power_spectrum() for example.
from .simulation import simulate
from .storage import load_evolution
from . import statistics