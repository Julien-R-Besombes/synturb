import numpy as np

from synturb.simulation import simulate
from synturb.storage import load_evolution

SEED = 12345


def test_simulate(tmp_path):
    """The generated fields are consistent with the parameters."""
    params = {"n": 16, "dim": 2, "dt": 0.1, "n_steps": 10, "box_size": 2.0,
              "integral_scale": 0.5, "eta": 0.01, "h": 1/3, "beta": 1/2,
              "d3": 1.0, "seed": SEED}
    simulate(tmp_path / "run", **params)
    fields, saved_params = load_evolution(tmp_path / "run")
    assert fields.shape == (11, 16, 16)
    assert saved_params == params

def test_same_seed_gives_same_run(tmp_path):
    """Two runs with the same seed are identical."""
    simulate(tmp_path / "a", n=16, n_steps=10, seed=SEED)
    simulate(tmp_path / "b", n=16, n_steps=10, seed=SEED)
    fields_a, _ = load_evolution(tmp_path / "a")
    fields_b, _ = load_evolution(tmp_path / "b")
    assert np.array_equal(fields_a, fields_b)