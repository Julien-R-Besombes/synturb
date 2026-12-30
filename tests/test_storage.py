import numpy as np
import pytest

from synturb.storage import load_evolution, save_evolution

SEED = 12345


def test_save_and_load(tmp_path):
    """Loading a run gives back the saved fields and parameters."""
    rng = np.random.default_rng(SEED)
    fields = rng.standard_normal((5, 8, 8))
    params = {"n": 8, "dt": 0.1} # example of what could be the parameters dict
    save_evolution(tmp_path / "run", iter(fields), 5, params)
    loaded, loaded_params = load_evolution(tmp_path / "run")
    assert np.allclose(loaded, fields)
    assert loaded_params == params


def test_existing_run_is_not_overwritten(tmp_path):
    """Saving in a folder that already exists raises an error."""
    fields = np.zeros((2, 4, 4))
    save_evolution(tmp_path / "run", iter(fields), 2, {})
    with pytest.raises(FileExistsError):
        save_evolution(tmp_path / "run", iter(fields), 2, {})
