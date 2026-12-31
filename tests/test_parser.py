import inspect

import pytest

from synturb.parser import build_parser, main
from synturb.simulation import simulate
from synturb.storage import load_evolution


def test_simulate_command(tmp_path):
    """The options of the command line are those of the saved run."""
    folder = str(tmp_path / "run")
    main(["simulate", folder, "--n", "16", "--n-steps", "5", "--eta", "0.1"])
    fields, params = load_evolution(folder)
    assert fields.shape == (6, 16, 16)
    assert params["eta"] == 0.1


def test_simulate_refuses_an_existing_folder(tmp_path):
    """The command stops if the folder already exists."""
    with pytest.raises(SystemExit):
        main(["simulate", str(tmp_path), "--n", "16", "--n-steps", "5"])


def test_analyze_command(tmp_path):
    """The command saves the statistics in the folder of the run."""
    folder = tmp_path / "run"
    main(["simulate", str(folder), "--n", "16", "--n-steps", "5"])
    main(["analyze", str(folder), "--space-orders", "2", "4",
          "--time-orders", "3", "--max-points", "50", "--every", "2"])
    for name, header in [("spectrum", "k,E"),
                         ("structure_functions", "l,S_2,S_4"),
                         ("time_structure_functions", "tau,S_3")]:
        lines = (folder / f"{name}.csv").read_text().splitlines()
        assert lines[0] == header


def test_same_defaults_as_simulate():
    """Without options, the command uses the default values of simulate."""
    options = vars(build_parser().parse_args(["simulate", "run"]))
    for name, parameter in inspect.signature(simulate).parameters.items():
        if name != "folder":
            assert options[name] == parameter.default
