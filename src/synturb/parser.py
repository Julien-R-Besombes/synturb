"""Command line of synturb.

``synturb simulate FOLDER [options]`` simulates a field and saves the run.
``synturb analyze FOLDER [options]`` computes the statistics of a saved run.
"""

import argparse

from .analysis import analyze
from .simulation import simulate


def build_parser():
    """Build the parser of the command line.

    The options of ``simulate`` have the names and the default values of the
    arguments of the function ``simulate``.

    Returns
    -------
    argparse.ArgumentParser
        Parser with two subcommands, ``simulate`` and ``analyze``.
    """
    parser = argparse.ArgumentParser(
        prog="synturb", description="Simulate synthetic turbulent random fields.")
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser(
        "simulate", help="simulate a field, make it evolve in time and save in a folder",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    command.add_argument("folder",
                         help="folder of the run, it must not exist yet")
    command.add_argument("--n", type=int, default=256,
                         help="number of points per direction")
    command.add_argument("--dim", type=int, default=2,
                         help="dimension of the field")
    command.add_argument("--dt", type=float, default=0.01,
                         help="time between two saved fields")
    command.add_argument("--n-steps", type=int, default=200,
                         help="number of time steps")
    command.add_argument("--box-size", type=float, default=1.0,
                         help="size L_tot of the periodic box")
    command.add_argument("--integral-scale", type=float, default=1.0,
                         help="large scale L")
    command.add_argument("--eta", type=float, default=0.0,
                         help="dissipative length scale, 0 for no cutoff")
    command.add_argument("--h", type=float, default=1 / 3,
                         help="Hurst exponent")
    command.add_argument("--beta", type=float, default=1 / 2,
                         help="temporal exponent")
    command.add_argument("--d3", type=float, default=1.0,
                         help="constant setting the velocity scale")
    command.add_argument("--seed", type=int, default=0,
                         help="seed of the random number generator")

    command = commands.add_parser(
        "analyze", help="save the statistics of a run in CSV files",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    command.add_argument("folder", help="folder of the run")
    command.add_argument("--space-orders", type=float, nargs="+", default=[2],
                         help="orders p of the structure functions in space")
    command.add_argument("--time-orders", type=float, nargs="+", default=[2],
                         help="orders p of the structure functions in time")
    command.add_argument("--max-points", type=int, default=None,
                         help="maximum number of points used in each field by "
                              "the structure functions, None for all")
    command.add_argument("--every", type=int, default=1,
                         help="use one field in EVERY for the statistics in "
                              "space")
    return parser


def main(argv=None):
    """Run the command line.

    Parameters
    ----------
    argv : list of str or None, optional
        Arguments of the command. If None (default), those typed in the
        terminal.
    """
    parser = build_parser()
    options = vars(parser.parse_args(argv))
    command = options.pop("command")
    folder = options["folder"]
    if command == "simulate":
        try:
            simulate(**options)
        except FileExistsError:
            parser.error(f"The folder {folder} already exists. "
                         "Please choose another one or delete this directory.")
        print(f"Run saved in {folder}")
    else:
        try:
            analyze(**options)
        except FileNotFoundError:
            parser.error(f"There is no run in the folder {folder}.")
        print(f"Statistics saved in {folder}")
