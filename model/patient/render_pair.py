"""Render plots for an already-completed abrupt/linear Patient pair.

The grid deliberately records CSVs without rendering. This command turns any selected
pair into the same main and grouped diagnostic PNGs as an ordinary plotted run, without
retraining or rerunning continuations.
"""

import argparse
from pathlib import Path

from .plot import render, render_extra
from .protocols import CONTINUATIONS


SCHEDULES = ("abrupt", "linear")


def _render(csv_path):
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    png_path = csv_path.with_suffix(".png")
    render(str(csv_path), str(png_path))
    render_extra(str(csv_path), str(png_path))
    print(f"[render] {csv_path} -> {png_path} + grouped extras")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair_dir", help="directory containing seedN_abrupt/linear")
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument(
        "--schedule",
        action="append",
        choices=SCHEDULES,
        default=[],
        help="render only this schedule; repeat as needed (default: both)",
    )
    parser.add_argument(
        "--protocol",
        action="append",
        choices=tuple(CONTINUATIONS),
        default=[],
        help="render only this continuation; repeat as needed (default: all)",
    )
    args = parser.parse_args()

    pair_dir = Path(args.pair_dir)
    schedules = args.schedule or SCHEDULES
    protocols = args.protocol or tuple(CONTINUATIONS)
    try:
        for schedule in schedules:
            run_dir = pair_dir / f"seed{args.seed}_{schedule}"
            _render(run_dir / "train_e0.csv")
            for protocol in protocols:
                _render(run_dir / "branch" / protocol / "full.csv")
    except FileNotFoundError as exc:
        parser.error(f"required trajectory not found: {exc.args[0]}")


if __name__ == "__main__":
    main()
