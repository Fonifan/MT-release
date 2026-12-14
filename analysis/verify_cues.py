"""Compare regenerated cue metrics or fresh runs with the archived evidence."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .cue_tables import CUES, PROTOCOLS, SCHEDULES, SEEDS
from .paths import ROOT


def compare(actual, expected):
    if actual.suffix == ".npz":
        with np.load(actual) as a, np.load(expected) as b:
            assert set(a.files) == set(b.files), actual
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key], err_msg=str(actual))
    else:
        pd.testing.assert_frame_equal(pd.read_csv(actual), pd.read_csv(expected),
                                      check_exact=True, obj=str(actual))


def check_fresh(output, seeds):
    counts = dict(training=0, continuations=0, copied_controls=0, input_files=0)
    for seed, schedule in product(seeds, SCHEDULES):
        for name in ("cause_specific", "pixel"):
            base = CUES / name
            paths = [base / "runs" / f"seed{seed}" / schedule]
            if name != "shared":
                paths.append(base / "training" / f"seed{seed}" / schedule)
            for path in paths:
                if not path.is_dir():
                    raise FileNotFoundError(path)
                for file in sorted(path.rglob("*")):
                    if file.name == "train_e0.csv":
                        key = "training"
                    elif file.name == "test.csv":
                        key = "copied_controls" if "fixed_cs" in file.parts else "continuations"
                    elif file.name in {"trial_inputs.csv", "observations.npz"}:
                        key = "input_files"
                    else:
                        continue
                    compare(output / name / file.relative_to(base), file)
                    counts[key] += 1
    assert counts == {key: n * len(seeds) for key, n in
                      zip(counts, (4, 24, 12, 76))}, counts
    print("Exact fresh-run matches", counts)


def check_metrics(output):
    count = 0
    for name in ("cause_specific", "pixel"):
        folder = output / ("metrics" if name in {"shared", "cause_specific", "pixel"} else "") / name
        for expected in sorted((CUES / name).glob("*.csv")):
            compare(folder / expected.name, expected)
            count += 1
    assert count == 7, count
    print(f"Matched {count} regenerated metric CSVs.")


def check_controls():
    for seed, schedule, protocol in product(SEEDS, SCHEDULES, PROTOCOLS):
        relative = Path("runs") / f"seed{seed}" / schedule
        for cue, arm in (("cs_plus", "cs_plus_control"), ("cs_minus", "cs_minus_switch")):
            control = CUES / "cause_specific" / relative / arm / protocol
            fixed = CUES / "pixel" / relative / "fixed_cs" / cue / protocol
            changed = CUES / "pixel" / relative / "pixel_change" / cue / protocol
            compare(fixed / "test.csv", control / "test.csv")
            compare(fixed / "observations.npz", changed / "observations.npz")
            compare(fixed / "trial_inputs.csv", changed / "trial_inputs.csv")
    print("Verified 72 reused controls and paired continuation inputs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/cues")
    parser.add_argument("--metrics", action="store_true")
    parser.add_argument("--fresh", nargs="+", type=int, choices=SEEDS, metavar="SEED")
    args = parser.parse_args()
    check_controls()
    if args.metrics:
        check_metrics(args.output)
    if args.fresh:
        check_fresh(args.output, args.fresh)
