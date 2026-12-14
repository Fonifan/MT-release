"""Recompute the two six-seed cue comparisons directly from trial logs."""
from itertools import product
import hashlib
import json

import pandas as pd

from .paths import ROOT

CUES = ROOT / "runs/cues"
SEEDS = range(24, 30)
SCHEDULES = ("abrupt", "linear")
PROTOCOLS = ("sr", "reinstatement", "rapid_reacq")


def cue_rows(campaign, arms, root=CUES, seeds=SEEDS):
    for schedule, protocol in product(SCHEDULES, PROTOCOLS):
        row = dict(schedule=schedule, protocol=protocol, n=len(seeds))
        means = {}
        for arm, directory in arms.items():
            onset, splits = [], 0
            for seed in seeds:
                base = root / campaign / "runs" / f"seed{seed}" / schedule / directory / protocol
                path = base / "test.csv"
                meta = json.loads((base / "metadata.json").read_text())
                if hashlib.sha256(path.read_bytes()).hexdigest() != meta["csv_sha256"]:
                    raise ValueError(f"Trajectory checksum differs at {path}")
                frame = pd.read_csv(path, usecols=["phase", "freezing", "split_now"])
                window = frame.loc[frame.phase == frame.phase.max(), "freezing"].head(5)
                if len(window) != 5 or window.isna().any():
                    raise ValueError(f"Incomplete onset window at {path}")
                onset.append(window.mean())
                splits += int(frame.split_now.any())
            means[arm] = pd.Series(onset, index=seeds)
            row[arm + "_split_seeds"] = splits
        control, intervention = means.values()
        means["difference"] = intervention - control
        for name, values in means.items():
            row[name + "_mean"] = values.mean()
            row[name + "_sample_sd"] = values.std(ddof=1)
        yield row


def cue_tables(root=CUES, seeds=SEEDS):
    yield "cs_extinction_tests", list(cue_rows("pixel", {
        "fixed": "fixed_cs/cs_minus", "image_change": "pixel_change/cs_minus"}, root, seeds))
    yield "cs_switch", list(cue_rows("cause_specific", {
        "control": "cs_plus_control", "switch": "cs_minus_switch"}, root, seeds))
