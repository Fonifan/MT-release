"""Confirm a setting that shows the schedule effect with new seeds and trace how it arises.

    python -m experiments.rats.mechanism HANDSCORES_DIR OUT --jobs 4      (after the searches)

Variants of the chosen setting: as it is; a single cause; counts that do not decay between
sessions. For comparison, the best single-cause setting of its own search.
"""
import argparse
import json
import multiprocessing as mp
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from experiments.rats.fit import GROUPS, load_rats, score, segments, vector
from experiments.rats.schedule_effect import contrasts, rat_contrasts
from model.patient.agent import PatientAgent
from model.patient.config import PatientEnvConfig
from model.patient.data_generator import SegmentSchedule
from model.patient.loop import run_episode

NAMES = ("level, exp. 1", "level, exp. 2", "return, exp. 1", "return, exp. 2")
SEEDS = range(100, 124)


def best(path):
    return min((json.loads(line) for line in open(path)), key=lambda r: r["objective"])["parameters"]


def trace(job):
    """One simulated rat, one row per trial. Cause 0 is the one formed in acquisition."""
    variant, parameters, exp, schedule, seed = job
    torch.set_num_threads(1)
    cfg = PatientEnvConfig(seed=seed, calm_steps=0, **parameters)
    torch.manual_seed(seed)
    with tempfile.TemporaryDirectory() as tmp:
        run_episode(PatientAgent(cfg), cfg, f"{tmp}/log.csv", seed, SegmentSchedule(segments(exp, schedule)))
        log = pd.read_csv(f"{tmp}/log.csv")
    keep = ["segment", "shock", "freezing", "n_active"] + [
        f"{c}_{k}" for c in ("q_z", "p_shock", "b_pred") for k in range(cfg.k_max)]
    return log[keep].assign(variant=variant, exp=exp, schedule=schedule, seed=seed, trial=range(1, len(log) + 1))


def effects(d, data):
    """The four contrasts per seed (a, b fitted to the mean over seeds), and the overall error."""
    seeds = sorted(d.seed.unique())
    curves = {(s, *g): x.freezing.to_numpy() for (s, *g), x in d.groupby(["seed", "exp", "schedule"])}
    models = np.array([vector({g: curves[(s, *g)] for g in GROUPS}) for s in seeds])
    sse, a, b = score(models.mean(0), data)
    return sse, b, np.array([contrasts(a + b * m) for m in models])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rats"); ap.add_argument("out", type=Path); ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    rats = load_rats(args.rats)
    data = np.concatenate([np.nanmean(rats[g], axis=0) for g in GROUPS])
    target = rat_contrasts(rats)
    chosen = best(args.out / "effect_search_refined.jsonl")
    variants = {"chosen": chosen, "chosen, single cause": {**chosen, "k_max": 1},
                "chosen, no decay between sessions": {**chosen, "decay_counts_during_declared_delays": False},
                "best single-cause setting": {**best(args.out / "effect_search_single.jsonl"), "k_max": 1}}
    jobs = [(v, p, *g, s) for v, p in variants.items() for g in GROUPS for s in SEEDS]
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        trials = pd.concat(pool.map(trace, jobs, chunksize=4))
    trials.to_csv(args.out / "effect_trials.csv.gz", index=False)
    rows = [dict(variant="rats", measure=n, mean=m, low=m - 1.96 * s, high=m + 1.96 * s)
            for n, m, s in zip(NAMES, *target)]
    for v in variants:
        sse, b, c = effects(trials[trials.variant == v], data)
        half = stats.t.ppf(0.975, len(c) - 1) * c.std(0, ddof=1) / np.sqrt(len(c))
        rows += [dict(variant=v, measure=n, mean=m, low=m - h, high=m + h, agree=int(k), sse=sse, b=b)
                 for n, m, h, k in zip(NAMES, c.mean(0), half, (c > 1e-9).sum(0))]
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "effect_confirmed.csv", index=False)
    print(json.dumps(variants, indent=1)); print(table.round(3).to_string())


if __name__ == "__main__":
    main()
