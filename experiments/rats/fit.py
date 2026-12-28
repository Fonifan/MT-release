"""Run and fit the model on the schedules of Gershman et al. (2013).

    python -m experiments.rats.fit HANDSCORES_DIR OUT --jobs 4

HANDSCORES_DIR: handscores/ of github.com/mingyus/fear-extinction-latent-cause-inference.
3 CS-US trials; a day later 24 extinction trials with shocks on SHOCKS; a day later 4 tests.
Exp 1: 4 more tests after 30 days. Exp 2: 2 shocks a day before the first test. Rats cannot
avoid, so there is no choice. Score: squared error over 84 group means of freezing, with
freezing = a + b * expected shock (least squares).
"""
import argparse
import json
import math
import multiprocessing as mp
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.rats import song2022
from model.patient.agent import PatientAgent
from model.patient.config import PatientEnvConfig
from model.patient.data_generator import Segment, SegmentSchedule
from model.patient.loop import run_episode

DAY = 40            # trial steps
SHOCKS = song2022.SHOCKS
LABELS = {1: {"standard": "Std. Ext.", "gradual": "Grad. Ext.", "reverse": "Rev. Ext."},
          2: {"standard": "Standard Ext", "gradual": "Gradual Ext", "reverse": "Reverse Ext"}}
GROUPS = [(exp, schedule) for exp in (1, 2) for schedule in SHOCKS]
SPACE = {           # low, high, logarithmic
    "prior_alpha": (0.05, 6.0, True), "crp_baseline_b": (0.5, 10.0, True),
    "counts_decay": (0.7, 0.995, False), "belief_ema_decay": (0.0, 0.95, False),
    "reward_weight": (1.0, 20.0, False), "reward_decoder_lr": (0.01, 3.0, True)}


def load_rats(directory):
    """{(experiment, schedule): rats x cues}, cues = extinction 1-4 and 21-24, test, recovery."""
    rats = {}
    for exp in (1, 2):
        sheet = pd.read_excel(Path(directory) / f"gershman2013_experiment{exp}.xlsx", header=None)
        names = sheet[0].tolist()
        for schedule, label in LABELS[exp].items():
            first = last = names.index(label) + 1
            while last < len(names) and str(names[last]).startswith("FE"):
                last += 1
            columns = [2, 3, 4, 5, 7, 8, 9, 10, 14, 15, 16, 17] + ([22, 23, 24, 25] if exp == 1 else [])
            rats[exp, schedule] = sheet.iloc[first:last, columns].to_numpy(dtype=float)
    return rats


def scored(trials, exp):
    """The cues that were scored in the rats, from a full trial sequence."""
    test = trials[27:35] if exp == 1 else trials[29:33]
    return np.r_[trials[3:7], trials[23:27], test]


def segments(exp, schedule):
    def forced(name, steps, p_shock, delay=0):
        return Segment(name, steps, 1.0, p_shock, delay_before=delay, avoid_available=False)
    out = [forced("acquisition", 3, 1.0)]
    out += [forced("extinction", 1, float(i in SHOCKS[schedule]), DAY if i == 1 else 0) for i in range(1, 25)]
    if exp == 2:
        out.append(forced("reminder", 2, 1.0, DAY))
    out.append(forced("test", 4, 0.0, DAY))
    if exp == 1:
        out.append(forced("recovery", 4, 0.0, 30 * DAY))
    return out


def simulate(job):
    parameters, exp, schedule, seed = job
    torch.set_num_threads(1)
    cfg = PatientEnvConfig(seed=seed, calm_steps=0, **parameters)
    torch.manual_seed(seed)
    with tempfile.TemporaryDirectory() as tmp:
        run_episode(PatientAgent(cfg), cfg, f"{tmp}/log.csv", seed, SegmentSchedule(segments(exp, schedule)))
        log = pd.read_csv(f"{tmp}/log.csv", usecols=["freezing", "n_active"])
    return log.freezing.to_numpy(), int(log.n_active.iloc[-1])


def curves(pool, parameters, seeds):
    """Mean trial sequence per group, and the mean number of causes at the end."""
    jobs = [(parameters, *group, seed) for group in GROUPS for seed in seeds]
    results = pool.map(simulate, jobs, chunksize=1)
    n = len(seeds)
    parts = {g: results[i * n:(i + 1) * n] for i, g in enumerate(GROUPS)}
    return ({g: np.mean([r[0] for r in rs], axis=0) for g, rs in parts.items()},
            {g: float(np.mean([r[1] for r in rs])) for g, rs in parts.items()})


def vector(sequences):
    return np.concatenate([scored(sequences[g], g[0]) for g in GROUPS])


def score(model, data):
    a, b = np.linalg.lstsq(np.c_[np.ones_like(model), model], data, rcond=None)[0]
    if b < 0:
        a, b = data.mean(), 0.0
    return float(((a + b * model - data) ** 2).sum()), float(a), float(b)


def draw(rng, centre=None, space=SPACE):
    out = {}
    for name, (low, high, log) in space.items():
        lo, hi = (math.log(low), math.log(high)) if log else (low, high)
        if centre is None:
            x = lo + rng.random() * (hi - lo)
        else:
            x = (math.log(centre[name]) if log else centre[name]) + rng.normal(0, 0.1) * (hi - lo)
        x = min(max(x, lo), hi)
        out[name] = float(math.exp(x) if log else x)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rats"); ap.add_argument("out", type=Path)
    ap.add_argument("--random", type=int, default=200); ap.add_argument("--local", type=int, default=250)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rats = load_rats(args.rats)
    data = np.concatenate([np.nanmean(rats[g], axis=0) for g in GROUPS])
    rng = np.random.default_rng(0)
    tried = []
    with mp.get_context("spawn").Pool(args.jobs) as pool, open(args.out / "rats_search.jsonl", "w") as fh:
        for i in range(args.random + args.local):
            centre = None if i < args.random else min(tried, key=lambda r: r["sse"])["parameters"]
            parameters = draw(rng, centre)
            model = vector(curves(pool, parameters, range(24, 27))[0])
            tried.append(dict(sse=score(model, data)[0], parameters=parameters, model=model.tolist()))
            fh.write(json.dumps(tried[-1]) + "\n"); fh.flush()
        top = sorted(tried, key=lambda r: r["sse"])[:5]
        finals = {"paper parameters": {}, **{f"fitted {i + 1}": r["parameters"] for i, r in enumerate(top)}}
        result = {}
        for name, parameters in finals.items():
            sequences, causes = curves(pool, parameters, range(24, 36))
            sse, a, b = score(vector(sequences), data)
            result[name] = dict(sse=sse, a=a, b=b, parameters=parameters,
                                causes={str(k): v for k, v in causes.items()},
                                curves={str(k): v.tolist() for k, v in sequences.items()})
            print(name, round(sse, 3), {k: round(v, 3) for k, v in parameters.items()}, causes, flush=True)
    print("constant", round(float(((data - data.mean()) ** 2).sum()), 3))
    (args.out / "rats_fit.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
