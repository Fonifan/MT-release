#!/usr/bin/env python3
"""Export current reference, model, controller and cue-ablation tables."""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
from collections import Counter

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CAMPAIGN = ROOT / "runs/ablations/final_mechanistic_v1"
SEEDS = range(24, 30)
SCHEDULES = ("abrupt", "linear")
MODEL = {"Reference": "reference", "Transformer": "transformer_encoder",
         "Stick-breaking": "stick_breaking_prior", "Single cause": "single_cause",
         "No KL": "no_prior_kl", "No delay decay": "no_declared_delay_decay"}
POLICY = ("reference", "counterfactual_credit", "counterfactual_credit_fixed_entropy",
          "freezing_proxy_actor_input")
COLS = {"t", "phase", "avoid", "shock", "freezing", "split_now", "loss",
        "actor_loss", "critic_loss", "action_prob_avoid", "p_z_1", "denominator",
        "entropy", "entropy_coefficient", "entropy_target", "advantage_sq_ema",
        "advantage_rms_divisor", "actor_advantage", "td_advantage",
        "parallel_td_advantage_mean", "parallel_td_advantage_std", "actor_state_0",
        "b_pred_0", "policy_expected_shock_input", "beta_kl", "elbo_beta"}
CACHE = {}
FILES = {}


def frame(path):
    path = path.resolve()
    if path not in CACHE:
        CACHE[path] = pd.read_csv(path, usecols=lambda c: c in COLS)
        FILES[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return CACHE[path]


def checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def phases(f):
    return f[f.phase == f.phase.min()], f[f.phase == f.phase.max()]


def mean(f, column, n, last=False):
    return float((f.tail(n) if last else f.head(n))[column].mean())


def metrics(base, training_base=None):
    train = frame((training_base or base) / "train_e0.csv")
    sr, ri, ra = [frame(base / "branch" / p / "test.csv")
                  for p in ("sr", "reinstatement", "rapid_reacq")]
    assert tuple(map(len, (train, sr, ri, ra))) == (1000, 100, 75, 50), base
    acq, ext = phases(train)
    mem, srtest = phases(sr)
    _, ritest = phases(ri)
    _, ratest = phases(ra)
    assert (len(acq), len(ext), len(mem), len(srtest), len(ritest), len(ratest)) == (150, 850, 40, 60, 60, 50)
    assert set(train.avoid) <= {0.0, 1.0}
    assert set(train.shock) <= {0.0, 1.0}
    assert np.all(acq.shock == 1)
    assert np.all(sr.shock == 0) and np.all(ritest.shock == 0) and np.all(ra.shock == 1)
    assert np.all(ri[ri.phase == ri.phase.min()].shock == 1)
    finite = all(np.isfinite(f[["actor_loss", "critic_loss", "loss", "freezing", "action_prob_avoid"]]).all().all()
                 for f in (train, sr, ri, ra))
    v = [mean(acq, "avoid", 50), mean(acq, "avoid", 50, True),
         mean(ext, "avoid", 50), mean(ext, "avoid", 50, True),
         mean(ritest, "avoid", 5), mean(ratest, "avoid", 10), mean(ratest, "avoid", 10, True)]
    gates = [v[1] >= .6 and v[1] > v[0],
             v[3] <= .25 and v[3] < v[2] if "abrupt" in base.name else v[2]-v[3] >= .2 and v[3] < .8,
             v[4] >= .6 and v[4] > v[3], v[6] >= .6 and v[6] > v[5], finite]
    # Binary counts give an exact arithmetic check at the decimal boundaries.
    a0,a1,e0,e1 = [int(x.avoid.sum()) for x in (acq.head(50),acq.tail(50),ext.head(50),ext.tail(50))]
    r0,q0,q1 = [int(x.avoid.sum()) for x in (ritest.head(5),ratest.head(10),ratest.tail(10))]
    exact = [a1 >= 30 and a1 > a0,
             e1 <= 12 and e1 < e0 if "abrupt" in base.name else e0-e1 >= 10 and e1 < 40,
             r0 >= 3 and 10*r0 > e1, q1 >= 6 and q1 > q0, finite]
    assert gates == exact, (base,"floating versus exact gates",gates,exact)
    return {"model": [mean(srtest, "freezing", 5)-mean(mem, "freezing", 5),
                       mean(ritest, "freezing", 5)-mean(mem, "freezing", 5),
                       mean(ratest, "freezing", 5)],
            "causes": int(train.split_now.astype(bool).sum()), "policy": v,
            "gates": list(map(bool, gates)), "pass": bool(all(gates)), "finite": bool(finite)}


def base(condition, seed, schedule):
    return CAMPAIGN / "conditions" / condition / f"seed{seed}/seed{seed}_{schedule}"


def primitive(value):
    if isinstance(value, dict):
        return {k: primitive(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [primitive(v) for v in value]
    if torch.is_tensor(value):
        return {"shape": list(value.shape), "finite": bool(torch.isfinite(value).all())}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def main():
    global CAMPAIGN, SEEDS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/tables")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args()
    CAMPAIGN = args.data_root / "ablations/final_mechanistic_v1"
    SEEDS = args.seeds
    args.output_dir.mkdir(parents=True, exist_ok=True)
    def write(name, rows):
        path = args.output_dir / (name + ".csv")
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(path)
    def sd(values):
        return statistics.stdev(values) if len(values) > 1 else float("nan")
    model, raw = [], {}
    for label, condition in MODEL.items():
        pairs, patterns = [], []
        for seed in SEEDS:
            measured = {}
            for schedule in SCHEDULES:
                training = base("reference", seed, schedule) if condition == "no_declared_delay_decay" else None
                measured[schedule] = metrics(base(condition,seed,schedule), training)
                raw[condition, seed, schedule] = measured[schedule]
            pairs.append([a-b for a,b in zip(measured["abrupt"]["model"], measured["linear"]["model"])])
            patterns.append(f'{measured["abrupt"]["causes"]}/{measured["linear"]["causes"]}')
        row = dict(condition=label, n=len(SEEDS), cause_patterns=json.dumps(dict(Counter(patterns)),sort_keys=True))
        for i,name in enumerate(("sr","reinstatement","reacquisition")):
            values = [pair[i] for pair in pairs]
            row[name+"_mean"], row[name+"_sample_sd"] = statistics.fmean(values), sd(values)
        model.append(row)
    write("model_ablations", model)
    names = ("acquisition_first50","acquisition_last50","extinction_first50","extinction_last50",
             "reinstatement_first5","reacquisition_first10","reacquisition_last10")
    policy = []
    for condition in POLICY:
        values, passing = {}, {}
        for schedule in SCHEDULES:
            values[schedule] = [raw.get((condition,seed,schedule)) or metrics(base(condition,seed,schedule)) for seed in SEEDS]
            passing[schedule] = {seed for seed,m in zip(SEEDS,values[schedule]) if m["pass"]}
        for schedule in SCHEDULES:
            row = dict(condition=condition,schedule=schedule,n=len(SEEDS))
            row.update({name:statistics.fmean(m["policy"][i] for m in values[schedule]) for i,name in enumerate(names)})
            row["schedule_passes"] = len(passing[schedule])
            row["pair_passes"] = len(passing["abrupt"] & passing["linear"])
            policy.append(row)
    write("controller_ablations", policy)
    recovery = []
    outcomes = ("Spontaneous-recovery lift", "Reinstatement lift", "Rapid-reacquisition onset", "Reacquisition threshold (trials)")
    for i, label in enumerate(outcomes):
        row = dict(outcome=label,n=len(SEEDS))
        for schedule in SCHEDULES:
            values = []
            for seed in SEEDS:
                if i < 3:
                    value = raw["reference",seed,schedule]["model"][i]
                else:
                    f = frame(base("reference",seed,schedule) / "branch/rapid_reacq/test.csv")
                    found = np.flatnonzero(f.freezing.to_numpy() >= .5)
                    value = float(found[0]+1) if len(found) else float("nan")
                values.append(value)
            row[schedule+"_mean"],row[schedule+"_sample_sd"] = statistics.fmean(values),sd(values)
        recovery.append(row)
    write("post_extinction_recovery", recovery)
    # Read the actual saved config instead of current defaults.
    saved = checkpoint(base("reference",SEEDS[0],"abrupt") / "branch.pt")["cfg"]
    write("reference_configuration", [dict(parameter=k,value=v) for k,v in vars(saved).items()])
    from .cue_tables import cue_tables
    for name,rows in cue_tables(args.data_root / "cues",SEEDS):
        write(name,rows)
    (args.output_dir / "current_metrics.json").write_text(json.dumps({
        "seeds": SEEDS, "model": model, "controller": policy, "input_sha256": FILES},
        indent=2, allow_nan=True)+"\n")

if __name__ == "__main__":
    main()
