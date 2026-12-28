"""Run whole lives (acquisition -> avoidance learning -> extinction -> tests).

    python -m experiments.avoidance.run OUT --jobs 4 [--conditions free_abrupt,forced_abrupt] [--seeds 24-31]

Without options it repeats every reported life, with the seeds given in conditions.py.

Each life writes OUT/CONDITION/seedN.csv.gz: training followed by the three
independent test continuations (column `test`). Conditions are in conditions.py.
"""
import argparse
import dataclasses
import multiprocessing as mp
import tempfile
from pathlib import Path

import pandas as pd
import torch

from experiments.avoidance.conditions import CONDITIONS, reported_seeds
from model.patient.agent import PatientAgent
from model.patient.config import PatientEnvConfig
from model.patient.data_generator import SegmentSchedule
from model.patient.loop import run_episode
from model.patient.protocols import CONTINUATIONS, acquisition_extinction

KEEP = ["t", "phase", "segment", "avoid_available", "observed", "shock", "avoid", "freezing",
        "action_prob_avoid", "n_active", "split_now", "entropy_coefficient",
        "b_pred_0", "b_pred_1", "q_z_0", "q_z_1", "p_shock_0", "p_shock_1"]


def run_life(job):
    condition, seed, out = job
    torch.set_num_threads(1)
    path = Path(out) / condition / f"seed{seed}.csv.gz"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = PatientEnvConfig(seed=seed, calm_steps=60, **CONDITIONS[condition])
    with tempfile.TemporaryDirectory() as tmp:
        csv, brain = f"{tmp}/log.csv", f"{tmp}/brain.pt"

        def episode(agent, segments, test):
            run_episode(agent, cfg, csv, seed, SegmentSchedule(segments),
                        continuation=test != "train")
            return pd.read_csv(csv).reindex(columns=KEEP).assign(test=test)

        torch.manual_seed(seed)
        agent = PatientAgent(cfg)
        frames = [episode(agent, acquisition_extinction(cfg), "train")]
        agent.save_full(brain)
        for name, (segments, gap) in CONTINUATIONS.items():
            torch.manual_seed(seed)
            agent = PatientAgent.load_full(brain, cfg=cfg)
            agent.simulate_time_delay(gap(cfg))
            frames.append(episode(agent, segments(cfg), name))
    pd.concat(frames).assign(condition=condition, seed=seed).to_csv(path, index=False)
    print(condition, seed, flush=True)


def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        seeds += range(int(first), int(last or first) + 1)
    return seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seeds")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    args = ap.parse_args()
    jobs = [(c, s, args.out) for c in args.conditions.split(",")
            for s in parse_seeds(args.seeds or reported_seeds(c))]
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        for _ in pool.imap_unordered(run_life, jobs):
            pass


if __name__ == "__main__":
    main()
