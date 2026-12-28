"""Why does avoidance make the memory form a second cause during gradual extinction?

    python -m experiments.avoidance.skipping OUT --seeds 24-31 --jobs 4

The actor is replaced by a fixed rule for which extinction trials are skipped, so only the
memory differs. A skipped trial has two effects: its outcome is not seen, and the cause
counts decay. Every variant starts from the same agent after avoidance learning.
  all_seen          no trial skipped (= forced approach)
  replay            exactly the trials the actor avoided in the free-choice life
  replay_nodecay    the same, but skipped trials do not decay the counts
  randomR[_nodecay] trials seen at random with probability R
  short             gradual extinction with as many trials as `replay` saw, none skipped
  long0.25          as random0.25 but four times as long (as many trials seen as all_seen)
"""
import argparse
import dataclasses
import multiprocessing as mp
import tempfile
from pathlib import Path

import pandas as pd
import torch

from experiments.avoidance.run import parse_seeds
from model.patient.agent import PatientAgent
from model.patient.config import PatientEnvConfig
from model.patient.data_generator import SegmentSchedule
from model.patient.loop import run_episode
from model.patient.protocols import CONTINUATIONS, acquisition_extinction

RATES = (0.5, 0.25, 0.125)


def scripted(agent, skip, decay):
    """Skip the listed trials; no policy learning; optionally no count decay while skipping."""
    actions = iter(skip)
    update, agent.act = agent.update, lambda x, state: int(next(actions))
    agent.update = lambda *a, **k: update(*a, **{**k, "train_policy": False})
    if not decay:
        agent.generative.skip_trial = lambda: None
    return agent


def run_seed(seed):
    torch.set_num_threads(1)
    cfg = PatientEnvConfig(seed=seed, calm_steps=60, extinction_schedule="linear")
    test_cfg = dataclasses.replace(cfg, avoid_available_test=False)
    *early, _ = acquisition_extinction(cfg)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        brain, csv = f"{tmp}/brain.pt", f"{tmp}/log.csv"

        def extinction(steps):
            # one more inescapable shock trial, from which the shock rate then declines
            return SegmentSchedule([dataclasses.replace(early[-1], steps=1, avoid_available=False),
                                    *acquisition_extinction(dataclasses.replace(cfg, extinction_steps=steps))[-1:]])

        def episode(agent, schedule, run_cfg=cfg):
            run_episode(agent, run_cfg, csv, seed, schedule, continuation=True)
            return pd.read_csv(csv)

        torch.manual_seed(seed)
        agent = PatientAgent(cfg)
        run_episode(agent, cfg, csv, seed, SegmentSchedule(early))
        agent.save_full(brain)
        free = episode(PatientAgent.load_full(brain), extinction(850)).avoid.astype(int).tolist()
        n_seen = free[1:].count(0)

        def random_skip(rate, steps):
            generator = torch.Generator().manual_seed(seed)
            return [0] + (torch.rand(steps, generator=generator) >= rate).int().tolist()

        variants = {"all_seen": ([0] * 851, True), "replay": (free, True), "replay_nodecay": (free, False),
                    "short": ([0] * (n_seen + 1), True), "long0.25": (random_skip(.25, 3400), True)}
        for r in RATES:
            variants[f"random{r}"] = (random_skip(r, 850), True)
            variants[f"random{r}_nodecay"] = (random_skip(r, 850), False)
        for name, (skip, decay) in variants.items():
            agent = scripted(PatientAgent.load_full(brain), skip, decay)
            log = episode(agent, extinction(len(skip) - 1))
            seen = log[(log.segment == "extinction") & (log.observed == 1)]
            split = seen[seen.split_now.astype(str) == "True"]
            agent.save_full(f"{tmp}/end.pt")
            segments, gap = CONTINUATIONS["sr"]
            tested = PatientAgent.load_full(f"{tmp}/end.pt", cfg=test_cfg)
            tested.simulate_time_delay(gap(test_cfg))
            test = episode(tested, SegmentSchedule(segments(test_cfg)), test_cfg)
            expected = seen.p_shock_0.where(seen.n_active < 2)     # single cause only
            rows.append(dict(
                seed=seed, variant=name, seen=len(seen), split=int(len(split) > 0),
                split_trial=int(split.t.iloc[0]) if len(split) else None,
                lag=(expected - seen.p_shock_env).mean(),
                fear_end=log.freezing.tail(20).mean(),
                sr_fear=test[test.segment == "sr_test"].freezing.head(5).mean()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", default="24-31,40-79")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        results = pool.map(run_seed, parse_seeds(args.seeds), chunksize=1)
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([r for rows in results for r in rows])
    table.to_csv(args.out / "skipping.csv", index=False)
    print(table.groupby("variant", sort=False).mean().round(3).to_string())


if __name__ == "__main__":
    main()
