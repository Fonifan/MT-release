"""Why does avoidance outlast fear after forced extinction?

    python -m experiments.avoidance.persistence OUT --seeds 24-31 --jobs 4

After forced extinction the agent gets TEST_STEPS trials with free choice. In addition the
actor is read out for chosen inputs, crossing the cue (CS+, CS-, none) with the belief
(danger cause, safe cause). Variants:
  reference   the policy does not learn while there is no choice
  fear_input  the actor sees expected shock instead of the cause belief
  credited    forced approaches are credited to the actor as if it had chosen them
"""
import argparse
import multiprocessing as mp
import tempfile
from pathlib import Path

import pandas as pd
import torch

from data.generators import make_generator
from experiments.avoidance.run import parse_seeds
from model.patient.agent import PatientAgent
from model.patient.config import PatientEnvConfig
from model.patient.data_generator import Segment, SegmentSchedule
from model.patient.loop import run_episode
from model.patient.protocols import acquisition_extinction

TEST_STEPS = 200
VARIANTS = {"reference": {}, "fear_input": {"actor_state_mode": "expected_shock"}, "credited": {}}


class CreditedAgent(PatientAgent):
    def update(self, *args, **kwargs):
        super().update(*args, **{**kwargs, "train_policy": True})


def p_avoid(agent, cue, state):
    with torch.no_grad():
        logits = agent.policy.actor(cue.unsqueeze(0), state.unsqueeze(0))
    return float(torch.softmax(logits, -1)[0, 1])


def run_seed(job):
    variant, seed, out = job
    torch.set_num_threads(1)
    cfg = PatientEnvConfig(seed=seed, calm_steps=60, avoid_available_ext=False, **VARIANTS[variant])
    torch.manual_seed(seed)
    agent = PatientAgent(cfg)
    acquisition, avoidance, extinction = acquisition_extinction(cfg)
    test = Segment("test", TEST_STEPS, cfg.x_mean_acq, cfg.p_shock_calm,
                   delay_before=cfg.short_delay_steps)
    with tempfile.TemporaryDirectory() as tmp:
        def episode(segments, first=False):
            run_episode(agent, cfg, f"{tmp}/log.csv", seed, SegmentSchedule(segments),
                        continuation=not first)
            log = pd.read_csv(f"{tmp}/log.csv")
            return log[["segment", "freezing", "action_prob_avoid", "avoid"]]

        logs = [episode([acquisition, avoidance], first=True)]
        if variant == "credited":
            agent.__class__ = CreditedAgent
        logs.append(episode([extinction]))
        agent.__class__ = PatientAgent

        generator = make_generator(cfg)
        cues = {name: generator._std_feat[name] for name in ("cs_plus", "cs_minus")}
        cues["none"] = torch.zeros(cfg.x_dim)
        belief = agent.predict_belief(cues["cs_plus"], log_prediction=False)
        eye = torch.eye(cfg.k_max)
        if variant == "fear_input":     # slot 0 carries expected shock: high / low
            states = {"danger": 0.95 * eye[0], "safe": 0.05 * eye[0]}
        else:
            states = {"danger": eye[0], "safe": eye[1]}
        probes = [dict(variant=variant, seed=seed, cue=c, belief=b, p_avoid=p_avoid(agent, x, s),
                       belief_danger_cause=float(belief[0]))
                  for c, x in cues.items() for b, s in states.items()]
        logs.append(episode([test]))
    log = pd.concat(logs).assign(variant=variant, seed=seed)
    log["trial"] = log.groupby("segment", sort=False).cumcount()
    return log, probes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", default="24-31,40-47")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    jobs = [(v, s, args.out) for v in VARIANTS for s in parse_seeds(args.seeds)]
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        results = pool.map(run_seed, jobs, chunksize=1)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat([r[0] for r in results]).to_csv(args.out / "persistence_trials.csv.gz", index=False)
    pd.DataFrame([p for r in results for p in r[1]]).to_csv(args.out / "persistence_probes.csv", index=False)


if __name__ == "__main__":
    main()
