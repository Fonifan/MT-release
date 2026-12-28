"""Can the actor learn to use the inferred cause?

    python -m experiments.avoidance.belief OUT --seeds 24-31 --jobs 4

free_extinction  the reference life; the actor is read out during free extinction
mixedN           N cycles of safe and dangerous blocks (same cue) instead of the
                 avoidance-learning phase; then forced extinction and a free-choice test
danger30         as mixed30, but every block is dangerous
The readout fixes the actor and changes only the belief it is given.
"""
import argparse
import multiprocessing as mp
import tempfile
from pathlib import Path

import pandas as pd
import torch

from data.generators import make_generator
from experiments.avoidance.persistence import p_avoid
from experiments.avoidance.run import parse_seeds
from model.patient.agent import PatientAgent
from model.patient.config import PatientEnvConfig
from model.patient.data_generator import Segment, SegmentSchedule
from model.patient.loop import run_episode
from model.patient.protocols import acquisition_extinction

BLOCK = 40          # trials without choice, then as many with choice
TEST_STEPS = 200
VARIANTS = {        # cycles, shock probability in the "safe" blocks, configuration
    "free_extinction": (0, None, {}),
    "mixed10": (10, 0.0, {}),
    "mixed30": (30, 0.0, {}),
    "mixed10_cost5": (10, 0.0, dict(avoid_cost=5.0)),
    "danger30": (30, 1.0, {}),
}
KEEP = ["segment", "freezing", "action_prob_avoid", "avoid", "b_pred_0", "n_active"]


def blocks(cfg, cycles, p_safe):
    segments = [acquisition_extinction(cfg)[0]]
    for _ in range(cycles):
        for name, p_shock in (("safe", p_safe), ("danger", cfg.p_shock_acq)):
            segments += [Segment(f"{name}_forced", BLOCK, cfg.x_mean_acq, p_shock, avoid_available=False),
                         Segment(f"{name}_choice", BLOCK, cfg.x_mean_acq, p_shock)]
    return segments


def run_seed(job):
    variant, seed = job
    torch.set_num_threads(1)
    cycles, p_safe, change = VARIANTS[variant]
    cfg = PatientEnvConfig(seed=seed, calm_steps=60, **change)
    cues = make_generator(cfg)._std_feat
    cues = {"trained": cues["cs_plus"], "other": cues["cs_minus"], "none": torch.zeros(cfg.x_dim)}
    torch.manual_seed(seed)
    agent = PatientAgent(cfg)
    probes, logs = [], []

    def probe(stage, trial):
        for cue, x in cues.items():
            for danger in (1.0, 0.9, 0.1, 0.0):
                belief = torch.zeros(cfg.k_max)
                belief[0], belief[1] = danger, 1.0 - danger
                probes.append(dict(variant=variant, seed=seed, stage=stage, trial=trial, cue=cue,
                                   danger=danger, p_avoid=p_avoid(agent, x, belief)))

    with tempfile.TemporaryDirectory() as tmp:
        def episode(stage, segments, every=None):
            """Run one stage; the actor is read out before every `every`-th trial and at the end."""
            count, act = iter(range(10 ** 6)), PatientAgent.act.__get__(agent)

            def counted_act(x, state):
                t = next(count)
                if every and t % every == 0:
                    probe(stage, t)
                return act(x, state)

            agent.act = counted_act
            run_episode(agent, cfg, f"{tmp}/log.csv", seed, SegmentSchedule(segments),
                        continuation=bool(logs))
            log = pd.read_csv(f"{tmp}/log.csv").reindex(columns=KEEP + ["phase"])
            log["trial"] = range(len(log))
            logs.append(log.assign(stage=stage))
            probe(stage, len(log))

        if variant == "free_extinction":
            acquisition, avoidance, extinction = acquisition_extinction(cfg)
            episode("training", [acquisition, avoidance])
            episode("extinction", [extinction], every=50)
        else:
            episode("training", blocks(cfg, cycles, p_safe), every=160)
            episode("extinction", [Segment("extinction", cfg.extinction_steps, cfg.x_mean_ext,
                                           cfg.p_shock_ext, avoid_available=False)])
            episode("test", [Segment("test", TEST_STEPS, cfg.x_mean_acq, cfg.p_shock_calm,
                                     delay_before=cfg.short_delay_steps)])
    return pd.concat(logs).assign(variant=variant, seed=seed), probes


def measures(log, probes):
    """One row per life."""
    rows = []
    for (variant, seed), d in log.groupby(["variant", "seed"], sort=False):
        r = dict(variant=variant, seed=seed)
        p = probes[(probes.variant == variant) & (probes.seed == seed) & (probes.cue == "trained")]
        for stage in ("training", "extinction"):
            end = p[p.stage == stage]
            end = end[end.trial == end.trial.max()].set_index("danger").p_avoid
            r.update({f"{stage}_p{b}": end[b] for b in (1.0, 0.9, 0.1, 0.0)})
            r[f"{stage}_gap"] = end[0.9] - end[0.1]
        train, test = d[d.stage == "training"], d[d.stage == "test"].head(5)
        if len(test):
            last = train[train.phase > train.phase.max() - 12]     # last 3 cycles
            for block in ("danger", "safe"):
                x = last[last.segment == f"{block}_choice"]
                r[f"belief_{block}"], r[f"avoid_{block}"] = x.b_pred_0.mean(), x.action_prob_avoid.mean()
                r[f"onset_avoid_{block}"] = x.groupby("phase").head(5).action_prob_avoid.mean()
            r["causes"] = d.n_active.max()
            r["memory_ok"] = r["causes"] == 2 and r["belief_danger"] - r["belief_safe"] >= 0.2
            r["test_avoid"], r["test_fear"] = test.action_prob_avoid.mean(), test.freezing.mean()
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", default="24-31,40-47")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    jobs = [(v, s) for v in sorted(VARIANTS, key=lambda v: -VARIANTS[v][0]) for s in parse_seeds(args.seeds)]
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        results = pool.map(run_seed, jobs, chunksize=1)
    args.out.mkdir(parents=True, exist_ok=True)
    log = pd.concat([r[0] for r in results])
    probes = pd.DataFrame([p for r in results for p in r[1]])
    lives = measures(log, probes)
    log.to_csv(args.out / "belief_trials.csv.gz", index=False)
    probes.to_csv(args.out / "belief_probes.csv", index=False)
    lives.to_csv(args.out / "belief_lives.csv", index=False)
    print(lives.groupby("variant").mean(numeric_only=True).round(2).T.to_string())


if __name__ == "__main__":
    main()
