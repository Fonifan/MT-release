"""Search for a setting that shows the rats' schedule effect (a demonstration, not a fit).

    python -m experiments.rats.schedule_effect HANDSCORES_DIR OUT --jobs 4                 (after fit.py)
    python -m experiments.rats.schedule_effect HANDSCORES_DIR OUT --jobs 4 --refine
Add --single-cause for the model with one cause.

Target: standard minus gradual extinction, for the level of freezing in the final test and for its
return since the end of extinction, in both experiments. The overall error may not exceed that of
Song et al.'s published settings.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from experiments.rats.compare import returned, slices
from experiments.rats.fit import GROUPS, curves, draw, load_rats, score, vector

MAX_ERROR = 1.67
MEASURES = {"level": lambda cues: np.nanmean(cues[..., -4:], axis=-1), "return": returned}


def rat_contrasts(rats):
    """Standard minus gradual and its standard error: level and return, experiments 1 and 2."""
    out = []
    for measure in MEASURES.values():
        for e in (1, 2):
            s, g = measure(rats[e, "standard"]), measure(rats[e, "gradual"])
            out.append((s.mean() - g.mean(), np.sqrt(s.var(ddof=1) / len(s) + g.var(ddof=1) / len(g))))
    return np.array(out).T


def contrasts(freezing):
    where = slices()
    return np.array([measure(freezing[where[e, "standard"]]) - measure(freezing[where[e, "gradual"]])
                     for measure in MEASURES.values() for e in (1, 2)])


def evaluate(model, data, target):
    sse, a, b = score(model, data)
    c = contrasts(a + b * model)
    misfit = float((((c - target[0]) / target[1]) ** 2).sum())
    return dict(misfit=misfit, sse=sse, contrasts=c.tolist(), objective=misfit + 100 * max(0.0, sse - MAX_ERROR))


def refine(pool, args, name, fixed, data, target, rng):
    """Rerun the 40 best sets with 12 seeds, then 100 local steps with 12 seeds around the best five."""
    found = sorted((json.loads(line) for line in open(args.out / f"{name}.jsonl")), key=lambda r: r["objective"])
    tried = []
    with open(args.out / f"{name}_refined.jsonl", "w") as fh:
        for i in range(140):
            if i < 40:
                p = found[i]["parameters"]
            else:
                p = draw(rng, sorted(tried, key=lambda r: r["objective"])[i % 5]["parameters"])
            model = vector(curves(pool, {**p, **fixed}, range(24, 36))[0])
            tried.append(dict(parameters=p, **evaluate(model, data, target)))
            fh.write(json.dumps(tried[-1]) + "\n"); fh.flush()
    return tried


def report(tried):
    for r in sorted(tried, key=lambda r: r["objective"])[:10]:
        print(round(r["misfit"], 2), round(r["sse"], 2), np.round(r["contrasts"], 3),
              {k: round(v, 3) for k, v in r["parameters"].items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rats"); ap.add_argument("out", type=Path)
    ap.add_argument("--single-cause", action="store_true"); ap.add_argument("--refine", action="store_true")
    ap.add_argument("--random", type=int, default=200); ap.add_argument("--local", type=int)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    rats = load_rats(args.rats)
    data = np.concatenate([np.nanmean(rats[g], axis=0) for g in GROUPS])
    target = rat_contrasts(rats)
    rng = np.random.default_rng(1)
    fixed = {"k_max": 1} if args.single_cause else {}
    name = "effect_search_single" if args.single_cause else "effect_search"
    if args.refine:
        with mp.get_context("spawn").Pool(args.jobs) as pool:
            report(refine(pool, args, name, fixed, data, target, rng))
        return
    tried = []
    if not fixed:
        for line in open(args.out / "rats_search.jsonl"):
            r = json.loads(line)
            tried.append(dict(parameters=r["parameters"], **evaluate(np.array(r["model"]), data, target)))
    n_random = args.random if fixed else 0
    n_local = args.local if args.local is not None else 400 if fixed else 600
    with mp.get_context("spawn").Pool(args.jobs) as pool, open(args.out / f"{name}.jsonl", "w") as fh:
        for r in tried:
            fh.write(json.dumps(r) + "\n")
        for i in range(n_random + n_local):
            centre = None
            if i >= n_random:
                centre = sorted(tried, key=lambda r: r["objective"])[i % 5]["parameters"]
            p = draw(rng, centre)
            model = vector(curves(pool, {**p, **fixed}, range(24, 27))[0])
            tried.append(dict(parameters=p, **evaluate(model, data, target)))
            fh.write(json.dumps(tried[-1]) + "\n"); fh.flush()
    print("rats", target.round(3).tolist())
    report(tried)


if __name__ == "__main__":
    main()
