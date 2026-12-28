"""Compare the fit with Song et al. (2022), refitted with the same search.

    python -m experiments.rats.compare HANDSCORES_DIR OUT --jobs 4      (after fit.py)

1. Squared error on the 84 group means. 2. Per rat: each rat takes the best parameter set of a
model's search, with its own a and b. 3. The effect of interest: the return of freezing (final test
minus the last four extinction cues) after standard minus after gradual extinction.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.rats import song2022
from experiments.rats.fit import GROUPS, draw, load_rats, score, vector

SONG_SPACE = {      # low, high, logarithmic
    "alpha": (0.01, 3.0, True), "slope": (0.005, 2.0, True), "baserate": (0.001, 1.0, True),
    "eta": (0.02, 0.8, False), "eta1s": (0.02, 0.9, False), "v0s": (0.001, 0.5, True)}
PUBLISHED = dict(alpha=0.2, slope=0.1, baserate=0.1, eta=0.2, eta1s=0.4, v0s=0.05)


def song(job):
    p, exp, schedule, seed, particles = job
    full = [p["alpha"], 1.0, p["slope"], p["baserate"], p["eta"], p["eta"], p["eta"], p["eta1s"], 0.5, p["v0s"]]
    return song2022.simulate(full, exp, schedule, n_particles=particles, seed=seed)


def song_curves(pool, p, seeds=(0,), particles=3000):
    results = pool.map(song, [(p, *g, s, particles) for g in GROUPS for s in seeds], chunksize=1)
    n = len(seeds)
    return {g: np.mean(results[i * n:(i + 1) * n], axis=0) for i, g in enumerate(GROUPS)}


def slices():
    out, start = {}, 0
    for g in GROUPS:
        n = 16 if g[0] == 1 else 12
        out[g] = slice(start, start + n); start += n
    return out


def per_rat(models, rats, k=8):
    """Best squared error and BIC of every rat over a model's parameter sets."""
    rows = []
    for g, where in slices().items():
        for y in rats[g]:
            ok = ~np.isnan(y)
            X, y, n = models[:, where][:, ok], y[ok], ok.sum()
            dx = X - X.mean(1, keepdims=True)
            b = np.clip((dx * (y - y.mean())).sum(1) / ((dx ** 2).sum(1) + 1e-12), 0, None)
            sse = ((y - y.mean() - b[:, None] * dx) ** 2).sum(1).min()
            rows.append((sse, n * np.log(max(sse, 1e-6) / n) + k * np.log(n)))
    return np.array(rows)


def returned(cues):
    """Final test (exp. 1: after 30 days, exp. 2: after the reminder) minus the end of extinction."""
    return np.nanmean(cues[..., -4:], axis=-1) - np.nanmean(cues[..., 4:8], axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rats"); ap.add_argument("out", type=Path); ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    rats = load_rats(args.rats)
    data = np.concatenate([np.nanmean(rats[g], axis=0) for g in GROUPS])
    ours = [json.loads(line) for line in open(args.out / "rats_search.jsonl")]
    fits = json.loads((args.out / "rats_fit.json").read_text())
    rng, tried = np.random.default_rng(0), []
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        for i in range(len(ours)):
            centre = None if i < 200 else min(tried, key=lambda r: r["sse"])["parameters"]
            p = draw(rng, centre, SONG_SPACE)
            model = vector(song_curves(pool, p))
            tried.append(dict(sse=score(model, data)[0], parameters=p, model=model.tolist()))
        best = min(tried, key=lambda r: r["sse"])["parameters"]
        predictions = {"Song et al., published": vector(song_curves(pool, PUBLISHED, range(3), 10000)),
                       "Song et al., fitted": vector(song_curves(pool, best, range(3), 10000))}
    for name, key in (("this model, paper settings", "paper parameters"), ("this model, fitted", "fitted 1")):
        predictions[name] = vector({g: np.array(fits[key]["curves"][str(g)]) for g in GROUPS})
    where = slices()
    rows = []
    for name, model in predictions.items():
        sse, a, b = score(model, data)
        freezing = a + b * model
        effect = {f"standard - gradual, exp. {e}": float(returned(freezing[where[e, "standard"]])
                                                          - returned(freezing[where[e, "gradual"]])) for e in (1, 2)}
        rows.append(dict(model=name, sse=sse, a=a, b=b, **effect))
    effect = {}
    for e in (1, 2):
        s, g = returned(rats[e, "standard"]), returned(rats[e, "gradual"])
        effect[f"standard - gradual, exp. {e}"] = s.mean() - g.mean()
        se = np.sqrt(s.var(ddof=1) / len(s) + g.var(ddof=1) / len(g))
        print(f"rats, exp. {e}: standard {s.mean():.3f} (n={len(s)}), gradual {g.mean():.3f} (n={len(g)}), "
              f"difference {s.mean() - g.mean():.3f}, standard error {se:.3f}")
    rows.append(dict(model="rats", sse=0.0, **effect))
    pd.DataFrame(rows).to_csv(args.out / "rats_comparison.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(), "\nSong fitted parameters", best)
    a, b = (per_rat(np.array([r["model"] for r in x]), rats) for x in (ours, tried))
    print(f"per rat: total squared error {a[:, 0].sum():.1f} (this model) {b[:, 0].sum():.1f} (Song), "
          f"BIC {a[:, 1].sum():.0f} and {b[:, 1].sum():.0f}, this model better in {(a[:, 1] < b[:, 1]).sum()} of {len(a)}")
    (args.out / "song_fit.json").write_text(json.dumps(
        dict(parameters=best, search=tried, predictions={k: v.tolist() for k, v in predictions.items()})))


if __name__ == "__main__":
    main()
