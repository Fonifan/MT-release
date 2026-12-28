"""Per-life measures, summary tables and paired tests of the claims in PLAN.md.

    python -m experiments.avoidance.analyse RUNS_DIR OUT_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TESTS = {"sr": ("sr", "sr_test"), "reinst": ("reinstatement", "test"),
         "reacq": ("rapid_reacq", "reacquisition"), "memory": ("sr", "memory_test")}


def measures(d):
    train = d[d.test == "train"]
    ext = train[train.segment == "extinction"]
    avoidance = train[train.segment == "avoidance"]
    fear = ext.freezing.to_numpy()
    below = np.flatnonzero(fear < 0.5)
    m = dict(
        condition=d.condition.iloc[0], seed=int(d.seed.iloc[0]),
        learned_avoid=avoidance.action_prob_avoid.tail(20).mean(),
        ext_time=int(below[0]) if len(below) else len(fear),
        exposures=int((ext.avoid == 0).sum()),
        exposures_100=int((ext.avoid.head(100) == 0).sum()),
        fear_100=fear[90:110].mean(), fear_end=fear[-20:].mean(),
        avoid_end=ext.action_prob_avoid.tail(20).mean(),
        causes=int(train.n_active.max()),   # not logged on hidden trials
    )
    m["ext_observed"] = int(ext.observed.head(m["ext_time"]).sum())     # outcomes seen until then
    for threshold in (0.7, 0.3):
        below = np.flatnonzero(fear < threshold)
        m[f"ext_time{threshold}"] = int(below[0]) if len(below) else len(fear)
    for name, (test, segment) in TESTS.items():
        x = d[(d.test == test) & (d.segment == segment)].head(5)
        m[f"{name}_fear"] = x.freezing.mean()
        m[f"{name}_rise"] = m[f"{name}_fear"] - m["fear_end"]
        m[f"{name}_avoid"] = x.action_prob_avoid.mean()
    # rise since the short-delay memory test: the return of fear due to the long delay or the reminder
    for name in ("sr", "reinst"):
        m[f"{name}_lift"] = m[f"{name}_fear"] - m["memory_fear"]
    # reacquisition: fear before its first shock, what ten shocks add, trials with a shock until fear is .5
    reacq = d[(d.test == "rapid_reacq")].freezing.to_numpy()
    m["reacq_first"], m["reacq_gain"] = reacq[0], reacq[10] - reacq[0]
    for name, x in (("reacq_half", reacq), ("acq_half", train.freezing.to_numpy())):
        above = np.flatnonzero(x >= 0.5)
        m[name] = int(above[0]) if len(above) else len(x)
    return m


def paired(table, a, b, column):
    """a minus b, matched by seed."""
    x = table.pivot(index="seed", columns="condition", values=column)
    diff = (x[a] - x[b]).dropna()
    return dict(contrast=f"{a} - {b}", measure=column, mean_a=x[a].mean(), mean_b=x[b].mean(),
                diff=diff.mean(), sd=diff.std(), positive=int((diff > 1e-9).sum()), n=len(diff))


def main():
    runs, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([measures(pd.read_csv(f)) for f in sorted(runs.glob("*/seed*.csv.gz"))])
    table.to_csv(out / "lives.csv", index=False)
    summary = table.drop(columns="seed").groupby("condition", sort=False).agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.insert(0, "n", table.groupby("condition").size())
    summary.to_csv(out / "summary.csv")

    rows = []
    for group in ("noactor", "free", "forced", "seen", "onecause_noactor"):
        for test in ("sr", "reinst", "reacq"):
            rows += [paired(table, f"{group}_abrupt", f"{group}_linear", f"{test}_{m}")
                     for m in ("fear", "rise")]
    for a, b in (("free_abrupt", "forced_abrupt"), ("seen_abrupt", "seen_forced_abrupt"),
                 ("free_abrupt", "seen_abrupt"), ("free_linear", "forced_linear"),
                 ("onecause_free_abrupt", "onecause_forced_abrupt"),
                 ("fearinput_free_abrupt", "fearinput_forced_abrupt")):
        rows += [paired(table, a, b, m) for m in ("ext_time", "fear_100", "sr_fear", "reinst_fear", "memory_avoid")]
    for a, b in (("forced_abrupt", "onecause_forced_abrupt"), ("noactor_abrupt", "onecause_noactor_abrupt")):
        rows += [paired(table, a, b, f"{t}_fear") for t in ("sr", "reinst", "reacq")]
    pd.DataFrame(rows).to_csv(out / "contrasts.csv", index=False)
    pd.set_option("display.width", 250)
    print(table.drop(columns="seed").groupby("condition").mean().round(2).to_string())
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    main()
