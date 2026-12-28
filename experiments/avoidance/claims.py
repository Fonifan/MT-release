"""Effect sizes of the main claims with 95% t intervals, and their robustness.

    python -m experiments.avoidance.claims RUNS_DIR OUT_DIR
"""
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from experiments.avoidance.analyse import measures
from experiments.avoidance.conditions import CONDITIONS, COSTS, MODULES, PROTOCOLS, RANDOM, RATS, SETTINGS, TRAINING

TESTS = ("sr_fear", "reinst_fear", "reacq_fear")


def read(path):
    return measures(pd.read_csv(path))


def effect(table, a, b, column, sign=1):
    """Paired a minus b; `agree` counts seeds with the expected sign."""
    x = table[table.condition == a].set_index("seed")[column]
    y = table[table.condition == b].set_index("seed")[column]
    diff = (x - y).dropna()
    n, half = len(diff), 0.0
    if n > 1 and diff.std() > 0:
        half = stats.t.ppf(0.975, n - 1) * diff.std() / np.sqrt(n)
    mean = diff.mean()
    return dict(a=a, b=b, measure=column, mean_a=x.mean(), mean_b=y.mean(), effect=mean,
                low=mean - half, high=mean + half, agree=int((sign * diff > 1e-9).sum()), n=n)


def holds(row):
    return row["low"] > 0 and row["agree"] >= 14 / 16 * row["n"]


def main():
    runs, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool() as pool:
        table = pd.DataFrame(pool.map(read, sorted(runs.glob("*/seed*.csv.gz")), chunksize=20))
    table.to_csv(out / "claims_lives.csv", index=False)

    main_effects = []
    for group in ("noactor", "free", "forced", "onecause_noactor", "nodelaydecay_noactor"):
        main_effects += [effect(table, f"{group}_abrupt", f"{group}_linear", m) for m in TESTS]
        main_effects += [effect(table, f"{group}_abrupt", f"{group}_linear", m)
                         for m in ("memory_fear", "sr_lift", "reinst_lift", "reacq_first", "reacq_gain")]
        main_effects.append(effect(table, f"{group}_abrupt", f"{group}_linear", "reacq_half", -1))
    for m, sign in (("reacq_first", 1), ("reacq_fear", 1), ("reacq_gain", 1), ("reacq_half", -1)):
        main_effects.append(effect(table, "shortreacq_noactor_abrupt", "shortreacq_noactor_linear", m, sign))
    for m in ("ext_time0.7", "ext_time0.3", "ext_observed"):
        main_effects.append(effect(table, "free_abrupt", "forced_abrupt", m))
    main_effects.append(effect(table, "free_abrupt", "noactor_abrupt", "ext_time"))
    for a, b in (("free_abrupt", "forced_abrupt"), ("seen_abrupt", "seen_forced_abrupt"),
                 ("onecause_free_abrupt", "onecause_forced_abrupt"), ("free_linear", "forced_linear")):
        main_effects += [effect(table, a, b, m) for m in ("ext_time", *TESTS)]
    for ablated in ("onecause_noactor_abrupt", "nodelaydecay_noactor_abrupt"):
        main_effects += [effect(table, "noactor_abrupt", ablated, m) for m in TESTS]
    main_effects.append(effect(table, "nodelaydecay_free_abrupt", "free_abrupt", "sr_fear"))
    for test in TESTS:      # rise from the end of extinction after abrupt extinction
        for c in ("noactor_abrupt", "nodelaydecay_noactor_abrupt", "onecause_noactor_abrupt"):
            d = table[table.condition == c].assign(condition="end")
            d[test] = d.fear_end
            main_effects.append({**effect(pd.concat([table, d]), c, "end", test), "b": "end of extinction"})
    pd.DataFrame(main_effects).to_csv(out / "claims_main.csv", index=False)

    robust = []
    for kind, settings in (("reference", {"": {}}), ("memory", SETTINGS), ("cost", COSTS), ("protocol", PROTOCOLS),
                           ("training", TRAINING), ("rats", RATS)):
        for setting in settings:
            name = f"{setting}:" if setting else ""
            t = table if setting else table[table.seed < 48]
            pairs = [("delay", "free_abrupt", "forced_abrupt", "ext_time")] if kind != "training" else []
            if kind != "cost":
                pairs += [(m, "noactor_abrupt", "noactor_linear", m) for m in TESTS]
            for claim, a, b, column in pairs:
                r = effect(t, name + a, name + b, column)
                robust.append(dict(kind=kind, setting=setting or "default", claim=claim, holds=holds(r), **r,
                                   causes_abrupt=t[t.condition == name + a].causes.mean(),
                                   causes_gradual=t[t.condition == name + b].causes.mean(),
                                   end_a=t[t.condition == name + a].fear_end.mean(),
                                   end_b=t[t.condition == name + b].fear_end.mean()))
    pd.DataFrame(robust).to_csv(out / "claims_robustness.csv", index=False)

    modules = []
    for module in ("", *(f"{m}_" for m in MODULES)):
        t = table[table.seed < 48]
        for group in ("noactor", "free"):
            modules += [dict(module=module, **effect(t, f"{module}{group}_abrupt", f"{module}{group}_linear", m))
                        for m in (*TESTS, "sr_lift", "reinst_lift", "reacq_half", "causes", "fear_end")]
        modules.append(dict(module=module, **effect(t, f"{module}free_abrupt", f"{module}forced_abrupt", "ext_time")))
    pd.DataFrame(modules).to_csv(out / "claims_modules.csv", index=False)

    rows = []
    for setting in RANDOM:
        x = table[table.condition.str.startswith(setting + ":")].copy()
        x.index = x.condition.str.split(":").str[1]
        rows.append(dict(setting=setting, **RANDOM[setting],
                         relapse=x.sr_fear["noactor_abrupt"] - x.sr_fear["noactor_linear"],
                         reinstatement=x.reinst_fear["noactor_abrupt"] - x.reinst_fear["noactor_linear"],
                         reacquisition=x.reacq_fear["noactor_abrupt"] - x.reacq_fear["noactor_linear"],
                         delay=x.ext_time["free_abrupt"] - x.ext_time["forced_abrupt"],
                         causes_abrupt=x.causes["noactor_abrupt"], causes_gradual=x.causes["noactor_linear"]))
    pd.DataFrame(rows).to_csv(out / "claims_random.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 30)
    print(pd.DataFrame(main_effects).round(3).to_string())
    print(pd.DataFrame(modules).round(3).to_string())
    print(pd.DataFrame(robust).drop(columns=["a", "b", "measure"]).round(2).to_string())
    r = pd.DataFrame(rows)
    print("random settings: relapse >= .05", (r.relapse >= .05).mean(), " delay >= 5", (r.delay >= 5).mean())


if __name__ == "__main__":
    main()
