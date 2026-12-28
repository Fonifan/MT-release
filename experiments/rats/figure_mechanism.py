"""Draw how the schedule effect arises (after mechanism.py and compare.py).

    python -m experiments.rats.figure_mechanism HANDSCORES_DIR RATS_DIR OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.avoidance.figures import AQUA, BLUE, INK, MUTED, ORANGE, plt
from experiments.rats.compare import slices
from experiments.rats.fit import GROUPS, load_rats, score, vector
from experiments.rats.schedule_effect import contrasts

COLORS = {"standard": BLUE, "gradual": ORANGE, "reverse": AQUA}
NAMES = {"standard": "standard", "gradual": "gradual", "reverse": "gradual, reversed order"}
SHIFT = {"acquisition": 0, "extinction": 2, "test": 4, "recovery": 6}


def over_trials(ax, d, column, title, marks=None):
    for schedule, color in COLORS.items():
        x = d[d.schedule == schedule]
        for segment, part in x.groupby("segment", sort=False):
            m = part.groupby("trial")[column].mean()
            ax.plot(m.index + SHIFT[segment], m, color=color, marker="o" if segment != "extinction" else None, ms=3,
                    label=NAMES[schedule] if segment == "acquisition" else None)
        if marks is not None:
            ax.plot(marks[schedule] + 2, x.groupby("trial")[column].mean()[marks[schedule]], "D", ms=7, color=color, mec="white")
    ax.set(title=title, ylim=(-.03, 1.03), xticks=[2, 17.5, 33.5, 39.5])
    ax.set_xticklabels(["shocks", "extinction", "test\n1 day", "test\n30 days"], fontsize=8)
    ax.grid(axis="x", visible=False)


def draw(variant, path, rats, source):
    data = np.concatenate([np.nanmean(rats[g], axis=0) for g in GROUPS])
    trials = pd.read_csv(source / "effect_trials.csv.gz")
    chosen = trials[trials.variant == variant]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
    exp1 = chosen[chosen.exp == 1]
    # n_active is logged before the trial: the cause forms one trial before it is first counted
    formed = {s: int(x[x.n_active > 1].groupby("seed").trial.min().median()) - 1 for s, x in exp1.groupby("schedule")}
    over_trials(axes[0, 0], exp1, "q_z_0", "A  Trial assigned to the old cause", formed)
    over_trials(axes[0, 1], exp1, "p_shock_0", "B  Shock value of the old cause")
    over_trials(axes[0, 2], exp1, "freezing", "C  Expected shock (fear)")
    axes[0, 0].plot([], [], "D", color=MUTED, ms=6, label="second cause forms")

    model = vector({g: x.groupby("trial").freezing.mean().to_numpy() for g, x in chosen.groupby(["exp", "schedule"])})
    _, a, b = score(model, data)
    for ax, exp, title in ((axes[1, 0], 1, "D  Freezing, experiment 1"), (axes[1, 1], 2, "E  Freezing, experiment 2")):
        for schedule, shift in (("standard", -.12), ("gradual", .12)):
            cues, y = rats[exp, schedule], (a + b * model)[slices()[exp, schedule]]
            sem = np.nanstd(cues, axis=0, ddof=1) / np.sqrt((~np.isnan(cues)).sum(0))
            x = np.r_[0:4, 5:9, 10:14, 15:19][:cues.shape[1]]
            ax.errorbar(x + shift, np.nanmean(cues, axis=0), yerr=sem, fmt="o", ms=4, lw=1, color=COLORS[schedule])
            for i in range(0, len(x), 4):
                ax.plot(x[i:i + 4], y[i:i + 4], color=COLORS[schedule])
        ticks = ["extinction\n1–4", "extinction\n21–24"] + (["test\n1 day", "test\n30 days"] if exp == 1 else ["test after\nreminder"])
        ax.set_xticks([1.5 + 5 * i for i in range(len(ticks))], ticks, fontsize=8)
        ax.grid(axis="x", visible=False); ax.set(title=title, ylim=(0, 1))
    axes[1, 0].errorbar([], [], yerr=[], fmt="o", ms=4, lw=1, color=MUTED, label="rats (mean ± SEM)")
    axes[1, 0].plot([], [], color=MUTED, label="model")
    axes[1, 0].legend(fontsize=8, loc="upper right")

    ax, table = axes[1, 2], pd.read_csv(source / "effect_confirmed.csv")
    song = np.array(json.loads((source / "song_fit.json").read_text())["predictions"]["Song et al., published"])
    _, a, b = score(song, data)
    rows = [("rats", table[table.variant == "rats"]), ("model", table[table.variant == variant]),
            ("best single cause", table[table.variant == "best single-cause setting"]),
            ("Song et al., published", pd.DataFrame(dict(mean=contrasts(a + b * song))))]
    styles = [(INK, "o", INK), (INK, "o", "white"), (MUTED, "s", MUTED), (MUTED, "^", "white")]
    for i, ((name, r), (color, marker, fill)) in enumerate(zip(rows, styles)):
        y = np.arange(4) + (i - 1.5) * .17
        if "low" in r:
            ax.hlines(y, r.low, r.high, color=color, lw=1.5)
        ax.plot(r["mean"], y, marker, ms=6.5, color=color, mfc=fill, label=name, zorder=3)
    ax.axvline(0, color=INK, lw=.8)
    ax.set_yticks(range(4), ["level, exp. 1", "level, exp. 2", "return, exp. 1", "return, exp. 2"])
    ax.set_ylim(3.6, -1.4); ax.set_xlim(-.1, .55); ax.grid(axis="y", visible=False)
    ax.set(title="F  Standard minus gradual, freezing")
    ax.legend(fontsize=8, loc="upper center", ncol=2)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(.5, -.04))
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    rats, source, out = load_rats(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    draw("chosen", out / "fig9_rat_mechanism.png", rats, source)


if __name__ == "__main__":
    main()
