"""Draw the result figures.

    python -m experiments.avoidance.figures RUNS_DIR OUT_DIR   (after analyse, persistence and belief)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
SEQ = LinearSegmentedColormap.from_list("blue", ["#e9f2fd", "#84b9f3", "#257de0", "#0e3d7e"])
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": .6, "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.titlesize": 10, "axes.titlelocation": "left", "lines.linewidth": 2,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def load(runs, condition):
    d = pd.concat([pd.read_csv(f) for f in sorted((runs / condition).glob("seed*.csv.gz"))])
    d["trial"] = d.groupby(["seed", "test", "segment"]).cumcount()
    return d


def band(ax, d, column, color, label, style="-", shift=0):
    g = d.groupby("trial")[column]
    mean, sd = g.mean(), g.std()
    ax.plot(mean.index + shift, mean, color=color, label=label, ls=style)
    ax.fill_between(mean.index + shift, (mean - sd).clip(0, 1), (mean + sd).clip(0, 1),
                    color=color, alpha=.15, lw=0)


def dots(ax, lives, groups, column):
    """groups: list of (x, condition, colour). Small dots are lives, bars are means."""
    rng = np.random.default_rng(0)
    for x, condition, color in groups:
        y = lives[lives.condition == condition][column].to_numpy()
        ax.scatter(x + rng.uniform(-.1, .1, len(y)), y, s=14, color=color, alpha=.45, lw=0)
        ax.plot([x - .16, x + .16], [y.mean()] * 2, color=color, lw=3, solid_capstyle="round")


def schedule(runs, lives, out):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), width_ratios=[1.3, 1, 1])
    for condition, color, label in (("noactor_abrupt", BLUE, "abrupt"), ("noactor_linear", ORANGE, "gradual")):
        d = load(runs, condition)
        band(axes[0], d[(d.test == "train") & (d.segment == "extinction")], "freezing", color, label)
    axes[0].set(title="Extinction without choice", xlabel="extinction trial", ylabel="fear (expected shock)", ylim=(0, 1))
    axes[0].legend()
    for ax, group, title in ((axes[1], "noactor", "Return of fear, no choice"),
                             (axes[2], "free", "Return of fear, actor chooses")):
        for i, test in enumerate(("sr", "reinst", "reacq")):
            dots(ax, lives, [(i - .2, f"{group}_abrupt", BLUE), (i + .2, f"{group}_linear", ORANGE)], f"{test}_fear")
        ax.set(title=title, ylim=(0, 1), xticks=range(3))
        ax.set_xticklabels(["spontaneous\nrecovery", "reinstatement", "rapid\nreacquisition"])
        ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(out / "fig1_abrupt_vs_gradual.png"); plt.close(fig)


def return_of_fear(runs, out):
    """What the reminder and the new shocks add, and where each test starts (no choice)."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for condition, color, label in (("noactor_abrupt", BLUE, "abrupt"), ("noactor_linear", ORANGE, "gradual")):
        d, short = load(runs, condition), load(runs, f"shortreacq_{condition}")
        test = d.test == "reinstatement"
        band(axes[0], d[test & (d.segment == "reminder")], "freezing", color, label)
        band(axes[0], d[test & (d.segment == "test") & (d.trial < 20)], "freezing", color, None, shift=18)
        band(axes[1], d[d.test == "rapid_reacq"], "freezing", color, label)
        band(axes[2], short[short.test == "rapid_reacq"], "freezing", color, label)
    first = load(runs, "noactor_abrupt")
    first = first[(first.segment == "acquisition") & (first.trial < 50)]
    for ax in axes[1:]:
        band(ax, first, "freezing", MUTED, "first acquisition", style=":")
    axes[0].axvline(16, color=MUTED, lw=.8)
    axes[0].set(title="Reinstatement: 15 reminder shocks, then test", xlabel="trial", ylabel="fear (expected shock)", ylim=(0, 1))
    axes[1].set(title="Reacquisition after 1,000 steps", xlabel="shock trial")
    axes[2].set(title="Reacquisition after 40 steps", xlabel="shock trial")
    for ax in axes:
        ax.legend(loc="lower right" if ax is not axes[0] else "upper right")
    fig.tight_layout(); fig.savefig(out / "fig10_return_of_fear.png"); plt.close(fig)


def avoidance(runs, lives, out):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), width_ratios=[1.2, 1.2, 1])
    for condition, color, label in (("forced_abrupt", BLUE, "forced approach"), ("free_abrupt", ORANGE, "actor chooses")):
        d = load(runs, condition)
        d = d[(d.test == "train") & (d.segment == "extinction") & (d.trial < 250)]
        band(axes[0], d, "freezing", color, label)
        band(axes[1], d, "action_prob_avoid", color, label)
    axes[0].set(title="Fear", xlabel="extinction trial", ylabel="expected shock", ylim=(0, 1))
    axes[1].set(title="Avoidance tendency of the actor", xlabel="extinction trial", ylabel="P(avoid)", ylim=(0, 1))
    axes[0].legend()
    dots(axes[2], lives, [(-.2, "forced_abrupt", BLUE), (.2, "free_abrupt", ORANGE),
                          (.8, "seen_forced_abrupt", BLUE), (1.2, "seen_abrupt", ORANGE)], "ext_time")
    axes[2].set(title="Trials until fear falls below 0.5", xticks=range(2), ylim=(0, None))
    axes[2].set_xticklabels(["avoiding hides\nthe outcome", "avoiding hides nothing\n(original model)"])
    axes[2].grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(out / "fig2_avoidance_delays_extinction.png"); plt.close(fig)


def exploration_and_cost(lives, out):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), width_ratios=[1.15, 1.15, 1])
    levels, steps = (0.01, 0.1, 0.3, 1.0), (50, 100, 200, 400)
    mean = lives.groupby("condition").mean()
    for ax, column, title, top in ((axes[0], "ext_time", "Trials until fear falls below 0.5", None),
                                   (axes[1], "exposures_100", "Approaches in first 100 trials", 100)):
        grid = np.array([[mean.loc[f"explore{c}_learn{n}", column] for n in steps] for c in levels])
        limit = top or grid.max()
        ax.imshow(grid, cmap=SEQ, vmin=0, vmax=limit, aspect="auto")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center",
                        color="white" if grid[i, j] > .45 * limit else INK)
        ax.set(title=title, xticks=range(4), yticks=range(4), xlabel="avoidance-learning trials", ylabel="exploration (entropy weight)")
        ax.set_xticklabels(steps); ax.set_yticklabels(levels); ax.grid(False)
    for conditions, color, label in (
            (["free_abrupt"] + [f"cost{c}_default" for c in (3, 5, 7, 9)], ORANGE, "default exploration, 100 trials"),
            (["explore0.01_learn400"] + [f"cost{c}_low" for c in (3, 5, 7, 9)], BLUE, "low exploration, 400 trials")):
        g = lives.groupby("condition").ext_time
        y, e = g.mean()[conditions], g.std()[conditions]
        axes[2].errorbar([1, 3, 5, 7, 9], y, yerr=e, color=color, marker="o", ms=6, label=label, elinewidth=1)
    axes[2].set(title="Cost of avoiding (shock costs 10)", xlabel="cost of avoiding", ylabel="trials until fear < 0.5", ylim=(0, None))
    axes[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig3_exploration_and_cost.png"); plt.close(fig)


def persistence(out):
    log = pd.read_csv(out / "persistence_trials.csv.gz"); probes = pd.read_csv(out / "persistence_probes.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2))
    names = (("reference", ORANGE, "reference"), ("credited", AQUA, "forced approach credited to actor"),
             ("fear_input", BLUE, "actor sees fear, not causes"))
    for variant, color, label in names:
        d = log[(log.variant == variant) & (log.segment == "test")]
        band(axes[0], d, "action_prob_avoid", color, label)
        band(axes[1], d, "freezing", color, label)
    axes[0].set(title="Avoidance after forced extinction", xlabel="free-choice test trial", ylabel="P(avoid)", ylim=(0, 1))
    axes[1].set(title="Fear in the same trials", xlabel="free-choice test trial", ylabel="expected shock", ylim=(0, 1))
    axes[1].legend(fontsize=8)
    p = probes[probes.variant == "reference"]
    for i, cue in enumerate(("cs_plus", "cs_minus", "none")):
        for dx, belief, marker in ((-.15, "danger", "o"), (.15, "safe", "s")):
            y = p[(p.cue == cue) & (p.belief == belief)].p_avoid
            axes[2].errorbar(i + dx, y.mean(), yerr=y.std(), marker=marker, ms=7, color=INK if belief == "danger" else "#9c9c9c",
                             label=f"believes {belief} cause" if i == 0 else None, elinewidth=1)
    axes[2].set(title="What the trained actor responds to", xticks=range(3), ylim=(0, 1), ylabel="P(avoid)")
    axes[2].set_xticklabels(["trained cue", "other cue", "no cue"]); axes[2].grid(axis="x", visible=False)
    axes[2].legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(out / "fig4_avoidance_outlasts_fear.png"); plt.close(fig)


def causes(runs, lives, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2))
    for condition, color, label in (("noactor_abrupt", BLUE, "latent causes"), ("onecause_noactor_abrupt", ORANGE, "single cause")):
        d = load(runs, condition)
        band(axes[0], d[(d.test == "sr") & (d.segment == "sr_test")], "freezing", color, label)
    axes[0].set(title="Spontaneous-recovery test", xlabel="test trial", ylabel="fear (expected shock)", ylim=(0, 1)); axes[0].legend()
    for i, test in enumerate(("sr", "reinst", "reacq")):
        dots(axes[1], lives, [(i - .2, "noactor_abrupt", BLUE), (i + .2, "onecause_noactor_abrupt", ORANGE)], f"{test}_fear")
    axes[1].set(title="First five test trials", ylim=(0, 1), xticks=range(3))
    axes[1].set_xticklabels(["spontaneous\nrecovery", "reinstatement", "rapid\nreacquisition"]); axes[1].grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(out / "fig5_without_latent_causes.png"); plt.close(fig)


def belief(out):
    probes = pd.read_csv(out / "belief_probes.csv"); trials = pd.read_csv(out / "belief_trials.csv.gz")
    lives = pd.read_csv(out / "belief_lives.csv")
    probes = probes[probes.cue == "trained"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), width_ratios=[1, 1, 1, 1.1])
    for ax, variant, stage, title, xlabel, unit in (
            (axes[0], "free_extinction", "extinction", "Readout: free extinction", "extinction trial", 1),
            (axes[1], "mixed30", "training", "Readout: mixed training", "cycle of safe and dangerous blocks", 160)):
        d = probes[(probes.variant == variant) & (probes.stage == stage)].copy()
        # drop the readout during the initial no-choice trials
        d["trial"] = (d.trial - (150 if variant == "mixed30" else 0)).clip(lower=0) / unit
        for danger, color, label in ((0.9, BLUE, "believes danger (0.9)"), (0.1, ORANGE, "believes safe (0.1)")):
            band(ax, d[d.danger == danger], "p_avoid", color, label)
        ax.set(title=title, xlabel=xlabel, ylabel="P(avoid), actor frozen", ylim=(0, 1))
    axes[0].legend(fontsize=8)
    for variant, color, label in (("danger30", BLUE, "always dangerous"), ("mixed30", ORANGE, "mixed")):
        d = trials[(trials.variant == variant) & (trials.stage == "test")]
        band(axes[2], d, "action_prob_avoid", color, label)
        fear = d.groupby("trial").freezing.mean()
        axes[2].plot(fear.index, fear, color=color, ls=":", lw=1.5)
    axes[2].set(title="Test after forced extinction (dotted: fear)", xlabel="free-choice trial", ylabel="P(avoid)", ylim=(0, 1))
    axes[2].legend(fontsize=8, title="training", title_fontsize=8)
    lives = lives.rename(columns={"variant": "condition"})
    order = ["free_extinction", "danger30", "mixed10", "mixed10_cost5", "mixed30"]
    dots(axes[3], lives, [(i, v, INK) for i, v in enumerate(order[1:])], "training_gap")
    dots(axes[3], lives, [(-1, order[0], INK)], "extinction_gap")
    axes[3].axhline(0, color="#c2c2c2", lw=1)
    axes[3].set(title="Use of the belief: P(avoid) danger minus safe", xticks=range(-1, 4))
    axes[3].set_xticklabels(["free\nextinction", "danger,\n30 cycles", "mixed,\n10", "mixed, 10,\ncost 5", "mixed,\n30"], fontsize=8)
    axes[3].grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(out / "fig6_learning_to_use_the_belief.png"); plt.close(fig)


def main():
    runs, out = Path(sys.argv[1]), Path(sys.argv[2])
    lives = pd.read_csv(out / "lives.csv")
    schedule(runs, lives, out)
    return_of_fear(runs, out)
    avoidance(runs, lives, out)
    exploration_and_cost(lives, out)
    persistence(out)
    causes(runs, lives, out)
    belief(out)


if __name__ == "__main__":
    main()
