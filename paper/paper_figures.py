"""Figures of the paper, drawn from the final runs.

    python paper_figures.py CODE_DIR RUNS_DIR RESULTS_DIR OUT_DIR

CODE_DIR: unpacked mt-release-final; RUNS_DIR: unpacked runs.tar; RESULTS_DIR: final-model-sgd/results.
"""
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import numpy as np
import pandas as pd
from experiments.avoidance.figures import AQUA, BLUE, INK, MUTED, ORANGE, SEQ, band, dots, load, plt

GREY = "#9c9c9c"
RUNS, RESULTS, OUT = (Path(p) for p in sys.argv[2:5])
LIVES = pd.read_csv(RESULTS / "lives.csv")
SCHEDULES = (("abrupt", BLUE), ("linear", ORANGE))
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5, "lines.linewidth": 1.6})


def save(fig, name):
    for i, ax in enumerate(fig.axes):
        ax.set_title(f"{'ABCDEFGH'[i]}  {ax.get_title(loc='left')}", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def by_test(ax):
    ax.set_xticks(range(3), ["spontaneous\nrecovery", "reinstatement", "rapid\nreacquisition"])
    ax.grid(axis="x", visible=False)


def protocols():
    """Schematic timelines; block widths are not to scale."""
    shock, safe, mixed, wait = "#f9cfb8", "#e4eefb", None, "white"
    rows = [("Training", [("acquisition", 150, shock, 0), ("avoidance\nlearning", 100, shock, 1), ("extinction\nabrupt or linear", 850, "ramp", 1)]),
            ("Spontaneous\nrecovery", [40, ("memory test", 40, safe, 1), 1000, ("test", 60, safe, 1)]),
            ("Reinstatement", [40, ("reminder\nshocks", 15, shock, 0), 40, ("test", 60, safe, 1)]),
            ("Rapid\nreacquisition", [1000, ("shocks\nresume", 50, shock, 1)])]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    for i, (name, blocks) in enumerate(rows):
        x, y = 0, -i * 1.25
        ax.text(-.15, y, name, ha="right", va="center", fontweight="bold")
        for b in blocks:
            if isinstance(b, int):
                ax.annotate("", (x + 1.05, y), (x + .05, y), arrowprops=dict(arrowstyle="->", color=MUTED, lw=.9))
                ax.text(x + .55, y + .12, f"{b:,} steps", ha="center", va="bottom", color=MUTED, fontsize=7)
                x += 1.1
                continue
            text, n, color, choice = b
            w = 3.3 if color == "ramp" else 1.5
            if color == "ramp":
                ax.imshow(np.linspace(0, 1, 100)[None], extent=(x, x + w, y - .4, y + .4), aspect="auto", zorder=0,
                          cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("r", [shock, safe]))
            ax.add_patch(plt.Rectangle((x, y - .4), w, .8, fc="none" if color == "ramp" else color, ec=INK, lw=1, ls="-" if choice else "--"))
            ax.text(x + w / 2, y, f"{text} ({n})" if "\n" in text else f"{text}\n({n})", ha="center", va="center", fontsize=7)
            x += w
    for j, (fc, ls, label) in enumerate(((shock, "-", "shock"), (safe, "-", "no shock"), ("white", "-", "avoidance available*"), ("white", "--", "approach only"))):
        ax.add_patch(plt.Rectangle((5.75, -1.05 - .6 * j), .35, .3, fc=fc, ec=INK if j > 1 else "none", lw=1, ls=ls))
        ax.text(6.2, -.9 - .6 * j, label, va="center", fontsize=7)
    ax.set(xlim=(-1.4, 8), ylim=(-4.3, .55)); ax.axis("off")
    fig.savefig(OUT / "experimental_protocols.pdf"); plt.close(fig)


def extinction():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for name, color in SCHEDULES:
        d = load(RUNS, f"noactor_{name}")
        d = d[d.test == "train"].assign(trial=lambda x: x.t + 1)
        band(axes[0], d, "freezing", color, f"{name} extinction")
        ext = d[d.segment == "extinction"]
        band(axes[1], ext, "p_shock_0", color, None)
        if name == "abrupt":
            band(axes[1], ext[ext.n_active == 2], "p_shock_1", color, None, style="--")
    axes[0].axvline(150.5, color=MUTED, lw=.8, ls=":")
    axes[0].set(title="Freezing proxy", xlabel="trial", ylabel="predicted shock probability", ylim=(0, 1))
    axes[1].set(title="Shock probability of each cause", xlabel="trial")
    axes[0].legend()
    for x, y, color, text in ((560, .88, BLUE, "abrupt, acquisition cause"), (560, .62, ORANGE, "linear, acquisition cause"),
                              (260, .1, BLUE, "abrupt, second cause")):
        axes[1].text(x, y, text, color=color, fontsize=7.5)
    save(fig, "extinction_dynamics")


def recovery():
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.6), sharey=True)
    axes = axes.flat
    for name, color in SCHEDULES:
        d, short = load(RUNS, f"noactor_{name}"), load(RUNS, f"shortreacq_noactor_{name}")
        for ax, test, first, second in ((axes[0], "sr", "memory_test", "sr_test"),
                                        (axes[1], "reinstatement", "reminder", "test")):
            n = 40 if test == "sr" else 15
            band(ax, d[(d.test == test) & (d.segment == first)], "freezing", color, name)
            band(ax, d[(d.test == test) & (d.segment == second)], "freezing", color, None, shift=n + 5)
        band(axes[2], d[d.test == "rapid_reacq"], "freezing", color, name)
        band(axes[3], short[short.test == "rapid_reacq"], "freezing", color, name)
    first = load(RUNS, "noactor_abrupt")
    first = first[(first.segment == "acquisition") & (first.trial < 50)]
    for ax in axes[2:]:
        band(ax, first, "freezing", MUTED, "first acquisition", style=":")
        ax.set_xlabel("shock trial")
    axes[0].axvline(42, color=MUTED, lw=.8, ls=":"); axes[1].axvline(17, color=MUTED, lw=.8, ls=":")
    axes[1].axvspan(0, 14, color=ORANGE, alpha=.07, lw=0)
    axes[0].set(title="Memory test, 1,000 steps, recovery test", xlabel="trial", ylim=(0, 1))
    axes[1].set(title="Reminder shocks, 40 steps, reinstatement test", xlabel="trial")
    axes[2].set(title="Reacquisition after 1,000 steps")
    axes[3].set(title="Reacquisition after 40 steps")
    for i, ax in enumerate(axes):
        ax.legend(loc="upper right" if i < 2 else "lower right")
        if i % 2 == 0:
            ax.set_ylabel("freezing proxy")
    save(fig, "recovery_trajectories")


def delay():
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.6), width_ratios=[1.15, 1.15, 1])
    for name, color, label in (("forced", BLUE, "enforced approach"), ("free", ORANGE, "free choice")):
        d = load(RUNS, f"{name}_abrupt")
        d = d[(d.test == "train") & (d.segment == "extinction") & (d.trial < 200)]
        band(axes[0], d, "freezing", color, label)
        band(axes[1], d, "action_prob_avoid", color, label)
    axes[0].set(title="Freezing proxy", xlabel="extinction trial", ylabel="predicted shock probability", ylim=(0, 1))
    axes[1].set(title="Avoidance", xlabel="extinction trial", ylabel="probability of avoiding", ylim=(0, 1))
    axes[0].legend(loc="upper right", fontsize=6.8)
    dots(axes[2], LIVES, [(-.2, "forced_abrupt", BLUE), (.2, "free_abrupt", ORANGE)], "ext_time")
    dots(axes[2], LIVES, [(.8, "forced_abrupt", BLUE), (1.2, "free_abrupt", ORANGE)], "ext_observed")
    dots(axes[2], LIVES, [(1.8, "seen_forced_abrupt", BLUE), (2.2, "seen_abrupt", ORANGE)], "ext_time")
    axes[2].set(title="Until proxy < 0.5", ylabel="trials or outcomes", ylim=(0, None))
    axes[2].set_xticks(range(3), ["trials", "outcomes\nobserved", "trials,\noutcomes\nvisible"], fontsize=7)
    axes[2].grid(axis="x", visible=False)
    save(fig, "avoidance_delay")


def schedule_avoidance():
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.5), sharey=True)
    for ax, group, title in zip(axes, ("noactor", "free", "forced"), ("No avoidance", "Free choice", "Enforced approach")):
        for i, test in enumerate(("sr", "reinst", "reacq")):
            dots(ax, LIVES, [(i - .2, f"{group}_abrupt", BLUE), (i + .2, f"{group}_linear", ORANGE)], f"{test}_fear")
        ax.set(title=title, ylim=(0, 1))
        by_test(ax); ax.tick_params(axis="x", labelsize=6.3)
    axes[0].set_ylabel("freezing proxy at test onset")
    for name, color in SCHEDULES:
        axes[0].plot([], [], color=color, label=name)
    axes[0].legend()
    save(fig, "schedule_and_avoidance")


def exploration():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), width_ratios=[1.1, 1])
    levels, steps = (0.01, 0.1, 0.3, 1.0), (50, 100, 200, 400)
    mean = LIVES.groupby("condition").ext_time.mean()
    grid = np.array([[mean[f"explore{c}_learn{n}"] for n in steps] for c in levels])
    axes[0].imshow(grid, cmap=SEQ, vmin=0, vmax=grid.max(), aspect="auto")
    for i in range(4):
        for j in range(4):
            axes[0].text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", color="white" if grid[i, j] > .45 * grid.max() else INK)
    axes[0].set(title="Extinction time (trials)", xlabel="avoidance-learning trials", ylabel="entropy coefficient")
    axes[0].set_xticks(range(4), steps); axes[0].set_yticks(range(4), levels); axes[0].grid(False)
    for conditions, color, label in (
            (["free_abrupt"] + [f"cost{c}_default" for c in (3, 5, 7, 9)], ORANGE, "reference configuration"),
            (["explore0.01_learn400"] + [f"cost{c}_low" for c in (3, 5, 7, 9)], BLUE, "low exploration, 400 trials")):
        g = LIVES[LIVES.seed < 48].groupby("condition").ext_time
        axes[1].errorbar([1, 3, 5, 7, 9], g.mean()[conditions], yerr=g.std()[conditions], color=color, marker="o", ms=4, label=label, elinewidth=1)
    axes[1].set(title="Cost of avoiding", xlabel="cost of avoiding (shock costs 10)", ylabel="extinction time (trials)", ylim=(0, None))
    axes[1].legend()
    save(fig, "exploration_and_cost")


def outlasting():
    log = pd.read_csv(RESULTS / "persistence_trials.csv.gz"); probes = pd.read_csv(RESULTS / "persistence_probes.csv")
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.6))
    for variant, color, label in (("reference", ORANGE, "reference"), ("fear_input", BLUE, "scalar actor input"),
                                  ("credited", AQUA, "enforced trials\ntrain controller")):
        d = log[(log.variant == variant) & (log.segment == "test")]
        band(axes[0], d, "action_prob_avoid", color, label)
        band(axes[1], d, "freezing", color, label)
    axes[0].set(title="Avoidance", xlabel="free-choice trial", ylabel="probability of avoiding", ylim=(0, 1))
    axes[1].set(title="Freezing proxy", xlabel="free-choice trial", ylabel="predicted shock probability", ylim=(0, 1))
    axes[1].legend()
    p = probes[probes.variant == "reference"]
    for i, cue in enumerate(("cs_plus", "cs_minus", "none")):
        for dx, belief, marker, color, label in ((-.15, "danger", "o", INK, "acquisition cause"), (.15, "safe", "s", GREY, "extinction cause")):
            y = p[(p.cue == cue) & (p.belief == belief)].p_avoid
            axes[2].errorbar(i + dx, y.mean(), yerr=y.std(), marker=marker, ms=5, color=color, ls="", label=label if i == 0 else None, elinewidth=1)
    axes[2].set(title="Actor readout", ylim=(0, 1), ylabel="probability of avoiding")
    axes[2].set_xticks(range(3), ["CS", "alternate\ncue", "no cue"]); axes[2].grid(axis="x", visible=False)
    axes[2].legend(loc="lower left", title="belief in", title_fontsize=7.5)
    save(fig, "avoidance_outlasts_fear")


def belief():
    probes = pd.read_csv(RESULTS / "belief_probes.csv"); trials = pd.read_csv(RESULTS / "belief_trials.csv.gz")
    lives = pd.read_csv(RESULTS / "belief_lives.csv").rename(columns={"variant": "condition"})
    probes = probes[probes.cue == "trained"]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.6))
    d = probes[(probes.variant == "mixed30") & (probes.stage == "training")].copy()
    d["trial"] = (d.trial - 150).clip(lower=0) / 160      # first readout is before acquisition
    for danger, color in ((0.9, BLUE), (0.1, ORANGE)):
        band(axes[0], d[d.danger == danger], "p_avoid", color, f"{danger}")
    axes[0].set(title="Mixed training", xlabel="cycle", ylabel="probability of avoiding", ylim=(0, 1))
    axes[0].legend(loc="lower left", title="belief in acquisition cause", title_fontsize=7.5)
    lives = pd.concat([lives, lives[lives.condition == "free_extinction"].assign(condition="free", training_gap=lambda x: x.extinction_gap)])
    order = ["free", "danger30", "mixed10", "mixed10_cost5", "mixed30"]
    dots(axes[1], lives, [(i, v, INK) for i, v in enumerate(order)], "training_gap")
    axes[1].axhline(0, color="#c2c2c2", lw=1)
    axes[1].set(title="Use of the belief", ylabel="difference in prob. of avoiding")
    axes[1].set_xticks(range(5), ["free\next.", "danger\n30", "mixed\n10", "mixed\n10, c=5", "mixed\n30"], fontsize=6.3)
    axes[1].grid(axis="x", visible=False)
    for variant, color, label in (("danger30", BLUE, "always dangerous"), ("mixed30", ORANGE, "safe and dangerous")):
        x = trials[(trials.variant == variant) & (trials.stage == "test")]
        band(axes[2], x, "action_prob_avoid", color, label)
        fear = x.groupby("trial").freezing.mean()
        axes[2].plot(fear.index, fear, color=color, ls=":", lw=1.2)
    axes[2].set(title="After extinction", xlabel="free-choice trial", ylabel="probability", ylim=(0, 1))
    axes[2].legend(title="training, 30 cycles", title_fontsize=7.5)
    save(fig, "learning_to_use_the_belief")


def ablations():
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.2), sharey=True)
    for row, prefix, title in ((axes[0], "onecause_", "single cause"), (axes[1], "nodelaydecay_", "no count decay in delays")):
        for group, style, alpha in (("", ":", 1), (prefix, "-", 1)):
            for name, color in SCHEDULES:
                d = load(RUNS, f"{group}noactor_{name}")
                for ax, test, segment in ((row[0], "sr", "sr_test"), (row[1], "reinstatement", "test"), (row[2], "rapid_reacq", "reacquisition")):
                    y = d[(d.test == test) & (d.segment == segment)].groupby("trial").freezing.mean()
                    ax.plot(y.index, y, color=color, ls=style, label=f"{name}, {title if group else 'reference'}")
        for ax, test in zip(row, ("Spontaneous recovery", "Reinstatement", "Rapid reacquisition")):
            ax.set(title=test, xlabel="trial", ylim=(0, 1))
        row[0].set_ylabel("freezing proxy"); row[0].legend(fontsize=6.3)
    save(fig, "ablations")


def interval(ax, y, r, holds):
    color = BLUE if holds else ORANGE
    ax.plot([r.low, r.high], [y, y], color=color, lw=1.6, solid_capstyle="round")
    ax.plot(r.effect, y, "o" if holds else "s", ms=4, color=color, mec="white", mew=.5)


def finish(fig, axes, names, ncol=2, y=-.03):
    for ax in axes:
        ax.set_yticks(range(len(names)), names); ax.set_ylim(len(names) - .4, -.6)
        ax.axvline(0, color=INK, lw=.8); ax.grid(axis="y", visible=False)
    for marker, color, text in (("o", BLUE, "reliable"), ("s", ORANGE, "not reliable")):
        axes[0].plot([], [], marker + "-", color=color, ms=4, label=text)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=ncol, bbox_to_anchor=(.5, y))


def robustness():
    d = pd.read_csv(RESULTS / "claims_robustness.csv")
    d = d[d.kind != "rats"]
    symbols = {"alpha": r"$\alpha$", "baseline": r"$b$", "shockweight": r"$w_s$", "countlife": r"half-life of $\delta_N$",
               "smoothing": r"half-life of $\rho$", "learningrate": r"$\beta_s$", "shockcost": r"$c_{\mathrm{shock}}$", "avoidcost": r"$c_{\mathrm{avoid}}$"}

    def label(s):
        if s == "default": return "reference"
        if s.startswith("scaled"): return "all phases × 1/" + s[-1]
        if s.startswith("extinction"): return f"{s[10:]} extinction trials"
        if s.startswith("shocks"): return f"{s[6:]} acquisition trials"
        name, factor = s.split("_x"); return f"{symbols[name]} × {factor}"
    order = [s for s in d.setting.unique()]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 5.4), sharey=True)
    for ax, claim in zip(axes, ("sr_fear", "delay")):
        for r in d[d.claim == claim].itertuples():
            interval(ax, order.index(r.setting), r, r.holds)
    finish(fig, axes, [label(s) for s in order])
    axes[0].set(title="Spontaneous recovery", xlabel="freezing proxy, abrupt minus linear")
    axes[1].set(title="Delay of extinction", xlabel="trials, free choice minus enforced approach")
    save(fig, "robustness")


def modules():
    d = pd.read_csv(RESULTS / "claims_modules.csv").fillna({"module": ""})
    names = {"": "reference", "transformer_": "Transformer", "nokl_": "no KL term", "stick_": "stick-breaking", "stickmatched_": "stick-breaking, matched"}
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.3), width_ratios=[1.2, 1, 1])
    for name, color, dx in (("abrupt", BLUE, -.17), ("linear", ORANGE, .17)):
        for i, module in enumerate(names):
            x = LIVES[(LIVES.condition == f"{module}noactor_{name}") & (LIVES.seed < 48)]
            y = i + dx
            axes[0].plot([x.memory_fear.mean(), x.sr_fear.mean()], [y, y], color=color, lw=1.2)
            axes[0].plot(x.memory_fear.mean(), y, "o", ms=4, mfc="white", mec=color)
            axes[0].plot(x.sr_fear.mean(), y, "o", ms=4, color=color, label=name if i == 0 else None)
    for ax, measure in ((axes[1], "sr_lift"), (axes[2], "reinst_lift")):
        for i, module in enumerate(names):
            r = d[(d.module == module) & (d.measure == measure) & (d.a == f"{module}noactor_abrupt")].iloc[0]
            interval(ax, i, r, r.low > 0 and r.agree >= 14)
    for ax in axes:
        ax.set_yticks(range(len(names)), names.values() if ax is axes[0] else [""] * len(names))
        ax.set_ylim(len(names) - .4, -.6); ax.grid(axis="y", visible=False)
    for ax in axes[1:]:
        ax.axvline(0, color=INK, lw=.8)
    axes[0].set(title="Memory test to recovery test", xlabel="freezing proxy", xlim=(0, 1)); axes[0].legend(loc="upper right")
    axes[1].set(title="Rise, spontaneous rec.", xlabel="abrupt minus linear")
    axes[2].set(title="Rise, reinstatement", xlabel="abrupt minus linear")
    save(fig, "memory_modules")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (protocols, extinction, recovery, delay, schedule_avoidance, exploration, outlasting, belief, ablations, robustness, modules):
        draw()
