"""Draw the effect sizes, their robustness and the rat comparison.

    python -m experiments.avoidance.figures_claims CLAIMS_DIR RATS_DIR HANDSCORES_DIR OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.avoidance.figures import BLUE, INK, ORANGE, plt
from experiments.rats.compare import slices
from experiments.rats.fit import GROUPS, load_rats, score

MAIN = [("noactor", "no choice"), ("free", "actor chooses"), ("forced", "forced approach"),
        ("onecause_noactor", "single cause, no choice"), ("nodelaydecay_noactor", "no decay in delays, no choice")]
LABELS = {"default": "paper settings", "alpha": "new-cause weight", "baseline": "baseline", "shockweight": "shock weight",
          "countlife": "count half-life", "smoothing": "evidence smoothing", "shockcost": "shock cost",
          "avoidcost": "avoidance cost", "learningrate": "learning rate"}


def label(setting):
    if setting.startswith("scaled"):
        return "all phases × 1/" + setting[-1]
    if setting.startswith("extinction"):
        return f"{setting[10:]} extinction trials"
    if setting.startswith("shocks"):
        return f"{setting[6:]} shock trials first"
    if setting.startswith("rat"):
        return {"ratfit": "best rat fit", "rateffect": "rat setting with schedule effect"}[setting]
    name, _, factor = setting.partition("_x")
    return LABELS[name] + (f" × {factor}" if factor else "")


def interval(ax, y, r, color):
    ax.plot([r.low, r.high], [y, y], color=color, lw=2, solid_capstyle="round")
    ax.plot(r.effect, y, "o", ms=6, color=color, mec="white", mew=.8)


def rows(ax, names):
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - .4, -.6)
    ax.axvline(0, color=INK, lw=.8)
    ax.grid(axis="y", visible=False)


def claims(source, out):
    main, robust = pd.read_csv(source / "claims_main.csv"), pd.read_csv(source / "claims_robustness.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 6.6))
    names = []
    for test, title in (("sr_fear", "recovery"), ("reinst_fear", "reinstatement"), ("reacq_fear", "reacquisition")):
        for group, name in MAIN:
            r = main[(main.a == f"{group}_abrupt") & (main.b == f"{group}_linear") & (main.measure == test)].iloc[0]
            interval(axes[0], len(names), r, BLUE if r.low > 0 else ORANGE)
            names.append(f"{title}: {name}" if group == "noactor" else name)
    rows(axes[0], names)
    axes[0].set(title="A  Abrupt minus gradual (48 seeds)", xlabel="difference in test fear")
    for ax, claim, title, unit in ((axes[1], "sr_fear", "B  Spontaneous recovery, other settings", "abrupt minus gradual, difference in fear"),
                                   (axes[2], "delay", "C  Delay of extinction, other settings", "free minus forced, trials")):
        part = robust[robust.claim == claim]
        for y, r in enumerate(part.itertuples()):
            interval(ax, y, r, BLUE if r.holds else ORANGE)
        rows(ax, [label(s) for s in part.setting])
        ax.set(title=title, xlabel=unit)
    for color, text in ((BLUE, "claim holds"), (ORANGE, "claim does not hold")):
        axes[1].plot([], [], "o-", color=color, label=text)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(.5, -.04))
    fig.tight_layout(); fig.savefig(out / "fig7_robustness.png"); plt.close(fig)


def modules(source, out):
    """The main effects with other memory modules (16 seeds)."""
    d = pd.read_csv(source / "claims_modules.csv").fillna({"module": ""})
    names = {"": "reference", "transformer_": "Transformer encoder", "nokl_": "no KL term",
             "stick_": "stick-breaking prior", "stickmatched_": "stick-breaking, matched"}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.5), sharey=True)
    for ax, measure, title in zip(axes, ("sr_lift", "reinst_lift", "ext_time"), (
            "Spontaneous recovery, rise", "Reinstatement, rise", "Delay through avoidance")):
        for y, module in enumerate(names):
            r = d[(d.module == module) & (d.measure == measure)
                  & d.a.str.endswith("free_abrupt" if measure == "ext_time" else "noactor_abrupt")].iloc[0]
            interval(ax, y, r, BLUE if r.low > 0 and r.agree >= 14 else ORANGE)
        rows(ax, list(names.values()))
        ax.set(title=title, xlabel="free minus forced, trials" if measure == "ext_time" else "abrupt minus gradual")
    for color, text in ((BLUE, "effect holds"), (ORANGE, "effect does not hold")):
        axes[0].plot([], [], "o-", color=color, label=text)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(.5, -.12))
    fig.tight_layout(); fig.savefig(out / "fig11_memory_modules.png"); plt.close(fig)


def rats(source, handscores, out):
    data = load_rats(handscores)
    means = np.concatenate([np.nanmean(data[g], axis=0) for g in GROUPS])
    predictions = json.loads((source / "song_fit.json").read_text())["predictions"]
    fitted = {}
    for name in ("this model, fitted", "Song et al., fitted"):
        _, a, b = score(np.array(predictions[name]), means)
        fitted[name] = a + b * np.array(predictions[name])
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharey=True)
    titles = {"standard": "standard", "gradual": "gradual", "reverse": "gradual, reversed order"}
    for ax, g in zip(axes.flat, GROUPS):
        cues = data[g]
        x = np.r_[0:4, 5:9, 10:14, 15:19][:cues.shape[1]]
        sem = np.nanstd(cues, axis=0, ddof=1) / np.sqrt((~np.isnan(cues)).sum(0))
        ax.errorbar(x, np.nanmean(cues, axis=0), yerr=sem, fmt="o", color=INK, ms=4.5, lw=1, label="rats (mean ± SEM)", zorder=3)
        for (name, y), color in zip(fitted.items(), (BLUE, ORANGE)):
            for i in range(0, len(x), 4):
                ax.plot(x[i:i + 4], y[slices()[g]][i:i + 4], color=color, label=name if i == 0 else None)
        ticks = ["extinction\n1–4", "extinction\n21–24"] + (["test\n1 day", "test\n30 days"] if g[0] == 1 else ["test after\nreminder"])
        ax.set_xticks([1.5 + 5 * i for i in range(len(ticks))], ticks, fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set(title=f"Exp. {g[0]}, {titles[g[1]]}", ylim=(0, 1))
    for ax in axes[:, 0]:
        ax.set_ylabel("freezing")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(.5, -.05))
    fig.tight_layout(); fig.savefig(out / "fig8_rats.png"); plt.close(fig)


if __name__ == "__main__":
    claims(Path(sys.argv[1]), Path(sys.argv[4]))
    modules(Path(sys.argv[1]), Path(sys.argv[4]))
    rats(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
