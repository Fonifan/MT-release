"""Render CS-change continuations using the manuscript's Results plot style.

This reads retained continuation CSVs only. It does not rerun the agent or
rewrite experimental metrics. CS-minus is the selected manuscript test cue.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


from .paths import ROOT
from . import make_results_plots as style

STYLE_SOURCE = Path(style.__file__)
SEEDS = tuple(range(24, 30))
VARIANTS = ("fixed_cs", "pixel_change")
STYLES = {
    "fixed_cs": (
        "Fixed cue during extinction",
        *style.CONTROLLER_STYLES["reference"][1:],
    ),
    "pixel_change": (
        "Pixel change during extinction",
        *style.CONTROLLER_STYLES["counterfactual_credit"][1:],
    ),
}
PROTOCOLS = (
    ("sr", "Spontaneous recovery", 100, 40.5, "Long delay", (),
     (1, 20, 40, 60, 80, 100)),
    ("reinstatement", "Reinstatement", 75, 15.5, "Short delay", ((0.5, 15.5),),
     (1, 15, 30, 45, 60, 75)),
    ("rapid_reacq", "Rapid reacquisition", 50, 1.0, "Long delay before trial 1",
     ((0.5, 50.5),), (1, 10, 20, 30, 40, 50)),
)
ROWS = (
    ("abrupt", "freezing", "Abrupt extinction\nFreezing proxy"),
    ("linear", "freezing", "Linear extinction\nFreezing proxy"),
    ("abrupt", "action_prob_avoid", "Abrupt extinction\nActor avoidance probability"),
    ("linear", "action_prob_avoid", "Linear extinction\nActor avoidance probability"),
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--campaign", type=Path,
                        default=ROOT / "runs/cues/pixel")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/figures")
    parser.add_argument("--test-cue", choices=("cs_plus", "cs_minus"), default="cs_minus")
    args = parser.parse_args()

    seeds = args.seeds
    frames, input_hashes = {}, {}
    for seed in seeds:
        for schedule in ("abrupt", "linear"):
            for variant in VARIANTS:
                for protocol, _, length, *_ in PROTOCOLS:
                    directory = (args.campaign / "runs" / f"seed{seed}" / schedule /
                                 variant / args.test_cue / protocol)
                    path = directory / "test.csv"
                    metadata = json.loads((directory / "metadata.json").read_text())
                    digest = sha(path)
                    assert digest == metadata["csv_sha256"], path
                    frame = pd.read_csv(path, usecols=["phase", "freezing", "action_prob_avoid"])
                    assert len(frame) == length, path
                    assert np.isfinite(frame.to_numpy()).all(), path
                    frames[seed, schedule, variant, protocol] = frame
                    input_hashes[str(path.resolve())] = digest

    fig, axes = plt.subplots(4, 3, figsize=(10.8, 8.7), sharey=True)
    curve_hashes = {}
    for row, (schedule, metric, ylabel) in enumerate(ROWS):
        for column, (protocol, title, length, boundary, delay_label, shocks, ticks) in enumerate(PROTOCOLS):
            ax = axes[row, column]
            trial = np.arange(1, length + 1, dtype=float)
            for variant, (_, color, linestyle) in STYLES.items():
                arrays = [frames[seed, schedule, variant, protocol][metric].to_numpy(dtype=float)
                          for seed in seeds]
                mean, sd = style.mean_sd(arrays)
                # Means and sample SDs use every retained trial without smoothing.
                # Only the displayed band bounds are restricted to probability limits.
                ax.fill_between(trial, np.clip(mean - sd, 0.0, 1.0),
                                np.clip(mean + sd, 0.0, 1.0), color=color,
                                alpha=0.075, linewidth=0)
                ax.plot(trial, mean, color=color, linestyle=linestyle, linewidth=1.55)
                curve_hashes[f"{schedule}/{protocol}/{metric}/{variant}"] = {
                    "mean_sha256": hashlib.sha256(mean.tobytes()).hexdigest(),
                    "sample_sd_sha256": hashlib.sha256(sd.tobytes()).hexdigest(),
                }

            for start, end in shocks:
                ax.axvspan(start, end, facecolor=style.SHOCK_SHADE, alpha=0.055,
                           edgecolor="none", zorder=0)
            ax.axvline(boundary, color=style.MUTED, linewidth=1.0,
                       linestyle=(0, (3, 3)), zorder=1)
            if row == 0:
                ax.text(boundary, 1.035, delay_label, transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=7.2, color=style.MUTED,
                        clip_on=False)
                ax.set_title(title, fontsize=10.5, color=style.TEXT, pad=25)
            style.style_axis(ax, yticks=tuple(np.arange(0.0, 1.01, 0.2)))
            ax.set_xlim(0.5, length + 0.5)
            ax.set_xticks(ticks)
            if row == len(ROWS) - 1:
                ax.set_xlabel("Continuation trial", color=style.TEXT, fontsize=9, labelpad=6)
            if column == 0:
                ax.set_ylabel(ylabel, color=style.TEXT, fontsize=8.5)

    for label, ax in zip("abcdefghijkl", axes.flat):
        ax.text(0.025, 0.95, label, transform=ax.transAxes, ha="left", va="top",
                color=style.TEXT, fontsize=8.5, fontweight="bold")
    handles = [Line2D([0], [0], color=color, linewidth=1.8, linestyle=linestyle,
                      label=label) for label, color, linestyle in STYLES.values()]
    handles += [
        Patch(facecolor=style.MUTED, alpha=0.14, edgecolor="none",
              label=(f"Mean ± sample SD ($n={len(seeds)}$)" if len(seeds)>1 else "Single-seed trajectory")),
        Patch(facecolor=style.SHOCK_SHADE, alpha=0.18, edgecolor="none",
              label="Shock scheduled"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.003),
               ncol=2, frameon=False, fontsize=8.3, handlelength=3.0, columnspacing=1.3)
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.07, top=0.86,
                        hspace=0.16, wspace=0.17)
    name = f"behavior_{args.test_cue}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    style.save_figure(fig, args.output_dir, name)
    provenance = {
        "test_cue": args.test_cue, "seeds": list(seeds),
        "aggregation": "Raw trial-wise arithmetic mean and sample SD (ddof=1); no smoothing.",
        "band_display": "Mean ± SD bounds clipped to [0,1] for display only.",
        "script_sha256": sha(Path(__file__)),
        "style_source": str(STYLE_SOURCE), "style_source_sha256": sha(STYLE_SOURCE),
        "source_csv_sha256": input_hashes, "curve_sha256": curve_hashes,
        "figure_sha256": {suffix: sha(args.output_dir / f"{name}.{suffix}")
                          for suffix in ("png", "svg")},
    }
    (args.output_dir / f"{name}.provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Rendered {name}: {len(input_hashes)} retained trajectories, {len(curve_hashes)} curves.")


if __name__ == "__main__":
    main()
