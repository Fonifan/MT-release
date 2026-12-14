#!/usr/bin/env python3
"""Decompose first-trial evidence after fresh cause-specific training."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parents[2]
    parser.add_argument("--campaign", type=Path,
                        default=base / "runs/cues/cause_specific")
    parser.add_argument("--figure-root", type=Path,
                        default=base / "outputs/cues/metrics/cause_specific/figures")
    parser.add_argument("--output-root", type=Path,
                        default=Path(__file__).resolve().parents[2] / "outputs/cues/metrics/cause_specific")
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(24, 30):
        for schedule in ("abrupt", "linear"):
            for protocol in ("sr", "reinstatement", "rapid_reacq"):
                priors = []
                for variant in ("cs_plus_control", "cs_minus_switch"):
                    path = args.campaign / "runs" / f"seed{seed}" / schedule / variant / protocol
                    df = pd.read_csv(path / "test.csv")
                    first = df.iloc[0]
                    candidate = int(first.n_active)
                    assert candidate < 8
                    assert first[f"dec_mu_norm_{candidate}"] == 0
                    assert first[f"dec_obs_std_{candidate}"] == 1
                    best = int(np.argmax([first[f"log_p_joint_{k}"] for k in range(candidate)]))
                    obs = first[f"log_p_x_{candidate}"] - first[f"log_p_x_{best}"]
                    shock = first[f"log_p_r_{candidate}"] - first[f"log_p_r_{best}"]
                    prior = first.split_threshold
                    assert abs(float(obs + shock + prior) - float(first.gap)) < 1e-5
                    rows.append({"seed": seed, "schedule": schedule, "protocol": protocol,
                                 "variant": variant, "candidate_index": candidate,
                                 "best_existing_index": best,
                                 "visual_log_score_difference": float(obs),
                                 "shock_log_score_difference": float(shock),
                                 "candidate_log_prior": float(prior), "gap": float(first.gap),
                                 "split": bool(first.split_now)})
                    priors.append(first[[f"b_pred_{k}" for k in range(8)]].to_numpy())
                assert np.array_equal(priors[0], priors[1])
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_root / "first_trial_evidence.csv", index=False)
    args.figure_root.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6))
    fig.subplots_adjust(left=.08, right=.99, bottom=.10, top=.84, hspace=.33, wspace=.28)
    labels = ("Memory/recovery", "Reminder/test", "Reinforced")
    for i, schedule in enumerate(("abrupt", "linear")):
        for j, protocol in enumerate(("sr", "reinstatement", "rapid_reacq")):
            ax = axes[i, j]
            group = frame[(frame.schedule == schedule) & (frame.protocol == protocol)]
            for seed in range(24, 30):
                pair = group[group.seed == seed].set_index("variant")
                values = pair.loc[["cs_plus_control", "cs_minus_switch"], "gap"].to_numpy()
                ax.plot([0, 1], values, color="#bfc4c7", linewidth=.8, zorder=1)
                ax.scatter([0, 1], values, color=["#5e6268", "#007e92"], s=24, zorder=2)
            ax.axhline(0, color="black", linestyle=":", linewidth=1)
            ax.set_xticks([0, 1], ["CS+ control", "CS− switch"])
            ax.set_xlim(-.2, 1.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.2)
            counts = group.groupby("variant").split.sum()
            ax.set_title(schedule.capitalize() + ": " + labels[j] +
                         f"\nFirst-trial splits: {counts['cs_plus_control']}/6 vs {counts['cs_minus_switch']}/6",
                         fontsize=10)
            if j == 0:
                ax.set_ylabel("First-trial splitting gap")
    fig.suptitle("Cause-specific decoder: cue-dependent splitting evidence", fontsize=14, y=.97)
    fig.text(.5, .91, "Paired points are seeds 24–29; the zero line is the splitting threshold.",
             ha="center", fontsize=10)
    for extension in ("png", "svg"):
        fig.savefig(args.figure_root / ("first_trial_evidence." + extension), dpi=180)
    plt.close(fig)
    summary = frame.groupby(["schedule", "protocol", "variant"]).agg(
        visual_difference_mean=("visual_log_score_difference", "mean"),
        gap_mean=("gap", "mean"), first_trial_splits=("split", "sum")).reset_index()
    (args.output_root / "first_trial_evidence_summary.json").write_text(
        json.dumps(summary.to_dict(orient="records"), indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
