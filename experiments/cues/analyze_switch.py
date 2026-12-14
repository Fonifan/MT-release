#!/usr/bin/env python3
"""Summarize the paired CS-switch continuations and produce cohort figures."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

SEEDS = list(range(24, 30))
SCHEDULES = ("abrupt", "linear")
PROTOCOLS = ("sr", "reinstatement", "rapid_reacq")
VARIANTS = ("cs_plus_control", "cs_minus_switch")
TITLES = {"sr": "Memory and recovery schedule",
          "reinstatement": "Reminder and test schedule",
          "rapid_reacq": "Reinforced continuation"}
COLORS = {"cs_plus_control": "#5e6268", "cs_minus_switch": "#007e92"}


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def stats(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "sample_sd": (float(a.std(ddof=1)) if len(a) > 1 else None),
            "min": float(a.min()), "max": float(a.max()), "n": len(a)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[2]
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--reference-campaign", type=Path, default=repo / "runs/ablations/final_mechanistic_v1")
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    seeds = args.seeds
    root = args.campaign or repo / "runs/cues" / "cause_specific"
    output = args.output_root or repo / "outputs/cues/metrics" / "cause_specific"
    figure_root = output / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest.get("obs_decoder_type", "shared") == "cause_specific"
    reference = repo
    assert digest(reference / "data/cs_features.pt") == manifest["feature_cache_sha256"]
    for key, expected in manifest["checkpoint_sha256"].items():
        seed, schedule = key.split("_")
        if int(seed) not in seeds:
            continue
        path = args.reference_campaign / ("conditions/reference/"
                         f"seed{seed}/seed{seed}_{schedule}/branch.pt")
        assert digest(path) == expected

    frames, metadata, rows, paired = {}, {}, [], []
    pair_integrity, controls_exact = 0, 0
    for seed in seeds:
        for schedule in SCHEDULES:
            base = root / "runs" / f"seed{seed}" / schedule
            complete = json.loads((base / "complete.json").read_text())
            assert len(complete["paired_integrity"]) == 3
            for check in complete["paired_integrity"]:
                assert all(check[field] for field in (
                    "observation_noise_exact", "realized_shocks_exact",
                    "schedule_and_delays_exact", "first_pre_US_freezing_exact"))
                pair_integrity += 1
            for variant in VARIANTS:
                for protocol in PROTOCOLS:
                    directory = base / variant / protocol
                    meta = json.loads((directory / "metadata.json").read_text())
                    assert digest(directory / "test.csv") == meta["csv_sha256"]
                    df = pd.read_csv(directory / "test.csv").copy()
                    df["post_trial_causes"] = df["n_active"] + df["split_now"].astype(int)
                    n0 = meta["initial_causes"]
                    q_new = [f"q_z_{k}" for k in range(n0, 8)]
                    df["new_cause_posterior_mass"] = df[q_new].sum(axis=1)
                    onset = df.loc[df.phase == df.phase.max()].head(5)
                    key = (seed, schedule, protocol, variant)
                    frames[key], metadata[key] = df, meta
                    if variant == "cs_plus_control":
                        assert meta["input_columns_match_retained"]
                        controls_exact += 1
                    row = {
                        "seed": seed, "schedule": schedule, "protocol": protocol,
                        "variant": variant, "initial_causes": n0,
                        "final_causes": meta["final_causes"],
                        "new_causes": meta["final_causes"] - n0,
                        "split_steps_zero_based": json.dumps(meta["split_steps_zero_based"]),
                        "first_split_trial": (meta["split_steps_zero_based"][0] + 1
                                              if meta["split_steps_zero_based"] else None),
                        "new_cause_mass_final5": float(df.new_cause_posterior_mass.tail(5).mean()),
                        "gap_ema_max": float(df.split_gap_ema.max()),
                    }
                    for field in ("freezing", "action_prob_avoid", "avoid"):
                        row[field + "_onset5"] = float(onset[field].mean())
                        row[field + "_final10"] = float(df[field].tail(10).mean())
                        row[field + "_branch_onset5"] = float(df[field].head(5).mean())
                        row[field + "_first_trial"] = float(df[field].iloc[0])
                    rows.append(row)
            for protocol in PROTOCOLS:
                key = (seed, schedule, protocol)
                a, b = (frames[key + (variant,)] for variant in VARIANTS)
                ma, mb = (metadata[key + (variant,)] for variant in VARIANTS)
                row = {"seed": seed, "schedule": schedule, "protocol": protocol,
                       "control_new_causes": ma["final_causes"] - ma["initial_causes"],
                       "switch_new_causes": mb["final_causes"] - mb["initial_causes"],
                       "same_split_steps": ma["split_steps_zero_based"] == mb["split_steps_zero_based"],
                       "control_split_steps": json.dumps(ma["split_steps_zero_based"]),
                       "switch_split_steps": json.dumps(mb["split_steps_zero_based"])}
                for field in ("freezing", "action_prob_avoid", "avoid", "post_trial_causes",
                              "gap", "split_gap_ema", "new_cause_posterior_mass"):
                    delta = b[field].to_numpy(float) - a[field].to_numpy(float)
                    row[field + "_max_abs_difference"] = float(np.abs(delta).max())
                    row[field + "_mean_abs_difference"] = float(np.abs(delta).mean())
                phase_mask = a.phase == a.phase.max()
                for field in ("freezing", "action_prob_avoid", "avoid"):
                    row[field + "_onset5_difference"] = float(
                        b.loc[phase_mask, field].head(5).mean()
                        - a.loc[phase_mask, field].head(5).mean())
                    row[field + "_branch_onset5_difference"] = float(
                        b[field].head(5).mean() - a[field].head(5).mean())
                    row[field + "_first_trial_difference"] = float(b[field].iloc[0] - a[field].iloc[0])
                q = [f"q_z_{k}" for k in range(8)]
                row["posterior_L1_max_difference"] = float(
                    np.abs(b[q].to_numpy() - a[q].to_numpy()).sum(axis=1).max())
                paired.append(row)
    runs, pairs = pd.DataFrame(rows), pd.DataFrame(paired)
    assert len(runs) == 12*len(seeds) and len(pairs) == 6*len(seeds) and controls_exact == 6*len(seeds)
    runs.to_csv(output / "run_metrics.csv", index=False)
    pairs.to_csv(output / "paired_metrics.csv", index=False)
    cohorts, table = [], []
    for schedule in SCHEDULES:
        for protocol in PROTOCOLS:
            group = pairs[(pairs.schedule == schedule) & (pairs.protocol == protocol)]
            cell = {"schedule": schedule, "protocol": protocol, "seeds": seeds,
                    "control_seeds_with_split": int((group.control_new_causes > 0).sum()),
                    "switch_seeds_with_split": int((group.switch_new_causes > 0).sum()),
                    "seeds_with_changed_split_steps": int((~group.same_split_steps).sum()),
                    "seeds_with_extra_causes_after_switch": int(
                        (group.switch_new_causes > group.control_new_causes).sum()),
                    "paired_differences": {}}
            for column in pairs.select_dtypes(include="number"):
                if column != "seed":
                    cell["paired_differences"][column] = stats(group[column])
            arms = {}
            for variant in VARIANTS:
                arm = runs[(runs.schedule == schedule) & (runs.protocol == protocol)
                           & (runs.variant == variant)]
                arms[variant] = {column: stats(arm[column]) for column in (
                    "freezing_onset5", "action_prob_avoid_onset5", "avoid_onset5",
                    "new_causes", "new_cause_mass_final5")}
            cell["arms"] = arms
            cohorts.append(cell)
            table.append({
                "schedule": schedule, "protocol": protocol,
                "control_split_seeds": cell["control_seeds_with_split"],
                "switch_split_seeds": cell["switch_seeds_with_split"],
                "changed_split_timing_seeds": cell["seeds_with_changed_split_steps"],
                **{metric + "_" + stat: cell["paired_differences"][metric][stat]
                   for metric in ("freezing_onset5_difference", "action_prob_avoid_onset5_difference",
                                  "avoid_onset5_difference") for stat in ("mean", "sample_sd")},
            })
    pd.DataFrame(table).to_csv(output / "cohort_summary.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "savefig.dpi": 180})

    def protocol_marks(ax, protocol, n):
        if protocol == "sr":
            ax.axvline(40.5, color="#b35a22", linestyle=":", linewidth=1)
        elif protocol == "reinstatement":
            ax.axvspan(0.5, 15.5, color="#f5dfcf", alpha=.65, zorder=-10)
            ax.axvline(15.5, color="#b35a22", linestyle=":", linewidth=1)
        else:
            ax.axvspan(.5, n + .5, color="#f5dfcf", alpha=.4, zorder=-10)
        ax.set_xlim(-.2, n + .5)
        ax.grid(axis="y", alpha=.18, linewidth=.6)

    def figure(fields, filename, title, limits):
        fig, axes = plt.subplots(4, 3, figsize=(13.4, 10.8), sharex="col")
        fig.subplots_adjust(left=.12, right=.99, bottom=.065, top=.87,
                            hspace=.24, wspace=.18)
        for metric_index, field in enumerate(fields):
            for schedule_index, schedule in enumerate(SCHEDULES):
                row = metric_index * 2 + schedule_index
                for column, protocol in enumerate(PROTOCOLS):
                    ax = axes[row, column]
                    for variant in VARIANTS:
                        values = np.stack([frames[(seed, schedule, protocol, variant)][field]
                                           .to_numpy(float) for seed in seeds])
                        n_trials = values.shape[1]
                        if field == "post_trial_causes":
                            n0 = metadata[(seeds[0], schedule, protocol, variant)]["initial_causes"]
                            values = np.column_stack((np.full(len(seeds), n0), values))
                            x = np.arange(0, n_trials + 1)
                        else:
                            x = np.arange(1, n_trials + 1)
                        mean, sd = values.mean(axis=0), (values.std(axis=0, ddof=1) if len(values)>1 else np.full(values.shape[1], np.nan))
                        is_control = variant == "cs_plus_control"
                        ax.fill_between(x, mean - sd, mean + sd, color=COLORS[variant], alpha=.13,
                                        step="post" if field == "post_trial_causes" else None)
                        ax.plot(x, mean, color=COLORS[variant],
                                linestyle="-" if is_control else "--",
                                linewidth=2.5 if is_control else 1.7,
                                drawstyle="steps-post" if field == "post_trial_causes" else "default",
                                label="CS+ control" if is_control else "CS− switch")
                    protocol_marks(ax, protocol, n_trials)
                    if row == 0:
                        gaps = {"sr": "Gaps: 40, then 1,000 steps",
                                "reinstatement": "Gaps: 40, then 40 steps",
                                "rapid_reacq": "Initial gap: 1,000 steps"}[protocol]
                        ax.set_title(TITLES[protocol] + "\n" + gaps, fontsize=10)
                    if column == 0:
                        label = {"freezing": "Freezing proxy", "action_prob_avoid": "Avoidance probability",
                                 "post_trial_causes": "Existing causes", "split_gap_ema": "Accumulated splitting gap"}[field]
                        ax.set_ylabel(schedule.capitalize() + " extinction\n" + label)
                    if field in limits:
                        ax.set_ylim(*limits[field])
                    if field == "post_trial_causes":
                        all_counts = np.stack([frames[(seed, schedule, protocol, variant)][field]
                                               .to_numpy(float) for seed in seeds])
                        top = max(2.55, float(np.max(all_counts.mean(0) + (all_counts.std(0, ddof=1) if len(all_counts)>1 else np.zeros(all_counts.shape[1])))) + .4)
                        ax.set_ylim(.75, top)
                        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
                    if field == "split_gap_ema":
                        ax.axhline(0, color="black", linewidth=.9, alpha=.65)
                    if row == 3:
                        ax.set_xlabel("Post-extinction observed trial")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.55, .947),
                   ncol=2, frameon=False)
        fig.suptitle(title + " (cause-specific decoder)", fontsize=13, y=.985)
        fig.savefig(figure_root / (filename + ".png"))
        fig.savefig(figure_root / (filename + ".svg"))
        plt.close(fig)

    figure(("freezing", "action_prob_avoid"), "behavior", "Post-extinction switch to the CS− image: behavior",
           {"freezing": (-.035, 1.035), "action_prob_avoid": (-.15, 1.15)})
    figure(("post_trial_causes", "split_gap_ema"), "structure",
           "Post-extinction switch to the CS− image: cause activation and splitting evidence", {})

    summary = {
        "seeds": seeds, "n_seeds": len(seeds), "runs": len(runs), "paired_continuations": len(pairs),
        "uncertainty": "Arithmetic mean and sample SD across selected seeds; not a confidence interval",
        "paired_effect_direction": "CS-minus switch minus CS-plus control within seed",
        "onset_window": "First five trials of final continuation segment",
        "switch_point": "Every post-extinction observed cue, including memory and reminder blocks",
        "controls_input_streams_exact_to_retained": controls_exact,
        "pairs_with_exact_noise_shocks_delays": pair_integrity,
        "all_split_steps_unchanged": bool(pairs.same_split_steps.all()),
        "cohorts": cohorts,
        "global_maximum_absolute_differences": {
            field: float(pairs[field].max()) for field in pairs
            if field.endswith("max_abs_difference") or field == "posterior_L1_max_difference"},
        "manipulation": "Previously unpresented cached CS-minus cue, using original normalization",
        "reference_checkpoint_hashes_unchanged": True,
        "obs_decoder_type": "cause_specific", "trained_from_scratch": True,
        "figure_paths": [str(figure_root / (name + extension)) for name in ("behavior", "structure")
                         for extension in (".png", ".svg")],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(pd.DataFrame(table).to_string(index=False))
    print("\nGlobal maximum absolute differences:")
    print(json.dumps(summary["global_maximum_absolute_differences"], indent=2))
    print("All split steps unchanged:", summary["all_split_steps_unchanged"])
    print("Controls with original input streams:", controls_exact, "; exact paired streams:", pair_integrity)


if __name__ == "__main__":
    main()
