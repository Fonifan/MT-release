"""Generate the primary reference and ablation figures for Results.

The reference figures summarize seeds 24--29. Curves are trial-wise arithmetic
means and bands are sample standard deviations across seeds. No temporal
smoothing is applied to the freezing-proxy figures. Controller figures use a
phase-local centered rolling mean only for sampled binary actions; actor
probabilities remain unsmoothed. Shock schedules are shown either as observed
rates in the reference figures or as background shading in ablation figures.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
MT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ROOT = (
    MT_ROOT / "runs/ablations/final_mechanistic_v1/conditions/reference"
)
DEFAULT_CONDITION_ROOT = DEFAULT_RUN_ROOT.parent
DEFAULT_PAIR_RESULTS = DEFAULT_CONDITION_ROOT.parent / "pair_results.csv"

ABRUPT = "#C43C4A"
LINEAR = "#4F8F3D"
SPLIT = "#E69F00"
SHOCK_SHADE = "#E69F00"
GRID = "#D6DCE5"
TEXT = "#263342"
MUTED = "#687386"

CONTROLLER_STYLES = {
    "reference": ("Reference", "#0072B2", "-"),
    "counterfactual_credit": (
        "Counterfactual credit",
        "#D55E00",
        (0, (6, 3)),
    ),
    "counterfactual_credit_fixed_entropy": (
        "Counterfactual + fixed entropy",
        "#CC79A7",
        (0, (5, 2, 1.5, 2)),
    ),
    "freezing_proxy_actor_input": (
        "Freezing-proxy actor input",
        "#009E73",
        (0, (1.5, 2)),
    ),
}

MODEL_ABLATION_STYLES = {
    "reference": ("Reference", "#0072B2"),
    "transformer_encoder": ("Transformer", "#009E73"),
    "stick_breaking_prior": ("Stick-breaking", "#E69F00"),
    "single_cause": ("Single cause", "#D55E00"),
    "no_prior_kl": ("No KL", "#CC79A7"),
    "no_declared_delay_decay": ("No delay decay", "#687386"),
}

REFERENCE_METRIC_STYLES = {
    "action_prob_avoid": ("Actor avoidance probability", "#0072B2", "-"),
    "avoid": ("Sampled avoidance (rolling mean)", "#CC79A7", (0, (6, 3))),
    "shock": ("Observed shock rate (rolling mean)", "#E69F00", (0, (1.5, 2))),
}

MODEL_TRAJECTORY_CONDITIONS = {
    "transformer_encoder": "Transformer",
    "stick_breaking_prior": "Stick-breaking prior",
    "single_cause": "Single cause",
    "no_declared_delay_decay": "No delay decay",
}

MODEL_TRAINING_TRAJECTORY_CONDITIONS = {
    condition: label
    for condition, label in MODEL_TRAJECTORY_CONDITIONS.items()
    if condition != "no_declared_delay_decay"
}

MODEL_PAIR_STYLES = {
    ("reference", "abrupt"): ("Reference, abrupt", "#4A5568", "-"),
    ("reference", "linear"): (
        "Reference, linear",
        "#9AA3AD",
        (0, (6, 3)),
    ),
    ("ablation", "abrupt"): ("Ablation, abrupt", ABRUPT, "-"),
    ("ablation", "linear"): (
        "Ablation, linear",
        LINEAR,
        (0, (6, 3)),
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=DEFAULT_RUN_ROOT,
        help="reference-condition directory containing the seed directories",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MT_ROOT / "outputs/figures",
        help="directory for generated SVG and PNG files",
    )
    parser.add_argument(
        "--condition-root",
        type=Path,
        default=DEFAULT_CONDITION_ROOT,
        help="directory containing the mechanistic-ablation condition runs",
    )
    parser.add_argument(
        "--pair-results",
        type=Path,
        default=DEFAULT_PAIR_RESULTS,
        help="pair-level summary CSV for the model-ablation effect plot",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(range(24, 30)),
        help="seed identifiers to aggregate",
    )
    return parser.parse_args()


def read_runs(
    run_root: Path,
    seeds: list[int],
    schedule: str,
    relative_path: str,
    columns: list[str],
) -> list[pd.DataFrame]:
    frames = []
    for seed in seeds:
        path = (
            run_root
            / f"seed{seed}"
            / f"seed{seed}_{schedule}"
            / relative_path
        )
        if not path.is_file():
            raise FileNotFoundError(f"required trajectory is missing: {path}")
        frames.append(pd.read_csv(path, usecols=columns))
    return frames


def mean_sd(arrays: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    lengths = {len(array) for array in arrays}
    if len(lengths) != 1:
        raise ValueError(f"trajectory lengths do not match: {sorted(lengths)}")
    values = np.stack(arrays)
    return values.mean(axis=0), (values.std(axis=0, ddof=1) if len(values)>1 else np.full(values.shape[1],np.nan))


def phasewise_centered_rolling_mean(
    frame: pd.DataFrame,
    column: str,
    window: int,
) -> np.ndarray:
    """Smooth one column without carrying observations across phase boundaries."""
    smoothed = np.empty(len(frame), dtype=float)
    for _, indices in frame.groupby("phase", sort=False).groups.items():
        positions = np.asarray(indices, dtype=int)
        values = frame.loc[indices, column].astype(float)
        smoothed[positions] = values.rolling(
            window=window,
            center=True,
            min_periods=1,
        ).mean()
    return smoothed


def style_axis(
    ax: plt.Axes,
    ylim: tuple[float, float] = (-0.02, 1.02),
    yticks: tuple[float, ...] = (0.0, 0.5, 1.0),
) -> None:
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=TEXT, labelsize=8, length=0)


def save_figure(fig: plt.Figure, output_dir: Path, name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / name
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", transparent=True)
    fig.savefig(
        stem.with_suffix(".png"),
        bbox_inches="tight",
        dpi=240,
        facecolor="white",
    )
    plt.close(fig)


def phase_boundary(frame: pd.DataFrame) -> float:
    phases = frame["phase"].to_numpy()
    changes = np.flatnonzero(phases[1:] != phases[:-1])
    if len(changes) != 1:
        raise ValueError(f"expected one training-phase boundary, found {len(changes)}")
    trials = frame["t"].to_numpy(dtype=float) + 1.0
    return float(trials[changes[0]] + 0.5)


def split_trial(frame: pd.DataFrame) -> float:
    split_flags = frame["split_now"].astype(str).str.lower().eq("true").to_numpy()
    after_initial_activation = frame["t"].to_numpy(dtype=float) > 0
    indices = np.flatnonzero(split_flags & after_initial_activation)
    if len(indices) != 1:
        raise ValueError(f"expected one abrupt second-cause split, found {len(indices)}")
    return float(frame["t"].iloc[indices[0]] + 1)


def make_training_figure(
    run_root: Path,
    seeds: list[int],
    output_dir: Path,
) -> None:
    columns = ["freezing", "t", "phase", "split_now"]
    by_schedule = {
        schedule: read_runs(
            run_root,
            seeds,
            schedule,
            "train_e0.csv",
            columns,
        )
        for schedule in ("abrupt", "linear")
    }

    boundary = phase_boundary(by_schedule["abrupt"][0])
    if any(phase_boundary(frame) != boundary for frames in by_schedule.values() for frame in frames):
        raise ValueError("training-phase boundaries differ across runs")

    abrupt_split = split_trial(by_schedule["abrupt"][0])
    if any(split_trial(frame) != abrupt_split for frame in by_schedule["abrupt"]):
        raise ValueError("abrupt second-cause split trial differs across seeds")

    fig, ax_freezing = plt.subplots(figsize=(8.3, 4.25))

    for schedule, color, linestyle in (
        ("abrupt", ABRUPT, "-"),
        ("linear", LINEAR, (0, (6, 3))),
    ):
        frames = by_schedule[schedule]
        mean, sd = mean_sd(
            [frame["freezing"].to_numpy(dtype=float) for frame in frames]
        )
        trial = frames[0]["t"].to_numpy(dtype=float) + 1.0

        ax_freezing.fill_between(
            trial,
            mean - sd,
            mean + sd,
            color=color,
            alpha=0.16,
            linewidth=0,
        )
        ax_freezing.plot(
            trial,
            mean,
            color=color,
            linestyle=linestyle,
            linewidth=2.15,
        )
    ax_freezing.axvline(
        boundary,
        color=MUTED,
        linewidth=1.0,
        linestyle=(0, (3, 3)),
        zorder=1,
    )
    ax_freezing.plot(
        [abrupt_split],
        [0.0],
        transform=ax_freezing.get_xaxis_transform(),
        color=SPLIT,
        marker="o",
        markersize=4.5,
        linestyle="none",
        clip_on=False,
        zorder=5,
    )
    ax_freezing.text(
        abrupt_split + 5,
        -0.17,
        "Second cause introduced\n(trial 156)",
        transform=ax_freezing.get_xaxis_transform(),
        color=SPLIT,
        fontsize=8,
        ha="left",
        va="top",
        clip_on=False,
    )

    style_axis(
        ax_freezing,
        ylim=(-0.02, 1.02),
        yticks=tuple(np.arange(0.0, 1.01, 0.2)),
    )
    ax_freezing.set_ylabel(
        "Freezing proxy (probability)",
        color=TEXT,
        fontsize=9,
    )
    ax_freezing.set_xlabel("Training trial", color=TEXT, fontsize=9, labelpad=7)
    ax_freezing.set_xlim(1, len(by_schedule["abrupt"][0]))
    ax_freezing.set_xticks([1, 150, 300, 450, 600, 750, 900, 1000])

    phase_labels = blended_transform_factory(
        ax_freezing.transData,
        ax_freezing.transAxes,
    )
    ax_freezing.text(
        boundary / 2,
        1.04,
        "Acquisition (trials 1–150)",
        transform=phase_labels,
        ha="center",
        color=TEXT,
        fontsize=9,
    )
    ax_freezing.text(
        boundary + (len(by_schedule["abrupt"][0]) - boundary) / 2,
        1.04,
        "Extinction (trials 151–1000)",
        transform=phase_labels,
        ha="center",
        color=TEXT,
        fontsize=9,
    )

    handles = [
        Line2D([0], [0], color=ABRUPT, linewidth=2.15, label="Abrupt extinction"),
        Line2D(
            [0],
            [0],
            color=LINEAR,
            linewidth=2.15,
            linestyle=(0, (6, 3)),
            label="Linear extinction",
        ),
        Patch(
            facecolor=MUTED,
            alpha=0.18,
            edgecolor="none",
            label=(f"Mean ± sample SD ($n={len(seeds)}$)" if len(seeds)>1 else "Single-seed trajectory"),
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.23, top=0.82)
    save_figure(fig, output_dir, "extinction_dynamics")


def make_continuation_figure(
    run_root: Path,
    seeds: list[int],
    output_dir: Path,
) -> None:
    protocols = (
        (
            "sr",
            "Spontaneous recovery",
            ((40.5, "Long delay"),),
            (),
            (1, 20, 40, 60, 80, 100),
        ),
        (
            "reinstatement",
            "Reinstatement",
            ((15.5, "Short delay"),),
            ((0.5, 15.5),),
            (1, 15, 30, 45, 60, 75),
        ),
        (
            "rapid_reacq",
            "Rapid reacquisition",
            ((1.0, "Long delay before trial 1"),),
            ((0.5, 50.5),),
            (1, 10, 20, 30, 40, 50),
        ),
    )
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.75), sharey=True)

    for ax, (protocol, title, delays, shocks, ticks) in zip(axes, protocols):
        trajectory_length = None
        for schedule, color, linestyle in (
            ("abrupt", ABRUPT, "-"),
            ("linear", LINEAR, (0, (6, 3))),
        ):
            frames = read_runs(
                run_root,
                seeds,
                schedule,
                f"branch/{protocol}/test.csv",
                ["freezing"],
            )
            mean, sd = mean_sd(
                [frame["freezing"].to_numpy(dtype=float) for frame in frames]
            )
            trial = np.arange(1, len(mean) + 1, dtype=float)
            trajectory_length = len(mean)
            ax.fill_between(
                trial,
                mean - sd,
                mean + sd,
                color=color,
                alpha=0.16,
                linewidth=0,
            )
            ax.plot(
                trial,
                mean,
                color=color,
                linestyle=linestyle,
                linewidth=2.1,
            )

        if trajectory_length is None:
            raise RuntimeError(f"no trajectories loaded for {protocol}")
        style_axis(
            ax,
            ylim=(-0.02, 1.02),
            yticks=tuple(np.arange(0.0, 1.01, 0.2)),
        )
        xmin, xmax = 0.5, trajectory_length + 0.5
        ax.set_xlim(xmin, xmax)
        ax.set_xticks(ticks)
        ax.set_xlabel("Continuation trial", color=TEXT, fontsize=9, labelpad=6)
        ax.set_title(title, fontsize=10.5, color=TEXT, pad=27)

        for start, end in shocks:
            ax.axvspan(
                start,
                end,
                facecolor=SHOCK_SHADE,
                alpha=0.07,
                edgecolor="none",
                zorder=0,
            )
        for boundary, label in delays:
            ax.axvline(
                boundary,
                color=MUTED,
                linewidth=1.0,
                linestyle=(0, (3, 3)),
                zorder=1,
            )
            ax.text(
                boundary,
                1.035,
                label,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=MUTED,
                clip_on=False,
            )

    axes[0].set_ylabel("Freezing proxy (probability)", color=TEXT, fontsize=9)
    handles = [
        Line2D([0], [0], color=ABRUPT, linewidth=2.1, label="Abrupt extinction"),
        Line2D(
            [0],
            [0],
            color=LINEAR,
            linewidth=2.1,
            linestyle=(0, (6, 3)),
            label="Linear extinction",
        ),
        Patch(
            facecolor=MUTED,
            alpha=0.18,
            edgecolor="none",
            label=(f"Mean ± sample SD ($n={len(seeds)}$)" if len(seeds)>1 else "Single-seed trajectory"),
        ),
        Patch(
            facecolor=SHOCK_SHADE,
            alpha=0.18,
            edgecolor="none",
            label="Shock scheduled",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.18, top=0.72, wspace=0.18)
    save_figure(fig, output_dir, "continuation_trajectories")


def make_controller_figure(
    condition_root: Path,
    seeds: list[int],
    output_dir: Path,
    rolling_window: int = 25,
) -> None:
    columns = ["t", "phase", "avoid", "action_prob_avoid"]
    runs = {
        (condition, schedule): read_runs(
            condition_root / condition,
            seeds,
            schedule,
            "train_e0.csv",
            columns,
        )
        for condition in CONTROLLER_STYLES
        for schedule in ("abrupt", "linear")
    }

    boundaries = {
        phase_boundary(frame)
        for frames in runs.values()
        for frame in frames
    }
    if len(boundaries) != 1:
        raise ValueError(f"controller phase boundaries differ: {sorted(boundaries)}")
    boundary = boundaries.pop()

    lengths = {
        len(frame)
        for frames in runs.values()
        for frame in frames
    }
    if len(lengths) != 1:
        raise ValueError(f"controller trajectory lengths differ: {sorted(lengths)}")
    trajectory_length = lengths.pop()

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(8.3, 6.6),
        sharex=True,
        sharey=True,
    )

    for column_index, schedule in enumerate(("abrupt", "linear")):
        for row_index, metric in enumerate(("avoid", "action_prob_avoid")):
            ax = axes[row_index, column_index]
            for condition, (_, color, linestyle) in CONTROLLER_STYLES.items():
                frames = runs[(condition, schedule)]
                if metric == "avoid":
                    arrays = [
                        phasewise_centered_rolling_mean(
                            frame,
                            "avoid",
                            rolling_window,
                        )
                        for frame in frames
                    ]
                else:
                    arrays = [
                        frame["action_prob_avoid"].to_numpy(dtype=float)
                        for frame in frames
                    ]

                mean, sd = mean_sd(arrays)
                trial = frames[0]["t"].to_numpy(dtype=float) + 1.0
                ax.fill_between(
                    trial,
                    np.clip(mean - sd, 0.0, 1.0),
                    np.clip(mean + sd, 0.0, 1.0),
                    color=color,
                    alpha=0.09,
                    linewidth=0,
                )
                ax.plot(
                    trial,
                    mean,
                    color=color,
                    linestyle=linestyle,
                    linewidth=1.65,
                )

            ax.axvline(
                boundary,
                color=MUTED,
                linewidth=1.0,
                linestyle=(0, (3, 3)),
                zorder=1,
            )
            style_axis(
                ax,
                ylim=(-0.02, 1.02),
                yticks=tuple(np.arange(0.0, 1.01, 0.2)),
            )
            ax.set_xlim(1, trajectory_length)
            ax.set_xticks([1, 150, 300, 500, 700, 1000])

        axes[0, column_index].set_title(
            f"{'Abrupt' if schedule == 'abrupt' else 'Linear'} extinction",
            fontsize=10.5,
            color=TEXT,
            pad=8,
        )
        axes[1, column_index].set_xlabel(
            "Training trial",
            color=TEXT,
            fontsize=9,
            labelpad=6,
        )

    axes[0, 0].set_ylabel(
        f"Sampled avoidance\n({rolling_window}-trial rolling mean)",
        color=TEXT,
        fontsize=9,
    )
    axes[1, 0].set_ylabel(
        "Actor avoidance probability",
        color=TEXT,
        fontsize=9,
    )

    for label, ax in zip(("a", "b", "c", "d"), axes.flat):
        ax.text(
            0.015,
            0.955,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            color=TEXT,
            fontsize=9,
            fontweight="bold",
        )

    handles = [
        Line2D(
            [0],
            [0],
            color=color,
            linewidth=1.8,
            linestyle=linestyle,
            label=label,
        )
        for label, color, linestyle in CONTROLLER_STYLES.values()
    ]
    handles.append(
        Patch(
            facecolor=MUTED,
            alpha=0.14,
            edgecolor="none",
            label=(f"Mean ± sample SD ($n={len(seeds)}$)" if len(seeds)>1 else "Single-seed trajectory"),
        )
    )
    # Matplotlib fills multi-row legends column-first. Reorder the handles so
    # the first visual row contains the three controller-credit conditions.
    handles = [handles[index] for index in (0, 3, 1, 4, 2)]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        fontsize=8.3,
        handlelength=3.0,
        columnspacing=1.35,
    )
    fig.subplots_adjust(
        left=0.115,
        right=0.99,
        bottom=0.09,
        top=0.84,
        hspace=0.13,
        wspace=0.13,
    )
    save_figure(fig, output_dir, "controller_dynamics")


def make_controller_continuation_figure(
    condition_root: Path,
    seeds: list[int],
    output_dir: Path,
    rolling_window: int = 5,
) -> None:
    protocols = (
        (
            "sr",
            "Spontaneous recovery",
            ((40.5, "Long delay"),),
            (),
            (1, 20, 40, 60, 80, 100),
        ),
        (
            "reinstatement",
            "Reinstatement",
            ((15.5, "Short delay"),),
            ((0.5, 15.5),),
            (1, 15, 30, 45, 60, 75),
        ),
        (
            "rapid_reacq",
            "Rapid reacquisition",
            ((1.0, "Long delay before trial 1"),),
            ((0.5, 50.5),),
            (1, 10, 20, 30, 40, 50),
        ),
    )
    row_specs = (
        ("abrupt", "avoid"),
        ("abrupt", "action_prob_avoid"),
        ("linear", "avoid"),
        ("linear", "action_prob_avoid"),
    )
    fig, axes = plt.subplots(4, 3, figsize=(10.8, 8.7), sharey=True)

    for row_index, (schedule, metric) in enumerate(row_specs):
        for column_index, (protocol, title, delays, shocks, ticks) in enumerate(
            protocols
        ):
            ax = axes[row_index, column_index]
            trajectory_length = None
            for condition, (_, color, linestyle) in CONTROLLER_STYLES.items():
                frames = read_runs(
                    condition_root / condition,
                    seeds,
                    schedule,
                    f"branch/{protocol}/test.csv",
                    ["phase", "avoid", "action_prob_avoid"],
                )
                if metric == "avoid":
                    arrays = [
                        phasewise_centered_rolling_mean(
                            frame,
                            "avoid",
                            rolling_window,
                        )
                        for frame in frames
                    ]
                else:
                    arrays = [
                        frame["action_prob_avoid"].to_numpy(dtype=float)
                        for frame in frames
                    ]
                mean, sd = mean_sd(arrays)
                trial = np.arange(1, len(mean) + 1, dtype=float)
                trajectory_length = len(mean)
                ax.fill_between(
                    trial,
                    np.clip(mean - sd, 0.0, 1.0),
                    np.clip(mean + sd, 0.0, 1.0),
                    color=color,
                    alpha=0.075,
                    linewidth=0,
                )
                ax.plot(
                    trial,
                    mean,
                    color=color,
                    linestyle=linestyle,
                    linewidth=1.55,
                )

            if trajectory_length is None:
                raise RuntimeError(
                    f"no controller trajectories loaded for {schedule}/{protocol}"
                )
            for start, end in shocks:
                ax.axvspan(
                    start,
                    end,
                    facecolor=SHOCK_SHADE,
                    alpha=0.055,
                    edgecolor="none",
                    zorder=0,
                )
            for boundary, label in delays:
                ax.axvline(
                    boundary,
                    color=MUTED,
                    linewidth=1.0,
                    linestyle=(0, (3, 3)),
                    zorder=1,
                )
                if row_index == 0:
                    ax.text(
                        boundary,
                        1.035,
                        label,
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        va="bottom",
                        fontsize=7.2,
                        color=MUTED,
                        clip_on=False,
                    )

            style_axis(
                ax,
                ylim=(-0.02, 1.02),
                yticks=tuple(np.arange(0.0, 1.01, 0.2)),
            )
            ax.set_xlim(0.5, trajectory_length + 0.5)
            ax.set_xticks(ticks)
            if row_index == 0:
                ax.set_title(title, fontsize=10.5, color=TEXT, pad=25)
            if row_index == len(row_specs) - 1:
                ax.set_xlabel(
                    "Continuation trial",
                    color=TEXT,
                    fontsize=9,
                    labelpad=6,
                )

    axes[0, 0].set_ylabel(
        f"Abrupt extinction\nSampled avoidance\n({rolling_window}-trial rolling mean)",
        color=TEXT,
        fontsize=8.5,
    )
    axes[1, 0].set_ylabel(
        "Abrupt extinction\nActor avoidance probability",
        color=TEXT,
        fontsize=8.5,
    )
    axes[2, 0].set_ylabel(
        f"Linear extinction\nSampled avoidance\n({rolling_window}-trial rolling mean)",
        color=TEXT,
        fontsize=8.5,
    )
    axes[3, 0].set_ylabel(
        "Linear extinction\nActor avoidance probability",
        color=TEXT,
        fontsize=8.5,
    )

    for label, ax in zip("abcdefghijkl", axes.flat):
        ax.text(
            0.025,
            0.95,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            color=TEXT,
            fontsize=8.5,
            fontweight="bold",
        )

    handles = [
        Line2D(
            [0],
            [0],
            color=color,
            linewidth=1.8,
            linestyle=linestyle,
            label=label,
        )
        for label, color, linestyle in CONTROLLER_STYLES.values()
    ]
    handles.extend(
        [
            Patch(
                facecolor=MUTED,
                alpha=0.14,
                edgecolor="none",
                label=(f"Mean ± sample SD ($n={len(seeds)}$)" if len(seeds)>1 else "Single-seed trajectory"),
            ),
            Patch(
                facecolor=SHOCK_SHADE,
                alpha=0.18,
                edgecolor="none",
                label="Shock scheduled",
            ),
        ]
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.003),
        ncol=3,
        frameon=False,
        fontsize=8.3,
        handlelength=3.0,
        columnspacing=1.3,
    )
    fig.subplots_adjust(
        left=0.12,
        right=0.99,
        bottom=0.07,
        top=0.84,
        hspace=0.16,
        wspace=0.17,
    )
    save_figure(fig, output_dir, "controller_continuations")


def reference_metric_handles(seeds: list[int]) -> list:
    handles = [
        Line2D(
            [0],
            [0],
            color=color,
            linewidth=1.9,
            linestyle=linestyle,
            label=label,
        )
        for label, color, linestyle in REFERENCE_METRIC_STYLES.values()
    ]
    handles.append(
        Patch(
            facecolor=MUTED,
            alpha=0.16,
            edgecolor="none",
            label=(f"Mean ± sample SD ($n={len(seeds)}$)" if len(seeds)>1 else "Single-seed trajectory"),
        )
    )
    return handles


def make_reference_controller_training_figure(
    run_root: Path,
    seeds: list[int],
    output_dir: Path,
    rolling_window: int = 25,
) -> None:
    columns = ["t", "phase", "avoid", "action_prob_avoid", "shock"]
    runs = {
        schedule: read_runs(
            run_root,
            seeds,
            schedule,
            "train_e0.csv",
            columns,
        )
        for schedule in ("abrupt", "linear")
    }
    boundaries = {
        phase_boundary(frame)
        for frames in runs.values()
        for frame in frames
    }
    if len(boundaries) != 1:
        raise ValueError(f"reference controller boundaries differ: {boundaries}")
    boundary = boundaries.pop()
    lengths = {len(frame) for frames in runs.values() for frame in frames}
    if len(lengths) != 1:
        raise ValueError(f"reference controller lengths differ: {lengths}")
    trajectory_length = lengths.pop()

    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.8), sharex=True, sharey=True)
    for ax, schedule in zip(axes, ("abrupt", "linear")):
        frames = runs[schedule]
        for metric, (_, color, linestyle) in REFERENCE_METRIC_STYLES.items():
            if metric in ("avoid", "shock"):
                arrays = [
                    phasewise_centered_rolling_mean(frame, metric, rolling_window)
                    for frame in frames
                ]
            else:
                arrays = [frame[metric].to_numpy(dtype=float) for frame in frames]
            mean, sd = mean_sd(arrays)
            trial = frames[0]["t"].to_numpy(dtype=float) + 1.0
            ax.fill_between(
                trial,
                np.clip(mean - sd, 0.0, 1.0),
                np.clip(mean + sd, 0.0, 1.0),
                color=color,
                alpha=0.11,
                linewidth=0,
            )
            ax.plot(
                trial,
                mean,
                color=color,
                linestyle=linestyle,
                linewidth=1.85,
            )
        ax.axvline(
            boundary,
            color=MUTED,
            linewidth=1.0,
            linestyle=(0, (3, 3)),
            zorder=1,
        )
        style_axis(
            ax,
            ylim=(-0.02, 1.02),
            yticks=tuple(np.arange(0.0, 1.01, 0.2)),
        )
        ax.set_xlim(1, trajectory_length)
        ax.set_xticks([1, 150, 300, 500, 700, 1000])
        ax.set_xlabel("Training trial", color=TEXT, fontsize=9, labelpad=7)
        ax.set_title(
            f"{'Abrupt' if schedule == 'abrupt' else 'Linear'} extinction",
            fontsize=10.5,
            color=TEXT,
            pad=8,
        )

    axes[0].set_ylabel("Rate or probability", color=TEXT, fontsize=9)
    for label, ax in zip(("a", "b"), axes):
        ax.text(
            0.012,
            0.95,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            color=TEXT,
            fontsize=9,
            fontweight="bold",
        )
    fig.legend(
        handles=reference_metric_handles(seeds),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=2,
        frameon=False,
        fontsize=8.3,
        handlelength=3.0,
    )
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.16, top=0.76, wspace=0.13)
    save_figure(fig, output_dir, "reference_controller_training")


def make_reference_controller_continuation_figure(
    run_root: Path,
    seeds: list[int],
    output_dir: Path,
    rolling_window: int = 5,
) -> None:
    protocols = (
        (
            "sr",
            "Spontaneous recovery",
            ((40.5, "Long delay"),),
            (),
            (1, 20, 40, 60, 80, 100),
        ),
        (
            "reinstatement",
            "Reinstatement",
            ((15.5, "Short delay"),),
            ((0.5, 15.5),),
            (1, 15, 30, 45, 60, 75),
        ),
        (
            "rapid_reacq",
            "Rapid reacquisition",
            ((1.0, "Long delay before trial 1"),),
            ((0.5, 50.5),),
            (1, 10, 20, 30, 40, 50),
        ),
    )
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 5.4), sharey=True)

    for row_index, schedule in enumerate(("abrupt", "linear")):
        for column_index, (protocol, title, delays, shocks, ticks) in enumerate(protocols):
            ax = axes[row_index, column_index]
            trajectory_length = None
            frames = read_runs(
                run_root,
                seeds,
                schedule,
                f"branch/{protocol}/test.csv",
                ["phase", "avoid", "action_prob_avoid", "shock"],
            )
            for metric, (_, color, linestyle) in REFERENCE_METRIC_STYLES.items():
                if metric in ("avoid", "shock"):
                    arrays = [
                        phasewise_centered_rolling_mean(
                            frame,
                            metric,
                            rolling_window,
                        )
                        for frame in frames
                    ]
                else:
                    arrays = [frame[metric].to_numpy(dtype=float) for frame in frames]
                mean, sd = mean_sd(arrays)
                trial = np.arange(1, len(mean) + 1, dtype=float)
                trajectory_length = len(mean)
                ax.fill_between(
                    trial,
                    np.clip(mean - sd, 0.0, 1.0),
                    np.clip(mean + sd, 0.0, 1.0),
                    color=color,
                    alpha=0.11,
                    linewidth=0,
                )
                ax.plot(
                    trial,
                    mean,
                    color=color,
                    linestyle=linestyle,
                    linewidth=1.8,
                )

            if trajectory_length is None:
                raise RuntimeError(f"no controller trajectories loaded for {protocol}")
            style_axis(
                ax,
                ylim=(-0.02, 1.02),
                yticks=tuple(np.arange(0.0, 1.01, 0.2)),
            )
            ax.set_xlim(0.5, trajectory_length + 0.5)
            ax.set_xticks(ticks)
            if row_index == 1:
                ax.set_xlabel("Continuation trial", color=TEXT, fontsize=9, labelpad=6)
            for boundary, label in delays:
                ax.axvline(
                    boundary,
                    color=MUTED,
                    linewidth=1.0,
                    linestyle=(0, (3, 3)),
                    zorder=1,
                )
                if row_index == 0:
                    ax.text(
                        boundary,
                        1.035,
                        label,
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                        color=MUTED,
                        clip_on=False,
                    )

            if row_index == 0:
                ax.set_title(title, fontsize=10.5, color=TEXT, pad=27)

    axes[0, 0].set_ylabel("Abrupt extinction\nRate or probability", color=TEXT, fontsize=9)
    axes[1, 0].set_ylabel("Linear extinction\nRate or probability", color=TEXT, fontsize=9)
    for label, ax in zip(("a", "b", "c", "d", "e", "f"), axes.flat):
        ax.text(
            0.025,
            0.95,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            color=TEXT,
            fontsize=9,
            fontweight="bold",
        )
    fig.legend(
        handles=reference_metric_handles(seeds),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        frameon=False,
        fontsize=8.3,
        handlelength=3.0,
    )
    fig.subplots_adjust(
        left=0.085,
        right=0.99,
        bottom=0.11,
        top=0.76,
        hspace=0.13,
        wspace=0.17,
    )
    save_figure(fig, output_dir, "reference_controller_continuations")


def model_pair_handles(seeds: list[int]) -> list:
    handles = [
        Line2D(
            [0],
            [0],
            color=color,
            linewidth=1.9,
            linestyle=linestyle,
            label=label,
        )
        for label, color, linestyle in MODEL_PAIR_STYLES.values()
    ]
    handles.append(
        Patch(
            facecolor=MUTED,
            alpha=0.16,
            edgecolor="none",
            label=(f"Mean ± sample SD ($n={len(seeds)}$)" if len(seeds)>1 else "Single-seed trajectory"),
        )
    )
    return handles


def plot_model_pair(
    ax: plt.Axes,
    reference_frames: dict[str, list[pd.DataFrame]],
    ablation_frames: dict[str, list[pd.DataFrame]],
    x_values: np.ndarray,
) -> None:
    for condition_kind, frames_by_schedule in (
        ("reference", reference_frames),
        ("ablation", ablation_frames),
    ):
        for schedule in ("abrupt", "linear"):
            _, color, linestyle = MODEL_PAIR_STYLES[(condition_kind, schedule)]
            mean, sd = mean_sd(
                [
                    frame["freezing"].to_numpy(dtype=float)
                    for frame in frames_by_schedule[schedule]
                ]
            )
            ax.fill_between(
                x_values,
                np.clip(mean - sd, 0.0, 1.0),
                np.clip(mean + sd, 0.0, 1.0),
                color=color,
                alpha=0.09 if condition_kind == "reference" else 0.13,
                linewidth=0,
            )
            ax.plot(
                x_values,
                mean,
                color=color,
                linestyle=linestyle,
                linewidth=1.55 if condition_kind == "reference" else 1.9,
                alpha=0.85 if condition_kind == "reference" else 1.0,
            )


def make_model_ablation_training_figure(
    condition_root: Path,
    seeds: list[int],
    output_dir: Path,
) -> None:
    columns = ["t", "phase", "freezing"]
    reference = {
        schedule: read_runs(
            condition_root / "reference",
            seeds,
            schedule,
            "train_e0.csv",
            columns,
        )
        for schedule in ("abrupt", "linear")
    }
    boundary = phase_boundary(reference["abrupt"][0])
    trajectory_length = len(reference["abrupt"][0])
    x_values = reference["abrupt"][0]["t"].to_numpy(dtype=float) + 1.0

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.8), sharex=True, sharey=True)
    for ax, (condition, title) in zip(
        axes,
        MODEL_TRAINING_TRAJECTORY_CONDITIONS.items(),
    ):
        ablation = {
            schedule: read_runs(
                condition_root / condition,
                seeds,
                schedule,
                "train_e0.csv",
                columns,
            )
            for schedule in ("abrupt", "linear")
        }
        lengths = {
            len(frame)
            for frames in (*reference.values(), *ablation.values())
            for frame in frames
        }
        if lengths != {trajectory_length}:
            raise ValueError(f"training lengths differ for {condition}: {lengths}")
        plot_model_pair(ax, reference, ablation, x_values)
        ax.axvline(
            boundary,
            color=MUTED,
            linewidth=1.0,
            linestyle=(0, (3, 3)),
            zorder=1,
        )
        style_axis(
            ax,
            ylim=(-0.02, 1.02),
            yticks=tuple(np.arange(0.0, 1.01, 0.2)),
        )
        ax.set_xlim(1, trajectory_length)
        ax.set_xticks([1, 150, 300, 500, 700, 1000])
        ax.set_title(title, fontsize=10.5, color=TEXT, pad=8)

    for ax in axes:
        ax.set_xlabel("Training trial", color=TEXT, fontsize=9, labelpad=6)
    axes[0].set_ylabel("Freezing proxy", color=TEXT, fontsize=9)
    for label, ax in zip(("a", "b", "c"), axes):
        ax.text(
            0.015,
            0.95,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            color=TEXT,
            fontsize=9,
            fontweight="bold",
        )
    fig.legend(
        handles=model_pair_handles(seeds),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        fontsize=8.3,
        handlelength=3.0,
        columnspacing=1.3,
    )
    fig.subplots_adjust(
        left=0.10,
        right=0.99,
        bottom=0.15,
        top=0.75,
        wspace=0.15,
    )
    save_figure(fig, output_dir, "generative_ablation_training_trajectories")


def make_model_ablation_continuation_figure(
    condition_root: Path,
    seeds: list[int],
    output_dir: Path,
) -> None:
    protocols = (
        (
            "sr",
            "Spontaneous recovery",
            ((40.5, "Long delay"),),
            (),
            (1, 20, 40, 60, 80, 100),
        ),
        (
            "reinstatement",
            "Reinstatement",
            ((15.5, "Short delay"),),
            ((0.5, 15.5),),
            (1, 15, 30, 45, 60, 75),
        ),
        (
            "rapid_reacq",
            "Rapid reacquisition",
            ((1.0, "Long delay before trial 1"),),
            ((0.5, 50.5),),
            (1, 10, 20, 30, 40, 50),
        ),
    )
    fig, axes = plt.subplots(4, 3, figsize=(10.8, 8.7), sharey=True)

    for row_index, (condition, row_label) in enumerate(
        MODEL_TRAJECTORY_CONDITIONS.items()
    ):
        for column_index, (protocol, title, delays, shocks, ticks) in enumerate(
            protocols
        ):
            ax = axes[row_index, column_index]
            reference = {
                schedule: read_runs(
                    condition_root / "reference",
                    seeds,
                    schedule,
                    f"branch/{protocol}/test.csv",
                    ["freezing"],
                )
                for schedule in ("abrupt", "linear")
            }
            ablation = {
                schedule: read_runs(
                    condition_root / condition,
                    seeds,
                    schedule,
                    f"branch/{protocol}/test.csv",
                    ["freezing"],
                )
                for schedule in ("abrupt", "linear")
            }
            lengths = {
                len(frame)
                for frames in (*reference.values(), *ablation.values())
                for frame in frames
            }
            if len(lengths) != 1:
                raise ValueError(
                    f"continuation lengths differ for {condition}/{protocol}: {lengths}"
                )
            trajectory_length = lengths.pop()
            x_values = np.arange(1, trajectory_length + 1, dtype=float)
            plot_model_pair(ax, reference, ablation, x_values)

            for start, end in shocks:
                ax.axvspan(
                    start,
                    end,
                    facecolor=SHOCK_SHADE,
                    alpha=0.055,
                    edgecolor="none",
                    zorder=0,
                )
            for boundary, label in delays:
                ax.axvline(
                    boundary,
                    color=MUTED,
                    linewidth=1.0,
                    linestyle=(0, (3, 3)),
                    zorder=1,
                )
                if row_index == 0:
                    ax.text(
                        boundary,
                        1.035,
                        label,
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        va="bottom",
                        fontsize=7.2,
                        color=MUTED,
                        clip_on=False,
                    )

            style_axis(
                ax,
                ylim=(-0.02, 1.02),
                yticks=tuple(np.arange(0.0, 1.01, 0.2)),
            )
            ax.set_xlim(0.5, trajectory_length + 0.5)
            ax.set_xticks(ticks)
            if row_index == 0:
                ax.set_title(title, fontsize=10.5, color=TEXT, pad=25)
            if row_index == len(MODEL_TRAJECTORY_CONDITIONS) - 1:
                ax.set_xlabel("Continuation trial", color=TEXT, fontsize=9, labelpad=6)
            if column_index == 0:
                ax.set_ylabel(f"{row_label}\nFreezing proxy", color=TEXT, fontsize=8.7)

    for label, ax in zip("abcdefghijkl", axes.flat):
        ax.text(
            0.025,
            0.95,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            color=TEXT,
            fontsize=8.5,
            fontweight="bold",
        )
    fig.legend(
        handles=model_pair_handles(seeds),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.003),
        ncol=3,
        frameon=False,
        fontsize=8.3,
        handlelength=3.0,
        columnspacing=1.3,
    )
    fig.subplots_adjust(
        left=0.10,
        right=0.99,
        bottom=0.07,
        top=0.86,
        hspace=0.16,
        wspace=0.17,
    )
    save_figure(fig, output_dir, "generative_ablation_continuation_trajectories")


def make_model_ablation_figure(
    pair_results_path: Path,
    seeds: list[int],
    output_dir: Path,
) -> None:
    if not pair_results_path.is_file():
        raise FileNotFoundError(f"pair-level summary is missing: {pair_results_path}")
    frame = pd.read_csv(pair_results_path)
    metrics = (
        ("sr_lift_abrupt_minus_linear", "Spontaneous recovery"),
        ("reinstatement_lift_abrupt_minus_linear", "Reinstatement"),
        ("reacq_onset5_abrupt_minus_linear", "Rapid reacquisition"),
    )
    selected = frame.loc[
        frame["condition"].isin(MODEL_ABLATION_STYLES)
        & frame["seed"].isin(seeds)
    ].copy()
    expected = len(MODEL_ABLATION_STYLES) * len(seeds)
    if len(selected) != expected:
        raise ValueError(
            f"expected {expected} model-ablation rows, found {len(selected)}"
        )
    counts = selected.groupby("condition")["seed"].nunique()
    if not (counts == len(seeds)).all():
        raise ValueError(f"incomplete model-ablation seed coverage: {counts.to_dict()}")

    conditions = list(MODEL_ABLATION_STYLES)
    y_positions = np.arange(len(conditions), dtype=float)
    jitter = np.linspace(-0.13, 0.13, len(seeds))
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.15), sharex=True, sharey=True)

    for ax, (metric, title) in zip(axes, metrics):
        for y, condition in zip(y_positions, conditions):
            label, color = MODEL_ABLATION_STYLES[condition]
            values = (
                selected.loc[selected["condition"].eq(condition)]
                .set_index("seed")
                .loc[seeds, metric]
                .to_numpy(dtype=float)
            )
            mean = float(values.mean())
            sd = float(values.std(ddof=1))
            ax.scatter(
                values,
                y + jitter,
                s=18,
                color=color,
                alpha=0.38,
                linewidths=0,
                zorder=2,
            )
            ax.errorbar(
                mean,
                y,
                xerr=sd,
                fmt="D",
                markersize=4.8,
                color=color,
                ecolor=color,
                elinewidth=1.5,
                capsize=2.5,
                capthick=1.2,
                zorder=3,
            )
        ax.axvline(0.0, color=MUTED, linewidth=1.0, linestyle=(0, (3, 3)), zorder=1)
        ax.grid(axis="x", color=GRID, linewidth=0.7, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=TEXT, labelsize=8, length=0)
        ax.set_xlim(-0.30, 0.62)
        ax.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6])
        ax.set_title(title, fontsize=10.5, color=TEXT, pad=8)
        ax.set_xlabel("Abrupt minus linear effect", color=TEXT, fontsize=9, labelpad=7)
        ax.invert_yaxis()

    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(
        [MODEL_ABLATION_STYLES[condition][0] for condition in conditions],
        color=TEXT,
        fontsize=8.5,
    )
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=MUTED,
            linestyle="none",
            markersize=4.5,
            alpha=0.45,
            label="Seed-pair effect",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color=TEXT,
            linestyle="-",
            linewidth=1.4,
            markersize=4.5,
            label="Mean ± sample SD",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.subplots_adjust(left=0.17, right=0.99, bottom=0.17, top=0.82, wspace=0.12)
    save_figure(fig, output_dir, "generative_ablation_effects")


def main() -> None:
    args = parse_args()
    make_training_figure(args.run_root, args.seeds, args.output_dir)
    make_continuation_figure(args.run_root, args.seeds, args.output_dir)
    make_reference_controller_training_figure(
        args.run_root,
        args.seeds,
        args.output_dir,
    )
    make_reference_controller_continuation_figure(
        args.run_root,
        args.seeds,
        args.output_dir,
    )
    make_model_ablation_training_figure(
        args.condition_root,
        args.seeds,
        args.output_dir,
    )
    make_model_ablation_continuation_figure(
        args.condition_root,
        args.seeds,
        args.output_dir,
    )
    make_controller_figure(args.condition_root, args.seeds, args.output_dir)
    make_controller_continuation_figure(
        args.condition_root,
        args.seeds,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
