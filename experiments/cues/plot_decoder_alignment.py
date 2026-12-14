#!/usr/bin/env python3
"""Compare retained cue features with cause-specific observation decoders.

Reads existing checkpoints/CSV logs only. No agent is trained or replayed.
The logged Gaussian likelihood and standard deviation recover the exact
full-vector RMS residual, up to float32 logging precision. Scalar feature
means are displayed separately from that full-vector fit measure.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
SEEDS = tuple(range(24, 30))
CAUSE_COLORS = ("#0072B2", "#D55E00", "#CC79A7", "#009E73")
PROTOCOLS = (
    ("sr", "Spontaneous recovery", 40.5),
    ("reinstatement", "Reinstatement", 15.5),
    ("rapid_reacq", "Rapid reacquisition", None),
)
STYLE_PATH = ROOT / "analysis/make_results_plots.py"
spec = importlib.util.spec_from_file_location("decoder_alignment_style", STYLE_PATH)
style = importlib.util.module_from_spec(spec)
spec.loader.exec_module(style)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def active_after(frame):
    return frame.n_active.to_numpy(int) + frame.split_now.to_numpy(bool).astype(int)


def residual(frame, k):
    """sqrt(mean_d((x_d-mu_kd)^2)), with pre-update parameters."""
    log_std = frame[f"dec_log_std_{k}"].to_numpy(float)
    log_px = frame[f"log_p_x_{k}"].to_numpy(float)
    mse = (-2 * log_px - 2 * log_std - math.log(2 * math.pi)) * np.exp(2 * log_std)
    if mse.min() < -1e-5:
        raise ValueError(f"Invalid recovered Gaussian squared residual: {mse.min()}")
    return np.sqrt(np.maximum(mse, 0))


def band(ax, trial, arrays, color, linestyle="-", label=None, probability=False):
    arrays = np.asarray(arrays, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(arrays, axis=0)
        sd = np.nanstd(arrays, axis=0, ddof=1)
    lo, hi = mean - sd, mean + sd
    if probability:
        lo, hi = np.maximum(lo, 0), np.minimum(hi, 1)
    ax.fill_between(trial, lo, hi, color=color, alpha=.09, linewidth=0)
    ax.plot(trial, mean, color=color, linestyle=linestyle, lw=1.5, label=label)


def draw_column(axes, frames, title, boundary, training=False):
    n = len(frames[0])
    trial = np.arange(1, n + 1)
    max_causes = max(int(active_after(f).max()) for f in frames)
    for ax in axes:
        style.style_axis(ax)
        ax.set_xlim(.5, n + .5)
        if boundary is not None:
            ax.axvline(boundary, color=style.MUTED, linestyle=":", lw=1)
        if training:
            ax.axvspan(.5, 150.5, color=style.SHOCK_SHADE, alpha=.05, lw=0)
        else:
            reinforced = frames[0].p_shock_env.to_numpy(float) > 0
            if reinforced.any():
                idx = np.flatnonzero(reinforced)
                ax.axvspan(idx.min() + .5, idx.max() + 1.5,
                           color=style.SHOCK_SHADE, alpha=.05, lw=0)
    band(axes[0], trial, [f.x_mean.to_numpy(float) for f in frames], style.TEXT,
         label="Observed cue feature mean")
    axes[1].axhline(.1, color=style.MUTED, ls=":", lw=1)
    axes[2].set_ylim(-.035, 1.035)
    axes[3].set_ylim(-.035, 1.035)
    for k in range(max_causes):
        color = CAUSE_COLORS[k]
        masks = [active_after(f) > k for f in frames]
        means = [np.where(mask, f[f"dec_mu_{k}"], np.nan)
                 for f, mask in zip(frames, masks)]
        errors = [np.where(mask, residual(f, k), np.nan)
                  for f, mask in zip(frames, masks)]
        sigmas = [np.where(mask, f[f"dec_obs_std_{k}"], np.nan)
                  for f, mask in zip(frames, masks)]
        shocks = [np.where(mask, f[f"p_shock_{k}"], np.nan)
                  for f, mask in zip(frames, masks)]
        band(axes[0], trial, means, color)
        band(axes[1], trial, errors, color)
        band(axes[1], trial, sigmas, color, linestyle=(0, (5, 3)))
        band(axes[2], trial, [f[f"q_z_{k}"].to_numpy(float) for f in frames],
             color, probability=True)
        band(axes[3], trial, shocks, color, probability=True)
    if not training:
        introduced = sum(int(active_after(f).max()) > int(f.n_active.iloc[0])
                         for f in frames)
        title += f"\nAdditional cause: {introduced}/6 seeds"
    axes[0].set_title(title, fontsize=11, color=style.TEXT, pad=12)
    axes[-1].set_xlabel("Training trial" if training else "Continuation trial", fontsize=9)
    for ax in axes[:3]:
        ax.tick_params(labelbottom=False)


def finish_figure(fig, axes, output, title):
    # The manuscript helper defaults to probability axes. Feature coordinates
    # can be negative and vector residuals can exceed one; fit these rows to
    # the actual plotted data and bands, using common limits within each row.
    for row in (0, 1):
        lower = min(float(ax.dataLim.ymin) for ax in axes[row])
        upper = max(float(ax.dataLim.ymax) for ax in axes[row])
        padding = max((upper-lower)*.06, .025)
        lower = lower-padding if row == 0 else 0.
        for ax in axes[row]:
            ax.set_ylim(lower, upper+padding)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    labels = (
        "Mean across\n512 feature coordinates",
        "Full-vector RMS error\n(solid); decoder std (dashed)",
        "Trial assignment\n(learning weight)",
        "Cause-specific\nshock prediction",
    )
    for i, label in enumerate(labels):
        axes[i, 0].set_ylabel(label, fontsize=9, color=style.TEXT)
    handles = [Line2D([], [], color=style.TEXT, lw=1.5, label="Observed cue mean")]
    handles += [Line2D([], [], color=color, lw=1.5, label=f"Cause {k+1}")
                for k, color in enumerate(CAUSE_COLORS[:3])]
    handles += [Line2D([], [], color=style.MUTED, ls=":", lw=1,
                       label="Feature-noise std = 0.1 (error row)")]
    fig.suptitle(title, fontsize=14, y=.985, color=style.TEXT)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.51, .956),
               ncol=5, frameon=False, fontsize=8.5)
    fig.text(.51, .016,
             "Six seeds; bands = sample SD. Decoder values precede the current update. "
             "Inactive heads are hidden; learning weights include all six seeds. Probability bands clipped to [0, 1].",
             ha="center", fontsize=8, color=style.MUTED)
    fig.subplots_adjust(left=.105, right=.985, bottom=.075, top=.875,
                        wspace=.26, hspace=.20)
    for suffix in ("png", "svg"):
        fig.savefig(output.with_suffix("." + suffix), dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "outputs/cues/alignment/figures")
    parser.add_argument("--metrics-dir", type=Path,
                        default=ROOT / "outputs/cues/alignment")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    campaign = ROOT / "runs/cues/pixel"
    controls = ROOT / "runs/cues/cause_specific"
    sys.path.insert(0, str(ROOT))
    feature_path = ROOT / "data/pixel_path/pixel_features.pt"
    endpoints = torch.load(feature_path, weights_only=False)["features"][[0, -1]].numpy()
    input_hashes = {str(feature_path): sha(feature_path), str(STYLE_PATH): sha(STYLE_PATH)}
    checkpoints, training = {}, {}
    endpoint_rows, update_rows = [], []
    max_checkpoint_error = 0.
    max_candidate_error = 0.
    candidate_checks = 0
    likelihood_checks = 0
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "svg.fonttype": "none"})

    def read_frame(path):
        nonlocal max_candidate_error, candidate_checks
        frame = pd.read_csv(path)
        input_hashes[str(path)] = sha(path)
        # Any head which has never been activated must retain N(0,I).
        for k in range(1, 8):
            unused = active_after(frame) <= k
            if unused.any():
                assert np.all(frame.loc[unused, f"dec_mu_norm_{k}"] == 0)
                assert np.all(frame.loc[unused, f"dec_obs_std_{k}"] == 1)
                recovered = residual(frame, k)[unused]
                direct = frame.loc[unused, "x_norm"].to_numpy(float) / math.sqrt(512)
                max_candidate_error = max(max_candidate_error, float(np.max(np.abs(recovered-direct))))
                candidate_checks += int(unused.sum())
        return frame

    for variant in ("fixed_cs", "pixel_change"):
        origin = controls if variant == "fixed_cs" else campaign
        for schedule in ("abrupt", "linear"):
            frames = []
            for seed in SEEDS:
                directory = origin / "training" / f"seed{seed}" / schedule
                frame = read_frame(directory / "train_e0.csv")
                frames.append(frame)
                cp_path = directory / "branch.pt"
                checkpoint = torch.load(cp_path, weights_only=False)
                assert checkpoint["cfg"].obs_pool == "mean"
                assert checkpoint["cfg"].obs_decoder_type == "cause_specific"
                input_hashes[str(cp_path)] = sha(cp_path)
                checkpoints[variant, schedule, seed] = checkpoint
                obs = checkpoint["generative"]["decoder_obs"]
                means = obs["mu"].numpy()
                sigmas = obs["log_std"].exp().numpy().reshape(-1)
                active = checkpoint["generative"]["active_causes"]
                for k in active:
                    row = dict(seed=seed, variant=variant, schedule=schedule, cause=k+1,
                               mean_coordinate=float(means[k].mean()), obs_std=float(sigmas[k]),
                               mean_vector_norm=float(np.linalg.norm(means[k])),
                               last50_learning_weight=float(frame[f"q_z_{k}"].tail(50).mean()))
                    for cue, x in zip(("cs_plus", "cs_minus"), endpoints):
                        error = float(np.sqrt(np.mean((x-means[k])**2)))
                        baseline = float(np.sqrt(np.mean(x*x)))
                        row[f"rmse_{cue}"] = error
                        row[f"initial_rmse_{cue}"] = baseline
                        row[f"error_reduction_{cue}"] = 1-error/baseline
                    endpoint_rows.append(row)
            training[variant, schedule] = frames

    for variant in ("pixel_change", "fixed_cs"):
        fig, axes = plt.subplots(4, 2, figsize=(11.5, 10), squeeze=False)
        for j, schedule in enumerate(("abrupt", "linear")):
            draw_column(axes[:, j], training[variant, schedule],
                        schedule.capitalize() + " extinction", 150.5, training=True)
        title = ("Cue change during extinction" if variant == "pixel_change"
                 else "Fixed-cue controls") + ": observation-decoder learning"
        finish_figure(fig, axes, args.output_dir / f"training_{variant}", title)

    # Every coordinate is shown: no selected feature dimensions or projection.
    # Seed 24 is a declared illustration; cohort metrics use all six seeds.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    examples = (
        ("abrupt", 0, 0, "Retained acquisition cause\nAbrupt schedule; CS+ target"),
        ("abrupt", 1, 1, "Extinction cause\nAbrupt schedule; CS− target"),
        ("linear", 0, 1, "Single cause\nLinear schedule; CS− target"),
    )
    for ax, (schedule, k, cue_index, title) in zip(axes, examples):
        decoder = checkpoints["pixel_change", schedule, 24]["generative"]["decoder_obs"]
        mu = decoder["mu"][k].numpy()
        sigma = decoder["log_std"][k].exp().item()
        x = endpoints[cue_index]
        lo = min(float(x.min()), float(mu.min()))-.15
        hi = max(float(x.max()), float(mu.max()))+.15
        xx = np.array([lo, hi])
        color = CAUSE_COLORS[k]
        ax.fill_between(xx, xx-sigma, xx+sigma, color=color, alpha=.12, lw=0)
        ax.plot(xx, xx, color=style.MUTED, ls=":", lw=1)
        ax.scatter(x, mu, s=10, color=color, alpha=.5, edgecolors="none")
        style.style_axis(ax, ylim=(lo, hi), yticks=())
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=10, pad=12, color=style.TEXT)
        ax.set_xlabel("Cue feature coordinate", fontsize=9)
        ax.text(.04, .94, f"RMS error = {np.sqrt(np.mean((x-mu)**2)):.3f}\nDecoder std = {sigma:.3f}",
                transform=ax.transAxes, va="top", fontsize=8.5, color=style.TEXT)
    axes[0].set_ylabel("Learned mean coordinate", fontsize=9)
    fig.suptitle("End-of-extinction decoder fit: all 512 feature coordinates (seed 24)",
                 fontsize=13, y=.985, color=style.TEXT)
    fig.text(.5, .025,
             "Dotted diagonal = exact mean fit. Shaded band = coordinate error within one learned decoder std; not seed uncertainty.",
             ha="center", fontsize=8, color=style.MUTED)
    fig.subplots_adjust(left=.065, right=.985, top=.83, bottom=.16, wspace=.27)
    for suffix in ("png", "svg"):
        fig.savefig(args.output_dir / f"feature_coordinates_seed24.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)

    for variant in ("pixel_change", "fixed_cs"):
        for cue in ("cs_minus", "cs_plus"):
            for schedule in ("abrupt", "linear"):
                fig, axes = plt.subplots(4, 3, figsize=(14.5, 10), squeeze=False)
                for j, (protocol, title, boundary) in enumerate(PROTOCOLS):
                    frames = []
                    for seed in SEEDS:
                        directory = campaign / "runs" / f"seed{seed}" / schedule / variant / cue / protocol
                        frame = read_frame(directory / "test.csv")
                        frames.append(frame)
                        xp = directory / "observations.npz"
                        input_hashes[str(xp)] = sha(xp)
                        with np.load(xp) as observed:
                            x = observed["observations"][0]
                        ck = checkpoints[variant, schedule, seed]
                        mu = ck["generative"]["decoder_obs"]["mu"].numpy()
                        for k in range(8):
                            direct = float(np.sqrt(np.mean((x-mu[k])**2)))
                            logged = float(residual(frame, k)[0])
                            max_checkpoint_error = max(max_checkpoint_error, abs(direct-logged))
                            likelihood_checks += 1
                        start = int(frame.n_active.iloc[0])
                        for k in range(int(active_after(frame).max())):
                            mask = active_after(frame) > k
                            valid = frame.loc[mask]
                            update_rows.append(dict(
                                seed=seed, variant=variant, schedule=schedule, test_cue=cue,
                                protocol=protocol, cause=k+1, newly_activated=k>=start,
                                learning_weight_total=float(frame[f"q_z_{k}"].sum()),
                                learning_weight_max=float(frame[f"q_z_{k}"].max()),
                                learning_weight_final5=float(frame[f"q_z_{k}"].tail(5).mean()),
                                mean_norm_start=float(valid[f"dec_mu_norm_{k}"].iloc[0]),
                                mean_norm_last_preupdate=float(valid[f"dec_mu_norm_{k}"].iloc[-1]),
                                obs_std_start=float(valid[f"dec_obs_std_{k}"].iloc[0]),
                                obs_std_last_preupdate=float(valid[f"dec_obs_std_{k}"].iloc[-1]),
                                rmse_last5=float(residual(frame, k)[-5:].mean()),
                                shock_start=float(valid[f"p_shock_{k}"].iloc[0]),
                                shock_last_preupdate=float(valid[f"p_shock_{k}"].iloc[-1]),
                            ))
                    draw_column(axes[:, j], frames, title, boundary)
                training_label = "CS changes in extinction" if variant == "pixel_change" else "Fixed-cue extinction"
                cue_label = "CS−" if cue == "cs_minus" else "CS+"
                finish_figure(fig, axes,
                              args.output_dir / f"tests_{variant}_{cue}_{schedule}",
                              f"{training_label}; {schedule} schedule; {cue_label} testing")

    assert max_checkpoint_error < 5e-6, max_checkpoint_error
    assert max_candidate_error < 5e-6, max_candidate_error
    endpoints_df = pd.DataFrame(endpoint_rows)
    endpoints_df.to_csv(args.metrics_dir / "endpoint_metrics.csv", index=False)
    summary = endpoints_df.groupby(["variant", "schedule", "cause"]).agg(
        n=("seed", "size"),
        rmse_cs_plus_mean=("rmse_cs_plus", "mean"), rmse_cs_plus_sd=("rmse_cs_plus", "std"),
        rmse_cs_minus_mean=("rmse_cs_minus", "mean"), rmse_cs_minus_sd=("rmse_cs_minus", "std"),
        obs_std_mean=("obs_std", "mean"), obs_std_sd=("obs_std", "std"),
        mean_coordinate_mean=("mean_coordinate", "mean"),
        learning_weight_last50_mean=("last50_learning_weight", "mean"),
        error_reduction_cs_minus_mean=("error_reduction_cs_minus", "mean"),
    ).reset_index()
    summary.to_csv(args.metrics_dir / "endpoint_summary.csv", index=False)
    pd.DataFrame(update_rows).to_csv(args.metrics_dir / "continuation_learning.csv", index=False)
    validation = dict(
        no_training_or_replay=True, seeds=list(SEEDS),
        first_trial_checkpoint_likelihood_comparisons=likelihood_checks,
        maximum_checkpoint_rmse_disagreement=max_checkpoint_error,
        unused_head_likelihood_comparisons=candidate_checks,
        maximum_unused_head_rmse_disagreement=max_candidate_error,
        parameters_are_preupdate=True,
        uncertainty="Sample SD across seeds; active-only decoder curves, all-seed learning weights",
        rms_error="All 512 coordinates of the current noisy observation, from logged Gaussian likelihood",
        scalar_mean="Mean across feature coordinates; not sufficient to establish vector alignment",
        obs_std="Learned per-coordinate isotropic standard deviation; not dec_mu_std",
    )
    (args.metrics_dir / "validation.json").write_text(json.dumps(validation, indent=2)+"\n")
    (args.metrics_dir / "provenance.json").write_text(json.dumps(dict(
        generator=str(Path(__file__).resolve()), generator_sha256=sha(__file__),
        input_sha256=input_hashes,
        output_sha256={str(p):sha(p) for p in sorted(args.output_dir.glob("*")) if p.is_file()},
        validation=validation,
    ), indent=2)+"\n")
    print(summary.to_string(index=False))
    print(json.dumps(validation, indent=2))
    print("Figures:", args.output_dir)


if __name__ == "__main__":
    main()
