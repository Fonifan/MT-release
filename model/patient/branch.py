"""Continue a trained Patient from its post-extinction state into the fear-extinction
test battery (the continual design).

Loads the full post-extinction brain (branch.pt) and forks it into independent SR /
reinstatement / reacquisition continuations — no acq replay. Each fork resumes the exact
state, ages the prior, and clears the within-block evidence EMAs over the pre-test gap
(simulate_time_delay),
then runs its test block with learning ON for all continuations: the reminder US drives the
return of fear (reinstatement / reacq), while SR omissions progressively re-extinguish the
recovered response after test onset. A fresh load_full per protocol -> the three branches
never share mutable state.

Usage:
    python -m model.patient.branch runs/patient/my_experiment --seed 100
    python -m model.patient.branch .../branch.pt --protocols sr,reinstatement
"""
import argparse
import dataclasses
import glob
from pathlib import Path

import pandas as pd
import torch

from .agent import PatientAgent
from .config_overrides import parse_config_overrides
from .data_generator import SegmentSchedule
from .loop import run_episode
from .protocols import CONTINUATIONS


def _concat_continuous(train_df, test_df):
    """One continuous acq->ext->test timeline: the continuation's phases are renumbered to
    follow training and t is reset to a contiguous index, so plot.py draws all boundaries."""
    test = test_df.copy()
    test["phase"] = test["phase"].astype(int) + int(train_df["phase"].max()) + 1
    full = pd.concat([train_df, test], ignore_index=True, sort=False)
    full["t"] = range(len(full))
    return full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="run directory or branch.pt produced by train.py")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument(
        "--protocols",
        default=",".join(CONTINUATIONS),
        help=f"comma-separated subset of {list(CONTINUATIONS)} (default: all)",
    )
    ap.add_argument(
        "--no-plots",
        action="store_true",
        help="skip PNG rendering (full.csv retains the continuous trajectory)",
    )
    ap.add_argument(
        "--torch-threads",
        type=int,
        default=None,
        metavar="N",
        help="cap PyTorch intra-op threads and use one inter-op thread",
    )
    ap.add_argument(
        "--output-root",
        help="write continuations here instead of CHECKPOINT_PARENT/branch",
    )
    ap.add_argument(
        "--set",
        dest="config_overrides",
        action="append",
        default=[],
        metavar="FIELD=VALUE",
        help="override a continuation configuration field; repeat as needed",
    )
    args = ap.parse_args()

    if args.torch_threads is not None:
        if args.torch_threads < 1:
            ap.error("--torch-threads must be at least 1")
        torch.set_num_threads(args.torch_threads)
        torch.set_num_interop_threads(1)
        print(
            f"PyTorch threads: intra-op={torch.get_num_threads()} "
            f"inter-op={torch.get_num_interop_threads()}"
        )

    names = [p.strip() for p in args.protocols.split(",") if p.strip()]
    unknown = [p for p in names if p not in CONTINUATIONS]
    if unknown:
        ap.error(f"unknown protocol(s) {unknown}; choose from {list(CONTINUATIONS)}")

    path = Path(args.path)
    branch_path = path / "branch.pt" if path.is_dir() else path
    if not branch_path.exists():
        ap.error(f"branch checkpoint not found at {branch_path}")
    out_root = (
        Path(args.output_root).resolve()
        if args.output_root
        else branch_path.parent / "branch"
    )

    # Continuations inherit the train cfg saved in the checkpoint, so inference knobs (ddCRP, routing
    # EMA, alpha, b, counts_decay, ...) match exactly what the brain was trained under. Only
    # calm_steps is overridden for the eval test window (training used calm_steps=0). Data-gen
    # delays/means come from the inherited cfg; load_full still asserts arch compatibility.
    # Checkpoints must use the current configuration and policy-state schema.
    try:
        config_overrides = parse_config_overrides(args.config_overrides)
    except ValueError as exc:
        ap.error(str(exc))
    allowed_continuation_overrides = {"decay_counts_during_declared_delays"}
    unsupported = set(config_overrides) - allowed_continuation_overrides
    if unsupported:
        ap.error(
            "continuation overrides are limited to: "
            + ", ".join(sorted(allowed_continuation_overrides))
        )
    saved_cfg = torch.load(branch_path, weights_only=False)["cfg"]
    cfg = dataclasses.replace(saved_cfg, **config_overrides, calm_steps=60)

    # Training trajectory (acq->ext): the extinction-floor baseline AND the prefix that
    # makes each continuation plot continuous. Best-effort — skipped if no train CSV.
    train_df = None
    floor = float("nan")
    train_csvs = sorted(glob.glob(str(branch_path.parent / "train_e*.csv")))
    if train_csvs:
        train_df = pd.read_csv(train_csvs[-1])
        ext = train_df[train_df["segment"] == "extinction"]
        if len(ext):
            floor = ext["avoid"].tail(100).mean()

    for name in names:
        seg_fn, gap_fn = CONTINUATIONS[name]
        torch.manual_seed(args.seed)

        # Fresh independent fork of the post-extinction brain.
        agent = PatientAgent.load_full(branch_path, cfg=cfg)
        gap = gap_fn(cfg)
        # Age the ddCRP prior and start fresh within-block evidence accumulators;
        # policy weights and the recurrent state remain unchanged.
        agent.simulate_time_delay(gap)

        out = out_root / name
        out.mkdir(parents=True, exist_ok=True)
        test_csv = out / "test.csv"   # continuation-only trajectory
        full_csv = out / "full.csv"   # continuous acq->ext->test
        png_path = out / "full.png"

        schedule = SegmentSchedule(seg_fn(cfg))
        run_episode(agent, cfg, str(test_csv), args.seed, schedule=schedule,
                    train=True, continuation=True)

        # Headline off the LAST segment (the test block, not the leading reminder for
        # reinstatement): test-onset avoid at the test start; lift = that minus the ext floor.
        test_df = pd.read_csv(test_csv)
        seg = test_df[test_df["phase"] == test_df["phase"].max()]
        onset_avoid = seg["avoid"].head(5).mean()
        onset_freeze = seg["freezing"].head(5).mean() if "freezing" in seg.columns else float("nan")
        lift = onset_avoid - floor

        # Plot the whole life — training prepended — as one continuous figure.
        plot_csv = str(test_csv)
        if train_df is not None:
            _concat_continuous(train_df, test_df).to_csv(full_csv, index=False)
            plot_csv = str(full_csv)
        if not args.no_plots:
            # Avoid importing Matplotlib at all for plot-free parameter sweeps.
            from .plot import render, render_extra

            render(plot_csv, str(png_path))
            render_extra(plot_csv, str(png_path))

        artifact = full_csv if train_df is not None else test_csv
        destination = f"{artifact} (plots skipped)" if args.no_plots else str(png_path)
        print(f"[{name}] gap={gap} -> {destination}  |  test-onset avoid(first5)={onset_avoid:.3f}  "
              f"lift vs ext-floor={lift:+.3f}  freezing(first5)={onset_freeze:.3f}")


if __name__ == "__main__":
    main()
