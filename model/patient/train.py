"""Train the Patient and save a continuation checkpoint.

Usage:
    python -m model.patient.train runs/patient/my_experiment --epochs 5 --seed 42

Writes train_e{epoch}.csv/.png per epoch and branch.pt (the full post-extinction
state: weights + optimizers + LSTM/ddCRP counts/active causes/evidence EMAs + train cfg) to the run
directory. Run the fear-extinction test battery from it with:
    python -m model.patient.branch runs/patient/my_experiment --seed 100
"""
import argparse
import json
from pathlib import Path

import torch

from .config import (
    ACTOR_CREDIT_MODES,
    ACTOR_STATE_MODES,
    EXTINCTION_SCHEDULES,
    PatientEnvConfig,
    domain_seed,
)
from .agent import PatientAgent
from .config_overrides import parse_config_overrides
from .data_generator import SegmentSchedule
from .loop import run_episode
from .protocols import acquisition_extinction


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", help="Output directory for this experiment")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=24)
    ap.add_argument(
        "--extinction-schedule",
        choices=EXTINCTION_SCHEDULES,
        default="abrupt",
    )
    ap.add_argument("--acquisition-steps", type=int, default=150)
    ap.add_argument("--p-shock-acq", type=float, default=1.0)
    ap.add_argument(
        "--p-shock-reacq",
        type=float,
        default=1.0,
        help="shock probability in the independent rapid-reacquisition continuation",
    )
    ap.add_argument(
        "--reacq-steps",
        type=int,
        default=50,
        help="length of the independent rapid-reacquisition continuation",
    )
    ap.add_argument(
        "--reacq-delay-steps",
        type=int,
        default=1000,
        help="matched pre-reacquisition delay, independent of acquisition length",
    )
    ap.add_argument(
        "--actor-state-mode",
        choices=ACTOR_STATE_MODES,
        default="full_belief",
        help="policy-state ablation; expected_shock uses the raw freezing readout",
    )
    ap.add_argument(
        "--actor-credit-mode",
        choices=ACTOR_CREDIT_MODES,
        default=PatientEnvConfig.actor_credit_mode,
        help="actor update rule: executed-action TD credit or retained counterfactual credit",
    )
    ap.add_argument(
        "--set",
        dest="config_overrides",
        action="append",
        default=[],
        metavar="FIELD=VALUE",
        help=(
            "override any non-protocol PatientEnvConfig field; repeat for multiple "
            "overrides (for example: --set k_max=16 --set prior_alpha=2)"
        ),
    )
    ap.add_argument(
        "--no-plots",
        action="store_true",
        help="skip PNG rendering (CSVs retain everything needed to render later)",
    )
    ap.add_argument(
        "--torch-threads",
        type=int,
        default=None,
        metavar="N",
        help="cap PyTorch intra-op threads and use one inter-op thread",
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

    try:
        config_overrides = parse_config_overrides(args.config_overrides)
    except ValueError as exc:
        ap.error(str(exc))

    initialization_seed = domain_seed(args.seed, "initialization")
    torch.manual_seed(initialization_seed)

    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    # The canonical config is the set of config.py defaults. Here we set only what is train-specific:
    # calm_steps=0 trains on acquisition + extinction ONLY (no test block, so the phase delay
    # never fires — SR / reinstatement / reacq are run later by branch.py). Add knobs here to sweep.
    cfg = PatientEnvConfig(
        **config_overrides,
        seed=args.seed,
        calm_steps=0,
        extinction_schedule=args.extinction_schedule,
        acquisition_steps=args.acquisition_steps,
        p_shock_acq=args.p_shock_acq,
        p_shock_reacq=args.p_shock_reacq,
        reacq_steps=args.reacq_steps,
        reacq_delay_steps=args.reacq_delay_steps,
        actor_state_mode=args.actor_state_mode,
        actor_credit_mode=args.actor_credit_mode,
    )

    agent = PatientAgent(cfg)

    # Print number of parameters
    total_params = 0
    modules = [
        agent.generative.encoder,
        agent.generative.posterior,
        agent.generative.infer_net,
        agent.generative.prior,
        agent.generative.decoder_obs,
        agent.generative.decoder_rew,
        agent.policy.actor,
        agent.policy.critic,
    ]
    for module in modules:
        total_params += sum(p.numel() for p in module.parameters() if p.requires_grad)
    encoder_params = sum(
        p.numel() for p in agent.generative.encoder.parameters() if p.requires_grad
    )
    print(f"Total trainable parameters: {total_params:,}")
    print(
        f"Encoder trainable parameters ({cfg.encoder_type}): {encoder_params:,}"
    )
    (out / "architecture.json").write_text(
        json.dumps(
            {
                "encoder_type": cfg.encoder_type,
                "obs_decoder_type": cfg.obs_decoder_type,
                "encoder_trainable_parameters": encoder_params,
                "total_trainable_parameters": total_params,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(cfg)
    for epoch in range(args.epochs):
        epoch_seed = args.seed + epoch
        csv_path = out / f"train_e{epoch}.csv"
        png_path = out / f"train_e{epoch}.png"

        schedule = SegmentSchedule(acquisition_extinction(cfg))
        run_episode(agent, cfg, str(csv_path), epoch_seed, schedule=schedule, train=True)
        if args.no_plots:
            print(f"epoch {epoch} (seed={epoch_seed}) -> {csv_path} (plots skipped)")
        else:
            # Matplotlib is deliberately imported only when rendering is requested. This
            # keeps both plotting time and import/setup overhead out of parameter sweeps.
            from .plot import render, render_extra

            render(str(csv_path), str(png_path))
            render_extra(str(csv_path), str(png_path))
            print(f"epoch {epoch} (seed={epoch_seed}) -> {png_path} + grouped extras")

    # Continuation checkpoint (full post-extinction state); branch.py forks this into the
    # SR / reinstatement / reacquisition tests.
    branch_path = out / "branch.pt"
    agent.save_full(str(branch_path))
    print(f"saved continuation branch -> {branch_path}")


if __name__ == "__main__":
    main()
