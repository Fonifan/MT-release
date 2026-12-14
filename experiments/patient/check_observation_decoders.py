"""Semantic and checkpoint checks for the two observation-decoder modes."""
import argparse
import dataclasses
import json
from pathlib import Path

import pandas as pd
import torch

from model.patient.agent import PatientAgent
from model.patient.config import PatientEnvConfig
from model.patient.data_generator import Segment, SegmentSchedule
from model.patient.generative.decoders import ObsDecoder, CauseSpecificObsDecoder
from model.patient.generative.losses import per_cause_log_joint, state_splitting_criterion
from model.patient.history import StepLogger
from model.patient.loop import run_episode
from model.patient.protocols import CONTINUATIONS


def decoder_checks():
    outcomes = {}
    for k_max in (1, 3):
        decoder = CauseSpecificObsDecoder(x_dim=4, k_max=k_max)
        with torch.no_grad():
            decoder.mu.copy_(torch.arange(k_max * 4).reshape(k_max, 4) / 5)
            decoder.log_std.copy_(torch.linspace(-1, .5, k_max).reshape(k_max, 1))
        mu, log_std = decoder(torch.eye(k_max))
        x = torch.tensor([-.2, .1, .5, 1.0])
        _, obs, _, _ = per_cause_log_joint(
            x, torch.tensor(0.), mu, log_std, torch.zeros(k_max), 3., "mean")
        expected = torch.stack([
            torch.distributions.Normal(decoder.mu[k], decoder.log_std[k].exp())
            .log_prob(x).mean() for k in range(k_max)])
        torch.testing.assert_close(obs, expected, rtol=0, atol=0)
        assert mu.shape == (k_max, 4) and log_std.shape == (k_max, 1)
        q = torch.zeros(k_max)
        q[0] = 1
        objective = -(q * obs).sum()
        objective.backward()
        assert decoder.mu.grad[0].abs().sum() > 0
        assert decoder.mu.grad[1:].count_nonzero() == 0
        assert decoder.log_std.grad[1:].count_nonzero() == 0
        outcomes[f"K={k_max}"] = {"likelihood_exact": True, "inactive_gradients_zero": True}

    decoder = CauseSpecificObsDecoder(x_dim=4, k_max=2)
    with torch.no_grad():
        decoder.mu[0].fill_(2)
        decoder.log_std[0].fill_(torch.log(torch.tensor(.25)))
    mu, log_std = decoder(torch.eye(2))
    gaps = {}
    for label, cue in (("familiar", torch.full((4,), 2.)), ("novel", torch.zeros(4))):
        joint, _, _, _ = per_cause_log_joint(
            cue, torch.tensor(0.), mu, log_std, torch.zeros(2), 3., "mean")
        StepLogger.instance().reset()
        split, _ = state_splitting_criterion(
            torch.tensor([1., 0.]), joint.detach(), [0],
            torch.log(torch.tensor([.5, .5])), None, .8)
        logged = StepLogger.instance().drain()
        gaps[label] = {"split": split, "gap": logged["gap"]}
    assert not gaps["familiar"]["split"] and gaps["novel"]["split"]
    outcomes["visual_evidence_changes_split_at_fixed_shock_prior"] = gaps

    shared = ObsDecoder(x_dim=4)
    shared_mu, shared_std = shared(torch.eye(2))
    assert shared_mu.shape == (2, 4) and shared_std.shape == ()
    assert set(shared.state_dict()) == {"mu", "log_std"}
    return outcomes


def checkpoint_checks(output):
    cfg = PatientEnvConfig(x_dim=4, hidden_size=8, actor_critic_hidden_size=8,
                           k_max=3, obs_type="gaussian", obs_decoder_type="cause_specific")
    agent = PatientAgent(cfg)
    schedule = SegmentSchedule([Segment("acquisition", 8, 1., 1.),
                                Segment("extinction", 8, 1., 0.)])
    run_episode(agent, cfg, str(output / "tiny_training.csv"), 24, schedule)
    path = output / "tiny_cause_specific.pt"
    agent.save_full(path)
    clone = PatientAgent.load_full(path)
    for key, tensor in agent.generative.decoder_obs.state_dict().items():
        assert torch.equal(tensor, clone.generative.decoder_obs.state_dict()[key])
    tail = SegmentSchedule([Segment("probe", 3, -1., 0.)])
    run_episode(agent, cfg, str(output / "tail_before_reload.csv"), 91, tail,
                continuation=True)
    run_episode(clone, cfg, str(output / "tail_after_reload.csv"), 91, tail,
                continuation=True)
    pd.testing.assert_frame_equal(pd.read_csv(output / "tail_before_reload.csv"),
                                  pd.read_csv(output / "tail_after_reload.csv"), check_exact=True)
    try:
        PatientAgent.load_full(path, cfg=dataclasses.replace(cfg, obs_decoder_type="shared"))
    except ValueError as error:
        assert "obs_decoder_type" in str(error)
    else:
        raise AssertionError("Mismatched decoder architecture was accepted")
    frame = pd.read_csv(output / "tiny_training.csv")
    assert torch.isfinite(torch.tensor(frame.loss.to_numpy())).all()
    assert "dec_obs_std_0" in frame and "obs_std" not in frame
    return {"exact_checkpoint_continuation": True, "architecture_mismatch_rejected": True,
            "finite_training": True, "cause_specific_scale_columns": True}


def retained_checks(reference_root, output):
    checks = []
    for schedule in ("abrupt", "linear"):
        base = reference_root / (
            "runs/ablations/final_mechanistic_v1/conditions/reference/"
            f"seed24/seed24_{schedule}")
        saved_cfg = torch.load(base / "branch.pt", weights_only=False)["cfg"]
        assert saved_cfg.obs_decoder_type == "shared"
        cfg = dataclasses.replace(saved_cfg, calm_steps=60,
                                  feature_cache_path=str(reference_root / "data/cs_features.pt"))
        for protocol, (builder, delay) in CONTINUATIONS.items():
            torch.manual_seed(24)
            agent = PatientAgent.load_full(base / "branch.pt", cfg=cfg)
            agent.simulate_time_delay(delay(cfg))
            csv_path = output / f"shared_seed24_{schedule}_{protocol}.csv"
            run_episode(agent, cfg, str(csv_path), 24, SegmentSchedule(builder(cfg)),
                        continuation=True)
            actual = pd.read_csv(csv_path)
            expected = pd.read_csv(base / "branch" / protocol / "test.csv")
            pd.testing.assert_frame_equal(actual, expected, check_exact=True)
            checks.append({"schedule": schedule, "protocol": protocol,
                           "all_retained_columns_exact": True, "columns": len(actual.columns)})
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    payload = {"status": "PASS", "decoder": decoder_checks(),
               "checkpoint": checkpoint_checks(args.output_dir)}
    if args.reference_root:
        payload["shared_legacy_controls"] = retained_checks(args.reference_root, args.output_dir)
    (args.output_dir / "checks.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
