#!/usr/bin/env python3
"""Train the cause-specific observation variant and run paired CS+/CS- tests.

Reference configurations, seeds, inputs, and protocols are retained. New agents
are trained from scratch with obs_decoder_type=cause_specific; original shared
checkpoints are used only for configuration and input-stream checks.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def source_hashes(root):
    return {
        str(path.relative_to(root)): digest(path)
        for directory in ("model", "data")
        for path in sorted((root / directory).rglob("*.py"))
    }


def worker(args):
    import numpy as np
    import pandas as pd
    import torch

    sys.path.insert(0, str(args.source_root))
    from data.generators import FeatureDataGenerator
    from data.paper_cache import require_cache
    from model.patient.agent import PatientAgent
    from model.patient.data_generator import SegmentSchedule
    import model.patient.loop as loop
    from model.patient.protocols import CONTINUATIONS, acquisition_extinction
    from model.patient.config import domain_seed

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert Path(loop.__file__).resolve().is_relative_to(args.source_root)
    reference_checkpoint = args.reference_campaign / "conditions/reference" / f"seed{args.seed}/seed{args.seed}_{args.schedule}/branch.pt"
    reference_hash = digest(reference_checkpoint)
    reference = torch.load(reference_checkpoint, map_location="cpu", weights_only=False)
    cache = require_cache(args.reference_root / "data/cs_features.pt")
    cache_hash = digest(cache)
    assert cache_hash == "06f4e514344c9f9be4db69cb6f1a25b209d9ff0fb3200f26b6bb1c10c0a27044"
    train_cfg = dataclasses.replace(reference["cfg"], obs_decoder_type="cause_specific",
                                    calm_steps=0, feature_cache_path=str(cache))
    assert train_cfg.seed == args.seed
    training = args.output_root / "training" / f"seed{args.seed}" / args.schedule
    training.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(domain_seed(args.seed, "initialization"))
    trained = PatientAgent(train_cfg)
    print(f"TRAIN seed={args.seed} {args.schedule} cause_specific", flush=True)
    loop.run_episode(trained, train_cfg, str(training / "train_e0.csv"), args.seed,
                     SegmentSchedule(acquisition_extinction(train_cfg)), train=True)
    train_frame = pd.read_csv(training / "train_e0.csv")
    assert np.isfinite(train_frame.loss).all()
    retained_train = pd.read_csv(reference_checkpoint.parent / "train_e0.csv")
    input_columns = ["t", "phase", "shock", "x_mean_env", "x_mean", "x_std", "x_norm",
                     "p_shock_env", "ext_progress", "train"]
    pd.testing.assert_frame_equal(train_frame[input_columns], retained_train[input_columns], check_exact=True)
    checkpoint = training / "branch.pt"
    trained.save_full(checkpoint)
    checkpoint_hash = digest(checkpoint)
    cfg = dataclasses.replace(train_cfg, calm_steps=60)
    initial_causes = len(trained.generative.active_causes)
    (training / "effective_config.json").write_text(json.dumps(dataclasses.asdict(train_cfg), indent=2) + "\n")
    (training / "metadata.json").write_text(json.dumps({
        "obs_decoder_type": "cause_specific", "seed": args.seed,
        "schedule": args.schedule, "final_causes": initial_causes,
        "split_steps_zero_based": train_frame.loc[train_frame.split_now, "t"].astype(int).tolist(),
        "checkpoint_sha256": checkpoint_hash, "training_inputs_match_retained": True,
        "reference_checkpoint_sha256": reference_hash,
    }, indent=2) + "\n")
    print(f"TRAIN DONE seed={args.seed} {args.schedule}: causes={initial_causes}", flush=True)
    base = args.output_root / "runs" / f"seed{args.seed}" / args.schedule
    base.mkdir(parents=True, exist_ok=False)
    record = {
        "seed": args.seed, "schedule": args.schedule,
        "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
        "cache": str(cache), "cache_sha256": cache_hash,
        "initial_causes": initial_causes, "configuration": dataclasses.asdict(cfg),
        "learning_enabled": True, "obs_decoder_type": "cause_specific",
        "reference_checkpoint_sha256": reference_hash,
        "training_inputs_match_retained": True, "runs": [], "paired_integrity": [],
    }
    original_factory = loop.make_generator

    class AuditedGenerator:
        """Record exact sampler noise without consuming its random stream."""
        def __init__(self, config):
            self.base = FeatureDataGenerator(config)
            self.config = config
            self.observations = []
            self.noises = []
            self.identities = []

        def reset(self, seed=None):
            self.base.reset(seed=seed)

        def generate(self, x_mean):
            probe = torch.Generator()
            probe.set_state(self.base._rng.get_state())
            noise = torch.randn(self.config.x_dim, generator=probe)
            observation, info = self.base.generate(x_mean)
            assert torch.equal(probe.get_state(), self.base._rng.get_state())
            expected = (self.base._std_feat[info["cs_id"]]
                        + self.config.feature_noise_std * noise)
            assert torch.equal(observation, expected)
            self.observations.append(observation.numpy().copy())
            self.noises.append(noise.numpy().copy())
            self.identities.append(info["cs_id"])
            return observation, info

    for variant, code, identity in (
        ("cs_plus_control", 1.0, "cs_plus"),
        ("cs_minus_switch", -1.0, "cs_minus"),
    ):
        for protocol, (segments_builder, gap_builder) in CONTINUATIONS.items():
            directory = base / variant / protocol
            directory.mkdir(parents=True, exist_ok=False)
            torch.manual_seed(args.seed)
            agent = PatientAgent.load_full(checkpoint, cfg=cfg)
            assert len(agent.generative.active_causes) == initial_causes
            gap = gap_builder(cfg)
            agent.simulate_time_delay(gap)
            original_segments = segments_builder(cfg)
            segments = [dataclasses.replace(segment, x_mean=code)
                        for segment in original_segments]
            for old, new in zip(original_segments, segments):
                assert dataclasses.replace(new, x_mean=old.x_mean) == old
            schedule = SegmentSchedule(segments)
            audit = AuditedGenerator(cfg)
            loop.make_generator = lambda config: audit
            started = time.monotonic()
            try:
                loop.run_episode(agent, cfg, str(directory / "test.csv"),
                                 args.seed, schedule, train=True, continuation=True)
            finally:
                loop.make_generator = original_factory
            elapsed = time.monotonic() - started
            frame = pd.read_csv(directory / "test.csv")
            observations = np.stack(audit.observations)
            noises = np.stack(audit.noises)
            assert len(frame) == schedule.total_steps() == len(observations)
            assert set(audit.identities) == {identity}
            assert (frame["x_mean_env"] == code).all()
            assert (frame["train"] == 1).all()
            np.savez_compressed(directory / "observations.npz",
                                observations=observations, noise=noises)
            with (directory / "trial_inputs.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "t", "cs_id", "cue_code", "segment", "p_shock", "delay_before",
                    "noise_sha256", "observation_sha256"])
                writer.writeheader()
                for t, (observation, noise) in enumerate(zip(observations, noises)):
                    params = schedule.at(t)
                    writer.writerow({
                        "t": t, "cs_id": identity, "cue_code": code,
                        "segment": params["segment"], "p_shock": params["p_shock"],
                        "delay_before": params["delay_before"],
                        "noise_sha256": hashlib.sha256(noise.tobytes()).hexdigest(),
                        "observation_sha256": hashlib.sha256(observation.tobytes()).hexdigest(),
                    })
            metadata = {
                "seed": args.seed, "schedule": args.schedule, "variant": variant,
                "protocol": protocol, "cue_code": code, "cs_id": identity,
                "pre_branch_delay": gap,
                "segments": [dataclasses.asdict(s) for s in segments],
                "trials": len(frame), "initial_causes": initial_causes,
                "final_causes": len(agent.generative.active_causes),
                "split_steps_zero_based": frame.loc[frame["split_now"], "t"].astype(int).tolist(),
                "learning_enabled": True, "elapsed_seconds": elapsed,
                "checkpoint_sha256": checkpoint_hash, "cache_sha256": cache_hash,
                "csv_sha256": digest(directory / "test.csv"),
            }
            if variant == "cs_plus_control":
                retained = pd.read_csv(reference_checkpoint.parent / "branch" / protocol / "test.csv")
                pd.testing.assert_frame_equal(frame[input_columns], retained[input_columns], check_exact=True)
                metadata["input_columns_match_retained"] = True
            (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            record["runs"].append(metadata)
            print(f"seed={args.seed} {args.schedule} {variant} {protocol}: "
                  f"{len(frame)} trials, causes {initial_causes}->{metadata['final_causes']}, "
                  f"splits={metadata['split_steps_zero_based']}, {elapsed:.2f}s", flush=True)

    for protocol in CONTINUATIONS:
        control = base / "cs_plus_control" / protocol
        switched = base / "cs_minus_switch" / protocol
        a, b = pd.read_csv(control / "test.csv"), pd.read_csv(switched / "test.csv")
        noise_a = np.load(control / "observations.npz")["noise"]
        noise_b = np.load(switched / "observations.npz")["noise"]
        assert np.array_equal(noise_a, noise_b)
        matched_columns = ["t", "phase", "shock", "p_shock_env", "ext_progress", "train"]
        pd.testing.assert_frame_equal(a[matched_columns], b[matched_columns], check_exact=True)
        inputs_a = pd.read_csv(control / "trial_inputs.csv")
        inputs_b = pd.read_csv(switched / "trial_inputs.csv")
        timing = ["t", "segment", "p_shock", "delay_before", "noise_sha256"]
        pd.testing.assert_frame_equal(inputs_a[timing], inputs_b[timing], check_exact=True)
        assert a["freezing"].iloc[0] == b["freezing"].iloc[0]
        record["paired_integrity"].append({
            "protocol": protocol, "observation_noise_exact": True,
            "realized_shocks_exact": True, "schedule_and_delays_exact": True,
            "first_pre_US_freezing_exact": True,
        })
    assert digest(checkpoint) == checkpoint_hash
    assert digest(reference_checkpoint) == reference_hash
    assert digest(cache) == cache_hash
    (base / "complete.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path,
                        default=Path(__file__).resolve().parents[2])
    parser.add_argument("--reference-root", type=Path,
                        default=Path(__file__).resolve().parents[2])
    parser.add_argument("--reference-campaign", type=Path,
                        default=Path(__file__).resolve().parents[2] / "runs/ablations/final_mechanistic_v1")
    parser.add_argument("--output-root", type=Path,
                        default=Path(__file__).resolve().parents[2] / "outputs/cues/cause_specific")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(24, 30)))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--schedule", choices=("abrupt", "linear"))
    args = parser.parse_args()
    args.source_root = args.source_root.resolve()
    args.reference_root = args.reference_root.resolve()
    args.output_root = args.output_root.resolve()
    args.reference_campaign = args.reference_campaign.resolve()
    if args.worker:
        worker(args)
        return
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_root / "manifest.json"
    immutable = {
        "source_root": str(args.source_root),
        "reference_root": str(args.reference_root),
        "obs_decoder_type": "cause_specific",
        "model_and_data_source_sha256": source_hashes(args.source_root),
        "feature_cache_sha256": digest(args.reference_root / "data/cs_features.pt"),
        "driver_sha256": digest(__file__),
        "seeds_planned": list(args.seeds),
        "checkpoint_sha256": {
            f"{seed}_{schedule}": digest(args.reference_campaign / "conditions/reference" / f"seed{seed}/seed{seed}_{schedule}/branch.pt")
            for seed in args.seeds for schedule in ("abrupt", "linear")
        },
        "cue_manipulation": "CS+ throughout training; CS- in every post-extinction block",
        "control": "CS+ retained throughout each continuation",
        "learning_enabled": True, "training_rerun": True,
        "normalization_recomputed": False,
        "python_executable": sys.executable,
        "publication_or_manuscript_change": False,
    }
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == immutable, "Campaign inputs changed"
    else:
        manifest_path.write_text(json.dumps(immutable, indent=2) + "\n")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    def launch(seed, schedule):
        log_path = args.output_root / f"seed{seed}_{schedule}.log"
        command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                   "--source-root", str(args.source_root), "--reference-root", str(args.reference_root),
                   "--reference-campaign", str(args.reference_campaign),
                   "--output-root", str(args.output_root),
                   "--seed", str(seed), "--schedule", schedule]
        print(f"START seed={seed} {schedule}", flush=True)
        with log_path.open("x") as log:
            result = subprocess.run(command, cwd=args.source_root, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Worker failed: seed={seed} {schedule}; see {log_path}")
        print(f"DONE seed={seed} {schedule}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(launch, seed, schedule) for seed in args.seeds
                   for schedule in ("abrupt", "linear")]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    assert source_hashes(args.source_root) == immutable["model_and_data_source_sha256"]
    print(f"Completed seeds {args.seeds}; model/data source unchanged.", flush=True)


if __name__ == "__main__":
    main()
