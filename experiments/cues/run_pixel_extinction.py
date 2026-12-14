#!/usr/bin/env python3
"""Six-seed pixel-change extinction study with fixed-cue controls and two test cues."""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes(root):
    return {str(p.relative_to(root)): sha(p) for folder in ('model', 'data')
            for p in sorted((root / folder).rglob('*.py'))}


def worker(a):
    import numpy as np
    import pandas as pd
    import torch
    sys.path.insert(0, str(a.source_root))
    from model.patient.agent import PatientAgent
    from model.patient.config import domain_seed
    from model.patient.data_generator import SegmentSchedule
    from model.patient.protocols import acquisition_extinction, CONTINUATIONS
    import model.patient.loop as loop
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    old_training = a.control_root / 'training' / f'seed{a.seed}' / a.schedule
    old_checkpoint = old_training / 'branch.pt'
    old_hash = sha(old_checkpoint)
    old = torch.load(old_checkpoint, weights_only=False)
    cfg = dataclasses.replace(old['cfg'], calm_steps=0,
                              feature_cache_path=str(a.reference_root / 'data/cs_features.pt'))
    assert cfg.obs_decoder_type == 'cause_specific' and cfg.extinction_schedule == a.schedule
    features = torch.load(a.pixel_cache, weights_only=False)
    path = features['features']
    assert len(path) == cfg.extinction_steps == 850
    assert not features['context_generated']
    plus, minus = path[0], path[-1]
    base = a.output_root / 'runs' / f'seed{a.seed}' / a.schedule
    base.mkdir(parents=True, exist_ok=False)
    original_factory = loop.make_generator

    class AuditGenerator:
        def __init__(self, means, fractions):
            self.means, self.fractions = means, fractions
            self.observations, self.noises = [], []
            self.rng = torch.Generator()

        def reset(self, seed=None):
            self.i = 0
            if seed is not None:
                self.rng.manual_seed(int(seed))

        def generate(self, x_mean):
            noise = torch.randn(cfg.x_dim, generator=self.rng)
            x = self.means[self.i] + cfg.feature_noise_std * noise
            fraction = float(self.fractions[self.i])
            self.i += 1
            self.observations.append(x.numpy().copy())
            self.noises.append(noise.numpy().copy())
            return x.detach(), {'x_mean_env': float(x_mean),
                                'cs_id': 'cs_plus' if fraction == 0 else
                                         'cs_minus' if fraction == 1 else 'pixel_blend'}

    def save_inputs(directory, schedule, fractions, observations, noises):
        np.savez_compressed(directory / 'observations.npz', observations=observations, noise=noises,
                            blend_alpha=np.asarray(fractions, dtype=np.float32))
        rows = []
        for t in range(schedule.total_steps()):
            p = schedule.at(t)
            rows.append({'t': t, 'segment': p['segment'], 'p_shock': p['p_shock'],
                         'delay_before': p['delay_before'], 'blend_alpha': float(fractions[t]),
                         'noise_sha256': hashlib.sha256(noises[t].tobytes()).hexdigest(),
                         'observation_sha256': hashlib.sha256(observations[t].tobytes()).hexdigest()})
        pd.DataFrame(rows).to_csv(directory / 'trial_inputs.csv', index=False)

    training = a.output_root / 'training' / f'seed{a.seed}' / a.schedule
    training.mkdir(parents=True, exist_ok=False)
    schedule = SegmentSchedule(acquisition_extinction(cfg))
    fraction_ext = (features['alpha'] if a.schedule == 'linear'
                    else torch.ones(cfg.extinction_steps))
    ext = path if a.schedule == 'linear' else minus.expand(cfg.extinction_steps, -1)
    means = torch.cat([plus.expand(cfg.acquisition_steps, -1), ext])
    fractions = torch.cat([torch.zeros(cfg.acquisition_steps), fraction_ext])
    audit = AuditGenerator(means, fractions)
    torch.manual_seed(domain_seed(a.seed, 'initialization'))
    agent = PatientAgent(cfg)
    loop.make_generator = lambda config: audit
    print(f'TRAIN seed={a.seed} {a.schedule} pixel_change', flush=True)
    try:
        loop.run_episode(agent, cfg, str(training / 'train_e0.csv'), a.seed, schedule, train=True)
    finally:
        loop.make_generator = original_factory
    frame = pd.read_csv(training / 'train_e0.csv')
    control_train = pd.read_csv(old_training / 'train_e0.csv')
    assert len(frame) == 1000 and np.isfinite(frame.loss).all()
    # The last acquisition TD update can use the next extinction cue.
    pd.testing.assert_frame_equal(frame.head(cfg.acquisition_steps-1),
                                  control_train.head(cfg.acquisition_steps-1), check_exact=True)
    matched = ['t', 'phase', 'shock', 'p_shock_env', 'ext_progress', 'train']
    pd.testing.assert_frame_equal(frame[matched], control_train[matched], check_exact=True)
    expected_rng = torch.Generator().manual_seed(domain_seed(a.seed, 'observation'))
    expected_noise = np.stack([torch.randn(cfg.x_dim, generator=expected_rng).numpy()
                               for _ in range(schedule.total_steps())])
    assert np.array_equal(expected_noise, np.stack(audit.noises))
    save_inputs(training, schedule, fractions, np.stack(audit.observations), np.stack(audit.noises))
    checkpoint = training / 'branch.pt'
    agent.save_full(checkpoint)
    checkpoint_hash = sha(checkpoint)
    train_meta = {'seed': a.seed, 'schedule': a.schedule, 'variant': 'pixel_change',
                  'checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_hash,
                  'initial_acquisition_149_rows_exact_to_control': True,
                  'shock_schedule_and_realizations_exact_to_control': True,
                  'observation_noise_matches_original_seed_stream': True,
                  'final_causes': len(agent.generative.active_causes),
                  'split_steps_zero_based': frame.loc[frame.split_now, 't'].astype(int).tolist(),
                  'effective_config': dataclasses.asdict(cfg), 'context_generated': False}
    (training / 'metadata.json').write_text(json.dumps(train_meta, indent=2) + '\n')
    print(f'TRAIN DONE seed={a.seed} {a.schedule}: {train_meta["final_causes"]} causes, '
          f'splits={train_meta["split_steps_zero_based"]}', flush=True)
    record = {'seed': a.seed, 'schedule': a.schedule, 'training': train_meta,
              'fixed_cue_checkpoint': str(old_checkpoint), 'fixed_cue_checkpoint_sha256': old_hash,
              'control_training_csv': str(old_training / 'train_e0.csv'),
              'runs': [], 'paired_integrity': [], 'test_cue_integrity': []}
    test_cfg = dataclasses.replace(cfg, calm_steps=60)
    for variant in ('fixed_cs', 'pixel_change'):
        for cue, value, identity, old_variant in (
            ('cs_plus', plus, 0., 'cs_plus_control'),
            ('cs_minus', minus, 1., 'cs_minus_switch'),
        ):
            for protocol, (build, delay) in CONTINUATIONS.items():
                directory = base / variant / cue / protocol
                directory.mkdir(parents=True, exist_ok=False)
                original_segments = build(test_cfg)
                # Cues alone change; shock probabilities, phase durations and gaps are intact.
                segments = [dataclasses.replace(s, x_mean=1. if cue == 'cs_plus' else -1.)
                            for s in original_segments]
                for original, changed in zip(original_segments, segments):
                    assert dataclasses.replace(changed, x_mean=original.x_mean) == original
                test_schedule = SegmentSchedule(segments)
                t0 = time.monotonic()
                if variant == 'fixed_cs':
                    origin = a.control_root / 'runs' / f'seed{a.seed}' / a.schedule / old_variant / protocol
                    old_meta = json.loads((origin / 'metadata.json').read_text())
                    assert old_meta['checkpoint_sha256'] == old_hash
                    assert sha(origin / 'test.csv') == old_meta['csv_sha256']
                    shutil.copyfile(origin / 'test.csv', directory / 'test.csv')
                    old_inputs = np.load(origin / 'observations.npz')
                    observations, noises = old_inputs['observations'], old_inputs['noise']
                    # Confirm reused controls have the exact two-cue input law used here.
                    expected = value.numpy()[None, :] + cfg.feature_noise_std * noises
                    assert np.array_equal(observations, expected)
                    initial_causes, final_causes = old_meta['initial_causes'], old_meta['final_causes']
                    branch_hash = old_hash
                else:
                    torch.manual_seed(a.seed)
                    branch = PatientAgent.load_full(checkpoint, cfg=test_cfg)
                    initial_causes = len(branch.generative.active_causes)
                    branch.simulate_time_delay(delay(test_cfg))
                    test_audit = AuditGenerator(value.expand(test_schedule.total_steps(), -1),
                                                torch.full((test_schedule.total_steps(),), identity))
                    loop.make_generator = lambda config: test_audit
                    try:
                        loop.run_episode(branch, test_cfg, str(directory / 'test.csv'), a.seed,
                                         test_schedule, train=True, continuation=True)
                    finally:
                        loop.make_generator = original_factory
                    observations, noises = np.stack(test_audit.observations), np.stack(test_audit.noises)
                    final_causes = len(branch.generative.active_causes)
                    branch_hash = checkpoint_hash
                save_inputs(directory, test_schedule, np.full(test_schedule.total_steps(), identity),
                            observations, noises)
                df = pd.read_csv(directory / 'test.csv')
                assert np.isfinite(df.loss).all() and len(df) == test_schedule.total_steps()
                assert (df.train == 1).all()
                meta = {'seed': a.seed, 'schedule': a.schedule, 'training_variant': variant,
                        'test_cue': cue, 'protocol': protocol, 'initial_causes': initial_causes,
                        'final_causes': final_causes, 'checkpoint_sha256': branch_hash,
                        'split_steps_zero_based': df.loc[df.split_now, 't'].astype(int).tolist(),
                        'segments': [dataclasses.asdict(s) for s in segments],
                        'pre_branch_delay': delay(test_cfg), 'trials': len(df),
                        'learning_enabled': True, 'context_generated': False,
                        'csv_sha256': sha(directory / 'test.csv'),
                        'reused_control': variant == 'fixed_cs',
                        'elapsed_seconds': time.monotonic()-t0}
                if variant == 'fixed_cs':
                    meta['origin'] = str(origin)
                (directory / 'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
                record['runs'].append(meta)
                print(f'{a.seed} {a.schedule} {variant} {cue} {protocol}: '
                      f'{initial_causes}->{final_causes}, splits={meta["split_steps_zero_based"]}', flush=True)
    for cue in ('cs_plus', 'cs_minus'):
        for protocol in CONTINUATIONS:
            paths = [base / variant / cue / protocol for variant in ('fixed_cs', 'pixel_change')]
            x, y = [pd.read_csv(p / 'test.csv') for p in paths]
            pd.testing.assert_frame_equal(x[matched], y[matched], check_exact=True)
            inputs = [pd.read_csv(p / 'trial_inputs.csv') for p in paths]
            pd.testing.assert_frame_equal(inputs[0], inputs[1], check_exact=True)
            arrays = [np.load(p / 'observations.npz') for p in paths]
            assert np.array_equal(arrays[0]['observations'], arrays[1]['observations'])
            assert np.array_equal(arrays[0]['noise'], arrays[1]['noise'])
            record['paired_integrity'].append({'test_cue': cue, 'protocol': protocol,
                'test_inputs_noise_shocks_and_delays_exact': True})
    for variant in ('fixed_cs', 'pixel_change'):
        for protocol in CONTINUATIONS:
            paths = [base / variant / cue / protocol for cue in ('cs_plus', 'cs_minus')]
            x, y = [pd.read_csv(p / 'test.csv') for p in paths]
            pd.testing.assert_frame_equal(x[matched], y[matched], check_exact=True)
            arrays = [np.load(p / 'observations.npz') for p in paths]
            assert np.array_equal(arrays[0]['noise'], arrays[1]['noise'])
            assert x.freezing.iloc[0] == y.freezing.iloc[0]
            record['test_cue_integrity'].append({'variant': variant, 'protocol': protocol,
                'noise_shocks_delays_exact': True, 'first_preUS_freezing_exact': True})
    assert sha(old_checkpoint) == old_hash and sha(checkpoint) == checkpoint_hash
    record['elapsed_seconds'] = time.monotonic()-started
    (base / 'complete.json').write_text(json.dumps(record, indent=2)+'\n')
    print(f'COMPLETE seed={a.seed} {a.schedule}, {record["elapsed_seconds"]:.1f}s', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    p.add_argument('--source-root', type=Path, default=root)
    p.add_argument('--reference-root', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--control-root', type=Path, default=root / 'runs/cues/cause_specific')
    p.add_argument('--pixel-cache', type=Path, default=root / 'data/pixel_path/pixel_features.pt')
    p.add_argument('--output-root', type=Path, default=root / 'outputs/cues/pixel')
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(24, 30)))
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--worker', action='store_true')
    p.add_argument('--seed', type=int)
    p.add_argument('--schedule', choices=('abrupt', 'linear'))
    a = p.parse_args()
    for name in ('source_root', 'reference_root', 'control_root', 'pixel_cache', 'output_root'):
        setattr(a, name, getattr(a, name).resolve())
    if a.worker:
        worker(a)
        return
    a.output_root.mkdir(parents=True, exist_ok=True)
    if a.pixel_cache == root / 'data/pixel_path/pixel_features.pt':
        meta = json.loads(a.pixel_cache.with_name('metadata.json').read_text())
        if sha(a.pixel_cache) != meta['sha256']['pixel_features'] or sha(a.reference_root / 'data/cs_features.pt') != meta['sha256']['retained_cache']:
            raise ValueError('Restore both feature caches from the release before training.')
    control_manifest = json.loads((a.control_root / 'manifest.json').read_text())
    hashes = source_hashes(a.source_root)
    for relative, expected in control_manifest['model_and_data_source_sha256'].items():
        if relative.startswith('model/'):
            assert hashes[relative] == expected, relative
    manifest = {'source_root': str(a.source_root), 'source_sha256': hashes,
                'driver_sha256': sha(__file__), 'pixel_cache_sha256': sha(a.pixel_cache),
                'control_manifest_sha256': sha(a.control_root / 'manifest.json'),
                'control_root': str(a.control_root), 'reference_root': str(a.reference_root),
                'retained_cache_sha256': sha(a.reference_root / 'data/cs_features.pt'),
                'seeds_planned': list(a.seeds), 'training_variants': ['fixed_cs', 'pixel_change'],
                'test_cues': ['cs_plus', 'cs_minus'], 'obs_decoder_type': 'cause_specific',
                'context_generated': False, 'normalization_recomputed': False,
                'fixed_controls': 'Retained cause-specific agents and their exact logged test branches',
                'training_change': 'Abrupt pixel switch or linear pixel crossfade during extinction only',
                'shock_schedules': 'Original schedules, unchanged',
                'test_scope': 'Selected cue throughout each post-extinction continuation, including reminder/memory',
                'learning_enabled': True, 'parameter_retuning': False,
                'main_text_focus': 'CS-minus tests after extinction. Both test cues retained.',
                'python': sys.executable}
    mpath = a.output_root / 'manifest.json'
    if mpath.exists():
        assert json.loads(mpath.read_text()) == manifest
    else:
        mpath.write_text(json.dumps(manifest, indent=2)+'\n')
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

    def launch(seed, schedule):
        path = a.output_root / f'seed{seed}_{schedule}.log'
        command = [sys.executable, str(Path(__file__).resolve()), '--worker',
                   '--seed', str(seed), '--schedule', schedule]
        for name in ('source_root', 'reference_root', 'control_root', 'pixel_cache', 'output_root'):
            command.extend(['--'+name.replace('_','-'), str(getattr(a,name))])
        print(f'START seed={seed} {schedule}', flush=True)
        with path.open('x') as handle:
            result = subprocess.run(command, env=env, cwd=a.source_root,
                                    stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Failed seed={seed} {schedule}; see {path}')
        print(f'DONE seed={seed} {schedule}', flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futures = [pool.submit(launch, seed, schedule) for seed in a.seeds
                   for schedule in ('abrupt', 'linear')]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    assert source_hashes(a.source_root) == hashes
    print(f'Completed seeds {a.seeds}; source unchanged.', flush=True)


if __name__ == '__main__':
    main()
