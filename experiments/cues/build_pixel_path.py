#!/usr/bin/env python3
"""Encode every extinction pixel blend using fixed retained normalization."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--image-root', type=Path, required=True)
    p.add_argument('--output-root', type=Path,
                   default=Path(__file__).resolve().parents[2] / 'outputs/cues/pixel_path')
    p.add_argument('--steps', type=int, default=850)
    a = p.parse_args()
    a.output_root.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(a.source_root.resolve()))
    from data.feature_cache import load_resnet18_encoder, _extract
    from data.image_io import load_image_file
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cache_path = a.source_root / 'data/cs_features.pt'
    original_hash = sha(cache_path)
    assert original_hash == '06f4e514344c9f9be4db69cb6f1a25b209d9ff0fb3200f26b6bb1c10c0a27044'
    cache = torch.load(cache_path, weights_only=False)
    images = {name: load_image_file(name, a.image_root / filename).image
              for name, filename in [('cs_plus', 'cs_plus.jpeg'), ('cs_minus', 'cs_minus.png')]}
    encoder = load_resnet18_encoder()
    alpha = torch.linspace(0., 1., a.steps)
    features = []
    with torch.inference_mode():
        for i, fraction in enumerate(alpha):
            pixels = (1 - fraction) * images['cs_plus'] + fraction * images['cs_minus']
            features.append(_extract(encoder, pixels))
            if i % 200 == 0:
                print(f'Encoded {i+1}/{a.steps} pixel blends', flush=True)
    raw = torch.stack(features)
    for name, index in [('cs_plus', 0), ('cs_minus', -1)]:
        torch.testing.assert_close(raw[index], cache['mean'][name], rtol=0, atol=0)
    standardized = (raw - cache['global_mean']) / cache['global_scale']
    assert torch.isfinite(standardized).all()
    payload = {'alpha': alpha, 'raw_features': raw, 'features': standardized,
               'global_mean': cache['global_mean'], 'global_scale': cache['global_scale'],
               'endpoints': {name: cache['mean'][name] for name in images},
               'normalization_recomputed': False, 'context_generated': False,
               'image_paths': {name: str((a.image_root / filename).resolve())
                               for name, filename in [('cs_plus', 'cs_plus.jpeg'), ('cs_minus', 'cs_minus.png')]}}
    target = a.output_root / 'pixel_features.pt'
    torch.save(payload, target)
    metadata = {'steps': a.steps, 'method': 'RGB crossfade of canonical original images; frozen ResNet18',
                'normalization': 'Retained global_mean and global_scale, unchanged',
                'endpoints_exact_to_original_cache': True, 'context_generated': False,
                'feature_noise': 'Not in this cache; injected independently per trial during RL',
                'alpha': 'j/(T-1), j=0,...,T-1; first extinction cue CS+, last cue CS-minus',
                'sha256': {'pixel_features': sha(target), 'retained_cache': original_hash,
                           'driver': sha(__file__),
                           **{name: sha(path) for name, path in payload['image_paths'].items()}}}
    assert sha(cache_path) == original_hash
    (a.output_root / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == '__main__':
    main()
