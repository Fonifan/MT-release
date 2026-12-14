"""Check two-cue generation, retained normalization, and unchanged input draws."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from data.cs_stimuli import CS_IDS, CS_CODES, generate_cs_images
from data.feature_cache import build_feature_cache
from data.generators import FeatureDataGenerator
from model.patient.config import PatientEnvConfig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    p.add_argument('--reference-cache', type=Path, default=root / 'data/cs_features.pt')
    p.add_argument('--image-root', type=Path, help='Optional original images for encoder checks')
    p.add_argument('--output-root', type=Path, required=True)
    a = p.parse_args()
    a.output_root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    assert CS_IDS == ('cs_plus', 'cs_minus')
    assert set(CS_CODES.values()) == set(CS_IDS)
    written, _ = generate_cs_images(a.output_root / 'generated')
    assert sorted(written) == ['cs_minus.png', 'cs_plus.png']
    assert not (a.output_root / 'generated/context.png').exists()
    path = root / 'data/pixel_path/pixel_features.pt'
    hashes = json.loads(path.with_name('metadata.json').read_text())['sha256']
    for file, key in [(path, 'pixel_features'), (a.reference_cache, 'retained_cache')]:
        assert hashlib.sha256(file.read_bytes()).hexdigest() == hashes[key]
    original = torch.load(a.reference_cache, weights_only=False)
    blend = torch.load(path, weights_only=False)
    assert blend['features'].shape == (850, 512)
    assert not blend['context_generated'] and not blend['normalization_recomputed']
    for key in ('global_mean', 'global_scale'):
        assert torch.equal(blend[key], original[key])
    for index, cue in [(0, 'cs_plus'), (-1, 'cs_minus')]:
        assert torch.equal(blend['raw_features'][index], original['mean'][cue])
    standardized = (blend['raw_features'] - original['global_mean']) / original['global_scale']
    assert torch.equal(standardized, blend['features'])
    if a.image_root:
        cache, images = build_feature_cache(a.output_root / 'two_cues.pt', a.image_root,
                                            generate_missing=False,
                                            normalization_cache=a.reference_cache)
        assert set(cache['mean']) == set(images) == set(CS_IDS)
        assert not cache['normalization_recomputed']
        for key in ('global_mean', 'global_scale'):
            assert torch.equal(cache[key], original[key])
        for cue in CS_IDS:
            assert torch.equal(cache['mean'][cue], original['mean'][cue])
    cfg = PatientEnvConfig(feature_cache_path=str(a.reference_cache))
    generator = FeatureDataGenerator(cfg)
    assert set(generator._std_feat) == set(generator._codes.values()) == set(CS_IDS)
    generator.reset(seed=123)
    expected_rng = torch.Generator().manual_seed(123)
    for code in (1., -1., 1., -1.):
        cue = CS_CODES[code]
        noise = torch.randn(cfg.x_dim, generator=expected_rng)
        expected = ((original['mean'][cue] - original['global_mean']) /
                    original['global_scale'] + cfg.feature_noise_std * noise)
        actual, info = generator.generate(code)
        assert info['cs_id'] == cue and torch.equal(actual, expected)
    result = {'status': 'PASS', 'only_two_cues_generated': True,
              'no_context_in_active_sampler': True, 'normalization_exact': True,
              'image_encoder_checked': bool(a.image_root), 'original_endpoints_exact': True, 'seeded_sampler_draws_exact': True}
    (a.output_root / 'checks.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
