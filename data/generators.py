"""Observation samplers: x_mean -> (x_t, info).

These turn the schedule's per-step distribution params into an actual observation.
`GaussianDataGenerator` fabricates a Gaussian blob (Phase-1 stand-in);
`FeatureDataGenerator` replays cached frozen-ResNet18 CS features (Phase 3). The
config is duck-typed (only attribute access), so this module has no dependency on
the model package. `make_generator` picks one from `cfg.obs_type`.
"""
import torch
from .cs_stimuli import CS_IDS


class DataGenerator:
    """Sampler for the CS observation channel only."""

    def reset(self, seed=None):
        raise NotImplementedError

    def generate(self, x_mean):
        raise NotImplementedError


class GaussianDataGenerator(DataGenerator):
    def __init__(self, config):
        self.cfg = config
        self._rng = None

    def reset(self, seed=None):
        if self._rng is None:
            self._rng = torch.Generator()
        if seed is not None:
            self._rng.manual_seed(int(seed))

    def generate(self, x_mean):
        if self._rng is None:
            self.reset()

        x_mean_t = torch.as_tensor(float(x_mean), dtype=torch.float32)
        noise = torch.randn(self.cfg.x_dim, generator=self._rng)
        x_t_vec = x_mean_t + self.cfg.x_noise_std * noise

        info = {
            "x_mean_env": float(x_mean),
        }
        return x_t_vec.detach(), info


class FeatureDataGenerator(DataGenerator):
    """Replays cached, standardized ResNet18 CS features keyed by a CS code.

    The schedule's `x_mean` is a CS *code* (see data.cs_stimuli.CS_CODES); it is
    snapped to the nearest known code. The CS is invariant across phases, so only
    p_shock differs between acquisition and extinction.
    """

    def __init__(self, config):
        self.cfg = config
        cache = torch.load(config.feature_cache_path, weights_only=False)
        assert cache["x_dim"] == config.x_dim, (
            f"feature cache x_dim={cache['x_dim']} != cfg.x_dim={config.x_dim}"
        )
        gmean, gscale = cache["global_mean"], cache["global_scale"]
        self._std_feat = {                       # cs_id -> standardized [x_dim]
            cs: (cache["mean"][cs] - gmean) / gscale for cs in CS_IDS
        }
        # Keep historical normalization while excluding the unused context cue.
        self._codes = {code: cs for code, cs in cache["cs_codes"].items() if cs in CS_IDS}
        self._rng = None

    def reset(self, seed=None):
        if self._rng is None:
            self._rng = torch.Generator()
        if seed is not None:
            self._rng.manual_seed(int(seed))

    def _cs_for(self, x_mean):
        code = min(self._codes, key=lambda c: abs(c - float(x_mean)))
        return self._codes[code]

    def generate(self, x_mean):
        if self._rng is None:
            self.reset()
        cs_id = self._cs_for(x_mean)
        base = self._std_feat[cs_id]                                  # [x_dim]
        noise = torch.randn(self.cfg.x_dim, generator=self._rng)
        x_t_vec = base + self.cfg.feature_noise_std * noise
        info = {"x_mean_env": float(x_mean), "cs_id": cs_id}
        return x_t_vec.detach(), info


def make_generator(config):
    """Factory: pick the observation sampler from cfg.obs_type."""
    if config.obs_type == "feature":
        return FeatureDataGenerator(config)
    if config.obs_type == "gaussian":
        return GaussianDataGenerator(config)
    raise ValueError(f"unknown obs_type {config.obs_type!r}")
