import math

import torch
import torch.nn as nn

from ..config import OBS_DECODER_STD
from ..history import StepLogger


class ObsDecoder(nn.Module):
    """One invariant-CS Gaussian, broadcast over the currently scored causes."""

    def __init__(self, x_dim):
        super().__init__()
        self.mu = nn.Parameter(torch.zeros(x_dim))
        self.log_std = nn.Parameter(torch.log(torch.tensor(float(OBS_DECODER_STD))))

    def forward(self, z_eye):
        mu = self.mu.unsqueeze(0).expand(z_eye.shape[0], -1)

        log = StepLogger.instance()
        with torch.no_grad():
            log.add_per_cause("dec_mu", mu.mean(dim=-1))
            log.add_per_cause("dec_mu_std", mu.std(dim=-1))
            log.add_per_cause("dec_mu_min", mu.min(dim=-1).values)
            log.add_per_cause("dec_mu_max", mu.max(dim=-1).values)
            log.add_per_cause("dec_mu_norm", mu.norm(dim=-1))
            log.add(
                log_std=float(self.log_std.detach().item()),
                obs_std=float(torch.exp(self.log_std).detach().item()),
            )
        return mu, self.log_std


class CauseSpecificObsDecoder(nn.Module):
    """Independent isotropic Gaussians for existing and candidate causes.

    Unused cause rows retain the N(0, OBS_DECODER_STD**2 I) prediction. They
    learn only after admission, when committed posterior mass is nonzero.
    No candidate is fitted to the current cue before its splitting score.
    """

    def __init__(self, x_dim, k_max):
        super().__init__()
        self.mu = nn.Parameter(torch.zeros(k_max, x_dim))
        self.log_std = nn.Parameter(torch.full(
            (k_max, 1), math.log(float(OBS_DECODER_STD))))

    def forward(self, z_eye):
        mu = z_eye @ self.mu
        log_std = z_eye @ self.log_std
        log = StepLogger.instance()
        with torch.no_grad():
            log.add_per_cause("dec_mu", mu.mean(dim=-1))
            log.add_per_cause("dec_mu_std", mu.std(dim=-1))
            log.add_per_cause("dec_mu_min", mu.min(dim=-1).values)
            log.add_per_cause("dec_mu_max", mu.max(dim=-1).values)
            log.add_per_cause("dec_mu_norm", mu.norm(dim=-1))
            log.add_per_cause("dec_log_std", log_std.squeeze(-1))
            log.add_per_cause("dec_obs_std", log_std.exp().squeeze(-1))
        return mu, log_std


class RewardDecoder(nn.Module):
    """Cause-specific Pavlovian shock logits: p(shock | cause)."""

    def __init__(self, k_max, r_dim, base_init_p):
        super().__init__()
        base_logit = math.log(base_init_p / (1.0 - base_init_p))
        self.base = nn.Parameter(base_logit * torch.ones(k_max, r_dim))

    def forward(self, z_eye):
        r_recon = z_eye @ self.base

        log = StepLogger.instance()
        with torch.no_grad():
            shock_logit = r_recon.squeeze(-1)
            log.add_per_cause("shock_logit", shock_logit)
            log.add_per_cause("dec_pshock", torch.sigmoid(shock_logit))
        return r_recon
