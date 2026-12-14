import torch
import torch.nn as nn
import torch.distributions as distributions

from ..history import StepLogger


class StickBreakingPrior(nn.Module):
    def __init__(self, k_max, alpha, baseline_b=0.0):
        super().__init__()
        self.k_max = k_max
        # TODO: fixed alpha, no learnable variational parameters for now
        self.register_buffer("alpha", torch.tensor(
            float(alpha), dtype=torch.float32))
        # Song et al. ddCRP constant baseline b added to each OLD cause's count at
        # read-out (config.crp_baseline_b). See crp_prior_probs / the SR mechanism.
        self.register_buffer("baseline_b", torch.tensor(
            float(baseline_b), dtype=torch.float32))

    def stick_break(self):
        pi = torch.zeros(self.k_max, device=self.alpha.device,
                         dtype=self.alpha.dtype)
        v = torch.zeros(self.k_max - 1, device=self.alpha.device,
                        dtype=self.alpha.dtype)
        for i in range(self.k_max - 1):
            draw = distributions.Beta(1, self.alpha).sample()
            v[i] = draw
            for j in range(i):
                draw *= (1 - v[j])
            pi[i] = draw
        pi[-1] = torch.clamp(1 - torch.sum(pi[:-1]), min=0)
        return pi / torch.sum(pi)

    def expected_probs(self):
        p = 1.0 / (1.0 + self.alpha)
        r = self.alpha / (1.0 + self.alpha)

        k_idx = torch.arange(
            self.k_max - 1, device=self.alpha.device, dtype=self.alpha.dtype)
        head = p * r.pow(k_idx)
        tail = r.pow(self.k_max - 1)

        p_z = torch.cat([head, tail.unsqueeze(0)])

        log = StepLogger.instance()
        log.add_per_cause("p_z", p_z)
        log.add(alpha=float(self.alpha.item()), prior_kind=0)  # 0 = stick
        return p_z

    def expected_log_probs(self):
        """log E[π_k] — stable version for KL computation."""
        log_p = -torch.log1p(self.alpha)
        log_r = torch.log(self.alpha) - torch.log1p(self.alpha)

        k_idx = torch.arange(
            self.k_max - 1, device=self.alpha.device, dtype=self.alpha.dtype)
        head = log_p + k_idx * log_r
        tail = (self.k_max - 1) * log_r

        log_p_z = torch.cat([head, tail.unsqueeze(0)])
        StepLogger.instance().add_per_cause("log_prior", log_p_z)
        return log_p_z

    def crp_prior_probs(self, counts, new_idx):
        """CRP prior probabilities from counts, with Song's constant baseline b on each OLD
        cause (config.crp_baseline_b):
        p_k   = (N_k + b) / (N + new_idx·b + α)   for k < new_idx
        p_new = α / (N + new_idx·b + α)
        b=0 = plain CRP. Applied at read-out (not stored), so the post-extinction washout
        (N_k→0) reverts old causes to b-parity -> SR."""
        k_max = len(counts)
        N = counts.sum()
        b = self.baseline_b
        p = torch.zeros(k_max, device=counts.device, dtype=counts.dtype)

        if new_idx >= k_max:
            # Capacity boundary: all slots are existing causes and alpha is absent.
            denominator = N + k_max * b
            if denominator.item() == 0.0:
                # Plain CRP (b=0) has no preference once every decayed count has
                # vanished. With no new slot available, use symmetry over the
                # existing causes instead of dividing zero by zero.
                p.fill_(1.0 / k_max)
            else:
                p[:] = (counts + b) / denominator
                p = p / torch.sum(p)
            log = StepLogger.instance()
            log.add_per_cause("p_z", p)
            log.add(
                alpha=float(self.alpha.item()),
                prior_kind=1,
                counts_total=float(N.item()),
                denominator=float(denominator.item()),
            )
            return p

        denominator = N + new_idx * b + self.alpha

        p[:new_idx] = (counts[:new_idx] + b) / denominator
        p[new_idx] = self.alpha / denominator

        # ensure remainder is small epsilon for KL safety
        epsilon = 1e-9
        for i in range(new_idx + 1, k_max):
            p[i] = epsilon

        p = p / torch.sum(p)

        log = StepLogger.instance()
        log.add_per_cause("p_z", p)
        log.add(
            alpha=float(self.alpha.item()),
            prior_kind=1,  # 1 = ddcrp
            counts_total=float(N.item()),
            denominator=float(denominator.item()),
        )
        return p

    def crp_prior_log_probs(self, counts, new_idx):
        """
        Compute stable log probabilities for the CRP prior.
        """
        p = self.crp_prior_probs(counts, new_idx)
        log_p = torch.log(p + 1e-12)
        StepLogger.instance().add_per_cause("log_prior", log_p)
        return log_p
