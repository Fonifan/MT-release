import torch.nn as nn

from ..history import StepLogger


class InferenceNet(nn.Module):
    """Learned per-cause amortized inference operator g_phi (the deep posterior).

    Applied SYMMETRICALLY per cause on that cause's features [amortized encoder logit f_phi(h_t)_k,
    reward log-likelihood, p_shock], so it generalises to dynamically-created causes (a fresh cause
    is just another feature row). It LEARNS how to fuse the amortized encoder signal with the reward
    evidence into an assignment logit; the CRP log-prior is added structurally by the manager and an
    EMA of the output is the temporal-accumulation clock. Trained end-to-end by the ELBO (q_z weights
    the recon): the shock features are detached (decoders trained only by the recon) but the encoder
    logit carries gradient, so g_phi AND the RNN encoder are both load-bearing. The fast dedicated
    learning rate improves its within-episode cold start but does not eliminate seed sensitivity."""

    def __init__(self, n_features, hidden=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, feats):
        # feats: [K, n_features] (detached evidence per cause) -> [K] assignment logits.
        return self.net(feats).squeeze(-1)


class Posterior(nn.Module):
    def __init__(self, hidden_size, k_max):
        super().__init__()
        self.logits_layer = nn.Linear(hidden_size, k_max)

    def forward(self, h_t):
        """Return the amortized logits f_phi(h_t). The manager combines these
        with the semi-amortized likelihood/prior guidance and applies the
        softmax, so q_z is logged there (not here)."""
        logits = self.logits_layer(h_t)
        StepLogger.instance().add_per_cause("posterior_logits", logits.squeeze(0))
        return logits
