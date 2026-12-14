import torch
import torch.distributions as distributions

from ..history import StepLogger


# ELBO
def per_cause_log_joint(
    x_t,            # [x_dim]
    s_t,            # scalar (0/1 shock indicator)
    mu_k,           # [K, x_dim]
    log_std_k,      # shared scalar or cause-specific [K, 1]
    shock_logit_k,  # [K] or [K, 1]
    reward_weight,  # scalar
    obs_pool,       # "sum" (×x_dim-inflated) or "mean" (obs O(1)); see config.obs_pool
):
    """Per-cause log p(x_t, s_t | z=k). Pure (no logging): shared by recon_term (the ELBO)
    and the manager's semi-amortized guidance, so both read the same likelihood + weighting.
    The shock Bernoulli log-prob is scaled by reward_weight to balance the single shock bit
    against the observation score. obs_pool="mean" averages the observation log-prob over
    x_dim instead of summing it. Returns joint, observation, weighted-shock and raw-shock
    scores, each shaped [K]."""
    # Preserve an explicit cause axis at the k_max=1 boundary. ``squeeze``
    # turns a length-one vector into a scalar when the manager has already
    # removed the reward dimension.
    shock_logit_k = shock_logit_k.reshape(-1)         # [K]
    std_k = torch.exp(log_std_k)

    # Observation likelihood: log p(x_t | z=k)
    x_rep = x_t.unsqueeze(0).expand_as(mu_k)          # [K, x_dim]
    obs_dist = distributions.Normal(loc=mu_k, scale=std_k)
    log_p_x_full = obs_dist.log_prob(x_rep)           # [K, x_dim]
    if obs_pool == "mean":
        log_p_x_k = log_p_x_full.mean(dim=-1)
    elif obs_pool == "sum":
        log_p_x_k = log_p_x_full.sum(dim=-1)
    else:
        raise ValueError(f"unknown obs_pool {obs_pool!r}")

    # Shock likelihood: log p(s_t | z=k), weighted by reward_weight.
    s_rep = s_t.float().reshape(-1).expand_as(shock_logit_k)  # [K]
    rew_dist = distributions.Bernoulli(logits=shock_logit_k)
    log_p_r_k_unscaled = rew_dist.log_prob(s_rep)     # [K]
    log_p_r_k = log_p_r_k_unscaled * reward_weight    # [K]

    log_p_joint_k = log_p_x_k + log_p_r_k             # [K]
    return log_p_joint_k, log_p_x_k, log_p_r_k, log_p_r_k_unscaled


def recon_term(
    q_z,            # [K]
    x_t,            # [x_dim]
    s_t,            # scalar (0/1 shock indicator)
    mu_k,           # [K, x_dim]
    log_std_k,      # shared scalar or cause-specific [K, 1]
    shock_logit_k,  # [K] or [K, 1]
    reward_weight,
    obs_pool,
):
    log = StepLogger.instance()

    log_p_joint_k, log_p_x_k, log_p_r_k, log_p_r_k_unscaled = per_cause_log_joint(
        x_t, s_t, mu_k, log_std_k, shock_logit_k, reward_weight=reward_weight, obs_pool=obs_pool
    )
    recon = torch.sum(q_z * log_p_joint_k)            # scalar

    log.add_per_cause("log_p_x", log_p_x_k)
    log.add_per_cause("log_p_r", log_p_r_k)
    log.add_per_cause("log_p_r_unscaled", log_p_r_k_unscaled)
    log.add_per_cause("log_p_joint", log_p_joint_k)
    # log_std / obs_std are logged by ObsDecoder.forward.
    log.add(recon=float(recon.item()))

    return recon


# KL prior
def kl_divergence(q_z, p_z):
    return torch.distributions.kl_divergence(
        distributions.Categorical(probs=q_z),
        distributions.Categorical(probs=p_z)
    )


def elbo(
    q_z,
    p_z,
    x_t,
    s_t,
    mu_k,
    log_std_k,
    shock_logit_k,
    reward_weight,
    obs_pool,
    elbo_beta,
):
    recon = recon_term(
        q_z, x_t, s_t, mu_k, log_std_k, shock_logit_k, reward_weight=reward_weight, obs_pool=obs_pool
    )
    kl = kl_divergence(q_z, p_z)
    beta_kl = elbo_beta * kl
    elbo_value = recon - beta_kl

    StepLogger.instance().add(
        kl=float(kl.item()),
        beta_kl=float(beta_kl.item()),
        elbo=float(elbo_value.item()),
        elbo_beta=float(elbo_beta),
    )
    return elbo_value


# Split penalty: charge Eq. 8 only when this trial actually spawns a cause.
def split_penalty(q_z, spawned_index, split_penalty_lambda):
    spawned_mass = (
        torch.zeros((), device=q_z.device, dtype=q_z.dtype)
        if spawned_index is None
        else q_z[spawned_index]
    )
    penalty = split_penalty_lambda * spawned_mass

    StepLogger.instance().add(
        split_pen=float(penalty.item()),
        split_pen_lambda=float(split_penalty_lambda),
        inactive_mass=float(spawned_mass.item()),
    )
    return penalty


def loss(
    q_z,
    p_z,
    x_t,
    s_t,
    mu_k,
    log_std_k,
    shock_logit_k,
    spawned_index,
    reward_weight,
    obs_pool,
    elbo_beta,
    split_penalty_lambda,
):
    elbo_value = elbo(
        q_z,
        p_z,
        x_t,
        s_t,
        mu_k,
        log_std_k,
        shock_logit_k,
        reward_weight=reward_weight,
        obs_pool=obs_pool,
        elbo_beta=elbo_beta,
    )
    split_pen = split_penalty(q_z, spawned_index, split_penalty_lambda)
    total = -(elbo_value - split_pen)

    StepLogger.instance().add(loss=float(total.item()))
    return total


def state_splitting_criterion(
    q_z,
    log_p_joint_k,
    active_causes,
    log_prior,
    previous_gap_ema,
    ema_decay,
):
    """Decide whether to spawn a new cause this step.

    The raw gap is the would-be-new slot's log p(x,r|z=new) + log p(z=new) minus the best
    active slot's log p(x,r|z=k), matching proposal Eq. 10 without an additional numeric
    margin. The split fires only when both the current raw gap and its temporal EMA are
    positive. This makes the declared evidence-accumulation clock load-bearing: one
    surprising omission can make instantaneous evidence positive, while interspersed shocks
    pull the accumulator back; a sustained omission run eventually crosses zero.
    """
    log = StepLogger.instance()
    new_idx = len(active_causes)
    n_active = new_idx

    if new_idx >= len(log_p_joint_k):
        log.add(
            split_now=False,
            n_active=n_active,
            q_new=0.0,
            best_active_q=float("-inf"),
            split_gap_ema=float("nan"),
            split_evidence_ready=False,
            new_score=float("-inf"),
            best_active=float("-inf"),
            gap=float("nan"),
            split_threshold=float("nan"),
        )
        return False, None

    threshold = log_prior[new_idx]
    new_score_val = (log_p_joint_k[new_idx] + threshold).item()
    best_active_val = (
        torch.max(log_p_joint_k[:new_idx]).item() if new_idx > 0 else float("-inf")
    )
    q_new = q_z[new_idx]
    best_active_q = (
        torch.max(q_z[:new_idx]) if new_idx > 0 else q_new.new_tensor(float("-inf"))
    )
    gap = new_score_val - best_active_val
    if new_idx == 0:
        gap_ema = float("inf")
    elif previous_gap_ema is None:
        gap_ema = gap
    else:
        gap_ema = float(ema_decay) * float(previous_gap_ema) + (
            1.0 - float(ema_decay)
        ) * gap
    accumulated_evidence_ready = gap_ema > 0.0
    split_now = gap > 0.0 and accumulated_evidence_ready

    log.add(
        split_now=bool(split_now),
        n_active=n_active,
        q_new=float(q_new.item()),
        best_active_q=float(best_active_q.item()),
        split_gap_ema=float(gap_ema),
        split_evidence_ready=bool(accumulated_evidence_ready),
        new_score=float(new_score_val),
        best_active=float(best_active_val),
        gap=float(gap),
        split_threshold=float(threshold.item()),
    )
    return bool(split_now), float(gap_ema)
