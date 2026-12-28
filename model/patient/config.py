from dataclasses import dataclass


K_MAX = 8
OBS_DECODER_STD = 1
SPLIT_PENALTY_LAMBDA = 2
ELBO_BETA = 1.0
ACTOR_CRITIC_GAMMA = 0.9
N_ACTIONS = 2
ACTOR_STATE_MODES = ("full_belief", "expected_shock")
ACTOR_CREDIT_MODES = ("counterfactual", "td")
ENTROPY_MODES = ("fixed", "adaptive")
ACTOR_OPTIMIZERS = ("adam", "rmsprop")
PRIOR_TYPES = ("ddcrp", "stick_breaking")
ENCODER_TYPES = ("lstm", "transformer")
OBS_POOLS = ("mean", "sum")
EXTINCTION_SCHEDULES = ("abrupt", "linear")
OBS_TYPES = ("feature", "gaussian")
OBS_DECODER_TYPES = ("shared", "cause_specific")

# Independent stochastic domains.  Environment reset must not reseed model or
# policy randomness, and observation draw count must not alter the US sequence.
SEED_DOMAIN_OFFSETS = {
    "initialization": 0,
    "observation": 10_000,
    "shock": 20_000,
    "policy": 30_000,
    "policy_initialization": 40_000,
    "policy_replicas": 50_000,
}


def domain_seed(seed: int, domain: str) -> int:
    return int(seed) + SEED_DOMAIN_OFFSETS[domain]


@dataclass
class PatientEnvConfig:
    # Model/training params
    x_dim: int = 512
    r_dim: int = 1
    hidden_size: int = 32
    actor_critic_hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.0
    encoder_type: str = "lstm"
    transformer_num_layers: int = 1
    transformer_num_heads: int = 4
    transformer_feedforward_dim: int = 512
    transformer_cache_size: int = 64
    # Separate only for the Transformer fairness pilot. The LSTM path retains
    # the historical shared cfg.lr optimizer grouping exactly.
    transformer_encoder_lr: float = 1e-3
    k_max: int = K_MAX
    prior_alpha: float = 0.9  # CRP concentration (new-cause weight in the prior)
    prior_type: str = "ddcrp"  # "ddcrp" (soft-count CRP, decayed) or "stick_breaking" (count-free DP prior)
    counts_decay: float = 0.98  # ddCRP temporal-locality EMA (= Song's exponential kernel); 1.0 = pure CRP
    # Shared evidence-accumulation horizon. q_z routes on an EMA of g_phi's per-cause logits, and
    # the structural split uses an EMA of its raw Eq. 10 gap. The raw AND accumulated split gaps
    # must be positive: interspersed shocks keep gradual extinction below threshold, whereas a
    # sustained no-shock run eventually splits abrupt extinction. This is the abrupt/gradual
    # DISSOCIATION clock. ema = d·ema + (1-d)·evidence. 0.0 = instantaneous; higher = longer
    # horizon / stickier.
    belief_ema_decay: float = 0.8
    # ddCRP constant baseline b (Song spontaneous-recovery mechanism), added to each OLD cause
    # at prior READ-OUT (not stored in counts): p_k = (N_k + b)/(N + n_active·b + α); p_new =
    # α/(…). Over the post-extinction delay the counts wash out (N_k→0) and the prior reverts to
    # b-parity → danger/safe re-equalize → fear returns. Inert during training (b ≪ steady-state
    # count). 0.0 = plain CRP (no SR). prior_type="ddcrp" only.
    crp_baseline_b: float = 5.0
    # Declared protocol gaps normally age ddCRP counts. The continuation-only
    # intervention disables only this gap-wise decay; ordinary per-trial decay
    # and clearing of the within-block routing/splitting accumulators remain.
    decay_counts_during_declared_delays: bool = True
    # Explicit Bernoulli prior predictive for a genuinely fresh cause. It is independent
    # of the ddCRP retrieval baseline and count-decay timescale.
    reward_base_init_p: float = 0.1875
    # --- Scale knobs (defaults = the natural-scale baseline: mean obs + small reward) ---
    # Per-cause reward weight in the likelihood / guidance / split gap. <0 → x_dim (the legacy ×512
    # mechanism that makes belief HARD via softmax saturation — kept as a fallback toggle).
    reward_weight: float = 3.0
    # Objective weights. elbo_beta scales KL(q(z)||p(z)); split_penalty_lambda is charged
    # exactly once on an accepted candidate and does not enter the pre-update split decision.
    elbo_beta: float = ELBO_BETA
    split_penalty_lambda: float = SPLIT_PENALTY_LAMBDA
    # Obs-likelihood reduction over x_dim: "sum" treats the 512-d CS as 512 independent
    # observations; the default "mean" treats the invariant CS as one O(1) stimulus.
    obs_pool: str = "mean"
    # The retained paper uses one shared Gaussian. The cause-specific variant
    # learns a mean vector and isotropic variance for each persistent cause.
    obs_decoder_type: str = "shared"
    lr: float = 1e-3
    # Learning rate of the per-cause shock logits, learned by plain SGD (thesis: Adam, 0.05).
    # One update is reward_decoder_lr * reward_weight * q(z=k) * (shock - p_shock_k).
    reward_decoder_lr: float = 0.048
    # Faster LR for the learned inference net g_phi (InferenceNet): its assignment logits are few
    # params, and the shared 1e-3 is too slow to amortize the routing map within one episode. The
    # seed-24 sensitivity + superposition screens promoted 0.2 together with belief_ema_decay=0.8
    # and crp_baseline_b=5. This is the best clean seed-24 configuration, not yet a multi-seed
    # optimum; see phase1_experiments.md and
    # experiments/patient/specs/patient_super_grid.json.
    infer_net_lr: float = 0.2
    actor_lr: float = 7e-4
    critic_lr: float = 1e-3
    # Optimizer choices remain conventional A2C variants. Adam's default long
    # second-moment horizon can impede rapid contingency reversals, while
    # RMSprop is the canonical optimizer used by many synchronous A2C setups.
    actor_optimizer: str = "rmsprop"
    actor_rmsprop_alpha: float = 0.99
    actor_optimizer_epsilon: float = 1e-5
    actor_critic_gamma: float = ACTOR_CRITIC_GAMMA
    entropy_coeff: float = 0.5
    # "adaptive" learns log(alpha) toward a phase-independent target entropy;
    # entropy_coeff is then the initial alpha rather than a fixed coefficient.
    entropy_mode: str = "adaptive"
    target_entropy_fraction: float = 0.7
    entropy_lr: float = 1e-2
    entropy_coeff_min: float = 1e-4
    entropy_coeff_max: float = 10.0
    # Optional LayerNorm after each actor hidden projection. This bounds the
    # activation magnitude created by the deliberately salient belief block
    # while leaving the critic architecture and the policy inputs unchanged.
    actor_hidden_layer_norm: bool = True
    # Actor-credit rule. "counterfactual" is the retained exact same-trial binary
    # comparison; "td" is one-step advantage actor-critic using the executed action.
    # TD is the selected default; counterfactual remains an explicit comparison mode.
    actor_credit_mode: str = "td"
    # The raw TD error is always logged and detached before entering the actor
    # loss. TD credit uses a persistent running-RMS scale.
    advantage_rms_decay: float = 0.9
    advantage_rms_epsilon: float = 1e-8
    # Number of independently sampled, actually rewarded action replicas at the
    # same pre-US state. Unlike temporal batching, this retains one optimizer
    # update per environment trial and estimates the on-policy action expectation.
    # 1 (thesis: 32): the actor learns only from the action it took. Replicas of a trial whose
    # US was hidden by avoidance would have to be rewarded with an outcome nobody saw.
    policy_action_replicas: int = 1
    # Counterfactual-mode normalization: make shock->avoid and omission->approach
    # have equal update strength. False weights the target by the literal gap between
    # the configured shock and avoidance costs. The critic always regresses raw returns.
    normalize_advantage: bool = True
    # Scale the k_max belief against the x_dim obs in the actor/critic input so the actor is
    # belief-conditioned, not drowned by the 512-d obs (with an invariant CS the belief is the
    # only action-relevant signal). The selected value matches the belief block's norm to the
    # observation block; 1.0 leaves belief comparatively weak. AC inputs only — it does not
    # touch the generative model or freezing readout.
    belief_input_scale: float = 32.0
    # POLICY-STATE ABLATION. "full_belief" preserves the corrected baseline and feeds
    # b_pred to the actor. "expected_shock" feeds rho=sum_k b_pred(k)*p(shock|k), the
    # uncalibrated freezing readout, in slot 0 with all other slots zero. The actor shape,
    # initialization, critic input (full b_pred), and actor-credit rule stay matched.
    actor_state_mode: str = "full_belief"
    # Data generation params
    acquisition_steps: int = 150        # Pavlovian: the avoidance response is not available
    avoidance_steps: int = 100          # avoidance learning: same contingency, response available
    extinction_steps: int = 850
    calm_steps: int = 50

    x_mean_acq: float = 1.0
    x_mean_ext: float = 1.0
    x_noise_std: float = 0.2

    p_shock_acq: float = 1.0
    p_shock_ext: float = 0.0
    p_shock_calm: float = 0.0

    # Continuation test protocols (see protocols.py). Unused during acq+ext training.
    # Reacquisition is an independent experimental contingency. Keep it explicit rather
    # than inheriting p_shock_acq so paired probes remain matched even when acquisition
    # settings are varied in a future experiment.
    p_shock_reacq: float = 1.0
    reminder_steps: int = 15            # reinstatement: shocks with the CS present (Song: 35). Both
                                        # schedules gain about equally: abrupt by reactivating the old
                                        # cause, gradual by relearning its single cause.
    p_shock_reminder: float = 1.0       # reinstatement: shock prob during the reminder
    # Song test delays in steps. The short delay is shared everywhere (reinstatement D1 == D2 == SR's
    # pre-memory-test delay == memory-test length) and must be << the long SR delay.
    short_delay_steps: int = 40        # D1 = D2 = memory-test length (the "~1 day" scale)
    sr_delay_steps: int = 1000          # D_SR, the long SR delay (the "~1 month" scale) >> short
    reacq_delay_steps: int = 1000       # matched pre-reacquisition delay for both schedules
    reacq_steps: int = 50               # matched rapid-reacquisition block length

    # Extinction transition shape: "abrupt" or "linear"
    extinction_schedule: str = "abrupt"
    shock_cost: float = 10.0
    avoid_cost: float = 1.0
    # An avoided trial hides its US from the generative model and the policy. False is the
    # control in which avoidance removes the cost of the shock but not the evidence.
    avoid_hides_outcome: bool = True
    # Is the avoidance response available during extinction? False = response prevention.
    avoid_available_ext: bool = True
    # ... and in the continuation tests? The reinstatement reminder is always inescapable.
    avoid_available_test: bool = True

    # Phase 3 (high-dim feature observations)
    obs_type: str = "feature"           # "feature" (adopted, Phase 3) or "gaussian" (legacy Phase 1)
    feature_cache_path: str = "data/cs_features.pt"
    feature_noise_std: float = 0.1      # within-CS perceptual variance (standardized space)

    seed: int = 24

    def __post_init__(self):
        if not 0.0 < self.reward_base_init_p < 1.0:
            raise ValueError("reward_base_init_p must lie strictly between zero and one")
        if self.elbo_beta < 0.0:
            raise ValueError("elbo_beta must be nonnegative")
        if self.split_penalty_lambda < 0.0:
            raise ValueError("split_penalty_lambda must be nonnegative")
        choices = {
            "actor_state_mode": ACTOR_STATE_MODES,
            "actor_credit_mode": ACTOR_CREDIT_MODES,
            "entropy_mode": ENTROPY_MODES,
            "actor_optimizer": ACTOR_OPTIMIZERS,
            "prior_type": PRIOR_TYPES,
            "encoder_type": ENCODER_TYPES,
            "obs_pool": OBS_POOLS,
            "extinction_schedule": EXTINCTION_SCHEDULES,
            "obs_type": OBS_TYPES,
            "obs_decoder_type": OBS_DECODER_TYPES,
        }
        for field, allowed in choices.items():
            value = getattr(self, field)
            if value not in allowed:
                raise ValueError(
                    f"{field} must be one of {allowed}, got {value!r}"
                )
        if self.hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        if self.transformer_num_layers < 1:
            raise ValueError("transformer_num_layers must be at least one")
        if self.transformer_num_heads < 1:
            raise ValueError("transformer_num_heads must be at least one")
        if (
            self.encoder_type == "transformer"
            and self.hidden_size % self.transformer_num_heads != 0
        ):
            raise ValueError("hidden_size must be divisible by transformer_num_heads")
        if self.transformer_feedforward_dim < 1:
            raise ValueError("transformer_feedforward_dim must be positive")
        if self.transformer_cache_size < 1:
            raise ValueError("transformer_cache_size must be at least one")
        if self.transformer_encoder_lr <= 0.0:
            raise ValueError("transformer_encoder_lr must be positive")
        if not 0.0 <= self.advantage_rms_decay < 1.0:
            raise ValueError("advantage_rms_decay must lie in [0, 1)")
        if self.advantage_rms_epsilon <= 0.0:
            raise ValueError("advantage_rms_epsilon must be positive")
        if not 0.0 <= self.actor_rmsprop_alpha < 1.0:
            raise ValueError("actor_rmsprop_alpha must lie in [0, 1)")
        if self.actor_optimizer_epsilon <= 0.0:
            raise ValueError("actor_optimizer_epsilon must be positive")
        if self.policy_action_replicas < 1:
            raise ValueError("policy_action_replicas must be at least one")
        if not 0.0 < self.target_entropy_fraction <= 1.0:
            raise ValueError("target_entropy_fraction must lie in (0, 1]")
        if self.entropy_lr <= 0.0:
            raise ValueError("entropy_lr must be positive")
        if self.entropy_mode == "adaptive" and self.entropy_coeff <= 0.0:
            raise ValueError("adaptive entropy_coeff must be positive")
        if self.entropy_mode == "fixed" and self.entropy_coeff < 0.0:
            raise ValueError("fixed entropy_coeff must be nonnegative")
        if not 0.0 < self.entropy_coeff_min < self.entropy_coeff_max:
            raise ValueError(
                "entropy coefficient bounds must satisfy 0 < min < max"
            )
