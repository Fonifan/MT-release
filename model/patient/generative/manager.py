import itertools

import torch
import torch.nn.functional as F

from ..config import PatientEnvConfig
from ..history import StepLogger, log_grad_norms, log_param_norms
from .encoder import PatientEncoder
from .posterior import Posterior, InferenceNet
from .prior import StickBreakingPrior
from .decoders import ObsDecoder, CauseSpecificObsDecoder, RewardDecoder
from .losses import loss, per_cause_log_joint, state_splitting_criterion


class GenerativeManager:
    def __init__(self, config: PatientEnvConfig):
        self.cfg = config

        # Reward weight shared by the ELBO recon, the semi-amortized guidance g_k, and the split
        # criterion — scales the single shock bit against the observation score. A negative config
        # value selects the historical x_dim multiplier; positive values (default: 3) set the
        # weight explicitly.
        self.reward_weight = self.cfg.x_dim if self.cfg.reward_weight < 0 else self.cfg.reward_weight

        self.encoder = PatientEncoder(
            x_dim=self.cfg.x_dim,
            s_dim=self.cfg.r_dim,
            hidden_size=self.cfg.hidden_size,
            num_layers=self.cfg.num_layers,
            dropout=self.cfg.dropout,
            encoder_type=self.cfg.encoder_type,
            transformer_num_layers=self.cfg.transformer_num_layers,
            transformer_num_heads=self.cfg.transformer_num_heads,
            transformer_feedforward_dim=self.cfg.transformer_feedforward_dim,
            transformer_cache_size=self.cfg.transformer_cache_size,
        )
        self.posterior = Posterior(hidden_size=self.cfg.hidden_size, k_max=self.cfg.k_max)
        # Learned per-cause inference operator g_phi (the deep posterior): fuses the amortized
        # encoder logit f_phi(h_t)_k with shock features [loglik, p_shock]; the CRP log-prior is
        # added structurally in _learned_q_z (it pins a cause once its counts drain — prevents
        # runaway unlearning). The encoder logit carries gradient, so the RNN is load-bearing.
        self.infer_net = InferenceNet(n_features=3)
        self.prior = StickBreakingPrior(
            k_max=self.cfg.k_max,
            alpha=self.cfg.prior_alpha,
            baseline_b=self.cfg.crp_baseline_b,  # Song et al. ddCRP baseline -> SR
        )
        if self.cfg.obs_decoder_type == "shared":
            self.decoder_obs = ObsDecoder(x_dim=self.cfg.x_dim)
        elif self.cfg.obs_decoder_type == "cause_specific":
            self.decoder_obs = CauseSpecificObsDecoder(
                x_dim=self.cfg.x_dim, k_max=self.cfg.k_max)
        else:
            raise ValueError(f"unknown obs_decoder_type {self.cfg.obs_decoder_type!r}")
        self.decoder_rew = RewardDecoder(
            k_max=self.cfg.k_max,
            r_dim=self.cfg.r_dim,
            base_init_p=self.cfg.reward_base_init_p,
        )

        # g_phi/infer_net (few assignment-logit params → amortizes the routing map) needs a faster LR
        # than the shared cfg.lr (1e-3), which Adam caps at ~lr/step — too slow to converge within one
        # episode. See config.infer_net_lr; it is the 8/12 neural-posterior fix (CONSTRAINTS.md C6/C9).
        if self.cfg.encoder_type == "lstm":
            shared_parameters = list(itertools.chain(
                self.encoder.parameters(),
                self.posterior.parameters(),
                self.decoder_obs.parameters(),
            ))
            optimizer_groups = [
                {"params": shared_parameters},
                {"params": list(self.infer_net.parameters()), "lr": self.cfg.infer_net_lr},
            ]
        else:
            optimizer_groups = [
                {
                    "params": list(itertools.chain(
                        self.posterior.parameters(),
                        self.decoder_obs.parameters(),
                    ))
                },
                {
                    "params": list(self.encoder.parameters()),
                    "lr": self.cfg.transformer_encoder_lr,
                },
                {"params": list(self.infer_net.parameters()), "lr": self.cfg.infer_net_lr},
            ]
        self.gen_optimizer = torch.optim.Adam(optimizer_groups, lr=self.cfg.lr)
        # The per-cause shock logits learn by plain SGD, i.e. by a delta rule:
        #   logit_k += reward_decoder_lr * reward_weight * q(z=k) * (shock - p_shock_k).
        # Adam's momentum kept changing the value of a cause that was no longer active.
        self.shock_optimizer = torch.optim.SGD(
            self.decoder_rew.parameters(), lr=self.cfg.reward_decoder_lr)

        self.reset_episode()

    def reset_episode(self):
        self.lstm_state = None
        # Start with NO instantiated causes (pure DP/CRP): the first observation spawns
        # cause 0 via the split criterion. Pre-declaring cause 0 with zero counts gave it
        # ~0 CRP prior, so the new-cause slot won at t=0 and spawned a redundant cause.
        self.active_causes = []
        self.counts = torch.zeros(self.cfg.k_max)
        # Two within-block evidence accumulators share belief_ema_decay: learned routing
        # logits and the structural Eq. 10 split gap.
        self._learned_ema = None
        self._split_gap_ema = None
        self._proposed_lstm_state = None
        self._proposed_ema = None
        self._proposed_routing_logits = None

    def full_state(self):
        """Full generative state for a continuation checkpoint: weights + optimizer +
        live episode state (LSTM, counts, active causes, and evidence accumulators)."""
        return {
            "encoder": self.encoder.state_dict(),
            "posterior": self.posterior.state_dict(),
            "infer_net": self.infer_net.state_dict(),
            "prior": self.prior.state_dict(),
            "decoder_obs": self.decoder_obs.state_dict(),
            "decoder_rew": self.decoder_rew.state_dict(),
            "gen_optimizer": self.gen_optimizer.state_dict(),
            "shock_optimizer": self.shock_optimizer.state_dict(),
            "lstm_state": self.lstm_state,
            "counts": self.counts,
            "active_causes": self.active_causes,
            "learned_ema": self._learned_ema,
            "split_gap_ema": self._split_gap_ema,
        }

    def load_full_state(self, d):
        """Restore everything full_state stored: weights, optimizer and live episode state."""
        self.encoder.load_state_dict(d["encoder"])
        self.posterior.load_state_dict(d["posterior"])
        self.infer_net.load_state_dict(d["infer_net"])
        self.prior.load_state_dict(d["prior"])
        self.decoder_obs.load_state_dict(d["decoder_obs"])
        self.decoder_rew.load_state_dict(d["decoder_rew"])
        self.gen_optimizer.load_state_dict(d["gen_optimizer"])
        self.shock_optimizer.load_state_dict(d["shock_optimizer"])
        self.lstm_state = d["lstm_state"]
        self.counts = d["counts"]
        self.active_causes = d["active_causes"]
        self._learned_ema = d.get("learned_ema", None)
        self._split_gap_ema = d.get("split_gap_ema", None)

    def simulate_time_delay(self, delta_t):
        """Age persistent inference state over an explicitly declared trial gap."""
        if delta_t < 0:
            raise ValueError("delta_t must be nonnegative")
        if self._proposed_lstm_state is not None:
            raise RuntimeError("cannot simulate a delay during provisional inference")
        # Decay the counts over the gap (ddCRP exponential kernel). Both causes decay
        # equally — the danger/safe contrast survives; SR comes from the baseline b at
        # read-out as the counts wash out (see crp_prior_probs).
        if self.cfg.decay_counts_during_declared_delays:
            self.counts = (self.cfg.counts_decay ** delta_t) * self.counts
        if delta_t > 0:
            # These EMAs are within-block evidence accumulators, not long-term memory.
            # Carrying extinction-biased evidence unchanged across a declared delay made
            # initial reinforced trials route to safety and produced the freezing dip. With
            # d=0.9, even the shortest canonical gap leaves only d**40 ~= 1.5%, so start
            # the next block fresh instead of retaining tiny, temperature-changing routing
            # logits or a stale structural split trend.
            self._learned_ema = None
            self._split_gap_ema = None

    def skip_trial(self):
        """Pass one trial whose US was not observed. There is nothing to infer or learn
        from; only the ordinary per-trial decay of the ddCRP counts takes place."""
        self.counts = self.cfg.counts_decay * self.counts

    def _learned_q_z(self, posterior_logits, s_t):
        """Learned amortized posterior (the deep posterior):
            q_z = softmax( EMA[ g_phi([f_phi(h_t)_k, loglik_k, p_shock_k]) + log p(z=k | counts) ] )
        over the CRP support (active causes ∪ the single new slot). g_phi (InferenceNet) LEARNS to
        fuse the amortized encoder logit f_phi(h_t) with the shock likelihood into an assignment;
        the CRP log-prior is added STRUCTURALLY (it pins a cause once its counts drain, preventing
        the runaway where a slightly-unlearned danger cause re-attracts mass). The shock features
        are detached (decoders trained by the recon) but the encoder logit carries gradient, so
        g_phi AND the RNN encoder train via q_z in the ELBO. This routing EMA is distinct from
        the parallel Eq. 10 gap EMA that gates structural cause creation in update_generative.
        This method proposes support-local state without mutating it before candidate resolution."""
        log = StepLogger.instance()
        new_idx = len(self.active_causes)
        support = min(new_idx + 1, self.cfg.k_max)
        with torch.no_grad(), log.muted():
            z_eye = torch.eye(self.cfg.k_max)
            shock_logit_k = self.decoder_rew(z_eye).squeeze(-1)
            p_shock_k = torch.sigmoid(shock_logit_k)
            s = torch.as_tensor(s_t, dtype=torch.float32).reshape(())
            loglik_k = torch.distributions.Bernoulli(logits=shock_logit_k).log_prob(
                s.expand_as(shock_logit_k)) * self.reward_weight
            if self.cfg.prior_type == "ddcrp":
                logprior_k = self.prior.crp_prior_log_probs(self.counts, new_idx)
            elif self.cfg.prior_type == "stick_breaking":
                logprior_k = self.prior.expected_log_probs()
            else:
                raise ValueError(f"unknown prior_type {self.cfg.prior_type!r}")
        # f_phi(h_t) keeps its gradient (trains the encoder); shock features are detached.
        f_phi_k = posterior_logits.reshape(self.cfg.k_max)
        feats = torch.stack([f_phi_k, loglik_k, p_shock_k], dim=-1)  # [k_max, 3]
        raw = self.infer_net(feats) + logprior_k  # [k_max]; grad flows to g_phi + encoder
        d = self.cfg.belief_ema_decay
        if d > 0.0:
            prev = self._learned_ema
            ema = torch.zeros_like(raw)
            if prev is None:
                ema[:support] = raw[:support]
            else:
                n_active = len(self.active_causes)
                ema[:n_active] = (
                    d * prev[:n_active] + (1.0 - d) * raw[:n_active]
                )
                if support > n_active:
                    # The one exposed candidate is fresh on every rejected trial.
                    ema[n_active] = raw[n_active]
            raw = ema
            proposed_ema = ema.detach()
        else:
            proposed_ema = None
        out = torch.zeros(self.cfg.k_max)
        out[:support] = F.softmax(raw[:support], dim=-1)
        return out, proposed_ema, raw

    def predictive_belief(self, x_t_vec, elapsed_steps=0):
        """Pre-US cause belief driving action and freezing:
            b_pred(z) = softmax(log P(z | counts))   over the active causes.
        This is the pure CRP prior-predictive, read BEFORE the US (cf. Song). It bypasses the amortized
        f_phi (which ingests the US and is safe-biased, training ending in extinction) AND the
        obs likelihood: on an invariant CS the obs carries ~no cause info, so the count ratio is
        the unbiased predict basis. Returns [k_max] (0 on inactive). x_t_vec is unused (kept for
        stable interface — the predictor may need the observation for a discriminable CS).

        elapsed_steps previews count decay without mutating persistent state. It is used only
        for a critic bootstrap across a declared delay; the real decay occurs at the next
        trial's pre-US boundary.
        """
        log = StepLogger.instance()
        q = torch.zeros(self.cfg.k_max)
        n = len(self.active_causes)
        if elapsed_steps < 0:
            raise ValueError("elapsed_steps must be nonnegative")
        if n == 0:
            q[0] = 1.0
            return q
        preview_counts = self.counts
        if elapsed_steps > 0 and self.cfg.decay_counts_during_declared_delays:
            preview_counts = (self.cfg.counts_decay ** elapsed_steps) * self.counts
        with torch.no_grad(), log.muted():
            if self.cfg.prior_type == "ddcrp":
                log_prior = self.prior.crp_prior_log_probs(preview_counts, n)
            elif self.cfg.prior_type == "stick_breaking":
                log_prior = self.prior.expected_log_probs()
            else:
                raise ValueError(f"unknown prior_type {self.cfg.prior_type!r}")
            q[:n] = torch.softmax(log_prior[:n], dim=-1)
        return q

    def infer_belief(self, x_t_vec, s_t):
        if self._proposed_lstm_state is not None:
            raise RuntimeError("previous provisional inference was not committed")
        x_in = x_t_vec.view(1, 1, self.cfg.x_dim)
        s_in = torch.as_tensor(s_t, dtype=torch.float32).reshape(1, 1, self.cfg.r_dim)

        if self.lstm_state is not None:
            self.lstm_state = self.encoder.detach_state(self.lstm_state)

        # encoder.forward / posterior.forward log enc_* and posterior_logits.
        # q_z is the semi-amortized belief, logged here (not in posterior).
        h_t, proposed_lstm_state = self.encoder(x_in, s_in, state=self.lstm_state)
        logits = self.posterior(h_t)  # f_phi(h_t): fed to g_phi as a feature (encoder is load-bearing)
        q_z, proposed_ema, routing_logits = self._learned_q_z(logits, s_t)
        self._proposed_lstm_state = proposed_lstm_state
        self._proposed_ema = proposed_ema
        self._proposed_routing_logits = routing_logits

        log = StepLogger.instance()
        log.add_per_cause("q_provisional", q_z)
        return q_z

    @staticmethod
    def _condition_to_support(values, support_size):
        conditioned = torch.zeros_like(values)
        conditioned[:support_size] = values[:support_size]
        total = conditioned.sum()
        if total <= 0:
            raise RuntimeError("cannot condition an empty cause distribution")
        return conditioned / total

    def update_generative(self, x_t_vec, s_t, q_z, train=True):
        """Resolve one provisional candidate, commit once, then learn support."""
        if self._proposed_lstm_state is None:
            raise RuntimeError("generative update requires provisional post-US inference")
        if self._proposed_routing_logits is None:
            raise RuntimeError("generative update requires provisional routing logits")
        log = StepLogger.instance()
        new_idx_pre = len(self.active_causes)

        grad_ctx = torch.enable_grad() if train else torch.no_grad()
        with grad_ctx:
            # prior.* methods log p_z / log_prior / alpha / counts_total inline
            if self.cfg.prior_type == "ddcrp":
                p_z = self.prior.crp_prior_probs(self.counts, new_idx_pre)
                log_prior = self.prior.crp_prior_log_probs(self.counts, new_idx_pre)
            elif self.cfg.prior_type == "stick_breaking":
                p_z = self.prior.expected_probs()
                log_prior = self.prior.expected_log_probs()

            z_eye = torch.eye(self.cfg.k_max)
            # decoder_obs / decoder_rew forwards log their own per-cause
            # diagnostics (dec_mu*, log_std, obs_std, shock_logit, dec_pshock).
            mu_k, log_std_k = self.decoder_obs(z_eye)
            shock_logit_k = self.decoder_rew(z_eye).squeeze(-1)

            # Eq. 10 reads the untouched pre-trial prior and current likelihood
            # before counts, support, recurrent state, decoders, or optimizers mutate.
            log_p_joint_for_split, _, _, _ = per_cause_log_joint(
                x_t_vec,
                s_t,
                mu_k,
                log_std_k,
                shock_logit_k,
                reward_weight=self.reward_weight,
                obs_pool=self.cfg.obs_pool,
            )
            split_now, proposed_split_gap_ema = state_splitting_criterion(
                q_z=q_z.detach(),
                log_p_joint_k=log_p_joint_for_split.detach(),
                active_causes=self.active_causes,
                log_prior=log_prior.detach(),
                previous_gap_ema=self._split_gap_ema,
                ema_decay=self.cfg.belief_ema_decay,
            )

            accepted = bool(split_now and new_idx_pre < self.cfg.k_max)
            if accepted:
                self.active_causes.append(new_idx_pre)
                support_size = new_idx_pre + 1
                spawned_index = new_idx_pre
            else:
                support_size = max(1, new_idx_pre)
                spawned_index = None

            # Condition in logit space. Dividing provisional probabilities is
            # mathematically equivalent at ordinary scales, but can underflow every old
            # cause when a rejected candidate saturates near one, producing inf/NaN
            # gradients through the tiny normalization denominator.
            q_committed = torch.zeros_like(q_z)
            q_committed[:support_size] = F.softmax(
                self._proposed_routing_logits[:support_size], dim=-1
            )
            p_committed = self._condition_to_support(p_z, support_size)

            # Rejected candidate mass is absent. An accepted candidate is active
            # for the trigger-trial M-step and Eq. 8 penalty.
            loss_value = loss(
                q_committed,
                p_committed,
                x_t_vec,
                s_t,
                mu_k,
                log_std_k,
                shock_logit_k,
                spawned_index,
                reward_weight=self.reward_weight,
                obs_pool=self.cfg.obs_pool,
                elbo_beta=self.cfg.elbo_beta,
                split_penalty_lambda=self.cfg.split_penalty_lambda,
            )

        if train:
            self.gen_optimizer.zero_grad()
            self.shock_optimizer.zero_grad()
            loss_value.backward()
            log_grad_norms(self.encoder, "encoder")
            log_grad_norms(self.posterior, "posterior")
            log_grad_norms(self.decoder_obs, "dec_obs")
            log_grad_norms(self.decoder_rew, "dec_rew")
            self.gen_optimizer.step()
            self.shock_optimizer.step()

        # Commit persistent state once. Unsupported future slots and a rejected
        # candidate retain no evidence history.
        self.lstm_state = self.encoder.detach_state(self._proposed_lstm_state)
        if self._proposed_ema is None:
            self._learned_ema = None
        else:
            committed_ema = torch.zeros_like(self._proposed_ema)
            committed_ema[:support_size] = self._proposed_ema[:support_size]
            self._learned_ema = committed_ema
        self._proposed_lstm_state = None
        self._proposed_ema = None
        self._proposed_routing_logits = None
        self._split_gap_ema = None if accepted else proposed_split_gap_ema

        if self.counts.device != q_committed.device:
            self.counts = self.counts.to(q_committed.device)
        self.counts = self.cfg.counts_decay * self.counts + q_committed.detach()
        log.add_per_cause("q_z", q_committed)
        log.add_per_cause("counts", self.counts)
        log.add(counts_total=float(self.counts.sum().item()))

        log_param_norms(self.encoder, "encoder")
        log_param_norms(self.posterior, "posterior")
        log_param_norms(self.decoder_obs, "dec_obs")
        log_param_norms(self.decoder_rew, "dec_rew")
