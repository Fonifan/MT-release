import torch

from .config import PatientEnvConfig, domain_seed
from .generative.manager import GenerativeManager
from .history import StepLogger
from .policy.manager import PolicyManager

# Config fields that determine tensor shapes / module structure. A checkpoint can
# only be loaded into an agent whose cfg matches on these; data-generation fields
# (durations, means, shock probs, schedule, costs) are free to differ at eval.
ARCH_FIELDS = (
    "x_dim", "r_dim", "hidden_size", "actor_critic_hidden_size",
    "num_layers", "k_max", "prior_type", "actor_hidden_layer_norm",
    "encoder_type", "transformer_num_layers", "transformer_num_heads",
    "transformer_feedforward_dim", "transformer_cache_size",
    "obs_decoder_type",
)


def _assert_arch_compatible(cfg: PatientEnvConfig, saved_cfg: PatientEnvConfig):
    mismatches = [
        (f, getattr(saved_cfg, f), getattr(cfg, f))
        for f in ARCH_FIELDS
        if getattr(saved_cfg, f) != getattr(cfg, f)
    ]
    if mismatches:
        lines = "\n".join(f"  {f}: checkpoint={s!r} eval={e!r}" for f, s, e in mismatches)
        raise ValueError(
            "Eval config is architecturally incompatible with the checkpoint "
            f"(state_dicts would not load):\n{lines}"
        )


class PatientAgent:
    def __init__(self, config: PatientEnvConfig):
        self.cfg = config

        # Each subsystem owns a semantic initialization stream. fork_rng restores the
        # caller's global state, so construction order cannot couple model weights.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(domain_seed(self.cfg.seed, "initialization"))
            self.generative = GenerativeManager(self.cfg)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(domain_seed(self.cfg.seed, "policy_initialization"))
            self.policy = PolicyManager(self.cfg)

        self._trial_open = False
        self.reset_episode()

    def reset_episode(self):
        if self._trial_open:
            raise RuntimeError("cannot reset Patient during an open trial")
        self.generative.reset_episode()

    def begin_trial(self):
        """Open one CS-to-update transaction."""
        if self._trial_open:
            raise RuntimeError("previous Patient trial is still open")
        self._trial_open = True

    def save_full(self, path):
        """Persist a continuation checkpoint: weights + optimizers + live episode state
        (LSTM, ddCRP counts, active causes, and evidence EMAs). load_full resumes it mid-life to fork the
        post-extinction Patient into the test battery, no acq replay (see branch.py)."""
        if self._trial_open:
            raise RuntimeError("cannot checkpoint Patient during an open trial")
        torch.save({
            "cfg": self.cfg,
            "generative": self.generative.full_state(),
            "policy": self.policy.full_state(),
        }, path)

    @classmethod
    def load_full(cls, path, cfg=None):
        """Build an agent from a continuation checkpoint (save_full) — weights, optimizers
        and episode state — so it resumes where training left off. A cfg override must be
        architecturally compatible with the saved cfg (see _assert_arch_compatible)."""
        ckpt = torch.load(path, weights_only=False)
        saved_cfg = ckpt["cfg"]
        if cfg is None:
            cfg = saved_cfg
        else:
            _assert_arch_compatible(cfg, saved_cfg)

        agent = cls(cfg)
        agent.generative.load_full_state(ckpt["generative"])
        agent.policy.load_full_state(ckpt["policy"])
        return agent

    def simulate_time_delay(self, delta_t):
        self.generative.simulate_time_delay(delta_t)

    def infer_belief(self, x_t_vec, s_t):
        """Propose post-US responsibility without committing persistent state."""
        if not self._trial_open:
            raise RuntimeError("post-US inference requires an open Patient trial")
        return self.generative.infer_belief(x_t_vec, s_t)

    def predict_belief(self, x_t_vec, log_prediction=True, elapsed_steps=0):
        """Return the pre-US belief; optionally log its fixed expected-shock readout."""
        b_pred = self.generative.predictive_belief(
            x_t_vec, elapsed_steps=elapsed_steps
        )
        if not log_prediction:
            return b_pred
        log = StepLogger.instance()
        with torch.no_grad(), log.muted():
            z_eye = torch.eye(self.cfg.k_max)
            shock_logits = self.generative.decoder_rew(z_eye).squeeze(-1)
            p_shock_per_cause = torch.sigmoid(shock_logits)
            freezing = (b_pred * p_shock_per_cause).sum()
        log.add_per_cause("p_shock", p_shock_per_cause)
        log.add_per_cause("b_pred", b_pred)
        log.add(freezing=float(freezing.item()))
        return b_pred

    def actor_state(self, b_pred):
        """Construct the declared pre-US actor-state ablation without mutation."""
        log = StepLogger.instance()
        with torch.no_grad(), log.muted():
            z_eye = torch.eye(self.cfg.k_max)
            p_shock = torch.sigmoid(
                self.generative.decoder_rew(z_eye).squeeze(-1)
            )
            expected_shock = torch.sum(b_pred * p_shock)

        if self.cfg.actor_state_mode == "full_belief":
            state = b_pred.detach().clone()
        elif self.cfg.actor_state_mode == "expected_shock":
            state = torch.zeros_like(b_pred)
            state[0] = expected_shock
        else:
            raise RuntimeError(f"unknown actor_state_mode {self.cfg.actor_state_mode!r}")

        log.add_per_cause("actor_state", state)
        log.add(
            actor_state_mode=self.cfg.actor_state_mode,
            policy_expected_shock_input=float(expected_shock.item()),
            policy_uses_full_belief=int(
                self.cfg.actor_state_mode == "full_belief"
            ),
        )
        return state

    def act(self, x_t_vec, actor_state):
        """Sample from the policy using the stored pre-US actor state."""
        return self.policy.act(x_t_vec, actor_state)

    def update(
        self,
        x_t_vec,
        r_t_vec,
        s_t,
        a_t_scalar,
        q_z,
        behavior_b,
        behavior_actor_state,
        next_x_vec,
        next_delay_before,
        done,
        train=True,
        train_policy=True,
    ):
        """Update the generative model, TD critic, and configured actor-credit rule.

        When train=False (eval), no gradient steps are taken on either model;
        beliefs, LSTM state, CRP counts and cause spawning still evolve. All
        diagnostics are deposited via StepLogger; nothing is returned.

        q_z=None marks a trial whose US was hidden by avoidance: the generative model
        skips it. train_policy=False marks a trial without a choice."""
        if not self._trial_open:
            raise RuntimeError("Patient update requires an open trial")
        if q_z is None:
            self.generative.skip_trial()
        else:
            self.generative.update_generative(
                x_t_vec=x_t_vec,
                s_t=s_t,
                q_z=q_z,
                train=train,
            )
        next_b = None if done else self.predict_belief(
            next_x_vec,
            log_prediction=False,
            elapsed_steps=next_delay_before,
        )
        self.policy.update_policy(
            x_t_vec=x_t_vec,
            reward_raw=r_t_vec.item(),
            shock_raw=s_t,
            critic_b=behavior_b,
            actor_state=behavior_actor_state,
            a_t_scalar=a_t_scalar,
            next_x_vec=next_x_vec,
            next_b=next_b,
            done=done,
            train=train and train_policy,
        )
        self._trial_open = False
