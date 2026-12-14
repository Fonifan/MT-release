import math

import torch

from ..config import N_ACTIONS, PatientEnvConfig, domain_seed
from ..history import StepLogger, log_grad_norms, log_param_norms
from .actor_critic import BeliefActor, BeliefCritic


class PolicyManager:
    def __init__(self, config: PatientEnvConfig):
        self.cfg = config

        self.actor = BeliefActor(
            in_dim=self.cfg.x_dim + self.cfg.k_max,
            hidden_dim=self.cfg.actor_critic_hidden_size,
            belief_scale=self.cfg.belief_input_scale,
            hidden_layer_norm=self.cfg.actor_hidden_layer_norm,
        )
        self.critic = BeliefCritic(
            in_dim=self.cfg.x_dim + self.cfg.k_max,
            hidden_dim=self.cfg.actor_critic_hidden_size,
            belief_scale=self.cfg.belief_input_scale,
        )
        actor_optimizer = self.cfg.actor_optimizer
        actor_optimizer_epsilon = float(self.cfg.actor_optimizer_epsilon)
        if actor_optimizer == "adam":
            self.actor_optimizer = torch.optim.Adam(
                self.actor.parameters(),
                lr=self.cfg.actor_lr,
                eps=actor_optimizer_epsilon,
            )
        elif actor_optimizer == "rmsprop":
            self.actor_optimizer = torch.optim.RMSprop(
                self.actor.parameters(),
                lr=self.cfg.actor_lr,
                alpha=float(self.cfg.actor_rmsprop_alpha),
                eps=actor_optimizer_epsilon,
            )
        else:
            raise RuntimeError(f"unknown actor optimizer {actor_optimizer!r}")
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=self.cfg.critic_lr
        )

        # Fixed entropy may legitimately be zero; the dormant log parameter
        # still needs a finite initialization.
        initial_alpha = max(float(self.cfg.entropy_coeff), 1e-8)
        self._log_entropy_coeff = torch.tensor(
            math.log(initial_alpha), dtype=torch.float32, requires_grad=True
        )
        self.entropy_optimizer = torch.optim.Adam(
            [self._log_entropy_coeff],
            lr=float(self.cfg.entropy_lr),
        )

        # Running mean-square of the detached TD advantage. It persists across
        # episodes and continuation checkpoints, but evaluation never mutates it.
        self._adv_sq_ema = 1.0
        self._action_rng = torch.Generator().manual_seed(
            domain_seed(self.cfg.seed, "policy")
        )
        self._replica_action_rng = torch.Generator().manual_seed(
            domain_seed(self.cfg.seed, "policy_replicas")
        )

    @property
    def actor_credit_mode(self):
        return self.cfg.actor_credit_mode

    @property
    def entropy_mode(self):
        return self.cfg.entropy_mode

    @property
    def policy_action_replicas(self):
        return int(self.cfg.policy_action_replicas)

    @property
    def target_entropy(self):
        fraction = float(self.cfg.target_entropy_fraction)
        return fraction * math.log(N_ACTIONS)

    def _entropy_coefficient(self):
        if self.entropy_mode == "fixed":
            return self._log_entropy_coeff.new_tensor(float(self.cfg.entropy_coeff))
        if self.entropy_mode == "adaptive":
            return self._log_entropy_coeff.exp()
        raise RuntimeError(f"unknown entropy_mode {self.entropy_mode!r}")

    def full_state(self):
        """Full policy state for a continuation checkpoint."""
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "adv_sq_ema": self._adv_sq_ema,
            "action_rng_state": self._action_rng.get_state(),
            "replica_action_rng_state": self._replica_action_rng.get_state(),
            "log_entropy_coeff": self._log_entropy_coeff.detach().clone(),
            "entropy_optimizer": self.entropy_optimizer.state_dict(),
        }

    def load_full_state(self, d):
        """Restore everything stored by full_state."""
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])
        self.actor_optimizer.load_state_dict(d["actor_optimizer"])
        self.critic_optimizer.load_state_dict(d["critic_optimizer"])
        self._adv_sq_ema = float(d["adv_sq_ema"])
        self._action_rng.set_state(d["action_rng_state"])
        self._replica_action_rng.set_state(d["replica_action_rng_state"])
        with torch.no_grad():
            self._log_entropy_coeff.copy_(d["log_entropy_coeff"])
        self.entropy_optimizer.load_state_dict(d["entropy_optimizer"])

    def act(self, x_t_vec, actor_state):
        logits = self.actor(
            x_t_vec.detach().unsqueeze(0), actor_state.detach().unsqueeze(0)
        )
        probs = torch.softmax(logits, dim=-1)
        return int(
            torch.multinomial(
                probs.squeeze(0), 1, generator=self._action_rng
            ).item()
        )

    def _scale_td_advantage(self, td_advantage, update_statistics):
        """Return actor advantage and the RMS divisor used for diagnostics."""
        if update_statistics:
            decay = self.cfg.advantage_rms_decay
            square = float(td_advantage.pow(2).mean().item())
            self._adv_sq_ema = decay * self._adv_sq_ema + (1.0 - decay) * square
        epsilon = self.cfg.advantage_rms_epsilon
        divisor = math.sqrt(self._adv_sq_ema) + epsilon
        return td_advantage / divisor, divisor

    def _update_entropy_coefficient(self, entropies):
        """Apply the phase-independent target-entropy dual update."""
        if self.entropy_mode == "fixed":
            return {
                "loss": float("nan"),
                "coefficient": float(self.cfg.entropy_coeff),
            }

        entropy = torch.stack([value.detach().reshape(()) for value in entropies]).mean()
        self.entropy_optimizer.zero_grad(set_to_none=True)
        loss = self._log_entropy_coeff * (entropy - self.target_entropy)
        loss.backward()
        self.entropy_optimizer.step()
        with torch.no_grad():
            lower = math.log(float(self.cfg.entropy_coeff_min))
            upper = math.log(float(self.cfg.entropy_coeff_max))
            self._log_entropy_coeff.clamp_(lower, upper)
        return {
            "loss": float(loss.detach().item()),
            "coefficient": float(self._entropy_coefficient().detach().item()),
        }

    def _compute_loss_terms(
        self,
        x_t_vec,
        reward_raw,
        shock_raw,
        critic_b,
        actor_state,
        a_t_scalar,
        next_x_vec,
        next_b,
        done,
        update_advantage_statistics=False,
        advantage_divisor_override=None,
    ):
        """Build critic and actor losses from one stored behavior transition.

        All policy inputs are detached at this boundary. In TD mode, the actor
        uses the executed action and a separately detached critic TD error.
        """
        reward = float(reward_raw)
        shock = float(torch.as_tensor(shock_raw).reshape(()).item())
        if shock not in (0.0, 1.0):
            raise ValueError("binary Patient policy requires shock_raw in {0, 1}")
        action = int(a_t_scalar)
        if action not in (0, 1) or float(a_t_scalar) != action:
            raise ValueError("binary Patient action must be 0 or 1")

        policy_x = x_t_vec.detach().unsqueeze(0)
        critic_state = critic_b.detach().unsqueeze(0)
        behavior_actor_state = actor_state.detach().unsqueeze(0)

        value = self.critic(policy_x, critic_state)
        with torch.no_grad():
            if done:
                next_value = torch.zeros_like(value)
            else:
                if next_x_vec is None or next_b is None:
                    raise ValueError("nonterminal policy update requires next state")
                next_value = self.critic(
                    next_x_vec.detach().unsqueeze(0),
                    next_b.detach().unsqueeze(0),
                )
            td_target = (
                reward
                + self.cfg.actor_critic_gamma
                * (1 - int(done))
                * next_value
            )
        td_error = td_target - value
        critic_loss = 0.5 * td_error.pow(2)

        actor_logits = self.actor(policy_x, behavior_actor_state)
        dist = torch.distributions.Categorical(logits=actor_logits)
        action_tensor = torch.tensor(
            [action], dtype=torch.long, device=actor_logits.device
        )
        log_prob = dist.log_prob(action_tensor)
        entropy = dist.entropy()

        if self.actor_credit_mode == "td":
            raw_actor_advantage = td_error.detach()
            if advantage_divisor_override is None:
                actor_advantage, advantage_divisor = self._scale_td_advantage(
                    raw_actor_advantage,
                    update_statistics=update_advantage_statistics,
                )
            else:
                advantage_divisor = float(advantage_divisor_override)
                actor_advantage = raw_actor_advantage / advantage_divisor
            actor_loss = -actor_advantage * log_prob
            actor_target_action = action
            actor_target_log_prob = log_prob
            advantage_source = "detached_td_error"
        elif self.actor_credit_mode == "counterfactual":
            counterfactual_rewards = actor_logits.new_tensor(
                [-self.cfg.shock_cost * shock, -self.cfg.avoid_cost]
            )
            counterfactual_target_action = int(
                torch.argmax(counterfactual_rewards).item()
            )
            target_tensor = torch.tensor(
                [counterfactual_target_action],
                dtype=torch.long,
                device=actor_logits.device,
            )
            counterfactual_target_log_prob = dist.log_prob(target_tensor)
            counterfactual_span = (
                counterfactual_rewards.max() - counterfactual_rewards.min()
            )
            if self.cfg.normalize_advantage:
                actor_advantage = (counterfactual_span > 0).to(
                    actor_logits.dtype
                )
            else:
                actor_advantage = counterfactual_span
            raw_actor_advantage = actor_advantage
            advantage_divisor = 1.0
            actor_loss = -actor_advantage * counterfactual_target_log_prob
            actor_target_action = counterfactual_target_action
            actor_target_log_prob = counterfactual_target_log_prob
            advantage_source = "exact_binary_counterfactual"
        else:
            raise RuntimeError(f"unknown actor_credit_mode {self.actor_credit_mode!r}")

        entropy_coefficient = self._entropy_coefficient().detach()
        actor_loss = actor_loss - entropy_coefficient * entropy
        action_probs = torch.softmax(actor_logits, dim=-1).squeeze(0)
        terms = {
            "reward": reward,
            "shock": shock,
            "action": action,
            "value": value,
            "next_value": next_value,
            "td_target": td_target,
            "td_error": td_error,
            "critic_loss": critic_loss,
            "actor_logits": actor_logits,
            "log_prob": log_prob,
            "entropy": entropy,
            "entropy_coefficient": entropy_coefficient,
            "actor_loss": actor_loss,
            "action_probs": action_probs,
            "raw_actor_advantage": raw_actor_advantage,
            "actor_advantage": actor_advantage,
            "advantage_divisor": advantage_divisor,
            "advantage_source": advantage_source,
            "actor_target_action": actor_target_action,
            "actor_target_log_prob": actor_target_log_prob,
        }
        if self.actor_credit_mode == "counterfactual":
            terms.update(
                counterfactual_rewards=counterfactual_rewards,
                counterfactual_span=counterfactual_span,
            )
        return terms

    def _log_absent_policy_gradients(self):
        """Keep the first-row CSV schema stable between batch boundaries."""
        log = StepLogger.instance()
        for prefix, module in (("actor", self.actor), ("critic", self.critic)):
            for name, _ in module.named_parameters():
                clean = name.replace(".", "_")
                log.add(**{f"grad_norm_{prefix}_{clean}": float("nan")})

    def _sample_parallel_actions(self, x_t_vec, actor_state, primary_action):
        """Sample actions executed by matched, action-independent replicas.

        The primary behavior action keeps its historical RNG stream. Additional
        replicas use a separate deterministic stream, so enabling replicas does
        not perturb exogenous randomness or the first action draw.
        """
        actions = [int(primary_action)]
        remaining = self.policy_action_replicas - 1
        if remaining <= 0:
            return actions
        with torch.no_grad():
            logits = self.actor(
                x_t_vec.detach().unsqueeze(0),
                actor_state.detach().unsqueeze(0),
            )
            probs = torch.softmax(logits, dim=-1).squeeze(0)
            extra = torch.multinomial(
                probs,
                remaining,
                replacement=True,
                generator=self._replica_action_rng,
            )
        actions.extend(int(action) for action in extra.tolist())
        return actions

    def _parallel_reward(self, shock, action):
        return (
            -float(self.cfg.shock_cost) * float(shock) * (1 - int(action))
            - float(self.cfg.avoid_cost) * int(action)
        )

    def _apply_parallel_td_step(
        self,
        x_t_vec,
        reward_raw,
        shock_raw,
        critic_b,
        actor_state,
        a_t_scalar,
        next_x_vec,
        next_b,
        done,
    ):
        """One same-cadence A2C step from independently executed action replicas."""
        shock = float(torch.as_tensor(shock_raw).reshape(()).item())
        actions = self._sample_parallel_actions(
            x_t_vec, actor_state, int(a_t_scalar)
        )
        rewards = [self._parallel_reward(shock, action) for action in actions]
        if not math.isclose(
            rewards[0], float(reward_raw), rel_tol=0.0, abs_tol=1e-6
        ):
            raise RuntimeError(
                "primary parallel-replica reward does not match environment reward"
            )

        terms_batch = [
            self._compute_loss_terms(
                x_t_vec=x_t_vec,
                reward_raw=reward,
                shock_raw=shock,
                critic_b=critic_b,
                actor_state=actor_state,
                a_t_scalar=action,
                next_x_vec=next_x_vec,
                next_b=next_b,
                done=done,
                update_advantage_statistics=False,
                advantage_divisor_override=1.0,
            )
            for action, reward in zip(actions, rewards)
        ]
        detached_deltas = torch.stack(
            [terms["td_error"].detach().reshape(()) for terms in terms_batch]
        )

        actor_advantages, divisor = self._scale_td_advantage(
            detached_deltas, update_statistics=True
        )

        actor_losses = []
        for index, terms in enumerate(terms_batch):
            advantage = actor_advantages[index].reshape_as(terms["log_prob"])
            loss = (
                -advantage * terms["log_prob"]
                - terms["entropy_coefficient"] * terms["entropy"]
            )
            terms["actor_advantage"] = advantage
            terms["advantage_divisor"] = divisor
            terms["advantage_source"] = "detached_td_error_parallel"
            terms["actor_loss"] = loss
            actor_losses.append(loss.reshape(()))

        critic_loss = torch.stack(
            [terms["critic_loss"].reshape(()) for terms in terms_batch]
        ).mean()
        actor_loss = torch.stack(actor_losses).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        log_grad_norms(self.critic, "critic")
        self.critic_optimizer.step()
        self.critic_optimizer.zero_grad(set_to_none=True)

        actor_loss.backward()
        log_grad_norms(self.actor, "actor")
        self.actor_optimizer.step()
        entropy_result = self._update_entropy_coefficient(
            [terms["entropy"] for terms in terms_batch]
        )

        primary_terms = terms_batch[0]
        return {
            "terms": primary_terms,
            "actor_loss": float(actor_loss.detach().item()),
            "critic_loss": float(critic_loss.detach().item()),
            "entropy_result": entropy_result,
            "actions": actions,
            "advantage_mean": float(detached_deltas.mean().item()),
            "advantage_std": float(detached_deltas.std(unbiased=False).item()),
        }

    def update_policy(
        self,
        x_t_vec,
        reward_raw,
        shock_raw,
        critic_b,
        actor_state,
        a_t_scalar,
        next_x_vec,
        next_b,
        done,
        train=True,
    ):
        """Compute diagnostics and optionally apply one policy-learning step.

        In TD mode this is standard executed-action advantage actor-critic:
        the actor's learning signal is the critic's detached one-step TD error.
        Parallel actions form a synchronous on-policy batch at the same state.
        Counterfactual mode retains the exact binary same-trial comparison.
        Evaluation computes identical diagnostics without changing parameters or
        the running TD-advantage statistic.
        """
        log = StepLogger.instance()
        replica_actions = [int(a_t_scalar)]
        parallel_advantage_mean = float("nan")
        parallel_advantage_std = float("nan")
        entropy_result = {
            "loss": float("nan"),
            "coefficient": float(self._entropy_coefficient().detach().item()),
        }

        if (
            train
            and self.actor_credit_mode == "td"
            and self.policy_action_replicas > 1
        ):
            parallel_result = self._apply_parallel_td_step(
                x_t_vec=x_t_vec,
                reward_raw=reward_raw,
                shock_raw=shock_raw,
                critic_b=critic_b,
                actor_state=actor_state,
                a_t_scalar=a_t_scalar,
                next_x_vec=next_x_vec,
                next_b=next_b,
                done=done,
            )
            terms = parallel_result["terms"]
            entropy_result = parallel_result["entropy_result"]
            replica_actions = parallel_result["actions"]
            parallel_advantage_mean = parallel_result["advantage_mean"]
            parallel_advantage_std = parallel_result["advantage_std"]
            optimized_actor_loss = parallel_result["actor_loss"]
            optimized_critic_loss = parallel_result["critic_loss"]
        else:
            if train:
                self.actor_optimizer.zero_grad(set_to_none=True)
                self.critic_optimizer.zero_grad(set_to_none=True)

            with (torch.enable_grad() if train else torch.no_grad()):
                terms = self._compute_loss_terms(
                    x_t_vec=x_t_vec,
                    reward_raw=reward_raw,
                    shock_raw=shock_raw,
                    critic_b=critic_b,
                    actor_state=actor_state,
                    a_t_scalar=a_t_scalar,
                    next_x_vec=next_x_vec,
                    next_b=next_b,
                    done=done,
                    update_advantage_statistics=train,
                )
            optimized_actor_loss = float(terms["actor_loss"].detach().item())
            optimized_critic_loss = float(terms["critic_loss"].detach().item())

            if train:
                terms["critic_loss"].backward()
                log_grad_norms(self.critic, "critic")
                self.critic_optimizer.step()
                # Clear critic gradients before actor backward. The detached TD
                # error makes this unnecessary mathematically, but keeps the two
                # optimizer graphs explicitly isolated.
                self.critic_optimizer.zero_grad(set_to_none=True)

                terms["actor_loss"].backward()
                log_grad_norms(self.actor, "actor")
                self.actor_optimizer.step()
                entropy_result = self._update_entropy_coefficient(
                    [terms["entropy"]]
                )
            else:
                self._log_absent_policy_gradients()

        diagnostics = dict(
            actor_credit_mode=self.actor_credit_mode,
            actor_optimizer=self.cfg.actor_optimizer,
            actor_hidden_layer_norm=int(self.cfg.actor_hidden_layer_norm),
            entropy_mode=self.entropy_mode,
            entropy_target=float(self.target_entropy),
            entropy_coefficient=float(entropy_result["coefficient"]),
            entropy_coefficient_loss=float(entropy_result["loss"]),
            td_advantage_normalization=(
                "running_rms"
                if self.actor_credit_mode == "td"
                else "not_applicable"
            ),
            policy_action_replicas=self.policy_action_replicas,
            parallel_action_approach_count=sum(
                action == 0 for action in replica_actions
            ),
            parallel_action_avoid_count=sum(
                action == 1 for action in replica_actions
            ),
            parallel_td_advantage_mean=parallel_advantage_mean,
            parallel_td_advantage_std=parallel_advantage_std,
            actor_advantage_source=terms["advantage_source"],
            actor_loss=optimized_actor_loss,
            critic_loss=optimized_critic_loss,
            v=float(terms["value"].detach().item()),
            next_v=float(terms["next_value"].detach().item()),
            target_v=float(terms["td_target"].detach().item()),
            td_target=float(terms["td_target"].detach().item()),
            td_error=float(terms["td_error"].detach().item()),
            td_advantage=float(terms["td_error"].detach().item()),
            actor_advantage_raw=float(
                terms["raw_actor_advantage"].detach().item()
            ),
            actor_advantage=float(terms["actor_advantage"].detach().item()),
            advantage_rms_divisor=float(terms["advantage_divisor"]),
            advantage_sq_ema=float(self._adv_sq_ema),
            entropy=float(terms["entropy"].detach().item()),
            log_prob_taken=float(terms["log_prob"].detach().item()),
            executed_action_log_prob=float(terms["log_prob"].detach().item()),
            log_prob_actor_target=float(
                terms["actor_target_log_prob"].detach().item()
            ),
            actor_update_target_action=terms["actor_target_action"],
            actor_update_reversed=int(
                terms["actor_target_action"] != terms["action"]
            ),
            reward_raw=terms["reward"],
            actor_logit_approach=float(
                terms["actor_logits"][0, 0].detach().item()
            ),
            actor_logit_avoid=float(
                terms["actor_logits"][0, 1].detach().item()
            ),
            action_prob_approach=float(terms["action_probs"][0].detach().item()),
            action_prob_avoid=float(terms["action_probs"][1].detach().item()),
        )
        if self.actor_credit_mode == "counterfactual":
            diagnostics.update(
                counterfactual_reward_approach=float(
                    terms["counterfactual_rewards"][0].detach().item()
                ),
                counterfactual_reward_avoid=float(
                    terms["counterfactual_rewards"][1].detach().item()
                ),
                counterfactual_advantage_span=float(
                    terms["counterfactual_span"].detach().item()
                ),
                counterfactual_advantage_normalized=int(
                    self.cfg.normalize_advantage
                ),
            )
        log.add(**diagnostics)
        log_param_norms(self.actor, "actor")
        log_param_norms(self.critic, "critic")
