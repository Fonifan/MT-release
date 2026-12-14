"""Executable semantic checks for the mechanistic-ablation implementations."""

import argparse
import json
import math
from pathlib import Path

import torch

from model.patient.agent import PatientAgent
from model.patient.config import PatientEnvConfig
from model.patient.generative.encoder import PatientEncoder
from model.patient.generative.manager import GenerativeManager
from model.patient.policy.manager import PolicyManager


def _encoder(kind):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7101)
        return PatientEncoder(
            x_dim=8,
            s_dim=1,
            hidden_size=32,
            num_layers=1,
            dropout=0.0,
            encoder_type=kind,
            transformer_num_layers=1,
            transformer_num_heads=4,
            transformer_feedforward_dim=512,
            transformer_cache_size=64,
        )


def _delay_checks():
    results = {}
    for enabled in (True, False):
        cfg = PatientEnvConfig(
            x_dim=8,
            hidden_size=32,
            actor_critic_hidden_size=8,
            k_max=2,
            decay_counts_during_declared_delays=enabled,
        )
        manager = GenerativeManager(cfg)
        manager.counts = torch.tensor([4.0, 2.0])
        manager._learned_ema = torch.tensor([1.0, -1.0])
        manager._split_gap_ema = 3.0
        before = manager.counts.clone()
        manager.simulate_time_delay(10)
        expected = (cfg.counts_decay ** 10) * before if enabled else before
        assert torch.equal(manager.counts, expected)
        assert manager._learned_ema is None
        assert manager._split_gap_ema is None
        preview = manager.predictive_belief(torch.zeros(cfg.x_dim), elapsed_steps=5)
        direct_counts = manager.counts.clone()
        if enabled:
            manager.counts = (cfg.counts_decay ** 5) * manager.counts
        direct = manager.predictive_belief(torch.zeros(cfg.x_dim), elapsed_steps=0)
        manager.counts = direct_counts
        assert torch.equal(preview, direct)
        results[str(enabled).lower()] = manager.counts.tolist()
    return results


def _transformer_checks():
    encoder = _encoder("transformer")
    inputs = []
    state = None
    outputs = []
    for index in range(70):
        x = torch.linspace(-1.0, 1.0, 8).view(1, 1, 8) + index / 100.0
        s = torch.tensor([[[float(index % 2)]]])
        inputs.append((x, s))
        output, proposed = encoder(x, s, state=state)
        state = encoder.detach_state(proposed)
        outputs.append(output.detach())
    assert state["position"] == 70
    assert all(cache.shape[1] == 64 for cache in state["cache"])

    # A restored cache and position must give the exact same next-token output.
    clone = _encoder("transformer")
    clone.load_state_dict(encoder.state_dict())
    next_x = torch.full((1, 1, 8), 0.25)
    next_s = torch.ones(1, 1, 1)
    expected, expected_state = encoder(next_x, next_s, state=state)
    actual, actual_state = clone(next_x, next_s, state=state)
    assert torch.equal(expected, actual)
    assert actual_state["position"] == expected_state["position"] == 71
    for left, right in zip(expected_state["cache"], actual_state["cache"]):
        assert torch.equal(left, right)

    # Cached history is detached: a later loss cannot backpropagate into a
    # previous trial's input.
    detached_encoder = _encoder("transformer")
    first_x = torch.randn(1, 1, 8, requires_grad=True)
    first_s = torch.zeros(1, 1, 1)
    _, first_state = detached_encoder(first_x, first_s)
    first_state = detached_encoder.detach_state(first_state)
    second_x = torch.randn(1, 1, 8, requires_grad=True)
    second_s = torch.ones(1, 1, 1)
    second_output, _ = detached_encoder(second_x, second_s, state=first_state)
    second_output.sum().backward()
    assert first_x.grad is None
    assert second_x.grad is not None

    # The current representation depends on past tokens, demonstrating that
    # the detached cache is persistent rather than silently ignored.
    history_a = _encoder("transformer")
    history_b = _encoder("transformer")
    history_b.load_state_dict(history_a.state_dict())
    _, state_a = history_a(torch.zeros(1, 1, 8), torch.zeros(1, 1, 1))
    _, state_b = history_b(torch.ones(1, 1, 8), torch.ones(1, 1, 1))
    current_x = torch.full((1, 1, 8), 0.5)
    current_s = torch.zeros(1, 1, 1)
    current_a, _ = history_a(current_x, current_s, history_a.detach_state(state_a))
    current_b, _ = history_b(current_x, current_s, history_b.detach_state(state_b))
    assert not torch.equal(current_a, current_b)

    lstm_parameters = sum(p.numel() for p in _encoder("lstm").parameters())
    transformer_parameters = sum(p.numel() for p in encoder.parameters())
    return {
        "cache_length": state["cache"][0].shape[1],
        "position_after_70_trials": state["position"],
        "checkpoint_next_output_exact": True,
        "past_input_gradient_is_none": True,
        "cached_history_changes_current_output": True,
        "lstm_parameters": lstm_parameters,
        "transformer_parameters": transformer_parameters,
    }


def _policy_ablation_checks():
    common = dict(
        x_dim=8,
        hidden_size=8,
        actor_critic_hidden_size=8,
        k_max=2,
        entropy_mode="fixed",
        entropy_coeff=0.0,
        policy_action_replicas=1,
    )
    belief = torch.tensor([0.25, 0.75])

    full_agent = PatientAgent(
        PatientEnvConfig(**common, actor_state_mode="full_belief")
    )
    full_actor_state = full_agent.actor_state(belief)
    assert torch.equal(full_actor_state, belief)

    proxy_agent = PatientAgent(
        PatientEnvConfig(**common, actor_state_mode="expected_shock")
    )
    cause_risks = torch.tensor([0.2, 0.8])
    with torch.no_grad():
        proxy_agent.generative.decoder_rew.base[:, 0].copy_(
            torch.logit(cause_risks)
        )
    proxy_actor_state = proxy_agent.actor_state(belief)
    expected_proxy = torch.dot(belief, cause_risks)
    assert torch.allclose(
        proxy_actor_state,
        torch.tensor([expected_proxy.item(), 0.0]),
    )

    seen = {}
    def capture(name):
        def hook(_module, args):
            seen[name] = args[1].detach().clone()

        return hook

    policy = PolicyManager(PatientEnvConfig(**common, actor_state_mode="expected_shock"))
    actor_hook = policy.actor.register_forward_pre_hook(capture("actor"))
    critic_hook = policy.critic.register_forward_pre_hook(capture("critic"))
    policy._compute_loss_terms(
        x_t_vec=torch.zeros(common["x_dim"]),
        reward_raw=-1.0,
        shock_raw=0.0,
        critic_b=belief,
        actor_state=proxy_actor_state,
        a_t_scalar=1,
        next_x_vec=None,
        next_b=None,
        done=True,
    )
    actor_hook.remove()
    critic_hook.remove()
    assert torch.equal(seen["actor"].squeeze(0), proxy_actor_state)
    assert torch.equal(seen["critic"].squeeze(0), belief)

    td_policy = PolicyManager(PatientEnvConfig(**common, actor_credit_mode="td"))
    td_terms = td_policy._compute_loss_terms(
        x_t_vec=torch.zeros(common["x_dim"]),
        reward_raw=-100.0,
        shock_raw=1.0,
        critic_b=belief,
        actor_state=belief,
        a_t_scalar=0,
        next_x_vec=None,
        next_b=None,
        done=True,
    )
    counterfactual_policy = PolicyManager(
        PatientEnvConfig(**common, actor_credit_mode="counterfactual")
    )
    counterfactual_terms = counterfactual_policy._compute_loss_terms(
        x_t_vec=torch.zeros(common["x_dim"]),
        reward_raw=-100.0,
        shock_raw=1.0,
        critic_b=belief,
        actor_state=belief,
        a_t_scalar=0,
        next_x_vec=None,
        next_b=None,
        done=True,
    )
    assert td_terms["advantage_source"] == "detached_td_error"
    assert counterfactual_terms["advantage_source"] == "exact_binary_counterfactual"
    assert counterfactual_terms["actor_target_action"] == 1

    calibrated_counterfactual = PolicyManager(
        PatientEnvConfig(
            **{
                **common,
                "actor_credit_mode": "counterfactual",
                "entropy_mode": "fixed",
                "entropy_coeff": 0.01,
            }
        )
    )
    assert math.isclose(
        float(calibrated_counterfactual._entropy_coefficient().item()),
        0.01,
        rel_tol=0.0,
        abs_tol=1e-8,
    )

    return {
        "full_belief_actor_state_exact": True,
        "freezing_proxy_value": float(expected_proxy.item()),
        "freezing_proxy_only_in_slot_zero": True,
        "critic_retains_full_belief": True,
        "td_advantage_source": td_terms["advantage_source"],
        "counterfactual_advantage_source": counterfactual_terms[
            "advantage_source"
        ],
        "counterfactual_shock_target_action": int(
            counterfactual_terms["actor_target_action"]
        ),
        "calibrated_counterfactual_fixed_entropy": float(
            calibrated_counterfactual._entropy_coefficient().item()
        ),
    }


def run_checks():
    return {
        "status": "PASS",
        "declared_delay_decay": _delay_checks(),
        "policy_ablations": _policy_ablation_checks(),
        "transformer": _transformer_checks(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    args = parser.parse_args()
    payload = run_checks()
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
