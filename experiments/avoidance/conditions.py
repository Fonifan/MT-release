"""Every simulated condition as a set of differences from PatientEnvConfig.

The reference (free_abrupt) uses the defaults: Pavlovian acquisition, avoidance learning,
extinction and tests with free choice, avoidance hides the outcome.
"""
import random

LINEAR = dict(extinction_schedule="linear")
FORCED = dict(avoid_available_ext=False)     # response prevention; tests with free choice
SEEN = dict(avoid_hides_outcome=False)       # avoidance hides nothing (original model)
ONE_CAUSE = dict(k_max=1)                    # no latent causes
NO_ACTOR = dict(avoidance_steps=0, avoid_available_ext=False, avoid_available_test=False)
FEAR_INPUT = dict(actor_state_mode="expected_shock")  # actor sees expected shock, not causes

CONDITIONS = {
    "noactor_abrupt": NO_ACTOR,
    "noactor_linear": {**NO_ACTOR, **LINEAR},
    "free_abrupt": {},
    "free_linear": LINEAR,
    "forced_abrupt": FORCED,
    "forced_linear": {**FORCED, **LINEAR},
    "seen_abrupt": SEEN,
    "seen_forced_abrupt": {**SEEN, **FORCED},
    "seen_linear": {**SEEN, **LINEAR},
    "onecause_noactor_abrupt": {**ONE_CAUSE, **NO_ACTOR},
    "onecause_noactor_linear": {**ONE_CAUSE, **NO_ACTOR, **LINEAR},
    "onecause_free_abrupt": ONE_CAUSE,
    "onecause_forced_abrupt": {**ONE_CAUSE, **FORCED},
    "fearinput_free_abrupt": FEAR_INPUT,
    "fearinput_forced_abrupt": {**FEAR_INPUT, **FORCED},
}


def fixed(coefficient):
    return dict(entropy_mode="fixed", entropy_coeff=coefficient)


# Exploration x amount of avoidance learning
for coefficient in (0.01, 0.1, 0.3, 1.0):
    for steps in (50, 100, 200, 400):
        CONDITIONS[f"explore{coefficient}_learn{steps}"] = dict(
            **fixed(coefficient), avoidance_steps=steps)

# Cost of avoiding (shock costs 10), with the default and with low exploration
for cost in (3.0, 5.0, 7.0, 9.0):
    CONDITIONS[f"cost{cost:g}_default"] = dict(avoid_cost=cost)
    CONDITIONS[f"cost{cost:g}_low"] = dict(avoid_cost=cost, avoidance_steps=400, **fixed(0.01))

# Does the loss of gradual extinction's benefit hold across settings?
for name, change in {
    "explore0.01": fixed(0.01), "explore0.3": fixed(0.3), "explore1.0": fixed(1.0),
    "learn50": dict(avoidance_steps=50), "learn400": dict(avoidance_steps=400),
}.items():
    CONDITIONS[f"{name}_free_linear"] = {**LINEAR, **change}
for name, change in {
    "ema0.7": dict(belief_ema_decay=0.7), "ema0.9": dict(belief_ema_decay=0.9),
    "alpha0.45": dict(prior_alpha=0.45), "alpha1.8": dict(prior_alpha=1.8),
}.items():
    CONDITIONS[f"{name}_free_linear"] = {**LINEAR, **change}
    CONDITIONS[f"{name}_forced_linear"] = {**LINEAR, **FORCED, **change}

# Count decay during the delays before the tests switched off
NO_DELAY_DECAY = dict(decay_counts_during_declared_delays=False)
for name in ("noactor_abrupt", "noactor_linear", "free_abrupt"):
    CONDITIONS[f"nodelaydecay_{name}"] = {**CONDITIONS[name], **NO_DELAY_DECAY}

# Reacquisition after the short instead of the long delay: without spontaneous recovery at its start
for name in ("noactor_abrupt", "noactor_linear"):
    CONDITIONS[f"shortreacq_{name}"] = {**CONDITIONS[name], "reacq_delay_steps": 40}

# Other memory modules: Transformer encoder, count-free prior (also with the new-cause probability
# matched to the reference), no KL term
MODULES = {"transformer": dict(encoder_type="transformer"), "stick": dict(prior_type="stick_breaking"),
           "stickmatched": dict(prior_type="stick_breaking", prior_alpha=0.0174350), "nokl": dict(elbo_beta=0.0)}
for module, change in MODULES.items():
    for name in ("noactor_abrupt", "noactor_linear", "free_abrupt", "free_linear", "forced_abrupt"):
        CONDITIONS[f"{module}_{name}"] = {**CONDITIONS[name], **change}

# Robustness: the four conditions behind the two main claims, in other settings
CLAIMS = ("noactor_abrupt", "noactor_linear", "free_abrupt", "forced_abrupt")
MEMORY = {      # default, and the function that scales it by a factor
    "alpha": ("prior_alpha", lambda f: 0.9 * f),
    "baseline": ("crp_baseline_b", lambda f: 5.0 * f),
    "shockweight": ("reward_weight", lambda f: 3.0 * f),
    "countlife": ("counts_decay", lambda f: 0.98 ** (1 / f)),       # half-life
    "smoothing": ("belief_ema_decay", lambda f: 0.8 ** (1 / f)),    # half-life
    "learningrate": ("reward_decoder_lr", lambda f: 0.048 * f),
}
SETTINGS = {f"{name}_x{f}": {field: scale(f)}
            for name, (field, scale) in MEMORY.items() for f in (0.5, 2)}
COSTS = {f"{name}_x{f}": {field: value * f}
         for name, field, value in (("shockcost", "shock_cost", 10.0), ("avoidcost", "avoid_cost", 1.0))
         for f in (0.5, 2)}
PROTOCOLS = {f"scaled_1/{k}".replace("/", "of"): dict(acquisition_steps=a, avoidance_steps=v, extinction_steps=e)
             for k, a, v, e in ((2, 75, 50, 425), (4, 38, 25, 212), (8, 19, 12, 106))}
PROTOCOLS |= {f"extinction{n}": dict(extinction_steps=n) for n in (400, 200, 100, 50)}
# Shock trials before extinction, full-length extinction, without choice only. Lives without
# choice skip the avoidance-learning phase, so their reference is 150 (not 250).
TRAINING = {f"shocks{n}": dict(acquisition_steps=n) for n in (75, 90, 105, 120, 300)}
# Settings from the rat data on the paper's protocol: the best fit (experiments/rats/fit.py) and
# the one chosen to show the schedule effect (experiments/rats/schedule_effect.py)
RATS = {"ratfit": dict(prior_alpha=1.306, crp_baseline_b=1.411, counts_decay=0.781,
                       belief_ema_decay=0.592, reward_weight=12.711, reward_decoder_lr=0.03),
        "rateffect": dict(prior_alpha=6.0, crp_baseline_b=1.915, counts_decay=0.932,
                          belief_ema_decay=0.816, reward_weight=20.0, reward_decoder_lr=0.035)}
draw = random.Random(0)
RANDOM = {f"random{i}": {field: scale(2 ** draw.uniform(-1, 1)) for field, scale in MEMORY.values()}
          for i in range(100)}
for group in (SETTINGS, COSTS, PROTOCOLS, TRAINING, RATS, RANDOM):
    for setting, change in group.items():
        for name in CLAIMS[2:] if group is COSTS else CLAIMS[:2] if group is TRAINING else CLAIMS:
            CONDITIONS[f"{setting}:{name}"] = {**change, **CONDITIONS[name]}

# Seeds of the reported runs: 48 for the main comparisons, one for each random setting, else 16
MAIN = [name for name in CONDITIONS if name in ("free_linear", "forced_linear", "seen_abrupt", "seen_forced_abrupt")
        or name in CLAIMS or name.startswith(("onecause_", "nodelaydecay_", "shortreacq_"))]


def reported_seeds(condition):
    if condition in MAIN:
        return "24-31,40-79"
    return "24" if condition.split(":")[0] in RANDOM else "24-31,40-47"
