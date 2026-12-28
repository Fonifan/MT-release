"""Conditioning protocols as ordered Segment lists.

Training uses `acquisition_extinction`. The fear-extinction *test* phenomena
(spontaneous recovery, reinstatement, rapid reacquisition) are run as continuations
of a saved post-extinction brain — see `CONTINUATIONS` and `branch.py`.
"""
from .config import PatientEnvConfig
from .data_generator import Segment


def _extinction_segment(cfg: PatientEnvConfig) -> Segment:
    """Abrupt = jump to ext params; linear = interpolate acq→ext across the block."""
    return Segment(
        name="extinction",
        steps=cfg.extinction_steps,
        x_mean=cfg.x_mean_ext,
        p_shock=cfg.p_shock_ext,
        interp_from_prev=(cfg.extinction_schedule == "linear"),
        avoid_available=cfg.avoid_available_ext,
    )


def acquisition_extinction(cfg: PatientEnvConfig):
    """Training protocol: Pavlovian acquisition → avoidance learning → extinction.
    No test block, no delay."""
    return [
        Segment("acquisition", cfg.acquisition_steps, cfg.x_mean_acq, cfg.p_shock_acq,
                avoid_available=False),
        Segment("avoidance", cfg.avoidance_steps, cfg.x_mean_acq, cfg.p_shock_acq),
        _extinction_segment(cfg),
    ]


# --- Continuation test segments (for branch.py / continual learning) ------------
# The post-extinction tail only — the acq+ext base is NOT replayed; the pre-test gap is
# applied by the runner via agent.simulate_time_delay(gap), so these carry no delay_before.
# All blocks re-present the conditioned CS+ (x_mean_acq), never a separate context feature:
# with an invariant CS a context obs would be out-of-distribution and spawn a spurious
# "novel stimulus" cause. With no c_t channel (out of scope) the unsignaled reminder US is
# delivered during CS+ exposure.

def sr_test(cfg: PatientEnvConfig):
    """SR continuation: a short-delay MEMORY TEST (extinction retained -> no recovery), then
    the long SR delay -> SR TEST (CS+, no US) where fear recovers, then re-extinguishes over
    the no-US trials. The memory test is the delay-dependence control: recovery surfaces only
    after the long D_SR (sr_delay_steps), when the counts wash out to b-parity. The short D1
    is applied by branch.py before the schedule; D_SR via delay_before on sr_test."""
    return [
        Segment("memory_test", cfg.short_delay_steps, cfg.x_mean_acq, cfg.p_shock_calm,
                avoid_available=cfg.avoid_available_test),
        Segment("sr_test", cfg.calm_steps, cfg.x_mean_acq, cfg.p_shock_calm,
                delay_before=cfg.sr_delay_steps, avoid_available=cfg.avoid_available_test),
    ]


def reinstatement_test(cfg: PatientEnvConfig):
    """Reinstatement continuation: reminder (CS+ + unsignaled US) -> [short D2 delay] -> test
    (CS+, no US). Reminder trials update the Patient before the delayed test. D2 == D1 =
    cfg.short_delay_steps; the gap ages ddCRP counts and clears the evidence accumulators,
    but never rewrites policy weights."""
    return [
        Segment("reminder", cfg.reminder_steps, cfg.x_mean_acq, cfg.p_shock_reminder,
                avoid_available=False),
        Segment("test", cfg.calm_steps, cfg.x_mean_acq, cfg.p_shock_calm,
                delay_before=cfg.short_delay_steps, avoid_available=cfg.avoid_available_test),
    ]


def reacq_test(cfg: PatientEnvConfig):
    """Rapid-reacquisition continuation with its own matched contingency."""
    return [Segment("reacquisition", cfg.reacq_steps, cfg.x_mean_acq, cfg.p_shock_reacq,
                    avoid_available=cfg.avoid_available_test)]


def _full_gap(cfg: PatientEnvConfig) -> int:
    """Matched rapid-reacquisition gap, independent of acquisition length."""
    return cfg.reacq_delay_steps


def _short_gap(cfg: PatientEnvConfig) -> int:
    """SR / reinstatement first delay D1 (the short '~1 day' scale)."""
    return cfg.short_delay_steps


# name -> (test-segments builder, pre-test gap D1). branch.py applies the gap before the schedule
# (ages the ddCRP counts), then runs the test block with learning ON for all continuations.
# The reminder shocks raise fear after both schedules: after abrupt extinction by reactivating the
# retained danger cause, after gradual extinction by relearning the single cause.
# The first reacquisition trial follows the same long delay as the spontaneous-recovery test, so the
# fear on it is spontaneous recovery; what the new shocks add is the rise after it.
CONTINUATIONS = {
    "sr":            (sr_test,            _short_gap),
    "reinstatement": (reinstatement_test, _short_gap),
    "rapid_reacq":   (reacq_test,         _full_gap),
}
