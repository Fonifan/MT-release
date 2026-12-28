"""Schedule layer: t -> distribution params (which CS / x_mean, p_shock) over phases.

The observation *samplers* (Gaussian blobs / frozen-ResNet18 CS features) live in the
top-level `data` package. This module keeps only the protocol structure: a
`SegmentSchedule` is built from an ordered list of `Segment`s (see `protocols.py`). Swap
in a `TherapistSchedule` later when the Therapist owns exposure parameters.
"""
from dataclasses import dataclass


# --- Schedules: t -> distribution params ---------------------------------

class Schedule:
    """Stateless: t → distribution params for the data generator."""

    def total_steps(self) -> int:
        raise NotImplementedError

    def at(self, t: int) -> dict:
        """Returns at minimum: x_mean, p_shock, phase, ext_progress."""
        raise NotImplementedError


@dataclass
class Segment:
    """One contiguous block of a protocol.

    delay_before: elapsed time applied before the first cue of this segment.
    interp_from_prev: if True, x_mean/p_shock are linearly interpolated from the
        previous segment's values across this segment (gradual extinction).
    avoid_available: if False the agent can only approach (Pavlovian trials,
        response prevention). It makes no choice, so the policy does not learn.
    """
    name: str
    steps: int
    x_mean: float
    p_shock: float
    delay_before: int = 0
    interp_from_prev: bool = False
    avoid_available: bool = True


class SegmentSchedule(Schedule):
    """Schedule built from an ordered list of Segments. phase = segment index.

    Zero-step segments are dropped. `ext_progress` is reported (for plotting) only
    within a segment named "extinction"; elsewhere it is 0.0.
    """

    def __init__(self, segments):
        self.segments = [s for s in segments if s.steps > 0]
        if not self.segments:
            raise ValueError("SegmentSchedule needs at least one non-empty segment")
        # cumulative start offsets, parallel to self.segments
        self._starts = []
        acc = 0
        for s in self.segments:
            self._starts.append(acc)
            acc += s.steps
        self._total = acc

    def total_steps(self) -> int:
        return self._total

    def _locate(self, t: int):
        """Return (index, local_t) for a valid scheduled trial."""
        if t < 0 or t >= self._total:
            raise IndexError(f"trial index {t} outside schedule [0, {self._total})")
        idx = 0
        for i, start in enumerate(self._starts):
            if t >= start:
                idx = i
            else:
                break
        return idx, t - self._starts[idx]

    def at(self, t: int) -> dict:
        idx, local_t = self._locate(t)
        seg = self.segments[idx]

        if seg.interp_from_prev and idx > 0 and seg.steps > 1:
            prev = self.segments[idx - 1]
            progress = min(1.0, local_t / float(seg.steps - 1))
            x_mean = (1.0 - progress) * prev.x_mean + progress * seg.x_mean
            p_shock = (1.0 - progress) * prev.p_shock + progress * seg.p_shock
        else:
            x_mean, p_shock = seg.x_mean, seg.p_shock

        if seg.name == "extinction":
            ext_progress = 1.0 if seg.steps <= 1 else min(1.0, local_t / float(seg.steps - 1))
        else:
            ext_progress = 0.0

        return {
            "phase": idx,
            "x_mean": float(x_mean),
            "p_shock": float(p_shock),
            "ext_progress": float(ext_progress),
            "segment": seg.name,
            "avoid_available": seg.avoid_available,
            "delay_before": int(seg.delay_before) if local_t == 0 else 0,
        }
