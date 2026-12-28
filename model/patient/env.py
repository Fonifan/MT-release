import torch

from .config import PatientEnvConfig, domain_seed


class PatientEnv:
    """Hold one CS until an action produces that same trial's US and reward."""

    def __init__(self, config: PatientEnvConfig, schedule, generator):
        self.cfg = config
        self.schedule = schedule
        self.generator = generator

        self._shock_rng = torch.Generator()
        self._current_x = None
        self._current_params = None

    @property
    def total_steps(self) -> int:
        return self.schedule.total_steps()

    def _make_cue(self, trial_index):
        params = self.schedule.at(trial_index)
        x_t_vec, gen_info = self.generator.generate(x_mean=params["x_mean"])
        info = {
            "t": trial_index,
            "phase": params["phase"],
            "ext_progress": params["ext_progress"],
            "segment": params.get("segment"),
            "avoid_available": params["avoid_available"],
            "delay_before": params.get("delay_before", 0),
            "p_shock_env": float(params["p_shock"]),
            **gen_info,
        }
        return x_t_vec.detach(), params, info

    def reset(self, seed=None):
        base_seed = self.cfg.seed if seed is None else int(seed)
        self.generator.reset(seed=domain_seed(base_seed, "observation"))
        self._shock_rng.manual_seed(domain_seed(base_seed, "shock"))
        self.t = 0
        self._current_x, self._current_params, current_info = self._make_cue(0)
        return self._current_x, current_info

    def step(self, action_scalar):
        if self._current_x is None:
            raise RuntimeError("Episode finished. Call reset() before step().")

        avoid = float(torch.clamp(
            torch.as_tensor(action_scalar, dtype=torch.float32), 0.0, 1.0
        ).item())
        p_shock = float(self._current_params["p_shock"])
        s_t = torch.bernoulli(
            torch.tensor(p_shock), generator=self._shock_rng
        ).float()
        reward = (
            -self.cfg.shock_cost * s_t.item() * (1.0 - avoid)
            - self.cfg.avoid_cost * avoid
        )
        r_t = torch.tensor([reward], dtype=torch.float32)

        done = self.t == self.total_steps - 1
        outcome_info = {
            "t": self.t,
            "shock": int(s_t.item()),
            "avoid": avoid,
            "done": done,
        }
        if done:
            x_next = None
            next_info = None
            self._current_x = self._current_params = None
        else:
            self.t += 1
            x_next, params, next_info = self._make_cue(self.t)
            self._current_x = x_next
            self._current_params = params

        return (r_t.detach(), s_t.detach()), done, x_next, outcome_info, next_info
