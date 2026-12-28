"""One CS -> action -> same-index US/reward -> update per scheduled trial."""

from data.generators import make_generator
from .env import PatientEnv
from .history import HistoryWriter, StepLogger


def run_episode(agent, cfg, csv_path, seed, schedule, train=True, continuation=False):
    """Drive one PatientEnv episode. With continuation=True the agent's episode state
    (LSTM, ddCRP counts, active causes, evidence EMAs) is NOT reset — the run resumes
    a loaded post-extinction brain (see branch.py); the caller is responsible for any
    pre-test gap (agent.simulate_time_delay). Otherwise each call starts a fresh life."""
    env = PatientEnv(cfg, schedule=schedule, generator=make_generator(cfg))

    x_t, info = env.reset(seed=seed)
    if not continuation:
        agent.reset_episode()
    StepLogger.instance().reset()

    with HistoryWriter(csv_path, k_max=cfg.k_max) as writer:
        while x_t is not None:
            agent.begin_trial()
            if info.get("delay_before", 0):
                agent.simulate_time_delay(info["delay_before"])

            b_pred = agent.predict_belief(x_t)
            actor_state = agent.actor_state(b_pred)
            a_t = agent.act(x_t, actor_state)
            avoid = float(a_t) if info["avoid_available"] else 0.0

            (r_t, s_t), done, x_next, outcome_info, next_info = env.step(avoid)
            hidden = cfg.avoid_hides_outcome and avoid == 1.0
            q_post = None if hidden else agent.infer_belief(x_t, s_t)

            agent.update(
                x_t_vec=x_t,
                r_t_vec=r_t,
                s_t=s_t,
                a_t_scalar=avoid,
                q_z=q_post,
                behavior_b=b_pred,
                behavior_actor_state=actor_state,
                next_x_vec=x_next,
                next_delay_before=(
                    0 if next_info is None else next_info.get("delay_before", 0)
                ),
                done=done,
                train=train,
                train_policy=info["avoid_available"],
            )

            StepLogger.instance().add(
                t=info["t"],
                phase=info["phase"],
                segment=info["segment"],
                avoid_available=int(info["avoid_available"]),
                observed=int(not hidden),
                shock=outcome_info["shock"],
                avoid=avoid,
                done=done,
                x_mean=float(x_t.mean().item()),
                x_std=float(x_t.std().item()),
                x_norm=float(x_t.norm().item()),
                x_mean_env=info.get("x_mean_env", float("nan")),
                ext_progress=info.get("ext_progress", float("nan")),
                p_shock_env=info.get("p_shock_env", float("nan")),
                r_t=float(r_t.item()),
                train=int(train),
            )

            writer.write_row(StepLogger.instance().drain())

            x_t, info = x_next, next_info
