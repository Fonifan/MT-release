# Changes against the student's original code (Fonifan/MT-release, commit 024bef4)

Model code: 8 files in `model/patient/`, about 70 added lines. The latent causes, the split rule, the networks and the actor-critic update are untouched; the learning rule for the causes' shock values is new (item 5).

1. **Avoiding hides the outcome** (`avoid_hides_outcome`, default on). On an avoided trial the memory makes no inference and no update; only the usual per-trial decay of the cause counts takes place. The actor sees only the cost of avoiding. *Needed because* in the original the agent saw every shock, avoided or not. Off = the original behaviour, used as control.
2. **Trials without a choice** (`avoid_available` per protocol segment; `avoid_available_ext`, `avoid_available_test`). The agent can only approach, and the policy does not learn. *Needed for* Pavlovian acquisition, response prevention, and the inescapable shocks before the reinstatement test.
3. **Avoidance-learning phase** (`avoidance_steps`, 100 trials, shock still certain) between acquisition and extinction. *Needed because* the actor no longer learns during Pavlovian acquisition, and earlier pilots showed that free choice from the first trial weakens fear learning.
4. **One action per trial** (`policy_action_replicas` 32 -> 1; the student's own setting). *Needed because* the 31 extra virtual actions would have to be rewarded with an outcome the agent did not see.
5. **Plain SGD for the causes' shock values** (`shock_optimizer` in `generative/manager.py`, `reward_decoder_lr` 0.048). The networks keep Adam. Each cause's value (logit) v then follows a delta rule: `v_k += learning rate x shock weight x assignment to k x (shock - predicted shock of k)`. *Needed because* with Adam the momentum kept moving the value of a cause that was no longer active.

New: `experiments/avoidance/` (conditions, runner, analysis, persistence test, skipped-trial test, belief-use test, effect sizes, robustness, other memory modules, figures) and `experiments/rats/` (fit to Gershman et al. 2013, port of Song et al. 2022, comparison, search for the schedule effect and its mechanism).

24 Dec (final): model unchanged except for comments; shock-trial conditions renamed to their true numbers; extra measures for the return of fear; short-delay reacquisition; Transformer, stick-breaking and no-KL conditions; seeds of the reported runs in `conditions.py`; `requirements.txt` lists the versions used.

**Checks:** items 1-4 alone leave fear identical to the original code on every trial when there is no choice and no avoidance phase (checked before item 5). Item 5 follows the equation above to rounding error, and changes fear also without choice.

**Limits:** the thesis scripts (`run_all.py`, `analysis/`, `experiments/patient`, `experiments/cues`) are unchanged and expect the original 1000-trial protocol; use the original release for them. If the first trial of a log is hidden, that log has no per-cause columns.

Reproduce (about 3 hours on 4 cores; HANDSCORES = handscores/ of github.com/mingyus/fear-extinction-latent-cause-inference; needs openpyxl and scipy):

    python -m experiments.avoidance.run runs --jobs 4        (all conditions with the reported seeds)
    python -m experiments.avoidance.persistence results --jobs 4
    python -m experiments.avoidance.skipping results --jobs 4
    python -m experiments.avoidance.belief results --jobs 4
    python -m experiments.avoidance.analyse runs results
    python -m experiments.avoidance.figures runs results
    python -m experiments.rats.fit HANDSCORES rats --jobs 4
    python -m experiments.rats.compare HANDSCORES rats --jobs 4
    python -m experiments.rats.schedule_effect HANDSCORES rats --jobs 4
    python -m experiments.rats.schedule_effect HANDSCORES rats --jobs 4 --refine
    python -m experiments.rats.schedule_effect HANDSCORES rats --jobs 4 --single-cause
    python -m experiments.rats.mechanism HANDSCORES rats --jobs 4
    python -m experiments.rats.figure_mechanism HANDSCORES rats results
    python -m experiments.avoidance.claims runs results
    python -m experiments.avoidance.figures_claims results rats HANDSCORES results

Seeds: 48 (24-31, 40-79) for the main comparisons, 24 for each random setting, 16 (24-31, 40-47) otherwise.
