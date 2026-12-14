"""Phase-aware metrics and qualitative grades for paired Patient experiments."""

import csv
import math
from pathlib import Path


ONSET_WINDOW = 5
ACQUISITION_FLOOR = 0.8
EXTINCTION_CEILING = 0.2
EXPECTED_ROWS = {
    "train": 1000,
    "sr": 100,
    "reinstatement": 75,
    "rapid_reacq": 50,
}


class MetricsError(RuntimeError):
    pass


def _read_csv(path):
    path = Path(path)
    if not path.is_file():
        raise MetricsError(f"missing CSV: {path}")
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise MetricsError(f"empty CSV: {path}")
    return rows


def _number(row, key):
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise MetricsError(f"invalid {key!r} value {row.get(key)!r}") from exc
    if not math.isfinite(value):
        raise MetricsError(f"non-finite {key!r} value {value!r}")
    return value


def _truth(value):
    return str(value).strip().lower() in {"1", "true", "yes"}


def _mean(values):
    if not values:
        raise MetricsError("cannot average an empty sequence")
    return sum(values) / len(values)


def _phase_rows(rows, which):
    phase_values = sorted({int(_number(row, "phase")) for row in rows})
    if not phase_values:
        raise MetricsError("trajectory has no phases")
    target = phase_values[0] if which == "first" else phase_values[-1]
    return [row for row in rows if int(_number(row, "phase")) == target]


def _series_metrics(rows, key, prefix, include_last100=False):
    values = [_number(row, key) for row in rows]
    max_index = max(range(len(values)), key=values.__getitem__)
    min_index = min(range(len(values)), key=values.__getitem__)
    result = {
        f"{prefix}_onset1": values[0],
        f"{prefix}_onset5": _mean(values[:ONSET_WINDOW]),
        f"{prefix}_onset10": _mean(values[:10]),
        f"{prefix}_max": values[max_index],
        f"{prefix}_max_t": int(_number(rows[max_index], "t")),
        f"{prefix}_min": values[min_index],
        f"{prefix}_min_t": int(_number(rows[min_index], "t")),
        f"{prefix}_mean": _mean(values),
        f"{prefix}_last10": _mean(values[-10:]),
    }
    if include_last100:
        result[f"{prefix}_last100"] = _mean(values[-100:])
    return result


def _avoidance_metrics(rows, prefix):
    values = [_number(row, "avoid") for row in rows]
    return {
        f"{prefix}_avoid_onset5": _mean(values[:ONSET_WINDOW]),
        f"{prefix}_avoid_onset10": _mean(values[:10]),
        f"{prefix}_avoid_mean": _mean(values),
        f"{prefix}_avoid_last10": _mean(values[-10:]),
    }


def _policy_probability_metrics(rows, prefix):
    values = [_number(row, "action_prob_avoid") for row in rows]
    return {
        f"{prefix}_prob_avoid_onset5": _mean(values[:ONSET_WINDOW]),
        f"{prefix}_prob_avoid_onset10": _mean(values[:10]),
        f"{prefix}_prob_avoid_mean": _mean(values),
        f"{prefix}_prob_avoid_last10": _mean(values[-10:]),
    }


def _split_steps(rows):
    return [int(_number(row, "t")) for row in rows if _truth(row.get("split_now"))]


def _split_phases(rows):
    return [int(_number(row, "phase")) for row in rows if _truth(row.get("split_now"))]


def _max_active(rows):
    return max(int(_number(row, "n_active")) for row in rows)


def _first_threshold_trial(rows, key, threshold):
    for index, row in enumerate(rows, start=1):
        if _number(row, key) >= threshold:
            return index
    return ""


def required_pair_artifacts(
    pair_dir, seed, require_plots=True, training_pair_dir=None
):
    pair_dir = Path(pair_dir)
    training_pair_dir = (
        pair_dir if training_pair_dir is None else Path(training_pair_dir)
    )
    required = []
    plot_suffixes = (
        ".png",
        "_inference.png",
        "_loss.png",
        "_split.png",
        "_decoders.png",
        "_ac.png",
        "_norms.png",
    )
    for schedule in ("abrupt", "linear"):
        run_dir = pair_dir / f"seed{seed}_{schedule}"
        training_run_dir = training_pair_dir / f"seed{seed}_{schedule}"
        train_base = training_run_dir / "train_e0"
        required.extend(
            [training_run_dir / "train_e0.csv", training_run_dir / "branch.pt"]
        )
        if require_plots:
            required.extend(Path(f"{train_base}{suffix}") for suffix in plot_suffixes)
        for protocol in ("sr", "reinstatement", "rapid_reacq"):
            protocol_dir = run_dir / "branch" / protocol
            full_base = protocol_dir / "full"
            required.extend([protocol_dir / "test.csv", protocol_dir / "full.csv"])
            if require_plots:
                required.extend(Path(f"{full_base}{suffix}") for suffix in plot_suffixes)
    return required


def pair_artifacts_complete(
    pair_dir, seed, require_plots=True, training_pair_dir=None
):
    return all(
        path.is_file()
        for path in required_pair_artifacts(
            pair_dir,
            seed,
            require_plots=require_plots,
            training_pair_dir=training_pair_dir,
        )
    )


def summarize_schedule(pair_dir, seed, schedule, training_pair_dir=None):
    """Return one flat metric row for one schedule in a completed pair."""
    run_dir = Path(pair_dir) / f"seed{seed}_{schedule}"
    training_pair_dir = (
        Path(pair_dir) if training_pair_dir is None else Path(training_pair_dir)
    )
    training_run_dir = training_pair_dir / f"seed{seed}_{schedule}"
    train = _read_csv(training_run_dir / "train_e0.csv")
    sr_rows = _read_csv(run_dir / "branch" / "sr" / "test.csv")
    reinstatement_rows = _read_csv(
        run_dir / "branch" / "reinstatement" / "test.csv"
    )
    reacq_rows = _read_csv(run_dir / "branch" / "rapid_reacq" / "test.csv")

    observed_lengths = {
        "train": len(train),
        "sr": len(sr_rows),
        "reinstatement": len(reinstatement_rows),
        "rapid_reacq": len(reacq_rows),
    }
    if observed_lengths != EXPECTED_ROWS:
        raise MetricsError(
            f"{schedule} trajectory lengths are {observed_lengths}, expected {EXPECTED_ROWS}"
        )

    acquisition = _phase_rows(train, "first")
    extinction = _phase_rows(train, "last")
    memory_test = _phase_rows(sr_rows, "first")
    sr_test = _phase_rows(sr_rows, "last")
    reminder = _phase_rows(reinstatement_rows, "first")
    reinstatement_test = _phase_rows(reinstatement_rows, "last")
    reacquisition = _phase_rows(reacq_rows, "last")

    split_steps = _split_steps(train)
    split_phases = _split_phases(train)
    # Every accepted cause corresponds to one split event; t=0 instantiates cause zero.
    cause_count = len(split_steps)
    if cause_count < 1:
        raise MetricsError(f"{schedule} training never instantiated its initial cause")

    row = {
        "seed": seed,
        "schedule": schedule,
        "run_dir": str(run_dir),
        "integrity_pass": True,
        "train_rows": len(train),
        "sr_rows": len(sr_rows),
        "reinstatement_rows": len(reinstatement_rows),
        "reacq_rows": len(reacq_rows),
        "cause_count_post_extinction": cause_count,
        "max_logged_active_train": _max_active(train),
        "extra_split_count_train": max(0, cause_count - 1),
        "extra_split_steps_train": ";".join(map(str, split_steps[1:])),
        "extra_split_phases_train": ";".join(map(str, split_phases[1:])),
        "sr_branch_split_count": len(_split_steps(sr_rows)),
        "reinstatement_branch_split_count": len(_split_steps(reinstatement_rows)),
        "reacq_branch_split_count": len(_split_steps(reacq_rows)),
    }

    for rows, prefix, last100 in (
        (acquisition, "acq_freezing", True),
        (extinction, "ext_freezing", True),
        (memory_test, "memory_freezing", False),
        (sr_test, "sr_freezing", False),
        (reminder, "reminder_freezing", False),
        (reinstatement_test, "reinstatement_freezing", False),
        (reacquisition, "reacq_freezing", False),
    ):
        row.update(_series_metrics(rows, "freezing", prefix, include_last100=last100))
        behavior_prefix = prefix.removesuffix("_freezing")
        row.update(_avoidance_metrics(rows, behavior_prefix))
        row.update(_policy_probability_metrics(rows, behavior_prefix))

    all_rows = train + sr_rows + reinstatement_rows + reacq_rows
    all_freezing = [_number(item, "freezing") for item in all_rows]
    row.update(
        freezing_max_all=max(all_freezing),
        freezing_min_all=min(all_freezing),
        extinction_reduction=(
            row["acq_freezing_last10"] - row["ext_freezing_last10"]
        ),
        sr_lift=(
            row["sr_freezing_onset5"] - row["memory_freezing_onset5"]
        ),
        reinstatement_lift=(
            row["reinstatement_freezing_onset5"]
            - row["memory_freezing_onset5"]
        ),
        reacq_trials_to_freezing_0_5=_first_threshold_trial(
            reacquisition, "freezing", 0.5
        ),
    )
    return row


def _acquisition_pair_integrity(pair_dir, seed):
    abrupt = _phase_rows(
        _read_csv(Path(pair_dir) / f"seed{seed}_abrupt" / "train_e0.csv"),
        "first",
    )
    linear = _phase_rows(
        _read_csv(Path(pair_dir) / f"seed{seed}_linear" / "train_e0.csv"),
        "first",
    )
    if len(abrupt) != len(linear):
        return False, float("inf"), False, False
    freezing_diff = max(
        abs(_number(a, "freezing") - _number(b, "freezing"))
        for a, b in zip(abrupt, linear)
    )
    shocks_equal = all(
        _number(a, "shock") == _number(b, "shock")
        for a, b in zip(abrupt, linear)
    )
    actions_equal = all(
        _number(a, "avoid") == _number(b, "avoid")
        for a, b in zip(abrupt, linear)
    )
    return (
        freezing_diff <= 1e-7 and shocks_equal and actions_equal,
        freezing_diff,
        shocks_equal,
        actions_equal,
    )


def classify_structure(abrupt_causes, linear_causes, k_max):
    if linear_causes == 1 and abrupt_causes == 2:
        return "EXACT_STRUCTURE"
    if linear_causes == 1 and 2 < abrupt_causes <= k_max:
        return "WEAK_STRUCTURAL_FAIL"
    return "STRUCTURAL_FAIL"


def classify_behavior(abrupt, linear):
    sr_difference = abrupt["sr_lift"] - linear["sr_lift"]
    reinstatement_difference = (
        abrupt["reinstatement_lift"] - linear["reinstatement_lift"]
    )
    reacq_difference = (
        abrupt["reacq_freezing_onset5"] - linear["reacq_freezing_onset5"]
    )
    directional_pass = (
        sr_difference > 0.0
        and reinstatement_difference > 0.0
        and reacq_difference > 0.0
    )
    absolute_pass = (
        abrupt["acq_freezing_last10"] >= ACQUISITION_FLOOR
        and linear["acq_freezing_last10"] >= ACQUISITION_FLOOR
        and abrupt["ext_freezing_last10"] <= EXTINCTION_CEILING
        and linear["ext_freezing_last10"] <= EXTINCTION_CEILING
    )
    grade = (
        "PASS"
        if directional_pass and absolute_pass
        else "WEAK_PASS"
        if directional_pass
        else "BEHAVIORAL_FAIL"
    )
    differences = {
        "sr": sr_difference,
        "reinstatement": reinstatement_difference,
        "reacq": reacq_difference,
    }
    return grade, directional_pass, absolute_pass, differences


def summarize_pair(pair_dir, seed, k_max, training_pair_dir=None):
    """Summarize and classify a completed abrupt/linear pair."""
    abrupt = summarize_schedule(
        pair_dir, seed, "abrupt", training_pair_dir=training_pair_dir
    )
    linear = summarize_schedule(
        pair_dir, seed, "linear", training_pair_dir=training_pair_dir
    )
    acquisition_pair_dir = pair_dir if training_pair_dir is None else training_pair_dir
    pair_integrity, acquisition_diff, shocks_equal, actions_equal = (
        _acquisition_pair_integrity(acquisition_pair_dir, seed)
    )

    abrupt_causes = abrupt["cause_count_post_extinction"]
    linear_causes = linear["cause_count_post_extinction"]
    structure_grade = classify_structure(abrupt_causes, linear_causes, k_max)
    behavior_grade, directional_pass, absolute_pass, differences = classify_behavior(
        abrupt, linear
    )
    sr_difference = differences["sr"]
    reinstatement_difference = differences["reinstatement"]
    reacq_difference = differences["reacq"]

    integrity_pass = bool(
        abrupt["integrity_pass"] and linear["integrity_pass"] and pair_integrity
    )
    if not integrity_pass:
        overall_grade = "INVALID"
    elif structure_grade == "STRUCTURAL_FAIL" or behavior_grade == "BEHAVIORAL_FAIL":
        overall_grade = "FAIL"
    elif structure_grade == "EXACT_STRUCTURE" and behavior_grade == "PASS":
        overall_grade = "PASS"
    else:
        overall_grade = "WEAK_PASS"

    pair = {
        "seed": seed,
        "pair_dir": str(pair_dir),
        "k_max": k_max,
        "integrity_pass": integrity_pass,
        "acquisition_pair_identical": pair_integrity,
        "acquisition_freezing_max_abs_diff": acquisition_diff,
        "acquisition_shocks_equal": shocks_equal,
        "acquisition_actions_equal": actions_equal,
        "abrupt_cause_count": abrupt_causes,
        "linear_cause_count": linear_causes,
        "abrupt_extra_split_steps_train": abrupt["extra_split_steps_train"],
        "linear_extra_split_steps_train": linear["extra_split_steps_train"],
        "abrupt_sr_branch_split_count": abrupt["sr_branch_split_count"],
        "linear_sr_branch_split_count": linear["sr_branch_split_count"],
        "abrupt_reinstatement_branch_split_count": abrupt[
            "reinstatement_branch_split_count"
        ],
        "linear_reinstatement_branch_split_count": linear[
            "reinstatement_branch_split_count"
        ],
        "abrupt_reacq_branch_split_count": abrupt["reacq_branch_split_count"],
        "linear_reacq_branch_split_count": linear["reacq_branch_split_count"],
        "structure_grade": structure_grade,
        "capacity_saturated": abrupt_causes == k_max,
        "abrupt_sr_lift": abrupt["sr_lift"],
        "linear_sr_lift": linear["sr_lift"],
        "sr_lift_abrupt_minus_linear": sr_difference,
        "abrupt_reinstatement_lift": abrupt["reinstatement_lift"],
        "linear_reinstatement_lift": linear["reinstatement_lift"],
        "reinstatement_lift_abrupt_minus_linear": reinstatement_difference,
        "abrupt_reacq_onset5": abrupt["reacq_freezing_onset5"],
        "linear_reacq_onset5": linear["reacq_freezing_onset5"],
        "reacq_onset5_abrupt_minus_linear": reacq_difference,
        "abrupt_sr_avoid_lift": (
            abrupt["sr_avoid_onset5"] - abrupt["memory_avoid_onset5"]
        ),
        "linear_sr_avoid_lift": (
            linear["sr_avoid_onset5"] - linear["memory_avoid_onset5"]
        ),
        "sr_avoid_lift_abrupt_minus_linear": (
            abrupt["sr_avoid_onset5"]
            - abrupt["memory_avoid_onset5"]
            - linear["sr_avoid_onset5"]
            + linear["memory_avoid_onset5"]
        ),
        "abrupt_reinstatement_avoid_lift": (
            abrupt["reinstatement_avoid_onset5"]
            - abrupt["memory_avoid_onset5"]
        ),
        "linear_reinstatement_avoid_lift": (
            linear["reinstatement_avoid_onset5"]
            - linear["memory_avoid_onset5"]
        ),
        "reinstatement_avoid_lift_abrupt_minus_linear": (
            abrupt["reinstatement_avoid_onset5"]
            - abrupt["memory_avoid_onset5"]
            - linear["reinstatement_avoid_onset5"]
            + linear["memory_avoid_onset5"]
        ),
        "abrupt_reacq_avoid_onset5": abrupt["reacq_avoid_onset5"],
        "linear_reacq_avoid_onset5": linear["reacq_avoid_onset5"],
        "reacq_avoid_onset5_abrupt_minus_linear": (
            abrupt["reacq_avoid_onset5"] - linear["reacq_avoid_onset5"]
        ),
        "abrupt_sr_prob_avoid_lift": (
            abrupt["sr_prob_avoid_onset5"]
            - abrupt["memory_prob_avoid_onset5"]
        ),
        "linear_sr_prob_avoid_lift": (
            linear["sr_prob_avoid_onset5"]
            - linear["memory_prob_avoid_onset5"]
        ),
        "sr_prob_avoid_lift_abrupt_minus_linear": (
            abrupt["sr_prob_avoid_onset5"]
            - abrupt["memory_prob_avoid_onset5"]
            - linear["sr_prob_avoid_onset5"]
            + linear["memory_prob_avoid_onset5"]
        ),
        "abrupt_reinstatement_prob_avoid_lift": (
            abrupt["reinstatement_prob_avoid_onset5"]
            - abrupt["memory_prob_avoid_onset5"]
        ),
        "linear_reinstatement_prob_avoid_lift": (
            linear["reinstatement_prob_avoid_onset5"]
            - linear["memory_prob_avoid_onset5"]
        ),
        "reinstatement_prob_avoid_lift_abrupt_minus_linear": (
            abrupt["reinstatement_prob_avoid_onset5"]
            - abrupt["memory_prob_avoid_onset5"]
            - linear["reinstatement_prob_avoid_onset5"]
            + linear["memory_prob_avoid_onset5"]
        ),
        "abrupt_reacq_prob_avoid_onset5": abrupt[
            "reacq_prob_avoid_onset5"
        ],
        "linear_reacq_prob_avoid_onset5": linear[
            "reacq_prob_avoid_onset5"
        ],
        "reacq_prob_avoid_onset5_abrupt_minus_linear": (
            abrupt["reacq_prob_avoid_onset5"]
            - linear["reacq_prob_avoid_onset5"]
        ),
        "abrupt_reacq_trials_to_freezing_0_5": abrupt[
            "reacq_trials_to_freezing_0_5"
        ],
        "linear_reacq_trials_to_freezing_0_5": linear[
            "reacq_trials_to_freezing_0_5"
        ],
        "abrupt_acq_last10": abrupt["acq_freezing_last10"],
        "linear_acq_last10": linear["acq_freezing_last10"],
        "abrupt_ext_last10": abrupt["ext_freezing_last10"],
        "linear_ext_last10": linear["ext_freezing_last10"],
        "abrupt_freezing_max_all": abrupt["freezing_max_all"],
        "linear_freezing_max_all": linear["freezing_max_all"],
        "abrupt_freezing_min_all": abrupt["freezing_min_all"],
        "linear_freezing_min_all": linear["freezing_min_all"],
        "absolute_acquisition_extinction_pass": absolute_pass,
        "directional_recovery_pass": directional_pass,
        "behavior_grade": behavior_grade,
        "overall_grade": overall_grade,
        "unexpected_continuation_split": any(
            schedule[f"{protocol}_branch_split_count"] > 0
            for schedule in (abrupt, linear)
            for protocol in ("sr", "reinstatement", "reacq")
        ),
    }
    return [abrupt, linear], pair


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        return
    fieldnames = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
