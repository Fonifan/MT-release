"""Run and summarize the fixed multi-seed Patient mechanistic-ablation campaign.

The campaign differs from the sensitivity grid in two important ways: every condition is
evaluated at six matched seeds, and one condition forks only the continuations from the
reference checkpoints.  Training conditions still delegate to ``run_patient_pair.sh`` and
all scientific metrics come from ``grid_metrics.py``.
"""

import argparse
import csv
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import signal
import statistics
import subprocess
import sys
import time

from model.patient.config import PatientEnvConfig
from model.patient.config_overrides import cli_value, config_field_types
from .grid_metrics import (
    MetricsError,
    pair_artifacts_complete,
    summarize_pair,
    write_csv,
)


ALLOWED_MODES = {"train_and_branch", "branch_only"}
DEDICATED_TRAIN_FLAGS = {
    "actor_credit_mode": "--actor-credit-mode",
    "actor_state_mode": "--actor-state-mode",
}
POLICY_ABLATION_CONDITIONS = (
    "counterfactual_credit",
    "counterfactual_credit_fixed_entropy",
    "freezing_proxy_actor_input",
)
POLICY_GRID_CONDITIONS = ("reference",) + POLICY_ABLATION_CONDITIONS
POLICY_GRID_SELECTION_RULE = {
    "acquisition": "last50 >= 0.60 and last50 > first50",
    "abrupt_extinction": "last50 <= 0.25 and last50 < first50",
    "linear_extinction": "first50 - last50 >= 0.20 and last50 < 0.80",
    "reinstatement": "test first5 >= 0.60 and exceeds extinction last50",
    "reacquisition": "last10 >= 0.60 and last10 > first10",
    "other": "finite actor and critic losses; both schedules must pass",
}
POLICY_INVARIANT_SCALARS = {
    "freezing",
    "enc_x_norm",
    "enc_s_norm",
    "enc_seq_out_norm",
    "enc_h_norm",
    "enc_lstm_h_norm",
    "enc_lstm_c_norm",
    "alpha",
    "prior_kind",
    "counts_total",
    "denominator",
    "log_std",
    "obs_std",
    "split_now",
    "n_active",
    "q_new",
    "best_active_q",
    "split_gap_ema",
    "split_evidence_ready",
    "new_score",
    "best_active",
    "gap",
    "split_threshold",
    "recon",
    "kl",
    "beta_kl",
    "elbo",
    "elbo_beta",
    "split_pen",
    "split_pen_lambda",
    "inactive_mass",
    "loss",
    "t",
    "phase",
    "shock",
    "done",
    "x_mean",
    "x_std",
    "x_norm",
    "x_mean_env",
    "ext_progress",
    "p_shock_env",
    "train",
}
POLICY_INVARIANT_PREFIXES = (
    "p_shock_",
    "b_pred_",
    "posterior_logits_",
    "q_provisional_",
    "p_z_",
    "log_prior_",
    "dec_mu_",
    "dec_mu_std_",
    "dec_mu_min_",
    "dec_mu_max_",
    "dec_mu_norm_",
    "shock_logit_",
    "dec_pshock_",
    "log_p_x_",
    "log_p_r_",
    "log_p_r_unscaled_",
    "log_p_joint_",
    "q_z_",
    "counts_",
    "grad_norm_encoder_",
    "grad_norm_posterior_",
    "grad_norm_dec_",
    "param_norm_encoder_",
    "param_norm_posterior_",
    "param_norm_dec_",
)


@dataclasses.dataclass(frozen=True)
class CampaignJob:
    condition: str
    seed: int
    mode: str
    train_overrides: dict
    continuation_overrides: dict
    source_condition: str | None
    pair_dir: Path
    source_pair_dir: Path | None


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _resolve(path, base):
    path = Path(path)
    return path if path.is_absolute() else (base / path)


def _read_json(path, default=None):
    try:
        with Path(path).open() as handle:
            return json.load(handle)
    except FileNotFoundError:
        return default


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def _validate_scalar(name, value):
    field_type = config_field_types().get(name)
    if field_type is None:
        raise ValueError(f"unknown PatientEnvConfig field {name!r}")
    if field_type is bool:
        if type(value) is not bool:
            raise ValueError(f"{name} expects a JSON boolean, got {value!r}")
    elif field_type is int:
        if type(value) is not int:
            raise ValueError(f"{name} expects a JSON integer, got {value!r}")
    elif field_type is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} expects a JSON number, got {value!r}")
        value = float(value)
    elif field_type is str:
        if not isinstance(value, str):
            raise ValueError(f"{name} expects a JSON string, got {value!r}")
    return value


def _validate_overrides(mapping, context):
    if not isinstance(mapping, dict):
        raise ValueError(f"{context} must be a JSON object")
    return {name: _validate_scalar(name, value) for name, value in mapping.items()}


def _load_spec(path, repo_root):
    path = Path(path).resolve()
    with path.open() as handle:
        spec = json.load(handle)
    for key in ("name", "output_root", "seeds", "protocol", "conditions"):
        if key not in spec:
            raise ValueError(f"campaign spec is missing {key!r}")
    if not isinstance(spec["name"], str) or not spec["name"]:
        raise ValueError("campaign name must be a non-empty string")
    seeds = spec["seeds"]
    if not isinstance(seeds, list) or not seeds or any(type(seed) is not int for seed in seeds):
        raise ValueError("seeds must be a non-empty JSON integer list")
    if len(seeds) != len(set(seeds)):
        raise ValueError("seeds must not contain duplicates")
    if spec.get("branch_seed") != "match_training_seed":
        raise ValueError("branch_seed must be 'match_training_seed'")
    if type(spec.get("torch_threads", 1)) is not int or spec.get("torch_threads", 1) < 1:
        raise ValueError("torch_threads must be a positive integer")
    if not isinstance(spec["protocol"], dict):
        raise ValueError("protocol must be a JSON object")

    conditions = spec["conditions"]
    if not isinstance(conditions, list) or not conditions:
        raise ValueError("conditions must be a non-empty JSON list")
    ids = []
    normalized = []
    for raw in conditions:
        if not isinstance(raw, dict):
            raise ValueError("every condition must be a JSON object")
        condition_id = raw.get("id")
        mode = raw.get("mode")
        if not isinstance(condition_id, str) or not condition_id:
            raise ValueError("every condition needs a non-empty id")
        if mode not in ALLOWED_MODES:
            raise ValueError(f"condition {condition_id!r} has invalid mode {mode!r}")
        item = dict(raw)
        item["train_overrides"] = _validate_overrides(
            raw.get("train_overrides", {}), f"{condition_id}.train_overrides"
        )
        item["continuation_overrides"] = _validate_overrides(
            raw.get("continuation_overrides", {}),
            f"{condition_id}.continuation_overrides",
        )
        if mode == "branch_only" and not isinstance(raw.get("source_condition"), str):
            raise ValueError(f"branch-only condition {condition_id!r} needs source_condition")
        ids.append(condition_id)
        normalized.append(item)
    if len(ids) != len(set(ids)):
        raise ValueError("condition ids must not contain duplicates")
    known = set(ids)
    for condition in normalized:
        source = condition.get("source_condition")
        if source is not None and source not in known:
            raise ValueError(
                f"condition {condition['id']!r} has unknown source_condition {source!r}"
            )
    spec["conditions"] = normalized
    output_root = _resolve(spec["output_root"], repo_root).resolve()
    retained = spec.get("retained_reference_seed24")
    retained_path = None if retained is None else _resolve(retained, repo_root).resolve()
    return path, spec, output_root, retained_path


def _jobs(spec, output_root):
    jobs = []
    for condition in spec["conditions"]:
        for seed in spec["seeds"]:
            pair_dir = output_root / "conditions" / condition["id"] / f"seed{seed}"
            source = condition.get("source_condition")
            source_dir = (
                None
                if source is None
                else output_root / "conditions" / source / f"seed{seed}"
            )
            jobs.append(
                CampaignJob(
                    condition=condition["id"],
                    seed=seed,
                    mode=condition["mode"],
                    train_overrides=condition["train_overrides"],
                    continuation_overrides=condition["continuation_overrides"],
                    source_condition=source,
                    pair_dir=pair_dir,
                    source_pair_dir=source_dir,
                )
            )
    return jobs


def _job_paths(output_root, job):
    meta = output_root / "meta" / job.condition / f"seed{job.seed}"
    return {
        "config": meta / "effective_config.json",
        "status": meta / "status.json",
        "log": output_root / "logs" / job.condition / f"seed{job.seed}.log",
    }


def _effective_configs(job):
    base = dataclasses.asdict(PatientEnvConfig())
    base.update(job.train_overrides)
    base["seed"] = job.seed
    base["calm_steps"] = 0
    schedules = {}
    for schedule in ("abrupt", "linear"):
        config = dict(base)
        config["extinction_schedule"] = schedule
        schedules[schedule] = config
    continuation = dict(base)
    continuation.update(job.continuation_overrides)
    continuation["calm_steps"] = 60
    return {"training_by_schedule": schedules, "continuation": continuation}


def _metadata(spec_path, spec_hash, spec, job):
    source_checkpoints = []
    if job.source_pair_dir is not None:
        source_checkpoints = [
            str(job.source_pair_dir / f"seed{job.seed}_{schedule}" / "branch.pt")
            for schedule in ("abrupt", "linear")
        ]
    source_hashes = {}
    for checkpoint in source_checkpoints:
        checkpoint_path = Path(checkpoint)
        if checkpoint_path.is_file():
            source_hashes[checkpoint] = hashlib.sha256(
                checkpoint_path.read_bytes()
            ).hexdigest()
    return {
        "spec": str(spec_path),
        "spec_sha256": spec_hash,
        "campaign": spec["name"],
        "condition": job.condition,
        "seed": job.seed,
        "branch_seed": job.seed,
        "mode": job.mode,
        "train_overrides": job.train_overrides,
        "continuation_overrides": job.continuation_overrides,
        "effective_config": _effective_configs(job),
        "protocol": spec["protocol"],
        "pair_dir": str(job.pair_dir),
        "source_condition": job.source_condition,
        "source_pair_dir": "" if job.source_pair_dir is None else str(job.source_pair_dir),
        "source_checkpoints": source_checkpoints,
        "source_checkpoint_sha256": source_hashes,
        "plots_generated_during_campaign": False,
    }


def _prepare_metadata(output_root, spec_path, spec_hash, spec, job):
    paths = _job_paths(output_root, job)
    metadata = _metadata(spec_path, spec_hash, spec, job)
    existing = _read_json(paths["config"])
    if existing is not None:
        stable = (
            "condition",
            "seed",
            "mode",
            "train_overrides",
            "continuation_overrides",
            "pair_dir",
            "source_pair_dir",
        )
        changed = [name for name in stable if existing.get(name) != metadata.get(name)]
        if changed:
            raise RuntimeError(
                f"metadata collision for {job.condition}/seed{job.seed}: "
                + ", ".join(changed)
            )
    _write_json(paths["config"], metadata)
    return paths


def _command(repo_root, spec, job):
    command = [
        str(repo_root / "run_patient_pair.sh"),
        str(job.pair_dir),
        str(job.seed),
        str(job.seed),
        "--no-plots",
        "--torch-threads",
        str(spec.get("torch_threads", 1)),
    ]
    if job.mode == "branch_only":
        command.extend(["--branch-only-source", str(job.source_pair_dir)])
        for name, value in sorted(job.continuation_overrides.items()):
            command.extend(["--branch-set", f"{name}={cli_value(value)}"])
    else:
        for name, value in sorted(job.train_overrides.items()):
            if name not in config_field_types():
                raise ValueError(
                    f"condition {job.condition!r} is not executable yet: "
                    f"PatientEnvConfig has no field {name!r}"
                )
            dedicated_flag = DEDICATED_TRAIN_FLAGS.get(name)
            if dedicated_flag is None:
                command.extend(["--set", f"{name}={cli_value(value)}"])
            else:
                command.extend([dedicated_flag, cli_value(value)])
    return command


def _job_complete(job):
    if job.mode == "branch_only":
        try:
            return pair_artifacts_complete(
                job.pair_dir,
                job.seed,
                require_plots=False,
                training_pair_dir=job.source_pair_dir,
            )
        except TypeError:
            return False
    return pair_artifacts_complete(job.pair_dir, job.seed, require_plots=False)


def _ensure_feature_cache(repo_root):
    from data.paper_cache import require_cache
    try:
        require_cache(repo_root / PatientEnvConfig.feature_cache_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ablations] {exc}", file=sys.stderr)
        return 1
    return 0

def _terminate(active):
    for item in active.values():
        if item["process"].poll() is None:
            try:
                os.killpg(item["process"].pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 10.0
    for item in active.values():
        process = item["process"]
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        item["log_handle"].close()


def _run_jobs(repo_root, output_root, spec_path, spec_hash, spec, jobs, concurrency):
    pending = []
    for job in jobs:
        paths = _prepare_metadata(output_root, spec_path, spec_hash, spec, job)
        complete = _job_complete(job)
        status = _read_json(paths["status"], {})
        if complete and status.get("state") != "failed":
            if status.get("state") not in {"complete", "invalid"}:
                _write_json(
                    paths["status"],
                    {"state": "complete", "recovered_from_artifacts": True, "finished_at": _now()},
                )
            print(f"[ablations][skip] {job.condition}/seed{job.seed}: complete")
        else:
            pending.append(job)
    print(
        f"[ablations] {len(jobs)} jobs selected; {len(pending)} pending; "
        f"jobs={concurrency}"
    )
    queue = iter(pending)
    active = {}
    failed = []
    try:
        while True:
            while len(active) < concurrency:
                try:
                    job = next(queue)
                except StopIteration:
                    break
                paths = _job_paths(output_root, job)
                paths["log"].parent.mkdir(parents=True, exist_ok=True)
                try:
                    command = _command(repo_root, spec, job)
                except ValueError as exc:
                    failed.append(f"{job.condition}/seed{job.seed}")
                    _write_json(
                        paths["status"],
                        {"state": "failed", "launch_error": str(exc), "finished_at": _now()},
                    )
                    print(f"[ablations][failed] {job.condition}/seed{job.seed}: {exc}", file=sys.stderr)
                    continue
                log_handle = paths["log"].open("a")
                log_handle.write(f"\n===== {_now()} =====\n{shlex.join(command)}\n")
                log_handle.flush()
                started = time.monotonic()
                process = subprocess.Popen(
                    command,
                    cwd=repo_root,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                _write_json(
                    paths["status"],
                    {"state": "running", "pid": process.pid, "started_at": _now(), "command": command},
                )
                active[process.pid] = {
                    "process": process,
                    "job": job,
                    "paths": paths,
                    "started": started,
                    "log_handle": log_handle,
                }
                print(f"[ablations][start] {job.condition}/seed{job.seed} pid={process.pid}")
            if not active:
                break
            time.sleep(0.25)
            for pid, item in list(active.items()):
                process = item["process"]
                returncode = process.poll()
                if returncode is None:
                    continue
                item["log_handle"].close()
                elapsed = time.monotonic() - item["started"]
                job = item["job"]
                complete = _job_complete(job)
                success = returncode == 0 and complete
                _write_json(
                    item["paths"]["status"],
                    {
                        "state": "complete" if success else "failed",
                        "exit_code": returncode,
                        "artifacts_complete": complete,
                        "duration_seconds": round(elapsed, 3),
                        "finished_at": _now(),
                        "log": str(item["paths"]["log"]),
                    },
                )
                label = f"{job.condition}/seed{job.seed}"
                if success:
                    print(f"[ablations][done] {label} ({elapsed:.1f}s)")
                else:
                    failed.append(label)
                    print(
                        f"[ablations][failed] {label}: exit={returncode} "
                        f"artifacts_complete={complete}",
                        file=sys.stderr,
                    )
                del active[pid]
    except KeyboardInterrupt:
        print("\n[ablations] interrupted; terminating active jobs", file=sys.stderr)
        _terminate(active)
        for item in active.values():
            _write_json(item["paths"]["status"], {"state": "interrupted", "finished_at": _now()})
        return 130
    return 1 if failed else 0


def _manifest_rows(output_root, jobs):
    rows = []
    for job in jobs:
        paths = _job_paths(output_root, job)
        status = _read_json(paths["status"], {})
        complete = _job_complete(job)
        rows.append(
            {
                "condition": job.condition,
                "seed": job.seed,
                "mode": job.mode,
                "train_overrides": json.dumps(job.train_overrides, sort_keys=True, separators=(",", ":")),
                "continuation_overrides": json.dumps(
                    job.continuation_overrides, sort_keys=True, separators=(",", ":")
                ),
                "source_condition": job.source_condition or "",
                "source_checkpoints": ";".join(
                    str(job.source_pair_dir / f"seed{job.seed}_{schedule}" / "branch.pt")
                    for schedule in ("abrupt", "linear")
                ) if job.source_pair_dir else "",
                "state": status.get("state", "complete" if complete else "pending"),
                "exit_code": status.get("exit_code", ""),
                "duration_seconds": status.get("duration_seconds", ""),
                "artifacts_complete": complete,
                "pair_dir": str(job.pair_dir),
                "effective_config": str(paths["config"]),
                "log": str(paths["log"]),
            }
        )
    return rows


def _numeric_summary(rows, group):
    result = {"condition": group[0], "level": group[1], "schedule": group[2], "n": len(rows)}
    excluded = {"seed", "k_max"}
    keys = []
    for row in rows:
        for key, value in row.items():
            if key in excluded or key in keys or isinstance(value, bool):
                continue
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                keys.append(key)
    for key in keys:
        values = [
            float(row[key])
            for row in rows
            if isinstance(row.get(key), (int, float))
            and not isinstance(row.get(key), bool)
            and math.isfinite(float(row[key]))
        ]
        if not values:
            continue
        result[f"{key}_mean"] = statistics.fmean(values)
        result[f"{key}_sd"] = statistics.stdev(values) if len(values) >= 2 else ""
        result[f"{key}_n"] = len(values)
    return result


def _condition_summaries(schedule_rows, pair_rows):
    rows = []
    conditions = sorted({row["condition"] for row in schedule_rows + pair_rows})
    for condition in conditions:
        for schedule in ("abrupt", "linear"):
            selected = [
                row for row in schedule_rows
                if row["condition"] == condition and row["schedule"] == schedule
            ]
            if selected:
                rows.append(_numeric_summary(selected, (condition, "schedule", schedule)))
        selected = [row for row in pair_rows if row["condition"] == condition]
        if selected:
            rows.append(_numeric_summary(selected, (condition, "pair", "matched")))
    return rows


def _trajectory_rows(path):
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise MetricsError(f"empty CSV: {path}")
    return rows


def _trajectory_phase(rows, which):
    phases = sorted({int(float(row["phase"])) for row in rows})
    if not phases:
        raise MetricsError("trajectory has no phases")
    target = phases[0] if which == "first" else phases[-1]
    return [row for row in rows if int(float(row["phase"])) == target]


def _window_mean(rows, field, size, *, last=False):
    values = [float(row[field]) for row in rows]
    selected = values[-size:] if last else values[:size]
    if not selected or any(not math.isfinite(value) for value in selected):
        raise MetricsError(f"invalid {field!r} window")
    return statistics.fmean(selected)


def _policy_grid_schedule(job, schedule):
    run_dir = job.pair_dir / f"seed{job.seed}_{schedule}"
    train = _trajectory_rows(run_dir / "train_e0.csv")
    acquisition = _trajectory_phase(train, "first")
    extinction = _trajectory_phase(train, "last")
    sr_rows = _trajectory_rows(run_dir / "branch" / "sr" / "test.csv")
    memory = _trajectory_phase(sr_rows, "first")
    spontaneous_recovery = _trajectory_phase(sr_rows, "last")
    reinstatement_rows = _trajectory_rows(
        run_dir / "branch" / "reinstatement" / "test.csv"
    )
    reminder = _trajectory_phase(reinstatement_rows, "first")
    reinstatement = _trajectory_phase(reinstatement_rows, "last")
    reacquisition = _trajectory_rows(
        run_dir / "branch" / "rapid_reacq" / "test.csv"
    )

    row = {
        "condition": job.condition,
        "seed": job.seed,
        "schedule": schedule,
        "run_dir": str(run_dir),
    }
    phase_windows = (
        ("acquisition", acquisition, 50, 50),
        ("extinction", extinction, 50, 50),
        ("memory", memory, 5, 5),
        ("spontaneous_recovery", spontaneous_recovery, 5, 10),
        ("reminder", reminder, 5, 10),
        ("reinstatement_test", reinstatement, 5, 10),
        ("reacquisition", reacquisition, 10, 10),
    )
    for phase_name, phase_rows, first_size, last_size in phase_windows:
        for source, label in (("avoid", "avoid"), ("action_prob_avoid", "prob_avoid")):
            row[f"{phase_name}_{label}_first{first_size}"] = _window_mean(
                phase_rows, source, first_size
            )
            row[f"{phase_name}_{label}_last{last_size}"] = _window_mean(
                phase_rows, source, last_size, last=True
            )

    loss_rows = train + sr_rows + reinstatement_rows + reacquisition
    losses = []
    for field in ("actor_loss", "critic_loss"):
        values = [float(item[field]) for item in loss_rows if item.get(field) not in (None, "")]
        row[f"{field}_max_abs"] = max((abs(value) for value in values), default=0.0)
        losses.extend(values)
    row["losses_finite"] = all(math.isfinite(value) for value in losses)

    acquisition_first = row["acquisition_avoid_first50"]
    acquisition_last = row["acquisition_avoid_last50"]
    extinction_first = row["extinction_avoid_first50"]
    extinction_last = row["extinction_avoid_last50"]
    reinstatement_first = row["reinstatement_test_avoid_first5"]
    reacquisition_first = row["reacquisition_avoid_first10"]
    reacquisition_last = row["reacquisition_avoid_last10"]
    row["acquisition_pass"] = (
        acquisition_last >= 0.60 and acquisition_last > acquisition_first
    )
    if schedule == "abrupt":
        row["extinction_pass"] = (
            extinction_last <= 0.25 and extinction_last < extinction_first
        )
    else:
        row["extinction_pass"] = (
            extinction_first - extinction_last >= 0.20 and extinction_last < 0.80
        )
    row["reinstatement_pass"] = (
        reinstatement_first >= 0.60 and reinstatement_first > extinction_last
    )
    row["reacquisition_pass"] = (
        reacquisition_last >= 0.60 and reacquisition_last > reacquisition_first
    )
    row["schedule_pass"] = row["losses_finite"] and all(
        row[name]
        for name in (
            "acquisition_pass",
            "extinction_pass",
            "reinstatement_pass",
            "reacquisition_pass",
        )
    )
    return row


def _policy_grid_summary(schedule_rows, pair_rows):
    summaries = []
    pass_fields = (
        "acquisition_pass",
        "extinction_pass",
        "reinstatement_pass",
        "reacquisition_pass",
        "schedule_pass",
    )
    for condition in POLICY_GRID_CONDITIONS:
        for schedule in ("abrupt", "linear"):
            selected = [
                row
                for row in schedule_rows
                if row["condition"] == condition and row["schedule"] == schedule
            ]
            if not selected:
                continue
            summary = _numeric_summary(selected, (condition, "schedule", schedule))
            for field in pass_fields:
                summary[f"{field}_count"] = sum(bool(row[field]) for row in selected)
                summary[f"{field}_rate"] = statistics.fmean(
                    float(bool(row[field])) for row in selected
                )
            summaries.append(summary)
        selected_pairs = [row for row in pair_rows if row["condition"] == condition]
        if selected_pairs:
            summaries.append(
                {
                    "condition": condition,
                    "level": "pair",
                    "schedule": "matched",
                    "n": len(selected_pairs),
                    "pair_pass_count": sum(bool(row["pair_pass"]) for row in selected_pairs),
                    "pair_pass_rate": statistics.fmean(
                        float(bool(row["pair_pass"])) for row in selected_pairs
                    ),
                }
            )
    return summaries


def _policy_grid_results(output_root, jobs):
    schedule_rows = []
    pair_rows = []
    job_map = {(job.condition, job.seed): job for job in jobs}
    for condition in POLICY_GRID_CONDITIONS:
        for seed in sorted({job.seed for job in jobs}):
            job = job_map.get((condition, seed))
            if job is None or not _job_complete(job):
                continue
            schedules = [
                _policy_grid_schedule(job, schedule)
                for schedule in ("abrupt", "linear")
            ]
            schedule_rows.extend(schedules)
            pair_rows.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "pair_pass": all(row["schedule_pass"] for row in schedules),
                    "abrupt_pass": schedules[0]["schedule_pass"],
                    "linear_pass": schedules[1]["schedule_pass"],
                }
            )
    summary_rows = _policy_grid_summary(schedule_rows, pair_rows)
    write_csv(output_root / "policy_grid_schedule_results.csv", schedule_rows)
    write_csv(output_root / "policy_grid_pair_results.csv", pair_rows)
    write_csv(output_root / "policy_grid_summary.csv", summary_rows)
    payload = {
        "selection_rule": POLICY_GRID_SELECTION_RULE,
        "schedule_results": schedule_rows,
        "pair_results": pair_rows,
        "summary": summary_rows,
    }
    _write_json(output_root / "policy_grid_results.json", payload)
    return payload


def _write_markdown(path, pair_rows, manifest_rows, policy_grid_results=None):
    lines = [
        "# Patient mechanistic-ablation campaign",
        "",
        f"Completed jobs: {sum(row['state'] == 'complete' for row in manifest_rows)}/{len(manifest_rows)}.",
        "",
        "| Condition | Seed | Integrity | Causes A/L | SR A-L | Reinstatement A-L | Reacq A-L |",
        "|---|---:|:---:|:---:|---:|---:|---:|",
    ]
    for row in sorted(pair_rows, key=lambda item: (item["condition"], item["seed"])):
        if row.get("overall_grade") == "INVALID":
            cells = [row["condition"], str(row["seed"]), "INVALID", "—", "—", "—", "—"]
        else:
            cells = [
                row["condition"],
                str(row["seed"]),
                "pass" if row["integrity_pass"] else "fail",
                f"{row['abrupt_cause_count']}/{row['linear_cause_count']}",
                f"{row['sr_lift_abrupt_minus_linear']:+.3f}",
                f"{row['reinstatement_lift_abrupt_minus_linear']:+.3f}",
                f"{row['reacq_onset5_abrupt_minus_linear']:+.3f}",
            ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "Effects are matched abrupt-minus-linear seed effects. SR and reinstatement first",
            "subtract the schedule-matched short-delay memory-test onset.",
            "",
        ]
    )
    if policy_grid_results:
        lines.extend(
            [
                "## Policy-ablation RL grid",
                "",
                "The policy conditions use the historical phase-wise sampled-avoidance gate;",
                "their reference-identical freezing effects above are not controller grades.",
                "",
                "| Condition | Schedule | Acquisition first50 -> last50 | Extinction first50 -> last50 | Reinstatement first5 | Reacquisition first10 -> last10 | Schedule passes |",
                "|---|:---:|---:|---:|---:|---:|---:|",
            ]
        )
        schedule_summaries = {
            (row["condition"], row["schedule"]): row
            for row in policy_grid_results["summary"]
            if row["level"] == "schedule"
        }
        for condition in POLICY_GRID_CONDITIONS:
            for schedule in ("abrupt", "linear"):
                row = schedule_summaries.get((condition, schedule))
                if row is None:
                    continue
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            condition,
                            schedule,
                            f"{row['acquisition_avoid_first50_mean']:.3f} -> {row['acquisition_avoid_last50_mean']:.3f}",
                            f"{row['extinction_avoid_first50_mean']:.3f} -> {row['extinction_avoid_last50_mean']:.3f}",
                            f"{row['reinstatement_test_avoid_first5_mean']:.3f}",
                            f"{row['reacquisition_avoid_first10_mean']:.3f} -> {row['reacquisition_avoid_last10_mean']:.3f}",
                            f"{row['schedule_pass_count']}/{row['n']}",
                        ]
                    )
                    + " |"
                )
        pair_summaries = {
            row["condition"]: row
            for row in policy_grid_results["summary"]
            if row["level"] == "pair"
        }
        lines.extend(["", "Matched-pair passes:"])
        for condition in POLICY_GRID_CONDITIONS:
            row = pair_summaries.get(condition)
            if row is not None:
                lines.append(
                    f"- `{condition}`: {row['pair_pass_count']}/{row['n']}"
                )
        lines.append("")
    path.write_text("\n".join(lines))


def _compare_csv(candidate, reference):
    with Path(candidate).open(newline="") as handle:
        candidate_rows = list(csv.DictReader(handle))
    with Path(reference).open(newline="") as handle:
        reference_rows = list(csv.DictReader(handle))
    if len(candidate_rows) != len(reference_rows):
        return {"match": False, "reason": "row_count", "candidate_rows": len(candidate_rows), "reference_rows": len(reference_rows)}
    reference_fields = list(reference_rows[0]) if reference_rows else []
    candidate_fields = list(candidate_rows[0]) if candidate_rows else []
    ignored = [name for name in reference_fields if "path" in name.lower() or "dir" in name.lower()]
    compared = [name for name in reference_fields if name not in ignored]
    missing = [name for name in compared if name not in candidate_fields]
    mismatches = []
    if not missing:
        for index, (candidate_row, reference_row) in enumerate(zip(candidate_rows, reference_rows)):
            for field in compared:
                if candidate_row[field] != reference_row[field]:
                    mismatches.append(
                        {
                            "row": index,
                            "field": field,
                            "reference": reference_row[field],
                            "candidate": candidate_row[field],
                        }
                    )
                    if len(mismatches) >= 20:
                        break
            if len(mismatches) >= 20:
                break
    return {
        "match": not missing and not mismatches,
        "rows": len(candidate_rows),
        "compared_fields": len(compared),
        "ignored_path_fields": ignored,
        "missing_reference_fields": missing,
        "candidate_only_fields": [name for name in candidate_fields if name not in reference_fields],
        "mismatch_count_capped": len(mismatches),
        "first_mismatches": mismatches,
    }


def _reference_comparison(output_root, candidate_dir, reference_dir):
    files = []
    for schedule in ("abrupt", "linear"):
        prefix = Path(f"seed24_{schedule}")
        files.append(prefix / "train_e0.csv")
        for protocol in ("sr", "reinstatement", "rapid_reacq"):
            files.append(prefix / "branch" / protocol / "test.csv")
            files.append(prefix / "branch" / protocol / "full.csv")
    comparisons = {}
    all_match = True
    for relative in files:
        candidate = candidate_dir / relative
        reference = reference_dir / relative
        if not candidate.is_file() or not reference.is_file():
            result = {"match": False, "reason": "missing_file"}
        else:
            result = _compare_csv(candidate, reference)
        comparisons[str(relative)] = result
        all_match = all_match and result["match"]
    payload = {
        "status": "PASS" if all_match else "FAIL",
        "candidate": str(candidate_dir),
        "reference": str(reference_dir),
        "compared_csv_files": len(files),
        "all_pre_existing_non_path_fields_exact": all_match,
        "files": comparisons,
    }
    _write_json(output_root / "reference_exact_comparison.json", payload)
    return all_match


def _cells_match(left, right, atol=1e-12):
    if left == right:
        return True, 0.0
    try:
        left_value = float(left)
        right_value = float(right)
    except (TypeError, ValueError):
        return False, None
    difference = abs(left_value - right_value)
    return math.isfinite(difference) and difference <= atol, difference


def _delay_invariance(output_root, jobs):
    """Audit the continuation-only delay intervention against its source branches."""
    stream_fields = (
        "t",
        "phase",
        "shock",
        "x_mean",
        "x_std",
        "x_norm",
        "x_mean_env",
        "ext_progress",
        "p_shock_env",
    )
    comparisons = []
    all_match = True
    expected_delay_jobs = [
        job for job in jobs if job.condition == "no_declared_delay_decay"
    ]
    delay_jobs = [job for job in expected_delay_jobs if _job_complete(job)]
    for job in delay_jobs:
        metadata = _read_json(_job_paths(output_root, job)["config"], {})
        recorded_hashes = metadata.get("source_checkpoint_sha256", {})
        for schedule in ("abrupt", "linear"):
            source_checkpoint = (
                job.source_pair_dir / f"seed{job.seed}_{schedule}" / "branch.pt"
            )
            actual_hash = (
                hashlib.sha256(source_checkpoint.read_bytes()).hexdigest()
                if source_checkpoint.is_file()
                else ""
            )
            hash_match = recorded_hashes.get(str(source_checkpoint)) == actual_hash
            for protocol in ("sr", "reinstatement", "rapid_reacq"):
                source = (
                    job.source_pair_dir
                    / f"seed{job.seed}_{schedule}"
                    / "branch"
                    / protocol
                    / "full.csv"
                )
                candidate = (
                    job.pair_dir
                    / f"seed{job.seed}_{schedule}"
                    / "branch"
                    / protocol
                    / "full.csv"
                )
                with source.open(newline="") as handle:
                    source_rows = list(csv.DictReader(handle))
                with candidate.open(newline="") as handle:
                    candidate_rows = list(csv.DictReader(handle))

                stream_mismatches = []
                max_stream_abs_difference = 0.0
                for index, (source_row, candidate_row) in enumerate(
                    zip(source_rows, candidate_rows)
                ):
                    for field in stream_fields:
                        match, difference = _cells_match(
                            source_row.get(field), candidate_row.get(field)
                        )
                        if difference is not None:
                            max_stream_abs_difference = max(
                                max_stream_abs_difference, difference
                            )
                        if not match and len(stream_mismatches) < 10:
                            stream_mismatches.append(
                                {
                                    "row": index,
                                    "field": field,
                                    "source": source_row.get(field),
                                    "candidate": candidate_row.get(field),
                                }
                            )

                prefix_mismatches = []
                max_prefix_abs_difference = 0.0
                prefix_rows = min(1000, len(source_rows), len(candidate_rows))
                common_fields = (
                    list(source_rows[0].keys())
                    if source_rows and candidate_rows
                    else []
                )
                for index in range(prefix_rows):
                    source_row = source_rows[index]
                    candidate_row = candidate_rows[index]
                    for field in common_fields:
                        match, difference = _cells_match(
                            source_row.get(field), candidate_row.get(field)
                        )
                        if difference is not None:
                            max_prefix_abs_difference = max(
                                max_prefix_abs_difference, difference
                            )
                        if not match and len(prefix_mismatches) < 10:
                            prefix_mismatches.append(
                                {
                                    "row": index,
                                    "field": field,
                                    "source": source_row.get(field),
                                    "candidate": candidate_row.get(field),
                                }
                            )

                row_count_match = len(source_rows) == len(candidate_rows)
                comparison_match = bool(
                    hash_match
                    and row_count_match
                    and not stream_mismatches
                    and not prefix_mismatches
                )
                all_match = all_match and comparison_match
                comparisons.append(
                    {
                        "seed": job.seed,
                        "schedule": schedule,
                        "protocol": protocol,
                        "source_checkpoint": str(source_checkpoint),
                        "source_checkpoint_sha256": actual_hash,
                        "recorded_checkpoint_hash_matches": hash_match,
                        "source_rows": len(source_rows),
                        "candidate_rows": len(candidate_rows),
                        "row_count_matches": row_count_match,
                        "environment_stream_fields": list(stream_fields),
                        "environment_stream_matches": not stream_mismatches,
                        "max_environment_stream_abs_difference": max_stream_abs_difference,
                        "environment_stream_mismatches": stream_mismatches,
                        "pre_continuation_prefix_rows": prefix_rows,
                        "pre_continuation_prefix_matches": not prefix_mismatches,
                        "max_pre_continuation_prefix_abs_difference": max_prefix_abs_difference,
                        "pre_continuation_prefix_mismatches": prefix_mismatches,
                        "status": "PASS" if comparison_match else "FAIL",
                    }
                )
    complete = len(delay_jobs) == len(expected_delay_jobs) and bool(expected_delay_jobs)
    status = "FAIL" if not all_match else "PASS" if complete else "INCOMPLETE"
    payload = {
        "status": status,
        "complete_delay_jobs": len(delay_jobs),
        "expected_delay_jobs": len(expected_delay_jobs),
        "comparison_count": len(comparisons),
        "numeric_absolute_tolerance": 1e-12,
        "note": (
            "The first 1,000 full-trajectory rows precede the continuation. "
            "Declared-delay decay is applied before the first continuation prediction, "
            "so there is no post-checkpoint prediction that precedes the intervention."
        ),
        "comparisons": comparisons,
    }
    _write_json(output_root / "delay_invariance.json", payload)
    return payload


def _policy_ablation_invariance(output_root, jobs):
    """Verify that actor-only interventions leave model/environment traces exact."""
    job_map = {(job.condition, job.seed): job for job in jobs}
    comparisons = []
    all_match = True
    for condition in POLICY_ABLATION_CONDITIONS:
        for seed in sorted({job.seed for job in jobs}):
            reference_job = job_map.get(("reference", seed))
            candidate_job = job_map.get((condition, seed))
            if (
                reference_job is None
                or candidate_job is None
                or not _job_complete(reference_job)
                or not _job_complete(candidate_job)
            ):
                comparisons.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "status": "MISSING",
                    }
                )
                all_match = False
                continue

            relative_files = []
            for schedule in ("abrupt", "linear"):
                prefix = Path(f"seed{seed}_{schedule}")
                relative_files.append(prefix / "train_e0.csv")
                for protocol in ("sr", "reinstatement", "rapid_reacq"):
                    relative_files.append(prefix / "branch" / protocol / "test.csv")
                    relative_files.append(prefix / "branch" / protocol / "full.csv")

            mismatches = []
            compared_cells = 0
            compared_rows = 0
            maximum_fields = 0
            for relative in relative_files:
                with (reference_job.pair_dir / relative).open(newline="") as handle:
                    reference_rows = list(csv.DictReader(handle))
                with (candidate_job.pair_dir / relative).open(newline="") as handle:
                    candidate_rows = list(csv.DictReader(handle))
                if len(reference_rows) != len(candidate_rows):
                    mismatches.append(
                        {
                            "file": str(relative),
                            "field": "row_count",
                            "reference": len(reference_rows),
                            "candidate": len(candidate_rows),
                        }
                    )
                    continue
                fields = [
                    name
                    for name in (reference_rows[0].keys() if reference_rows else [])
                    if name in POLICY_INVARIANT_SCALARS
                    or name.startswith(POLICY_INVARIANT_PREFIXES)
                ]
                maximum_fields = max(maximum_fields, len(fields))
                compared_rows += len(reference_rows)
                compared_cells += len(reference_rows) * len(fields)
                for row_index, (reference_row, candidate_row) in enumerate(
                    zip(reference_rows, candidate_rows)
                ):
                    for field in fields:
                        if reference_row[field] != candidate_row.get(field):
                            if len(mismatches) < 20:
                                mismatches.append(
                                    {
                                        "file": str(relative),
                                        "row": row_index,
                                        "field": field,
                                        "reference": reference_row[field],
                                        "candidate": candidate_row.get(field),
                                    }
                                )
            match = not mismatches
            all_match = all_match and match
            comparisons.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "status": "PASS" if match else "FAIL",
                    "compared_csv_files": len(relative_files),
                    "compared_rows": compared_rows,
                    "maximum_fields_per_row": maximum_fields,
                    "compared_cells": compared_cells,
                    "mismatches_capped": mismatches,
                }
            )

    payload = {
        "status": "PASS" if all_match else "FAIL",
        "reference_condition": "reference",
        "candidate_conditions": list(POLICY_ABLATION_CONDITIONS),
        "field_contract": {
            "scalars": sorted(POLICY_INVARIANT_SCALARS),
            "prefixes": list(POLICY_INVARIANT_PREFIXES),
        },
        "comparisons": comparisons,
    }
    _write_json(output_root / "policy_ablation_invariance.json", payload)
    return payload


def _summarize(output_root, jobs, retained_reference):
    schedule_rows = []
    pair_rows = []
    invalid = []
    for job in jobs:
        if not _job_complete(job):
            continue
        try:
            kwargs = {}
            if job.mode == "branch_only":
                kwargs["training_pair_dir"] = job.source_pair_dir
            schedules, pair = summarize_pair(
                job.pair_dir,
                seed=job.seed,
                k_max=int(_effective_configs(job)["continuation"]["k_max"]),
                **kwargs,
            )
        except (MetricsError, TypeError) as exc:
            invalid.append(f"{job.condition}/seed{job.seed}")
            pair_rows.append(
                {
                    "condition": job.condition,
                    "seed": job.seed,
                    "overall_grade": "INVALID",
                    "metrics_error": str(exc),
                    "pair_dir": str(job.pair_dir),
                }
            )
            status_path = _job_paths(output_root, job)["status"]
            status = _read_json(status_path, {})
            status.update(state="invalid", metrics_error=str(exc))
            _write_json(status_path, status)
            continue
        annotation = {
            "condition": job.condition,
            "condition_mode": job.mode,
            "train_overrides": json.dumps(job.train_overrides, sort_keys=True, separators=(",", ":")),
            "continuation_overrides": json.dumps(job.continuation_overrides, sort_keys=True, separators=(",", ":")),
        }
        schedule_rows.extend({**annotation, **row} for row in schedules)
        pair_rows.append({**annotation, **pair})

    manifest_rows = _manifest_rows(output_root, jobs)
    condition_rows = _condition_summaries(schedule_rows, pair_rows)
    write_csv(output_root / "schedule_results.csv", schedule_rows)
    write_csv(output_root / "pair_results.csv", pair_rows)
    write_csv(output_root / "condition_summary.csv", condition_rows)
    write_csv(output_root / "manifest.csv", manifest_rows)
    delay_invariance = _delay_invariance(output_root, jobs)
    policy_ablation_invariance = _policy_ablation_invariance(output_root, jobs)
    policy_grid_results = _policy_grid_results(output_root, jobs)
    summary = {
        "manifest_rows": manifest_rows,
        "schedule_results": schedule_rows,
        "pair_results": pair_rows,
        "condition_summary": condition_rows,
        "delay_invariance": delay_invariance,
        "policy_ablation_invariance": policy_ablation_invariance,
        "policy_grid_results": policy_grid_results,
    }
    _write_json(output_root / "summary.json", summary)
    _write_markdown(
        output_root / "summary.md",
        pair_rows,
        manifest_rows,
        policy_grid_results,
    )

    exact_ok = True
    reference_job = next(
        (job for job in jobs if job.condition == "reference" and job.seed == 24), None
    )
    if retained_reference is not None and reference_job is not None and _job_complete(reference_job):
        exact_ok = _reference_comparison(output_root, reference_job.pair_dir, retained_reference)
        status_path = _job_paths(output_root, reference_job)["status"]
        status = _read_json(status_path, {})
        if exact_ok:
            status.update(state="complete", reference_exact_comparison="PASS")
            status.pop("metrics_error", None)
        else:
            status.update(state="invalid", reference_exact_comparison="FAIL")
        _write_json(status_path, status)
        # The exact comparison can change the reference status after the first manifest
        # pass, so regenerate it from the final status.
        manifest_rows = _manifest_rows(output_root, jobs)
        write_csv(output_root / "manifest.csv", manifest_rows)
        summary["manifest_rows"] = manifest_rows
        _write_json(output_root / "summary.json", summary)
        _write_markdown(
            output_root / "summary.md",
            pair_rows,
            manifest_rows,
            policy_grid_results,
        )
    print(
        f"[ablations] summarized {len(pair_rows)} pairs and {len(schedule_rows)} schedules "
        f"under {output_root}"
    )
    if invalid:
        print(f"[ablations] invalid metrics: {', '.join(invalid)}", file=sys.stderr)
    if not exact_ok:
        print("[ablations] fresh seed-24 reference is not numerically invariant", file=sys.stderr)
    delay_ok = delay_invariance.get("status") != "FAIL"
    if not delay_ok:
        print("[ablations] delay-invariance audit failed", file=sys.stderr)
    policy_invariance_ok = policy_ablation_invariance.get("status") == "PASS"
    if not policy_invariance_ok:
        print("[ablations] policy-ablation invariance audit failed", file=sys.stderr)
    return 1 if invalid or not exact_ok or not delay_ok or not policy_invariance_ok else 0


def main():
    os.environ.setdefault("PATIENT_PYTHON", sys.executable)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "spec",
        nargs="?",
        default=str(
            Path(__file__).resolve().parent
            / "specs"
            / "patient_mechanistic_ablations.json"
        ),
    )
    parser.add_argument("--condition", action="append", default=[])
    parser.add_argument("--seed", action="append", type=int, default=[])
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--no-plots", action="store_true", help="accepted for the campaign contract; runs are always plot-free")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--output", type=Path, help="write a new campaign under this directory instead of the archived output root")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least one")
    if args.dry_run and args.summarize_only:
        parser.error("--dry-run and --summarize-only are mutually exclusive")

    repo_root = Path(__file__).resolve().parents[2]
    try:
        spec_path, spec, output_root, retained = _load_spec(
            _resolve(args.spec, Path.cwd()), repo_root
        )
        if args.output is not None:
            output_root = _resolve(args.output, repo_root)
        if args.seed:
            unknown = set(args.seed) - set(spec["seeds"])
            if unknown:
                raise ValueError(f"Unknown seeds {sorted(unknown)}")
            spec["seeds"] = args.seed
        all_jobs = _jobs(spec, output_root)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))
    known_conditions = {job.condition for job in all_jobs}
    unknown_conditions = set(args.condition) - known_conditions
    if unknown_conditions:
        parser.error("unknown condition(s): " + ", ".join(sorted(unknown_conditions)))
    unknown_seeds = set(args.seed) - set(spec["seeds"])
    if unknown_seeds:
        parser.error("unknown seed(s): " + ", ".join(map(str, sorted(unknown_seeds))))
    selected = [
        job for job in all_jobs
        if (not args.condition or job.condition in args.condition)
        and (not args.seed or job.seed in args.seed)
    ]

    print(
        f"[ablations] spec={spec_path} selected={len(selected)} total={len(all_jobs)} "
        f"output={output_root}"
    )
    for job in selected:
        print(
            f"  {job.condition}/seed{job.seed}: mode={job.mode} "
            f"train={json.dumps(job.train_overrides, sort_keys=True)} "
            f"continuation={json.dumps(job.continuation_overrides, sort_keys=True)}"
        )
    if args.dry_run:
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    spec_hash = hashlib.sha256(spec_path.read_bytes()).hexdigest()
    run_status = 0
    if not args.summarize_only:
        run_status = _ensure_feature_cache(repo_root)
        if run_status == 0:
            # Complete source trainings before scheduling branch-only interventions.
            for mode in ("train_and_branch", "branch_only"):
                stage = [job for job in selected if job.mode == mode]
                if stage:
                    run_status = _run_jobs(repo_root, output_root, spec_path, spec_hash,
                                           spec, stage, args.jobs)
                    if run_status:
                        break
        if run_status == 130:
            return run_status
    summary_status = _summarize(output_root, all_jobs, retained)
    return 1 if run_status or summary_status else 0


if __name__ == "__main__":
    raise SystemExit(main())
