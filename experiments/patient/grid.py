"""Run resumable OAT and targeted-combination Patient grids.

Each unique parameter setting launches run_patient_pair.sh once. That script already runs
the abrupt and linear pipelines concurrently; this harness additionally runs multiple
parameter settings concurrently with a bounded --jobs pool.
"""

import argparse
import dataclasses
import datetime as dt
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time

from model.patient.config import PatientEnvConfig
from model.patient.config_overrides import (
    cli_value,
    config_field_types,
    validate_override_names,
)
from .grid_metrics import (
    MetricsError,
    pair_artifacts_complete,
    summarize_pair,
    write_csv,
)


@dataclasses.dataclass
class Setting:
    id: str
    overrides: dict
    config: dict
    memberships: set
    pair_dir: Path | None = None


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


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


def _normalize_value(name, value):
    value_type = config_field_types()[name]
    if value_type is bool:
        if type(value) is not bool:
            raise ValueError(f"{name} expects a JSON boolean, got {value!r}")
        return value
    if value_type is int:
        if type(value) is not int:
            raise ValueError(f"{name} expects a JSON integer, got {value!r}")
        return value
    if value_type is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} expects a JSON number, got {value!r}")
        return float(value)
    if value_type is str:
        if not isinstance(value, str):
            raise ValueError(f"{name} expects a JSON string, got {value!r}")
        return value
    raise ValueError(f"unsupported PatientEnvConfig type for {name}: {value_type!r}")


def _normalize_mapping(mapping, context):
    if not isinstance(mapping, dict):
        raise ValueError(f"{context} must be a JSON object")
    validate_override_names(mapping)
    return {name: _normalize_value(name, value) for name, value in mapping.items()}


def _load_spec(path):
    path = Path(path).resolve()
    with path.open() as handle:
        spec = json.load(handle)
    for required in ("name", "seed", "baseline", "oat", "combinations"):
        if required not in spec:
            raise ValueError(f"grid spec is missing {required!r}")
    if not isinstance(spec["name"], str) or not spec["name"]:
        raise ValueError("grid spec name must be a non-empty string")
    if type(spec["seed"]) is not int:
        raise ValueError("grid seed must be an integer")
    setting_sources = spec.get("setting_sources", {})
    if not isinstance(setting_sources, dict) or any(
        not isinstance(setting_id, str) or not isinstance(source, str)
        for setting_id, source in setting_sources.items()
    ):
        raise ValueError("setting_sources must map setting ids to path strings")

    spec["baseline"] = _normalize_mapping(spec["baseline"], "baseline")
    PatientEnvConfig(seed=spec["seed"], calm_steps=0, **spec["baseline"])

    groups = spec["oat"].get("groups", {})
    if not isinstance(groups, dict):
        raise ValueError("oat.groups must be a JSON object")
    for group, parameters in groups.items():
        if not isinstance(parameters, dict):
            raise ValueError(f"OAT group {group!r} must be a JSON object")
        validate_override_names(parameters)
        for name, values in parameters.items():
            if not isinstance(values, list) or not values:
                raise ValueError(f"OAT parameter {name!r} must have a non-empty list")
            parameters[name] = [_normalize_value(name, value) for value in values]
            if spec["baseline"].get(name) not in parameters[name]:
                raise ValueError(
                    f"OAT parameter {name!r} does not include its baseline value "
                    f"{spec['baseline'].get(name)!r}"
                )

    controls = spec["oat"].get("controls", [])
    if not isinstance(controls, list):
        raise ValueError("oat.controls must be a JSON list")
    for control in controls:
        if not isinstance(control, dict) or "id" not in control or "overrides" not in control:
            raise ValueError("each OAT control needs id and overrides")
        control["overrides"] = _normalize_mapping(
            control["overrides"], f"control {control['id']!r}"
        )

    combinations = spec["combinations"]
    if not isinstance(combinations, dict):
        raise ValueError("combinations must be a JSON object")
    for name, block in combinations.items():
        parameters = block.get("parameters") if isinstance(block, dict) else None
        if not isinstance(parameters, dict) or len(parameters) < 2:
            raise ValueError(
                f"combination {name!r} must define at least two parameter lists"
            )
        validate_override_names(parameters)
        for parameter, values in parameters.items():
            if not isinstance(values, list) or not values:
                raise ValueError(
                    f"combination {name!r} parameter {parameter!r} needs values"
                )
            parameters[parameter] = [
                _normalize_value(parameter, value) for value in values
            ]
            if spec["baseline"].get(parameter) not in parameters[parameter]:
                raise ValueError(
                    f"combination {name!r} axis {parameter!r} does not include its "
                    f"baseline value {spec['baseline'].get(parameter)!r}"
                )
    return path, spec


def _value_slug(value):
    if isinstance(value, bool):
        raw = "true" if value else "false"
    else:
        raw = str(value)
    raw = raw.replace("-", "m").replace(".", "p")
    return re.sub(r"[^A-Za-z0-9_]+", "-", raw).strip("-")


def _setting_id(overrides):
    if not overrides:
        return "baseline"
    return "__".join(
        f"{name}-{_value_slug(value)}" for name, value in sorted(overrides.items())
    )


def _selected_group(group, selected_groups):
    return not selected_groups or group in selected_groups


def enumerate_settings(spec, mode="all", groups=(), parameters=(), combinations=()):
    """Expand OAT and Cartesian blocks, then deduplicate by effective configuration."""
    selected_groups = set(groups)
    selected_parameters = set(parameters)
    requested_combinations = set(combinations)
    known_combinations = set(spec["combinations"])
    unknown = requested_combinations - known_combinations
    if unknown:
        raise ValueError(f"unknown combination(s): {', '.join(sorted(unknown))}")
    known_groups = set(spec["oat"].get("groups", {}))
    known_groups.update(
        control.get("group", "control") for control in spec["oat"].get("controls", [])
    )
    known_groups.update(
        block.get("group", "combination") for block in spec["combinations"].values()
    )
    unknown_groups = selected_groups - known_groups
    if unknown_groups:
        raise ValueError(f"unknown group(s): {', '.join(sorted(unknown_groups))}")
    known_parameters = {
        parameter
        for group in spec["oat"].get("groups", {}).values()
        for parameter in group
    }
    unknown_parameters = selected_parameters - known_parameters
    if unknown_parameters:
        raise ValueError(
            f"unknown OAT parameter(s): {', '.join(sorted(unknown_parameters))}"
        )

    baseline = spec["baseline"]
    settings = {}

    def register(changes, membership):
        config = dict(baseline)
        config.update(changes)
        PatientEnvConfig(seed=spec["seed"], calm_steps=0, **config)
        overrides = {
            name: value
            for name, value in config.items()
            if name not in baseline or value != baseline[name]
        }
        key = json.dumps(overrides, sort_keys=True, separators=(",", ":"))
        if key not in settings:
            setting_id = _setting_id(overrides)
            settings[key] = Setting(setting_id, overrides, config, set())
        settings[key].memberships.add(membership)

    register({}, "baseline")

    if mode in {"all", "oat"}:
        for group, parameters in spec["oat"].get("groups", {}).items():
            if not _selected_group(group, selected_groups):
                continue
            for parameter, values in parameters.items():
                if selected_parameters and parameter not in selected_parameters:
                    continue
                for value in values:
                    register({parameter: value}, f"oat:{group}:{parameter}")
        controls = [] if selected_parameters else spec["oat"].get("controls", [])
        for control in controls:
            group = control.get("group", "control")
            if _selected_group(group, selected_groups):
                register(
                    control["overrides"],
                    f"oat:{group}:control:{control['id']}",
                )

    if mode in {"all", "combination"}:
        for name, block in spec["combinations"].items():
            if requested_combinations and name not in requested_combinations:
                continue
            if not _selected_group(block.get("group", "combination"), selected_groups):
                continue
            parameters = block["parameters"]
            names = list(parameters)
            for values in itertools.product(*(parameters[item] for item in names)):
                register(dict(zip(names, values)), f"combination:{name}")

    result = sorted(settings.values(), key=lambda item: (item.id != "baseline", item.id))
    ids = [item.id for item in result]
    if len(ids) != len(set(ids)):
        raise ValueError("two distinct configurations produced the same setting id")
    return result


def _paths(grid_root, setting):
    meta_dir = grid_root / "meta" / setting.id
    return {
        "meta": meta_dir / "setting.json",
        "status": meta_dir / "status.json",
        "log": grid_root / "logs" / f"{setting.id}.log",
    }


def _setting_metadata(spec_path, spec_hash, spec, setting):
    return {
        "spec": str(spec_path),
        "spec_sha256": spec_hash,
        "grid": spec["name"],
        "seed": spec["seed"],
        "setting_id": setting.id,
        "memberships": sorted(setting.memberships),
        "overrides_from_baseline": setting.overrides,
        "effective_config": setting.config,
        "pair_dir": str(setting.pair_dir),
        "plots_generated_during_sweep": False,
    }


def _prepare_metadata(grid_root, spec_path, spec_hash, spec, setting):
    paths = _paths(grid_root, setting)
    metadata = _setting_metadata(spec_path, spec_hash, spec, setting)
    existing = _read_json(paths["meta"])
    if existing is not None:
        stable_keys = ("setting_id", "overrides_from_baseline", "effective_config", "pair_dir")
        mismatches = [key for key in stable_keys if existing.get(key) != metadata.get(key)]
        if mismatches:
            raise RuntimeError(
                f"metadata collision for {setting.id}: changed {', '.join(mismatches)}"
            )
    _write_json(paths["meta"], metadata)
    return paths


def _command(repo_root, spec, setting):
    command = [
        str(repo_root / "run_patient_pair.sh"),
        str(setting.pair_dir),
        str(spec["seed"]),
        str(spec["seed"]),
        "--no-plots",
        "--torch-threads",
        "1",
    ]
    for name, value in sorted(setting.config.items()):
        command.extend(["--set", f"{name}={cli_value(value)}"])
    return command


def ensure_feature_cache(repo_root, spec):
    from data.paper_cache import require_cache
    try:
        require_cache(_resolve(spec["baseline"].get("feature_cache_path", "data/cs_features.pt"), repo_root))
    except (FileNotFoundError, ValueError) as exc:
        print(f"[grid] {exc}", file=sys.stderr)
        return 1
    return 0

def _terminate_process_groups(active):
    for item in active.values():
        process = item["process"]
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 10.0
    for item in active.values():
        process = item["process"]
        timeout = max(0.0, deadline - time.monotonic())
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        item["log_handle"].close()


def run_settings(repo_root, grid_root, spec_path, spec_hash, spec, settings, jobs):
    pending = []
    for setting in settings:
        paths = _prepare_metadata(grid_root, spec_path, spec_hash, spec, setting)
        artifacts_complete = pair_artifacts_complete(
            setting.pair_dir, spec["seed"], require_plots=False
        )
        status = _read_json(paths["status"], {})
        state = status.get("state")
        if artifacts_complete and state != "failed":
            if state not in {"complete", "invalid"}:
                _write_json(
                    paths["status"],
                    {
                        "state": "complete",
                        "recovered_from_artifacts": True,
                        "finished_at": _now(),
                    },
                )
            print(f"[grid][skip] {setting.id}: complete")
        else:
            pending.append(setting)

    print(
        f"[grid] {len(settings)} unique settings selected; {len(pending)} pending; "
        f"jobs={jobs} (up to {jobs * 2} Patient processes)"
    )
    queue = iter(pending)
    active = {}
    failed = []

    try:
        while True:
            while len(active) < jobs:
                try:
                    setting = next(queue)
                except StopIteration:
                    break
                paths = _paths(grid_root, setting)
                paths["log"].parent.mkdir(parents=True, exist_ok=True)
                command = _command(repo_root, spec, setting)
                log_handle = paths["log"].open("a")
                log_handle.write(f"\n===== {_now()} =====\n{shlex.join(command)}\n")
                log_handle.flush()
                started = time.monotonic()
                try:
                    process = subprocess.Popen(
                        command,
                        cwd=repo_root,
                        stdout=log_handle,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                except OSError as exc:
                    log_handle.write(f"launch failed: {exc}\n")
                    log_handle.close()
                    failed.append(setting.id)
                    _write_json(
                        paths["status"],
                        {
                            "state": "failed",
                            "launch_error": str(exc),
                            "finished_at": _now(),
                            "log": str(paths["log"]),
                        },
                    )
                    print(f"[grid][failed] {setting.id}: {exc}", file=sys.stderr)
                    continue
                _write_json(
                    paths["status"],
                    {
                        "state": "running",
                        "pid": process.pid,
                        "started_at": _now(),
                        "command": command,
                    },
                )
                active[process.pid] = {
                    "process": process,
                    "setting": setting,
                    "paths": paths,
                    "started": started,
                    "log_handle": log_handle,
                }
                print(f"[grid][start] {setting.id} pid={process.pid}")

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
                setting = item["setting"]
                artifacts_complete = pair_artifacts_complete(
                    setting.pair_dir, spec["seed"], require_plots=False
                )
                success = returncode == 0 and artifacts_complete
                payload = {
                    "state": "complete" if success else "failed",
                    "exit_code": returncode,
                    "artifacts_complete": artifacts_complete,
                    "duration_seconds": round(elapsed, 3),
                    "finished_at": _now(),
                    "log": str(item["paths"]["log"]),
                }
                _write_json(item["paths"]["status"], payload)
                if success:
                    print(f"[grid][done] {setting.id} ({elapsed:.1f}s)")
                else:
                    failed.append(setting.id)
                    print(
                        f"[grid][failed] {setting.id}: exit={returncode} "
                        f"artifacts_complete={artifacts_complete}",
                        file=sys.stderr,
                    )
                del active[pid]
    except KeyboardInterrupt:
        print("\n[grid] interrupted; terminating active parameter settings", file=sys.stderr)
        _terminate_process_groups(active)
        for item in active.values():
            _write_json(
                item["paths"]["status"],
                {"state": "interrupted", "finished_at": _now()},
            )
        return 130
    return 1 if failed else 0


def _annotation(setting):
    return {
        "setting_id": setting.id,
        "memberships": ";".join(sorted(setting.memberships)),
        "overrides": json.dumps(setting.overrides, sort_keys=True, separators=(",", ":")),
    }


def _manifest_rows(grid_root, spec, settings):
    rows = []
    for setting in settings:
        status = _read_json(_paths(grid_root, setting)["status"], {})
        artifacts_complete = pair_artifacts_complete(
            setting.pair_dir, spec["seed"], require_plots=False
        )
        state = status.get("state")
        if not state and artifacts_complete:
            state = "complete"
        rows.append(
            {
                **_annotation(setting),
                "state": state or "pending",
                "exit_code": status.get("exit_code", ""),
                "duration_seconds": status.get("duration_seconds", ""),
                "artifacts_complete": artifacts_complete,
                "pair_dir": str(setting.pair_dir),
                "log": str(_paths(grid_root, setting)["log"]),
            }
        )
    return rows


def _write_markdown(path, pair_rows):
    columns = [
        "setting",
        "structure",
        "behavior",
        "causes A/L",
        "SR A-L",
        "rein A-L",
        "reacq A-L",
        "acq last10 A/L",
        "ext last10 A/L",
    ]
    lines = ["# Patient grid summary", "", "| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in pair_rows:
        if row.get("overall_grade") == "INVALID":
            cells = [row["setting_id"], "INVALID", "INVALID", "—", "—", "—", "—", "—", "—"]
        else:
            cells = [
                row["setting_id"],
                row["structure_grade"],
                row["behavior_grade"],
                f"{row['abrupt_cause_count']}/{row['linear_cause_count']}",
                f"{row['sr_lift_abrupt_minus_linear']:+.3f}",
                f"{row['reinstatement_lift_abrupt_minus_linear']:+.3f}",
                f"{row['reacq_onset5_abrupt_minus_linear']:+.3f}",
                f"{row['abrupt_acq_last10']:.3f}/{row['linear_acq_last10']:.3f}",
                f"{row['abrupt_ext_last10']:.3f}/{row['linear_ext_last10']:.3f}",
            ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "All recovery comparisons use first-five test-onset freezing. SR and reinstatement",
            "are contrasts against the matched short-delay memory-test onset.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def summarize_settings(grid_root, spec, settings):
    schedule_rows = []
    pair_rows = []
    invalid = []
    for setting in settings:
        if not pair_artifacts_complete(
            setting.pair_dir, spec["seed"], require_plots=False
        ):
            continue
        annotation = _annotation(setting)
        try:
            schedules, pair = summarize_pair(
                setting.pair_dir,
                seed=spec["seed"],
                k_max=int(setting.config["k_max"]),
            )
        except MetricsError as exc:
            invalid.append(setting.id)
            pair_rows.append(
                {
                    **annotation,
                    "overall_grade": "INVALID",
                    "metrics_error": str(exc),
                    "pair_dir": str(setting.pair_dir),
                }
            )
            status_path = _paths(grid_root, setting)["status"]
            status = _read_json(status_path, {})
            status.update(state="invalid", metrics_error=str(exc))
            _write_json(status_path, status)
            continue
        schedule_rows.extend({**annotation, **row} for row in schedules)
        pair_rows.append({**annotation, **pair})

    write_csv(grid_root / "schedule_results.csv", schedule_rows)
    write_csv(grid_root / "pair_results.csv", pair_rows)
    write_csv(grid_root / "manifest.csv", _manifest_rows(grid_root, spec, settings))
    _write_markdown(grid_root / "summary.md", pair_rows)
    print(
        f"[grid] summarized {len(pair_rows)} pairs -> {grid_root / 'pair_results.csv'}"
    )
    if invalid:
        print(f"[grid] invalid metrics: {', '.join(invalid)}", file=sys.stderr)
    return 1 if invalid else 0


def _resolve(path, base):
    path = Path(path)
    return path if path.is_absolute() else base / path


def main():
    os.environ.setdefault("PATIENT_PYTHON", sys.executable)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "spec",
        nargs="?",
        default=str(Path(__file__).resolve().parent / "specs" / "patient_grid.json"),
    )
    parser.add_argument("--mode", choices=("all", "oat", "combination"), default="all")
    parser.add_argument("--group", action="append", default=[], help="select a grid group")
    parser.add_argument(
        "--parameter",
        action="append",
        default=[],
        help="select an OAT parameter",
    )
    parser.add_argument(
        "--combination",
        action="append",
        default=[],
        help="select a named combination block",
    )
    parser.add_argument("--setting", action="append", default=[], help="select an expanded setting id")
    parser.add_argument(
        "--jobs",
        type=int,
        default=3,
        help="concurrent parameter settings (measured default: 3)",
    )
    parser.add_argument("--output", help="grid output root (default: outputs/grids/SPEC_NAME)")
    parser.add_argument("--dry-run", action="store_true", help="enumerate without writing or running")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if args.mode == "oat" and args.combination:
        parser.error("--combination cannot be used with --mode oat")
    if args.mode != "oat" and args.parameter:
        parser.error("--parameter requires --mode oat")

    repo_root = Path(__file__).resolve().parents[2]
    try:
        spec_path, spec = _load_spec(_resolve(args.spec, Path.cwd()))
        settings = enumerate_settings(
            spec,
            mode=args.mode,
            groups=args.group,
            parameters=args.parameter,
            combinations=args.combination,
        )
        all_settings = enumerate_settings(spec, mode="all")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))

    if args.setting:
        requested = set(args.setting)
        known = {setting.id for setting in settings}
        unknown = requested - known
        if unknown:
            parser.error(f"unknown setting id(s): {', '.join(sorted(unknown))}")
        settings = [setting for setting in settings if setting.id in requested]

    grid_root = _resolve(
        args.output or Path("outputs") / "grids" / spec["name"], repo_root
    ).resolve()
    baseline_source = _resolve(
        spec.get("baseline_source", grid_root / "settings" / "baseline"), repo_root
    ).resolve()
    setting_sources = {
        setting_id: _resolve(source, repo_root).resolve()
        for setting_id, source in spec.get("setting_sources", {}).items()
    }
    known_setting_ids = {setting.id for setting in all_settings}
    unknown_sources = set(setting_sources) - known_setting_ids
    if unknown_sources:
        parser.error(
            "setting_sources contains unknown setting id(s): "
            + ", ".join(sorted(unknown_sources))
        )
    for setting in all_settings:
        if setting.id in setting_sources:
            setting.pair_dir = setting_sources[setting.id]
        elif setting.id == "baseline":
            setting.pair_dir = baseline_source
        else:
            setting.pair_dir = grid_root / "settings" / setting.id
    pair_dirs = {setting.id: setting.pair_dir for setting in all_settings}
    for setting in settings:
        setting.pair_dir = pair_dirs[setting.id]

    print(f"[grid] spec={spec_path} mode={args.mode} unique_settings={len(settings)}")
    for setting in settings:
        print(
            f"  {setting.id}: {json.dumps(setting.overrides, sort_keys=True)} "
            f"[{', '.join(sorted(setting.memberships))}]"
        )
    if args.dry_run:
        return 0

    grid_root.mkdir(parents=True, exist_ok=True)
    spec_hash = hashlib.sha256(spec_path.read_bytes()).hexdigest()
    run_status = 0
    if not args.summarize_only:
        run_status = ensure_feature_cache(repo_root, spec)
        if run_status == 0:
            run_status = run_settings(
                repo_root,
                grid_root,
                spec_path,
                spec_hash,
                spec,
                settings,
                jobs=args.jobs,
            )
        if run_status == 130:
            return run_status
    summary_status = summarize_settings(grid_root, spec, all_settings)
    return 1 if run_status or summary_status else 0


if __name__ == "__main__":
    raise SystemExit(main())
