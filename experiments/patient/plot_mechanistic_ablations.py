"""Render an existing mechanistic campaign without rerunning experiments."""

import argparse
import concurrent.futures
import datetime as dt
import json
import os
from pathlib import Path


EXTRA_SUFFIXES = (
    "_inference.png",
    "_loss.png",
    "_split.png",
    "_decoders.png",
    "_ac.png",
    "_norms.png",
)


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _targets(csv_path, extra):
    base = csv_path.with_suffix("")
    targets = [base.with_suffix(".png")]
    if extra:
        targets.extend(Path(f"{base}{suffix}") for suffix in EXTRA_SUFFIXES)
    return targets


def _render_one(csv_path, extra):
    os.environ.setdefault("MPLBACKEND", "Agg")
    from model.patient.plot import render, render_extra

    csv_path = Path(csv_path)
    output = csv_path.with_suffix(".png")
    render(str(csv_path), str(output))
    if extra:
        render_extra(str(csv_path), str(output))
    return str(csv_path)


def _discover(root, seed, conditions):
    condition_root = root / "conditions"
    if not condition_root.is_dir():
        raise ValueError(f"campaign conditions directory does not exist: {condition_root}")
    selected = set(conditions)
    tasks = []
    for condition_dir in sorted(condition_root.iterdir()):
        if not condition_dir.is_dir() or (
            selected and condition_dir.name not in selected
        ):
            continue
        seed_dir = condition_dir / f"seed{seed}"
        if not seed_dir.is_dir():
            continue
        tasks.extend(sorted(seed_dir.glob(f"seed{seed}_*/train_e*.csv")))
        tasks.extend(sorted(seed_dir.glob(f"seed{seed}_*/branch/*/full.csv")))
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        nargs="?",
        default="runs/ablations/final_mechanistic_v1",
        help="mechanistic campaign root",
    )
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--condition", action="append", default=[])
    parser.add_argument(
        "--main-only",
        action="store_true",
        help="render only the main seven-panel figure",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="rerender complete plot sets",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least one")

    root = Path(args.root).resolve()
    if not root.is_dir():
        parser.error(f"run root does not exist: {root}")
    matplotlib_cache = root / ".matplotlib-cache"
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))

    extra = not args.main_only
    try:
        discovered = _discover(root, args.seed, args.condition)
    except ValueError as exc:
        parser.error(str(exc))
    pending = [
        path
        for path in discovered
        if args.force or not all(target.is_file() for target in _targets(path, extra))
    ]
    skipped = [path for path in discovered if path not in pending]
    status_path = root / f"plot_seed{args.seed}_status.json"
    status = {
        "state": "running",
        "started_at": _now(),
        "root": str(root),
        "seed": args.seed,
        "jobs": args.jobs,
        "conditions": args.condition or ["all"],
        "grouped_diagnostics": extra,
        "discovered_plot_bases": len(discovered),
        "pending_plot_bases": len(pending),
        "skipped_complete_plot_bases": len(skipped),
        "expected_pngs": sum(len(_targets(path, extra)) for path in discovered),
        "failures": [],
    }
    status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    print(
        f"[plots] root={root} seed={args.seed} discovered={len(discovered)} "
        f"pending={len(pending)} skipped={len(skipped)} jobs={args.jobs}",
        flush=True,
    )

    failures = []
    completed = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(_render_one, str(path), extra): path for path in pending
        }
        for future in concurrent.futures.as_completed(futures):
            path = futures[future]
            try:
                future.result()
            except Exception as exc:  # preserve the remaining independent plots
                failures.append({"csv": str(path), "error": repr(exc)})
                print(f"[plots][failed] {path}: {exc}", flush=True)
            else:
                completed += 1
                print(
                    f"[plots][done {completed}/{len(pending)}] {path}",
                    flush=True,
                )

    produced = sum(
        target.is_file()
        for path in discovered
        for target in _targets(path, extra)
    )
    status.update(
        state="failed" if failures else "complete",
        finished_at=_now(),
        rendered_plot_bases=completed,
        produced_pngs=produced,
        failures=failures,
    )
    status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    print(
        f"[plots] {status['state']}: produced={produced}/{status['expected_pngs']} "
        f"status={status_path}",
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
