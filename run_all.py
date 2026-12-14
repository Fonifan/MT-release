#!/usr/bin/env python3
"""Train the current reference and ablations, then render their figures and tables."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STUDY_SEEDS = list(range(24, 30))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/current")
    parser.add_argument("--seeds", nargs="+", type=int, choices=STUDY_SEEDS, default=STUDY_SEEDS,
                        help="Seeds to train or aggregate. One seed gives means without uncertainty bands.")
    parser.add_argument("--jobs", type=int, default=2, help="Concurrent paired training jobs")
    parser.add_argument("--plots-only", action="store_true", help="Use existing runs without training")
    parser.add_argument("--data-root", type=Path, help="Existing runs root for --plots-only")
    parser.add_argument("--archive", type=Path, help="Restore the matching current-data archive before --plots-only")
    parser.add_argument("--grid", action="store_true", help="Also execute the current-reference sensitivity grid")
    parser.add_argument("--svg-only", action="store_true", help="Skip the architecture PNG export requiring Inkscape")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands without running or creating files")
    args = parser.parse_args()
    if args.jobs < 1 or not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive --jobs and distinct seeds.")
    if args.data_root and not args.plots_only:
        parser.error("--data-root is for --plots-only.")
    if args.archive and (not args.plots_only or args.data_root):
        parser.error("--archive restores runs/ in this checkout. Use it with --plots-only and no --data-root.")
    if args.grid and args.plots_only:
        parser.error("--grid performs training. Omit --plots-only to request grids.")
    output = args.output.resolve()
    data = (args.data_root.resolve() if args.data_root else ROOT / "runs") if args.plots_only else output / "runs"
    if not args.plots_only and output.exists():
        parser.error(f"{output} already exists. Choose a new --output or use --plots-only --data-root {output / 'runs'}.")
    if not args.svg_only and not args.dry_run and not shutil.which("inkscape"):
        parser.error("Install Inkscape for the architecture PNG or pass --svg-only.")
    campaign = data / "ablations/final_mechanistic_v1"
    cues = data / "cues"
    seeds = [str(seed) for seed in args.seeds]
    commands = []
    def add(name, module, *flags):
        commands.append((name, [sys.executable, "-B", "-m", module, *map(str, flags)]))
    add("inputs", "data.paper_cache")
    if args.archive:
        add("restore", "analysis.fetch_data", "--archive", args.archive.resolve())
    if not args.plots_only:
        add("reference_and_ablations", "experiments.patient.mechanistic_ablations",
            "--output", campaign, "--jobs", args.jobs,
            *[v for seed in seeds for v in ("--seed",seed)])
        add("cause_specific", "experiments.cues.run_cause_specific",
            "--reference-campaign", campaign, "--output-root", cues / "cause_specific",
            "--jobs",args.jobs,"--seeds",*seeds)
        add("pixel_change", "experiments.cues.run_pixel_extinction",
            "--control-root", cues / "cause_specific", "--output-root", cues / "pixel",
            "--jobs",args.jobs,"--seeds",*seeds)
    add("switch_analysis", "experiments.cues.analyze_switch",
        "--reference-campaign",campaign,"--campaign",cues/"cause_specific",
        "--output-root",output/"analysis/cause_specific","--seeds",*seeds)
    add("pixel_analysis", "experiments.cues.analyze_pixel_extinction",
        "--campaign",cues/"pixel","--control-root",cues/"cause_specific",
        "--output-root",output/"analysis/pixel","--seeds",*seeds)
    add("figures", "analysis.reproduce_figures",
        "--data-root",data,"--output-dir",output/"figures","--seeds",*seeds,
        *(["--svg-only"] if args.svg_only else []))
    add("tables", "analysis.reproduce_tables",
        "--data-root",data,"--output-dir",output/"tables","--seeds",*seeds)
    if args.grid:
        for name in ("patient_grid",):
            add(name, "experiments.patient.grid", ROOT / f"experiments/patient/specs/{name}.json",
                "--mode","all","--output",output/"grids"/name,"--jobs",args.jobs)
    if args.dry_run:
        for name,command in commands:
            print(name, shlex.join(command))
        return
    from data.paper_cache import require_cache
    require_cache()
    import hashlib
    pixel = ROOT / "data/pixel_path/pixel_features.pt"
    meta = json.loads(pixel.with_name("metadata.json").read_text())
    if hashlib.sha256(pixel.read_bytes()).hexdigest() != meta["sha256"]["pixel_features"]:
        parser.error("The retained pixel feature path differs. Restore it from Git.")
    output.mkdir(parents=True,exist_ok=True)
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1",PATIENT_PYTHON=sys.executable,
               OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
               MPLCONFIGDIR=str(output/"matplotlib"))
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    for name,command in commands:
        print(f"Running {name}",flush=True)
        log = logs / (name+".log")
        with log.open("w") as handle:
            result = subprocess.run(command,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT)
        if result.returncode:
            print(log.read_text()[-6000:],file=sys.stderr)
            raise SystemExit(f"{name} failed. Complete log in {log}")
    (output / "run.json").write_text(json.dumps({
        "completed":datetime.now().astimezone().isoformat(),
        "seeds":args.seeds,"data_root":str(data),"python":sys.version,
        "mode":"existing data" if args.plots_only else "fresh training",
        "grid":args.grid,"commands":commands},indent=2)+"\n")
    print(f"Complete. Runs in {data}. Figures in {output / 'figures'}. Tables in {output / 'tables'}.")

if __name__ == "__main__":
    main()
