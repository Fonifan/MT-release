"""Rebuild combined diagnostic CSVs from the retained primary trajectories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path

from .paths import ROOT, resolve_retained_path


def prepare(record):
    # Streaming equivalent of model.patient.branch._concat_continuous: union
    # columns in original order, shift test phases, and reset the trial index.
    run = resolve_retained_path(record["run_dir"])
    training = resolve_retained_path(record["training_run_dir"])
    train_rows = None
    produced = 0
    for protocol in ("sr", "reinstatement", "rapid_reacq"):
        output = run / "branch" / protocol / "full.csv"
        if output.exists():
            continue
        if train_rows is None:
            with (training / "train_e0.csv").open(newline="") as handle:
                reader = csv.reader(handle)
                train_header = next(reader)
                train_rows = list(reader)
            maximum_phase = max(int(float(row[train_header.index("phase")])) for row in train_rows)
        with output.with_name("test.csv").open(newline="") as handle:
            reader = csv.reader(handle)
            test_header = next(reader)
            test_rows = list(reader)
        columns = train_header + [name for name in test_header if name not in train_header]
        train_indices = [train_header.index(name) if name in train_header else None for name in columns]
        test_indices = [test_header.index(name) if name in test_header else None for name in columns]
        trial_index, phase_index = columns.index("t"), columns.index("phase")
        temporary = output.with_name(output.name + f".{os.getpid()}.partial")
        with temporary.open("w", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(columns)
            for index, values in enumerate(train_rows):
                row = [values[i] if i is not None else "" for i in train_indices]
                row[trial_index] = str(index)
                writer.writerow(row)
            for index, values in enumerate(test_rows, start=len(train_rows)):
                row = [values[i] if i is not None else "" for i in test_indices]
                row[phase_index] = str(int(float(row[phase_index])) + maximum_phase + 1)
                row[trial_index] = str(index)
                writer.writerow(row)
        temporary.replace(output)
        produced += 1
    return produced

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--limit", type=int, help="prepare only the first N distinct run directories")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    with (ROOT / "artifacts/run_dependencies.csv").open() as handle:
        records = list(csv.DictReader(handle))
    unique = {}
    for row in records:
        if row["run_dir"] in unique:
            assert unique[row["run_dir"]]["training_run_dir"] == row["training_run_dir"]
        unique[row["run_dir"]] = row
    selected = list(unique.values())[:args.limit]
    total = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for count, produced in enumerate(pool.map(prepare, selected), start=1):
            total += produced
            if count % 50 == 0 or count == len(selected):
                print(f"Prepared {count}/{len(selected)} run directories; wrote {total} combined CSVs", flush=True)


if __name__ == "__main__":
    main()
