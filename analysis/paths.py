"""Resolve archived path fields inside this checkout, never the old project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def resolve_retained_path(value):
    path = Path(value)
    if path.is_absolute():
        if path.is_relative_to(ROOT):
            relative = path.relative_to(ROOT)
        elif "runs" in path.parts:
            relative = Path(*path.parts[path.parts.index("runs"):])
        elif path.name.startswith("patient_") and path.suffix == ".json":
            relative = Path("experiments/patient/specs") / path.name
        else:
            raise ValueError(f"No portable mapping for archived path: {value}")
    else:
        relative = path
    resolved = (ROOT / relative).resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError(f"Path escapes the release checkout: {value}")
    return resolved
