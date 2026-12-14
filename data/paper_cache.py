"""Validate the retained paper input without regenerating it."""
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_CACHE = ROOT / "data/cs_features.pt"
PAPER_CACHE_SHA256 = "06f4e514344c9f9be4db69cb6f1a25b209d9ff0fb3200f26b6bb1c10c0a27044"


def require_cache(path=None):
    path = PAPER_CACHE if path is None else Path(path)
    path = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing feature cache: {path}. Restore the retained data/cs_features.pt from a clean checkout for paper reproduction. Generated example features are a different input and must be selected explicitly.")
    if path == PAPER_CACHE:
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != PAPER_CACHE_SHA256:
            raise ValueError(f"Paper-cache checksum differs: {digest}. Restore data/cs_features.pt from a clean checkout; do not rebuild it from example images.")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path)
    args = parser.parse_args()
    try:
        path = require_cache(args.path)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Feature cache verified: {path}")


if __name__ == "__main__":
    main()
