"""Verify or restore the versioned retained-data bundle."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import urllib.request

from .paths import ROOT


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def manifest():
    with (ROOT / "artifacts/data_manifest.csv").open() as handle:
        return {row["path"]: row for row in csv.DictReader(handle)}


def verify(entries):
    bad = []
    for name, row in entries.items():
        path = ROOT / name
        if not path.is_file() or path.stat().st_size != int(row["bytes"]) or digest(path) != row["sha256"]:
            bad.append(name)
    if bad:
        raise ValueError(f"{len(bad)} missing or differing artifacts; first: {bad[:5]}")
    print(f"Verified all {len(entries)} retained files by SHA-256.")


def restore(archive, entries):
    bundle = json.loads((ROOT / "artifacts/data_bundle.json").read_text())
    if digest(archive) != bundle["sha256"]:
        raise ValueError("Data archive SHA-256 differs from artifacts/data_bundle.json")
    seen = set()
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle:
            name = member.name
            if name not in entries or name in seen or not member.isfile():
                raise ValueError(f"Unexpected archive member: {name}")
            row = entries[name]
            target = (ROOT / name).resolve()
            if not target.is_relative_to(ROOT) or member.size != int(row["bytes"]):
                raise ValueError(f"Unsafe or differing archive entry: {name}")
            seen.add(name)
            if target.exists():
                if digest(target) != row["sha256"]:
                    raise ValueError(f"Existing artifact differs; refusing to overwrite {target}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".partial")
            with handle.extractfile(member) as source, temporary.open("xb") as output:
                shutil.copyfileobj(source, output)
            if digest(temporary) != row["sha256"]:
                temporary.unlink()
                raise ValueError(f"Extracted file checksum differs: {name}")
            temporary.replace(target)
    if seen != set(entries):
        raise ValueError("Data archive does not contain the complete manifest")
    print(f"Restored {len(seen)} retained files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="local patient-current-data-v3.tar.gz")
    parser.add_argument("--url", help="explicit URL for the matching versioned archive")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    entries = manifest()
    if args.verify_only:
        verify(entries)
        return
    archive = args.archive
    if archive is None:
        bundle = json.loads((ROOT / "artifacts/data_bundle.json").read_text())
        url = args.url or bundle.get("url")
        if not url:
            parser.error("No public archive URL has been assigned. Use --archive with the local release bundle.")
        archive = ROOT / "outputs/downloads" / bundle["filename"]
        archive.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, archive)
    restore(archive.resolve(), entries)


if __name__ == "__main__":
    main()
