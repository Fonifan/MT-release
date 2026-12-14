"""Create the retained-data archive from the explicit artifact manifest."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

from .paths import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new .tar.gz file outside Git")
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with (ROOT / "artifacts/data_manifest.csv").open() as handle:
        entries = sorted(csv.DictReader(handle), key=lambda row: row["path"])
    with output.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=3, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.PAX_FORMAT) as archive:
            for count, row in enumerate(entries, start=1):
                path = ROOT / row["path"]
                assert path.stat().st_size == int(row["bytes"]), path
                info = tarfile.TarInfo(row["path"])
                info.size = int(row["bytes"])
                info.mode = 0o644
                info.mtime = 0
                with path.open("rb") as handle:
                    archive.addfile(info, handle)
                if count % 400 == 0:
                    print(f"Archived {count}/{len(entries)} files", flush=True)
    with output.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    descriptor = dict(version=3, filename=output.name, sha256=checksum, bytes=output.stat().st_size,
                      files=len(entries), url=None,
                      uncompressed_bytes=sum(int(row["bytes"]) for row in entries))
    (ROOT / "artifacts/data_bundle.json").write_text(json.dumps(descriptor, indent=2) + "\n")
    print(json.dumps(descriptor, indent=2))


if __name__ == "__main__":
    main()
