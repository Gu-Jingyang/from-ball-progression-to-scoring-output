#!/usr/bin/env python3
"""Verify all selected original files locally or inside a delivered ZIP.

No network access, installation or file modifications. Python standard library.
Checks expected byte size and Git blob SHA against the saved pinned Git tree,
plus SHA-256 against the download manifest. Also rejects missing/duplicate paths.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--zip", type=Path, dest="archive")
    args = p.parse_args()
    z = None
    if args.archive:
        z = zipfile.ZipFile(args.archive)
        names = z.namelist()
        source_paths = [name for name in names if name.endswith("/metadata/source.json")]
        if len(source_paths) != 1 or len(names) != len(set(names)):
            raise SystemExit("Ambiguous root or duplicate archive members")
        prefix = source_paths[0][: -len("metadata/source.json")]

        def read(name):
            return z.read(prefix + name)
    else:

        def read(name):
            return (args.root / name).read_bytes()

    source = json.loads(read("metadata/source.json"))
    head = json.loads(read("metadata/head.json"))
    tree = json.loads(read("metadata/tree.json"))
    paths = json.loads(read("metadata/selected_paths.json"))
    manifest = list(
        csv.DictReader(io.StringIO(read("metadata/download_manifest.csv").decode("utf-8-sig")))
    )
    if (
        source["commit"] != head["sha"]
        or tree.get("truncated")
        or tree["sha"] not in (head["sha"], head["commit"]["tree"]["sha"])
        or len(paths) != len(set(paths))
    ):
        raise SystemExit("Invalid pinned source or path selection metadata")
    blobs = {b["path"]: b for b in tree["tree"] if b["type"] == "blob"}
    expected_sha256 = {r["path"]: r["sha256"] for r in manifest}
    if set(paths) != set(expected_sha256) or len(paths) != len(manifest):
        raise SystemExit("Selected paths and download manifest differ")
    failures = []
    total = 0
    for i, path in enumerate(paths, 1):
        try:
            data = read("raw/" + path)
            expected = blobs[path]
            gitsha = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
            if (
                len(data) != expected["size"]
                or gitsha != expected["sha"]
                or hashlib.sha256(data).hexdigest() != expected_sha256[path]
            ):
                failures.append(dict(path=path, error="size or checksum mismatch"))
            total += len(data)
        except Exception as exc:
            failures.append(dict(path=path, error=repr(exc)))
        if i % 200 == 0:
            print(f"Checked {i}/{len(paths)}", flush=True)
    if z:
        z.close()
    print(
        json.dumps(
            dict(
                provider=source["provider"],
                commit=source["commit"],
                files_checked=len(paths),
                bytes_checked=total,
                failures=failures,
            ),
            indent=2,
        )
    )
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
