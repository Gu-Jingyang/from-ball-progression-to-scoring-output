#!/usr/bin/env python3
"""Create a local ZIP of this candidate; never uploads or publishes it."""

import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import zipfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    target = args.output or root.parent / (root.name + ".zip")
    manifest = root / "metadata/package_contents.csv"
    files = [
        f
        for f in sorted(root.rglob("*"))
        if f.is_file()
        and f != manifest
        and f.name != ".DS_Store"
        and f.suffix not in (".pyc", ".part", ".zip")
        and "__pycache__" not in f.parts
        and "preview_1" not in f.parts
    ]
    with manifest.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        for f in files:
            h = hashlib.sha256()
            with f.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    h.update(chunk)
            writer.writerow(
                dict(path=str(f.relative_to(root)), bytes=f.stat().st_size, sha256=h.hexdigest())
            )
    files.append(manifest)
    files.sort()
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".zip.part")
    with zipfile.ZipFile(
        partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True
    ) as archive:
        for i, f in enumerate(files, 1):
            archive.write(f, arcname=root.name + "/" + str(f.relative_to(root)))
            if i % 200 == 0:
                print(f"Packed {i}/{len(files)} files", flush=True)
    partial.replace(target)
    digest = hashlib.sha256()
    with target.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    checksum = target.with_suffix(target.suffix + ".sha256")
    checksum.write_text(digest.hexdigest() + "  " + target.name + "\n")
    print(
        f"Created {target}; {len(files)} files; {target.stat().st_size:,} bytes; SHA256 {digest.hexdigest()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
