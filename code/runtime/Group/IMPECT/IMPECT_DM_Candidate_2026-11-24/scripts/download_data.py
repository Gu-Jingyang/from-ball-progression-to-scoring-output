#!/usr/bin/env python3
"""Download a pinned candidate, preserve original bytes, verify Git/SHA256 hashes.

Standard library only. After distribution this script is copied into each
candidate's scripts/ directory; default root is its parent. Nothing is uploaded.
"""

import argparse
import base64
import concurrent.futures as cf
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.parse
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--cache",
        type=Path,
        help="optional existing original-byte snapshot; hard-link when possible",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    source = json.loads((root / "metadata/source.json").read_text())
    tree = json.loads((root / "metadata/tree.json").read_text())
    if tree.get("truncated"):
        raise ValueError("Repository tree is truncated")
    blobs = {b["path"]: b for b in tree["tree"] if b["type"] == "blob"}
    paths = json.loads((root / "metadata/selected_paths.json").read_text())
    base = f"https://raw.githubusercontent.com/{source['repository']}/{source['commit']}/"

    manifest = root / "metadata/download_manifest.csv"
    published = {}
    if manifest.is_file():
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            records = list(csv.DictReader(stream))
        published = {r["path"]: r for r in records}
        if set(published) != set(paths) or len(published) != len(records):
            raise ValueError("Published SHA-256 manifest does not match the pinned file list")

    def get(path):
        expected = blobs[path]
        target = root / "raw" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        cached = args.cache / path if args.cache else None
        url = base + urllib.parse.quote(path)

        def verified(raw):
            gitsha = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            sha256 = hashlib.sha256(raw).hexdigest()
            if (
                len(raw) != expected["size"]
                or gitsha != expected["sha"]
                or (published and sha256 != published[path]["sha256"])
            ):
                raise ValueError(f"Byte size or checksum mismatch: {path}")
            return dict(path=path, bytes=len(raw), git_blob_sha=gitsha, sha256=sha256, source=url)

        def save(raw):
            part = target.with_suffix(target.suffix + ".part")
            part.write_bytes(raw)
            part.replace(target)

        if target.is_file():
            try:
                return verified(target.read_bytes())
            except ValueError:
                print(f"Replacing invalid local file: {path}", flush=True)
        if cached is not None and cached.is_file():
            raw = cached.read_bytes()
            try:
                record = verified(raw)
            except ValueError:
                print(f"Ignoring invalid cache file: {path}", flush=True)
            else:
                try:
                    if target.exists():
                        save(raw)
                    else:
                        os.link(cached, target)
                except OSError:
                    save(raw)
                return record

        for attempt in range(5):
            try:
                if attempt != 2:
                    req = urllib.request.Request(
                        url, headers={"User-Agent": "DM-candidate-research-package"}
                    )
                    with urllib.request.urlopen(req, timeout=45) as response:
                        raw = response.read()
                else:
                    # The Git blob API supplies the same pinned bytes if the raw CDN stalls.
                    fallback = (
                        f"https://api.github.com/repos/{source['repository']}"
                        f"/git/blobs/{expected['sha']}"
                    )
                    req = urllib.request.Request(
                        fallback,
                        headers={
                            "User-Agent": "DM-candidate-research-package",
                            "Accept": "application/vnd.github+json",
                        },
                    )
                    with urllib.request.urlopen(req, timeout=45) as response:
                        obj = json.load(response)
                    if obj.get("encoding") != "base64":
                        raise ValueError("Unsupported Git blob encoding")
                    raw = base64.b64decode(obj["content"])
                record = verified(raw)
                save(raw)
                return record
            except (OSError, ValueError):
                if attempt == 4:
                    raise
                time.sleep(1 + attempt)

    rows = []
    errors = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(get, p): p for p in paths}
        for result in cf.as_completed(pending):
            path = pending[result]
            try:
                rows.append(result.result())
            except Exception as exc:
                errors.append(dict(path=path, error=repr(exc)))
                print("FAILED", path, repr(exc), flush=True)
            if (len(rows) + len(errors)) % 25 == 0:
                print(f"Verified {len(rows)}/{len(paths)}; errors={len(errors)}", flush=True)
    rows.sort(key=lambda row: row["path"])
    if not published and not errors and len(rows) == len(paths):
        part = manifest.with_suffix(".csv.part")
        with part.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=["path", "bytes", "git_blob_sha", "sha256", "source"]
            )
            writer.writeheader()
            writer.writerows(rows)
        part.replace(manifest)
    summary = dict(
        commit=source["commit"],
        selected_files=len(paths),
        verified_files=len(rows),
        bytes=sum(r["bytes"] for r in rows),
        errors=errors,
    )
    (root / "metadata/download_status.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if errors or len(rows) != len(paths):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
