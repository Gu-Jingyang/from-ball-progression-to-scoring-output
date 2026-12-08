"""Record current submission files; hashes do not prove scientific validity."""

from pathlib import Path
import hashlib
import json


def main():
    root = Path(__file__).resolve().parents[2]
    files = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if not path.is_file() or relative.parts[0] in {"logs", "checks"}:
            continue
        if (
            path.name == "package_manifest.json"
            or any(part in {"__pycache__", ".ruff_cache"} for part in relative.parts)
            or path.suffix == ".pyc"
        ):
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1048576), b""):
                digest.update(chunk)
        files.append(
            {"path": relative.as_posix(), "size": path.stat().st_size, "sha256": digest.hexdigest()}
        )
    (root / "package_manifest.json").write_text(
        json.dumps({"files": files, "mutable_directories": ["logs", "checks"]}, indent=2),
        encoding="utf-8",
    )
    print(f"Manifest: {len(files)} files")


if __name__ == "__main__":
    main()
