#!/usr/bin/env python3
"""Verify SHA-256 integrity of AirSeva's 8 required frozen runtime model binaries."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Verify SHA-256 checksums of frozen AirSeva runtime models.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "MODEL_CHECKSUMS.json",
        help="Path to MODEL_CHECKSUMS.json (defaults to <project_root>/MODEL_CHECKSUMS.json).",
    )
    args = parser.parse_args()
    manifest_path = args.manifest
    if not manifest_path.exists():
        print(f"ERROR: Missing manifest: {manifest_path}", file=sys.stderr)
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = manifest.get("models", [])
    ok = 0
    bad = 0
    for entry in models:
        rel = entry["relative_path"]
        expected = entry["sha256"]
        exp_bytes = entry["size_bytes"]
        full = PROJECT_ROOT / rel
        if not full.exists():
            print(f"MISSING: {rel}")
            bad += 1
            continue
        actual_bytes = full.stat().st_size
        actual_hash = _sha256(full)
        if actual_bytes != exp_bytes or actual_hash != expected:
            print(f"MISMATCH: {rel} (bytes {actual_bytes} vs {exp_bytes}, sha {actual_hash[:12]} vs {expected[:12]})")
            bad += 1
        else:
            print(f"OK: {rel} ({actual_bytes / 1e6:.2f} MB)")
            ok += 1
    print(f"Model verification summary: {ok}/{len(models)} EXACT MATCH, {bad} failed/missing.")
    return 0 if bad == 0 and ok == len(models) else 1


if __name__ == "__main__":
    raise SystemExit(main())
