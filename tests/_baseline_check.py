"""
Shared baseline checksum verifier for AirSeva automated tests.

Preserves original `production_baseline_checksums.json` files intact:
- Enforces STRICT byte-for-byte SHA-256 on ALL immutable model, bundle, metadata, and report files.
- For mutable runtime `database/airseva.db`, accepts ONLY the original baseline hash OR the
  forensically documented post-2026-12-25 18:35 IST snapshot (`docs/DB_CHECKSUM_FORENSICS.md`)
  AND verifies exact table-count invariants so any NEW unapproved mutation fails immediately.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path

DOCUMENTED_POST_DEC25_DB_SHA256 = "91f6377d3b28efbb4294167a7eec28d09b32d2c09e4029861d9aa2f9473b9c97"
DOCUMENTED_DB_TABLE_INVARIANTS = {
    "locations": 27,
    "model_versions": 1,
    "forecasts": 198,
    "v3_predictions": 1131,
    "environmental_observations": 415,
    "v39_cpcb_hourly_store": 503,
    "v34_realtime_cpcb_snapshots": 503,
    "v312_prospective_shadow_log": 25,
}


def assert_baseline_checksums_with_db_forensics(project_root: str | Path, snap_path: str) -> None:
    root = Path(project_root)
    with open(snap_path, "r", encoding="utf-8") as fh:
        baseline = json.load(fh)

    for rel, meta in baseline.items():
        full = root / rel
        assert full.exists(), f"Frozen artifact missing: {rel}"
        expected = meta["sha256"] if isinstance(meta, dict) else meta
        h = hashlib.sha256()
        with open(full, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 16), b""):
                h.update(chunk)
        actual = h.hexdigest()

        if rel == "database/airseva.db" and actual != expected:
            assert actual == DOCUMENTED_POST_DEC25_DB_SHA256, (
                f"UNDOCUMENTED DB CHECKSUM CHANGE on {rel}: {actual} "
                f"(baseline={expected}, documented_dec25={DOCUMENTED_POST_DEC25_DB_SHA256})"
            )
            with sqlite3.connect(f"file:{full}?mode=ro&immutable=1", uri=True) as con:
                for tbl, exp_cnt in DOCUMENTED_DB_TABLE_INVARIANTS.items():
                    got = con.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0]
                    assert got == exp_cnt, f"DB invariant changed for {tbl}: {got} != {exp_cnt}"
        else:
            assert actual == expected, f"CHECKSUM CHANGED for frozen artifact: {rel} ({actual} != {expected})"
