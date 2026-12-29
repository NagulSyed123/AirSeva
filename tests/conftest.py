"""
Pytest session-wide database isolation.

Ensures `database/airseva.db` is NEVER mutated by automated tests (including module-level
`AirSevaDatabase().sync_locations(...)` executed when `app.py` is imported).
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PROD_DB = _PROJECT_ROOT / "database" / "airseva.db"
_TMP_DIR = tempfile.mkdtemp(prefix="airseva_pytest_db_")
_ISO_DB = Path(_TMP_DIR) / "airseva_isolated.db"

if _PROD_DB.exists():
    shutil.copy2(_PROD_DB, _ISO_DB)

os.environ["AIRSEVA_DATABASE_PATH"] = str(_ISO_DB)
os.environ["AIRSEVA_DISABLE_SCHEDULER"] = "1"
os.environ["AIRSEVA_READONLY_GET"] = "1"


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_TMP_DIR, ignore_errors=True)
