"""
AirSeva V3.8 — Rebuild Untouched `Unseen-12B` Holdout (`2025-01-01 .. 2026-11-08`) strictly `<= 22:59 IST`.

Streams XKDR 2024_11..2026_11 hourly CAAQM measurements into a temporary directory, extracts strictly
`hour BETWEEN 0 AND 22` (`00..22h IST`, zero `hour == 23`), attaches the identical CAMS/FIRMS/Target
observations from `v37_unseen12b_nextday23_holdout.parquet`, computes strictly `<= 22h` kinetics, lagged
EMAs, and AirSeva-27 `20-22h` spatial advection, saves `v38_unseen12b_nextday22_holdout.parquet`, and
cleans up `/tmp/v38_unseen12b_meas`.
"""

from __future__ import annotations

import shutil
import sys
import time
import warnings
from pathlib import Path

import duckdb
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_v37_unseen_holdout import UNSEEN12B_BASIN_MAP, UNSEEN12B_CITIES, _stream_xkdr_unseen12b  # noqa: E402
from src.v38_strict22_pipeline import (  # noqa: E402
    V38_HOURLY_22_CACHE,
    enrich_with_v38_strict22_features,
    extract_v38_00_22_from_glob,
)
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

OUT_PQ = DATA_PROCESSED_DIR / "v38_unseen12b_nextday22_holdout.parquet"


def main() -> None:
    t0 = time.time()
    tmp_meas = Path("/tmp/v38_unseen12b_meas")
    v37_u12b_pq = DATA_PROCESSED_DIR / "v37_unseen12b_nextday23_holdout.parquet"
    if not v37_u12b_pq.exists():
        raise FileNotFoundError(f"Missing {v37_u12b_pq}")

    print(f"Streaming XKDR 2024_11..2026_11 for strict 00..22h extraction across {len(UNSEEN12B_CITIES)} Unseen-12B cities...", flush=True)
    _stream_xkdr_unseen12b(tmp_meas, start_ym="2024_11")

    con = duckdb.connect(":memory:")
    con.execute("PRAGMA threads=4;")
    df_h22 = extract_v38_00_22_from_glob(str(tmp_meas / "*.parquet"), UNSEEN12B_CITIES, con=con)
    con.close()
    shutil.rmtree(tmp_meas, ignore_errors=True)
    print(f"Extracted {len(df_h22):,} Unseen-12B <=22h rows in {time.time() - t0:.1f}s", flush=True)

    df_v37 = pd.read_parquet(v37_u12b_pq).sort_values(["City", "Date"]).reset_index(drop=True)
    # Preserve CAMS Day-t columns (renamed v37_cams_* -> v38_cams_*) and strip all old CPCB v37_* cols
    cams_t0 = df_v37[["City", "Date", "v37_cams_aqi_t0", "v37_cams_pm25_t0", "v37_cams_pm10_t0", "v37_cams_pm25_eve_t0"]].rename(
        columns={
            "v37_cams_aqi_t0": "cams_AQI",
            "v37_cams_pm25_t0": "cams_PM2.5",
            "v37_cams_pm10_t0": "cams_PM10",
            "v37_cams_pm25_eve_t0": "PM2.5_eve_cams",
        }
    )
    keep_cols = [c for c in df_v37.columns if not c.startswith("v37_")]
    df_base = df_v37[keep_cols].copy()
    ref_h22 = pd.read_parquet(V38_HOURLY_22_CACHE) if V38_HOURLY_22_CACHE.exists() else None

    df_v38 = enrich_with_v38_strict22_features(
        df_base=df_base,
        df_h22=df_h22,
        df_nwp_ae=None,
        df_cams=cams_t0,
        ref_h22=ref_h22,
    )
    df_v38["v38_basin_id"] = df_v38["City"].map(lambda c: UNSEEN12B_BASIN_MAP.get(str(c), 3)).astype(float)
    df_v38 = df_v38[df_v38["Date"] >= "2025-01-01"].sort_values(["Date", "City"]).reset_index(drop=True)

    tmp_out = OUT_PQ.with_suffix(".tmp.parquet")
    df_v38.to_parquet(tmp_out, index=False)
    tmp_out.replace(OUT_PQ)
    print(f"Saved {OUT_PQ}: {df_v38.shape[0]:,} rows x {df_v38.shape[1]} cols in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
