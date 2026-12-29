"""
AirSeva V3.3 — 06:00 IST Overnight (00:00-05:59 IST) Telemetry Extractor.

Extracts strictly 00:00-05:59 IST overnight CPCB pollutants & station meteorology from
cached XKDR hourly Parquet files for the dedicated 06:00 IST Same-Day Morning Forecasting Model.
NEVER mixed into the 23:00 IST Next-Day Model features.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import calc_cpcb_sub_index  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR, MEAS_CACHE_DIR, TARGET_CITIES  # noqa: E402


def extract_overnight_00_05() -> pd.DataFrame:
    t0 = time.time()
    con = duckdb.connect()
    city_filter = ", ".join(f"'{c}'" for c in TARGET_CITIES)
    frames = []

    for yr in range(2015, 2027):
        yr_files = sorted(MEAS_CACHE_DIR.glob(f"{yr}_*.parquet"))
        if not yr_files:
            continue
        in_glob = str(MEAS_CACHE_DIR / f"{yr}_*.parquet")
        df_y = con.execute(
            f"""
            WITH stn_morn AS (
                SELECT
                    city_name,
                    station_id,
                    CAST(collected_at_ist AS DATE)::VARCHAR AS Target_Date,
                    parameter_name,
                    AVG(value) AS stn_m05,
                    AVG(CASE WHEN EXTRACT(HOUR FROM collected_at_ist) >= 4 THEN value ELSE NULL END) AS stn_m45
                FROM read_parquet('{in_glob}')
                WHERE source = 'cpcb_caaqm'
                  AND city_name IN ({city_filter})
                  AND EXTRACT(HOUR FROM collected_at_ist) BETWEEN 0 AND 5
                  AND parameter_name IN ('PM2.5', 'PM10', 'NO2', 'CO', 'Ozone', 'WS', 'RH', 'AT')
                  AND (
                    (parameter_name = 'PM2.5' AND value BETWEEN 0 AND 2500)
                    OR (parameter_name = 'PM10' AND value BETWEEN 0 AND 3500)
                    OR (parameter_name = 'NO2' AND value BETWEEN 0 AND 1500)
                    OR (parameter_name = 'CO' AND value BETWEEN 0 AND 100)
                    OR (parameter_name = 'Ozone' AND value BETWEEN 0 AND 1000)
                    OR (parameter_name = 'WS' AND value BETWEEN 0 AND 60)
                    OR (parameter_name = 'RH' AND value BETWEEN 0 AND 100)
                    OR (parameter_name = 'AT' AND value BETWEEN -25 AND 55)
                  )
                GROUP BY city_name, station_id, Target_Date, parameter_name
            )
            SELECT
                city_name AS City,
                Target_Date,
                MEDIAN(CASE WHEN parameter_name='PM2.5' THEN stn_m05 ELSE NULL END) AS morn_PM25_00_05,
                MEDIAN(CASE WHEN parameter_name='PM2.5' THEN stn_m45 ELSE NULL END) AS morn_PM25_04_05,
                QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN stn_m05 ELSE NULL END, 0.90) AS morn_PM25_p90,
                QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN stn_m05 ELSE NULL END, 0.10) AS morn_PM25_p10,
                AVG(CASE WHEN parameter_name='PM2.5' THEN CASE WHEN stn_m05 > 120.0 THEN 1.0 ELSE 0.0 END ELSE NULL END) AS morn_PM25_frac_gt120,
                MEDIAN(CASE WHEN parameter_name='PM10' THEN stn_m05 ELSE NULL END) AS morn_PM10_00_05,
                MEDIAN(CASE WHEN parameter_name='PM10' THEN stn_m45 ELSE NULL END) AS morn_PM10_04_05,
                MEDIAN(CASE WHEN parameter_name='NO2' THEN stn_m05 ELSE NULL END) AS morn_NO2_00_05,
                MEDIAN(CASE WHEN parameter_name='CO' THEN stn_m05 ELSE NULL END) AS morn_CO_00_05,
                MEDIAN(CASE WHEN parameter_name='Ozone' THEN stn_m05 ELSE NULL END) AS morn_O3_00_05,
                MEDIAN(CASE WHEN parameter_name='WS' THEN stn_m05 ELSE NULL END) AS morn_WS_00_05,
                MEDIAN(CASE WHEN parameter_name='WS' THEN stn_m45 ELSE NULL END) AS morn_WS_04_05,
                MEDIAN(CASE WHEN parameter_name='RH' THEN stn_m05 ELSE NULL END) AS morn_RH_00_05,
                MEDIAN(CASE WHEN parameter_name='AT' THEN stn_m05 ELSE NULL END) AS morn_AT_00_05
            FROM stn_morn
            GROUP BY city_name, Target_Date
            """
        ).fetchdf()
        frames.append(df_y)

    df_morn = pd.concat(frames, ignore_index=True).drop_duplicates(["City", "Target_Date"]).sort_values(["City", "Target_Date"]).reset_index(drop=True)
    # Approximate overnight AQI signal cleanly via CPCB sub-indices
    s_pm25 = df_morn["morn_PM25_00_05"].map(lambda v: calc_cpcb_sub_index("PM2.5", float(v)) if pd.notna(v) else np.nan)
    s_pm10 = df_morn["morn_PM10_00_05"].map(lambda v: calc_cpcb_sub_index("PM10", float(v)) if pd.notna(v) else np.nan)
    s_pm25_45 = df_morn["morn_PM25_04_05"].map(lambda v: calc_cpcb_sub_index("PM2.5", float(v)) if pd.notna(v) else np.nan)
    s_pm10_45 = df_morn["morn_PM10_04_05"].map(lambda v: calc_cpcb_sub_index("PM10", float(v)) if pd.notna(v) else np.nan)
    df_morn["morn_AQI_00_05"] = np.fmax(s_pm25.fillna(-1), s_pm10.fillna(-1))
    df_morn.loc[df_morn["morn_AQI_00_05"] < 0, "morn_AQI_00_05"] = np.nan
    df_morn["morn_AQI_04_05"] = np.fmax(s_pm25_45.fillna(-1), s_pm10_45.fillna(-1))
    df_morn.loc[df_morn["morn_AQI_04_05"] < 0, "morn_AQI_04_05"] = np.nan

    out_pq = DATA_PROCESSED_DIR / "v33_overnight_00_05_ist.parquet"
    tmp_pq = out_pq.with_suffix(".tmp.parquet")
    df_morn.to_parquet(tmp_pq, index=False)
    tmp_pq.replace(out_pq)
    print(f"Extracted {len(df_morn):,} Target_Date 00-05h IST overnight records -> {out_pq} in {time.time()-t0:.1f}s")
    return df_morn


if __name__ == "__main__":
    extract_overnight_00_05()
