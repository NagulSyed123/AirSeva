"""
AirSeva V3.9 — Strictly Causal `<= 22:59 IST` Completed-24h (`[t-1 23h .. t 22h]`) & FN-Signature Features.

Temporal Guarantee:
- Uses the exact identity `roll_day_22 = CAST(collected_at_ist + INTERVAL '1 hour' AS DATE)` so Day `t`
  receives ONLY `[t-1 23:00 .. t 22:59]` (`24` completed hours, strictly excluding Day `t`'s `23:00 IST`!).
- Extracts overnight carryover (`00..05h`), consecutive evening surge streak (`20..22h`), consecutive >120h ending at 22h,
  and deterministic Day-t FN-signature interaction terms with pre-issued `t+1` NWP evening wind collapse.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import compute_cpcb_indian_aqi  # noqa: E402
from src.xkdr_ingestion import (  # noqa: E402
    DATA_PROCESSED_DIR,
    HARD_SENSOR_BOUNDS,
    MEAS_CACHE_DIR,
    TARGET_CITIES,
)

V39_24H22_CACHE = DATA_PROCESSED_DIR / "v39_cpcb_24h_to_22_kinetics.parquet"
V39_U12B_24H22_CACHE = DATA_PROCESSED_DIR / "v39_unseen12b_24h_to_22_kinetics.parquet"

_POLLUTANT_SQL_STD = {
    "PM2.5": "PM2.5",
    "PM10": "PM10",
    "NO2": "NO2",
    "SO2": "SO2",
    "CO": "CO",
    "Ozone": "O3",
    "NH3": "NH3",
}


def extract_v39_24h_to_22_from_glob(
    parquet_glob: str,
    cities: Sequence[str],
    con: Optional[duckdb.DuckDBPyConnection] = None,
) -> pd.DataFrame:
    """
    Extract BOTH:
      1. Completed 24-hour window ending `22:59 IST` (`[t-1 23h .. t 22h]`) via `roll_day_22 = DATE(ts + 1h)`
      2. Strictly <=22h intra-day overnight/carryover kinetics (`00..05h`, `20..22h`, streak ending at `22h`)
    """
    own_con = con is None
    if own_con:
        con = duckdb.connect(":memory:")
        con.execute("PRAGMA threads=4;")

    city_sql = ", ".join(f"'{c.replace(chr(39), chr(39) * 2)}'" for c in cities)
    pm25_lo, pm25_hi = HARD_SENSOR_BOUNDS["PM2.5"]
    pm10_lo, pm10_hi = HARD_SENSOR_BOUNDS["PM10"]
    no2_lo, no2_hi = HARD_SENSOR_BOUNDS["NO2"]
    co_lo, co_hi = HARD_SENSOR_BOUNDS["CO"]
    o3_lo, o3_hi = HARD_SENSOR_BOUNDS["Ozone"]
    so2_lo, so2_hi = HARD_SENSOR_BOUNDS["SO2"]
    nh3_lo, nh3_hi = HARD_SENSOR_BOUNDS["NH3"]

    # 1. Exact 24-hour rolling window ending 22:59 IST (`r_hr = 0..23` where 0 = prev 23:00, 23 = today 22:00)
    hr24 = con.execute(
        f"""
        SELECT
            city_name AS City,
            CAST(collected_at_ist + INTERVAL '1 hour' AS DATE)::VARCHAR AS Date,
            EXTRACT(HOUR FROM (collected_at_ist + INTERVAL '1 hour'))::INT AS r_hr,
            parameter_name AS param,
            MEDIAN(value) AS val_med
        FROM read_parquet('{parquet_glob}')
        WHERE source = 'cpcb_caaqm'
          AND city_name IN ({city_sql})
          AND parameter_name IN ('PM2.5', 'PM10', 'NO2', 'CO', 'Ozone', 'SO2', 'NH3')
          AND (
            (parameter_name = 'PM2.5' AND value BETWEEN {pm25_lo} AND {pm25_hi})
            OR (parameter_name = 'PM10' AND value BETWEEN {pm10_lo} AND {pm10_hi})
            OR (parameter_name = 'NO2' AND value BETWEEN {no2_lo} AND {no2_hi})
            OR (parameter_name = 'CO' AND value BETWEEN {co_lo} AND {co_hi})
            OR (parameter_name = 'Ozone' AND value BETWEEN {o3_lo} AND {o3_hi})
            OR (parameter_name = 'SO2' AND value BETWEEN {so2_lo} AND {so2_hi})
            OR (parameter_name = 'NH3' AND value BETWEEN {nh3_lo} AND {nh3_hi})
          )
        GROUP BY 1, 2, 3, 4
        ORDER BY 1, 2, 3, 4
        """
    ).fetchdf()

    # 2. Strictly 0..22h intra-day overnight & late-evening momentum features on Date
    intra = con.execute(
        f"""
        WITH hr_0022 AS (
            SELECT
                city_name AS City,
                CAST(collected_at_ist AS DATE)::VARCHAR AS Date,
                EXTRACT(HOUR FROM collected_at_ist)::INT AS hour,
                parameter_name,
                MEDIAN(value) AS val_med
            FROM read_parquet('{parquet_glob}')
            WHERE source = 'cpcb_caaqm'
              AND city_name IN ({city_sql})
              AND EXTRACT(HOUR FROM collected_at_ist)::INT BETWEEN 0 AND 22
              AND parameter_name IN ('PM2.5', 'PM10', 'WS', 'RH')
              AND (
                (parameter_name = 'PM2.5' AND value BETWEEN {pm25_lo} AND {pm25_hi})
                OR (parameter_name = 'PM10' AND value BETWEEN {pm10_lo} AND {pm10_hi})
                OR (parameter_name = 'WS' AND value BETWEEN 0 AND 60)
                OR (parameter_name = 'RH' AND value BETWEEN 0 AND 100)
              )
            GROUP BY 1, 2, 3, 4
        )
        SELECT
            City,
            Date,
            AVG(CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 0 AND 5 THEN val_med END) AS v39_pm25_00_05,
            MIN(CASE WHEN parameter_name='PM2.5' THEN val_med END) AS v39_pm25_min_00_22,
            QUANTILE_CONT(CASE WHEN parameter_name='PM2.5' THEN val_med END, 0.75) AS v39_pm25_p75_00_22,
            MAX(CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 20 AND 22 THEN val_med END) AS v39_pm25_20_22_max,
            SUM(CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 20 AND 22 AND val_med > 120.0 THEN 1 ELSE 0 END) AS v39_pm25_n_gt120_2022,
            SUM(CASE WHEN parameter_name='PM2.5' AND hour BETWEEN 20 AND 22 AND val_med > 150.0 THEN 1 ELSE 0 END) AS v39_pm25_n_gt150_2022,
            (
                CASE WHEN MAX(CASE WHEN parameter_name='PM2.5' AND hour=22 THEN val_med END) > 120.0 THEN 1
                ELSE 0 END
                + CASE WHEN MAX(CASE WHEN parameter_name='PM2.5' AND hour=22 THEN val_med END) > 120.0
                        AND MAX(CASE WHEN parameter_name='PM2.5' AND hour=21 THEN val_med END) > 120.0 THEN 1 ELSE 0 END
                + CASE WHEN MAX(CASE WHEN parameter_name='PM2.5' AND hour=22 THEN val_med END) > 120.0
                        AND MAX(CASE WHEN parameter_name='PM2.5' AND hour=21 THEN val_med END) > 120.0
                        AND MAX(CASE WHEN parameter_name='PM2.5' AND hour=20 THEN val_med END) > 120.0 THEN 1 ELSE 0 END
                + CASE WHEN MAX(CASE WHEN parameter_name='PM2.5' AND hour=22 THEN val_med END) > 120.0
                        AND MAX(CASE WHEN parameter_name='PM2.5' AND hour=21 THEN val_med END) > 120.0
                        AND MAX(CASE WHEN parameter_name='PM2.5' AND hour=20 THEN val_med END) > 120.0
                        AND MAX(CASE WHEN parameter_name='PM2.5' AND hour=19 THEN val_med END) > 120.0 THEN 1 ELSE 0 END
            ) AS v39_consec_gt120_end22,
            AVG(CASE WHEN parameter_name='WS' AND hour BETWEEN 0 AND 5 THEN val_med * 3.6 END) AS v39_gmet_ws_00_05,
            AVG(CASE WHEN parameter_name='RH' AND hour BETWEEN 0 AND 5 THEN val_med END) AS v39_gmet_rh_00_05
        FROM hr_0022
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    ).fetchdf()

    if own_con:
        con.close()
    if hr24.empty:
        return pd.DataFrame()

    # Compute exact 24h CPCB NAQI ending at 22:59 IST (`r_hr = 0..23`)
    frames: List[pd.DataFrame] = []
    for city, c_grp in hr24.groupby("City", sort=True):
        c_dates = sorted(c_grp["Date"].unique())
        idx = pd.MultiIndex.from_product([c_dates, range(24)], names=["Date", "r_hr"])
        piv = c_grp.pivot(index=["Date", "r_hr"], columns="param", values="val_med").reindex(idx)
        nd = len(c_dates)
        sub_c = pd.DataFrame({"City": city, "Date": c_dates})

        def _g24(col: str) -> np.ndarray:
            if col not in piv.columns:
                return np.full((nd, 24), np.nan, dtype=np.float64)
            return piv[col].to_numpy(dtype=np.float64).reshape(nd, 24)

        for rk, sk in _POLLUTANT_SQL_STD.items():
            m = _g24(rk)
            vh = np.sum(~np.isnan(m), axis=1)
            with np.errstate(invalid="ignore"):
                m_avg = np.nanmean(m, axis=1)
            if sk in {"CO", "O3"}:
                rolls = []
                for end_h in range(7, 24):
                    w = m[:, end_h - 7 : end_h + 1]
                    vc = np.sum(~np.isnan(w), axis=1)
                    with np.errstate(invalid="ignore"):
                        wm = np.nanmean(w, axis=1)
                    rolls.append(np.where(vc >= 6, wm, np.nan))
                stk = np.column_stack(rolls)
                has8 = np.sum(~np.isnan(stk), axis=1) >= 1
                with np.errstate(invalid="ignore"):
                    mx8 = np.nanmax(stk, axis=1)
                sub_c[f"__p_{sk}"] = np.where((vh >= 16) & has8, mx8, np.nan)
            else:
                sub_c[f"__p_{sk}"] = np.where(vh >= 16, m_avg, np.nan)

        naqi_24 = np.full(nd, np.nan, dtype=float)
        sub_pm25 = np.full(nd, np.nan, dtype=float)
        sub_pm10 = np.full(nd, np.nan, dtype=float)
        recs = sub_c.to_dict(orient="records")
        for i, row in enumerate(recs):
            pd_d = {sk: (None if pd.isna(row[f"__p_{sk}"]) else float(row[f"__p_{sk}"])) for sk in _POLLUTANT_SQL_STD.values()}
            res = compute_cpcb_indian_aqi(pd_d, enforce_minimum_rule=True)
            if res["aqi"] is not None:
                naqi_24[i] = float(res["aqi"])
            subs = res.get("sub_indices") or {}
            if "PM2.5" in subs:
                sub_pm25[i] = float(subs["PM2.5"])
            if "PM10" in subs:
                sub_pm10[i] = float(subs["PM10"])

        frames.append(
            pd.DataFrame({
                "City": city,
                "Date": c_dates,
                "v39_aqi_24h_to_22": np.round(naqi_24, 2),
                "v39_pm25_24h_to_22": np.round(sub_c["__p_PM2.5"].to_numpy(float), 2),
                "v39_pm10_24h_to_22": np.round(sub_c["__p_PM10"].to_numpy(float), 2),
                "v39_no2_24h_to_22": np.round(sub_c["__p_NO2"].to_numpy(float), 2),
                "v39_co_max8h_24h_to_22": np.round(sub_c["__p_CO"].to_numpy(float), 4),
                "v39_o3_max8h_24h_to_22": np.round(sub_c["__p_O3"].to_numpy(float), 4),
                "v39_sub_pm25_24h_to_22": np.round(sub_pm25, 2),
                "v39_sub_pm10_24h_to_22": np.round(sub_pm10, 2),
            })
        )

    out_24 = pd.concat(frames, ignore_index=True)
    return out_24.merge(intra, on=["City", "Date"], how="left").drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)


def enrich_with_v39_strict22_features(df_in: pd.DataFrame, df_k24: pd.DataFrame) -> pd.DataFrame:
    """Merge 24h-ending-22h kinetics and compute zero-leakage overnight carryover & FN interactions."""
    df = df_in.copy()
    k_cols = [c for c in df_k24.columns if c not in ("City", "Date")]
    drop_ex = [c for c in k_cols if c in df.columns]
    if drop_ex:
        df = df.drop(columns=drop_ex)
    df = df.merge(df_k24, on=["City", "Date"], how="left").sort_values(["City", "Date"]).reset_index(drop=True)

    p25_d = pd.to_numeric(df["v38_pm25_00_22"], errors="coerce")
    p25_05 = pd.to_numeric(df["v39_pm25_00_05"], errors="coerce")
    p25_2022 = pd.to_numeric(df["v38_pm25_20_22"], errors="coerce")
    p25_22 = pd.to_numeric(df["v38_pm25_22h"], errors="coerce")
    aqi_24 = pd.to_numeric(df["v39_aqi_24h_to_22"], errors="coerce")
    aqi_22 = pd.to_numeric(df["v38_aqi_00_22"], errors="coerce")
    aqi_2022 = pd.to_numeric(df["v38_aqi_20_22_exact"], errors="coerce")
    aqi_2122 = pd.to_numeric(df["v38_aqi_21_22_exact"], errors="coerce")

    df["v39_aqi_24h_vs_0022"] = aqi_24 - aqi_22
    df["v39_pm25_rebound_2022_vs_0005"] = p25_2022 - p25_05
    df["v39_pm25_morning_vs_aft"] = pd.to_numeric(df.get("v38_pm25_06_10"), errors="coerce") - pd.to_numeric(df.get("v38_pm25_12_16"), errors="coerce")
    df["v39_pm25_day_vs_min"] = p25_d - pd.to_numeric(df["v39_pm25_min_00_22"], errors="coerce")
    df["v39_pm25_p75_to_2022_jump"] = p25_2022 - pd.to_numeric(df["v39_pm25_p75_00_22"], errors="coerce")

    # FN-signature physical interactions using pre-issued t+1 NWP forecasts ONLY
    ws_coll = pd.to_numeric(df.get("v38_fc_ws_eve_collapse"), errors="coerce").fillna(0.0)
    ws_18 = pd.to_numeric(df.get("fc_t1_ws_18_23"), errors="coerce")
    rh_18 = pd.to_numeric(df.get("fc_t1_rh_18_23"), errors="coerce")
    df["v39_fn_eve_trap"] = np.clip(p25_2022 - p25_d, 0.0, 300.0) * np.clip(-ws_coll, 0.0, 10.0)
    df["v39_aqi_2122_over_fc_ws18"] = aqi_2122 / np.maximum(ws_18, 0.8)
    df["v39_pm25_22h_x_fc_rh18"] = p25_22 * np.clip(rh_18 - 50.0, 0.0, 50.0) / 50.0

    # Causal consecutive elevated day / evening streaks strictly <= Day t 22:59 IST
    df["_dt"] = pd.to_datetime(df["Date"])
    c_day250 = np.zeros(len(df), dtype=float)
    c_eve250 = np.zeros(len(df), dtype=float)
    for _, g in df.groupby("City", sort=False):
        idxs = g.index.to_numpy()
        d_prev = None
        sd, se = 0, 0
        for ix in idxs:
            dt_cur = g.loc[ix, "_dt"]
            consec = d_prev is not None and (dt_cur - d_prev).days == 1
            a_d = aqi_24.loc[ix] if pd.notna(aqi_24.loc[ix]) else aqi_22.loc[ix]
            a_e = aqi_2022.loc[ix]
            if pd.notna(a_d) and float(a_d) >= 250.0:
                sd = (sd + 1) if consec else 1
            else:
                sd = 0
            if pd.notna(a_e) and float(a_e) >= 250.0:
                se = (se + 1) if consec else 1
            else:
                se = 0
            c_day250[ix] = float(sd)
            c_eve250[ix] = float(se)
            d_prev = dt_cur
    df["v39_consec_day_gt250"] = c_day250
    df["v39_consec_eve22_gt250"] = c_eve250
    df.drop(columns=["_dt"], inplace=True)
    return df


def build_and_cache_v39_kinetics() -> None:
    t0 = time.time()
    con = duckdb.connect(":memory:")
    con.execute("PRAGMA threads=4;")

    if not (V39_24H22_CACHE.exists() and V39_24H22_CACHE.stat().st_size > 0):
        frames = []
        for yr in range(2015, 2027):
            if not sorted(MEAS_CACHE_DIR.glob(f"{yr}_*.parquet")):
                continue
            f_y = extract_v39_24h_to_22_from_glob(str(MEAS_CACHE_DIR / f"{yr}_*.parquet"), TARGET_CITIES, con=con)
            if not f_y.empty:
                frames.append(f_y)
        df_out = pd.concat(frames, ignore_index=True).drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)
        tmp = V39_24H22_CACHE.with_suffix(".tmp.parquet")
        df_out.to_parquet(tmp, index=False)
        tmp.replace(V39_24H22_CACHE)
        print(f"Saved {V39_24H22_CACHE}: {len(df_out):,} rows in {time.time()-t0:.1f}s", flush=True)

    u12b_p = DATA_PROCESSED_DIR / "v38_unseen12b_nextday22_holdout.parquet"
    if u12b_p.exists() and not (V39_U12B_24H22_CACHE.exists() and V39_U12B_24H22_CACHE.stat().st_size > 0):
        import shutil
        from scripts.build_v37_unseen_holdout import UNSEEN12B_CITIES, _stream_xkdr_unseen12b

        tmp_meas = Path("/tmp/v39_unseen12b_meas")
        _stream_xkdr_unseen12b(tmp_meas, start_ym="2024_11")
        df_u = extract_v39_24h_to_22_from_glob(str(tmp_meas / "*.parquet"), UNSEEN12B_CITIES, con=con)
        shutil.rmtree(tmp_meas, ignore_errors=True)
        if not df_u.empty:
            df_u = df_u.drop_duplicates(["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)
            tmp_u = V39_U12B_24H22_CACHE.with_suffix(".tmp.parquet")
            df_u.to_parquet(tmp_u, index=False)
            tmp_u.replace(V39_U12B_24H22_CACHE)
            print(f"Saved {V39_U12B_24H22_CACHE}: {len(df_u):,} rows in {time.time()-t0:.1f}s", flush=True)

    con.close()


if __name__ == "__main__":
    build_and_cache_v39_kinetics()
