"""
V3 Prediction Verification Engine, Rolling 7D/30D Operational Evaluation,
Data & Performance Drift Detection, and Champion-vs-Challenger / Rollback Registry.

Stores all forecasts in SQLite (`database/airseva.db`) WITHOUT overwriting original predictions
when ground-truth observations later arrive, separates verified vs. pending predictions cleanly,
and monitors post-deployment reliability continuously.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, recall_score, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import ARTIFACTS_DIR, DATABASE_PATH  # noqa: E402
from src.preprocessing import get_cpcb_category, map_risk_tier  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402


class V3VerificationMonitor:
    """Continuous verification, drift surveillance, and champion model lifecycle manager."""

    def __init__(self, db_path: str | Path = DATABASE_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_tables()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=15)
        con.row_factory = sqlite3.Row
        return con

    def _init_tables(self) -> None:
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS v3_predictions (
                    prediction_id TEXT PRIMARY KEY,
                    city TEXT NOT NULL,
                    prediction_timestamp TEXT NOT NULL,
                    forecast_date TEXT NOT NULL,
                    forecast_horizon INTEGER NOT NULL,
                    model_version TEXT NOT NULL,
                    source_tier TEXT NOT NULL,
                    reliability_status TEXT NOT NULL,
                    predicted_aqi REAL NOT NULL,
                    predicted_category TEXT NOT NULL,
                    lower_bound REAL,
                    upper_bound REAL,
                    actual_aqi REAL,
                    actual_category TEXT,
                    absolute_error REAL,
                    category_correct INTEGER,
                    verified_at TEXT,
                    is_backtest INTEGER DEFAULT 0,
                    service_window TEXT DEFAULT '23:00_IST_next_day'
                );
                """
            )
            try:
                con.execute("ALTER TABLE v3_predictions ADD COLUMN service_window TEXT DEFAULT '23:00_IST_next_day';")
            except sqlite3.OperationalError:
                pass
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_v3_pred_city_date ON v3_predictions(city, forecast_date, forecast_horizon);"
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS v3_monitoring_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    details_json TEXT NOT NULL
                );
                """
            )
            con.commit()

    def log_prediction(
        self,
        city: str,
        forecast_date: str,
        horizon: int,
        model_version: str,
        source_tier: str,
        reliability_status: str,
        predicted_aqi: float,
        lower_bound: Optional[float],
        upper_bound: Optional[float],
        prediction_timestamp: Optional[str] = None,
        prediction_id: Optional[str] = None,
        is_backtest: int = 0,
        service_window: str = "23:00_IST_next_day",
    ) -> str:
        """Persist an immutable issued forecast record cleanly before ground truth is observed.
        Uses a deterministic idempotent prediction_id when none is passed so repeated GET calls
        for the exact same rounded prediction/source never create duplicate rows, while genuine
        revisions (different rounded predicted_aqi or source_tier) are preserved cleanly.
        """
        import hashlib

        if prediction_id:
            pid = prediction_id
        else:
            win = service_window or "23:00_IST_next_day"
            sig = f"{city}|{forecast_date}|h{int(horizon)}|{model_version}|{win}|bt{int(is_backtest)}|{source_tier}|{round(float(predicted_aqi), 1):.1f}"
            digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]
            pid = f"{city.lower().replace(' ', '_')}_{forecast_date}_h{int(horizon)}_{digest}"
        ts = prediction_timestamp or datetime.now(timezone.utc).isoformat()
        cat = get_cpcb_category(predicted_aqi)["band"]
        with self._connect() as con:
            con.execute(
                """
                INSERT OR IGNORE INTO v3_predictions (
                    prediction_id, city, prediction_timestamp, forecast_date, forecast_horizon,
                    model_version, source_tier, reliability_status, predicted_aqi,
                    predicted_category, lower_bound, upper_bound, is_backtest, service_window
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    city,
                    ts,
                    forecast_date,
                    int(horizon),
                    model_version,
                    source_tier,
                    reliability_status,
                    round(float(predicted_aqi), 2),
                    cat,
                    round(float(lower_bound), 2) if lower_bound is not None else None,
                    round(float(upper_bound), 2) if upper_bound is not None else None,
                    int(is_backtest),
                    service_window or "23:00_IST_next_day",
                ),
            )
            con.commit()
        return pid

    def _load_combined_ground_actuals(self) -> Optional[pd.DataFrame]:
        """Combine official XKDR daily ground truth with completed prior-day OGD incremental snapshots."""
        frames: List[pd.DataFrame] = []
        cpcb_pq = DATA_PROCESSED_DIR / "xkdr_cpcb_daily_v3.parquet"
        if cpcb_pq.exists():
            d_xkdr = pd.read_parquet(cpcb_pq, columns=["City", "Date", "AQI"]).dropna(subset=["AQI"])
            d_xkdr["Date"] = d_xkdr["Date"].astype(str)
            frames.append(d_xkdr)

        from datetime import timedelta as _td

        today_ist = datetime.now(timezone(_td(hours=5, minutes=30))).strftime("%Y-%m-%d")
        try:
            with self._connect() as con:
                has_h = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='v39_cpcb_hourly_store'").fetchone()
                if has_h:
                    d_ogd = pd.read_sql_query(
                        """
                        SELECT city AS City, obs_date_ist AS Date, AVG(cpcb_aqi) AS AQI
                        FROM v39_cpcb_hourly_store
                        WHERE obs_date_ist < ? AND cpcb_aqi IS NOT NULL
                        GROUP BY city, obs_date_ist
                        HAVING COUNT(DISTINCT obs_hour_ist) >= 16
                        """,
                        con,
                        params=(today_ist,),
                    )
                    if not d_ogd.empty:
                        d_ogd["Date"] = d_ogd["Date"].astype(str)
                        frames.append(d_ogd)
        except Exception:
            pass

        if not frames:
            return None
        comb = pd.concat(frames, ignore_index=True).drop_duplicates(["City", "Date"], keep="first")
        return comb.dropna(subset=["AQI"]).reset_index(drop=True)

    def reconcile_with_actuals(self, actuals_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Compare unverified predictions against newly arrived ground-truth CPCB observations without altering original predictions."""
        if actuals_df is None:
            actuals_df = self._load_combined_ground_actuals()
            if actuals_df is None or actuals_df.empty:
                return {"reconciled": 0, "reason": "no_actuals_source"}

        actual_map = {
            (str(r["City"]), str(r["Date"])): float(r["AQI"])
            for _, r in actuals_df.iterrows()
        }
        now_ts = datetime.now(timezone.utc).isoformat()
        updated = 0
        with self._connect() as con:
            pending = con.execute(
                "SELECT prediction_id, city, forecast_date, predicted_aqi, predicted_category FROM v3_predictions WHERE actual_aqi IS NULL"
            ).fetchall()
            for row in pending:
                key = (row["city"], row["forecast_date"])
                if key not in actual_map:
                    continue
                act_aqi = round(actual_map[key], 2)
                act_cat = get_cpcb_category(act_aqi)["band"]
                pred_tier = map_risk_tier(float(row["predicted_aqi"]))
                act_tier = map_risk_tier(act_aqi)
                abs_err = round(abs(act_aqi - float(row["predicted_aqi"])), 2)
                cat_ok = 1 if pred_tier == act_tier else 0
                con.execute(
                    """
                    UPDATE v3_predictions
                    SET actual_aqi = ?, actual_category = ?, absolute_error = ?,
                        category_correct = ?, verified_at = ?
                    WHERE prediction_id = ? AND actual_aqi IS NULL
                    """,
                    (act_aqi, act_cat, abs_err, cat_ok, now_ts, row["prediction_id"]),
                )
                updated += 1
            con.commit()
        return {"reconciled": updated, "checked_pending": len(pending)}

    def seed_recent_operational_ledger(self, days_window: int = 35) -> int:
        """
        Populate out-of-sample Oct-Nov 2026 verification records cleanly from the frozen V3 Champion
        (strictly untouched Test dates, never leaking future data) if v3_predictions is empty.
        """
        with self._connect() as con:
            existing = int(con.execute("SELECT COUNT(*) FROM v3_predictions").fetchone()[0])
        if existing > 0:
            return existing

        champ_dir = Path(ARTIFACTS_DIR) / "v3_champion"
        sup_pq = DATA_PROCESSED_DIR / "airseva_v3_supervised.parquet"
        if not (champ_dir / "v3_regressor_bundle.joblib").exists() or not sup_pq.exists():
            return 0

        rb = joblib.load(champ_dir / "v3_regressor_bundle.joblib")
        df_sup = pd.read_parquet(sup_pq)
        te = df_sup[df_sup["Date"] >= "2026-10-01"].sort_values(["Date", "City"]).reset_index(drop=True)
        if te.empty:
            return 0

        feats = rb["features"]
        X_te = te[feats]
        w = rb["weights"]
        p_hgb = np.clip(rb["models"]["hgb"].predict(X_te), 0, 500)
        p_cb = np.clip(rb["models"]["catboost"].predict(X_te), 0, 500)
        p_res = np.clip(te["AQI"].values + 0.5 * rb["models"]["hgb_delta"].predict(X_te) + 0.5 * rb["models"]["cb_delta"].predict(X_te), 0, 500)
        w_tot = w["Optuna HistGBR (Direct)"] + w["Optuna CatBoostR (Direct)"] + w["Approach B Residual (HGB+CB)"]
        preds = np.clip(
            (w["Optuna HistGBR (Direct)"] * p_hgb + w["Optuna CatBoostR (Direct)"] * p_cb + w["Approach B Residual (HGB+CB)"] * p_res) / max(w_tot, 1e-6),
            0,
            500,
        )
        cal_1 = rb["horizon_calibrators"][1]
        iv80 = cal_1.predict_interval(preds, confidence="80")
        lo80, hi80 = iv80["low"], iv80["high"]

        inserted = 0
        for i, row in te.iterrows():
            f_date = str(row["Target_Date_h1"])
            pid = f"v3op_{row['City'].lower().replace(' ', '_')}_{f_date}_h1"
            self.log_prediction(
                city=str(row["City"]),
                forecast_date=f_date,
                horizon=1,
                model_version="AirSeva-V3.0-Champion",
                source_tier="cpcb_ground",
                reliability_status="High",
                predicted_aqi=float(preds[i]),
                lower_bound=float(lo80[i]),
                upper_bound=float(hi80[i]),
                prediction_timestamp=f"{row['Date']}T23:30:00+05:30",
                prediction_id=pid,
                is_backtest=1,
            )
            inserted += 1

        # Reconcile all past dates up to 2026-11-08 cleanly (leaving >=2026-11-08 end-edge pending!)
        cpcb_pq = DATA_PROCESSED_DIR / "xkdr_cpcb_daily_v3.parquet"
        act_df = pd.read_parquet(cpcb_pq, columns=["City", "Date", "AQI"]).dropna(subset=["AQI"])
        self.reconcile_with_actuals(act_df[act_df["Date"] <= "2026-11-07"])
        return inserted

    @staticmethod
    def _window_metrics(sub: pd.DataFrame) -> Dict[str, Any]:
        if sub.empty:
            return {"samples": 0}
        y = sub["actual_aqi"].to_numpy(dtype=float)
        p = sub["predicted_aqi"].to_numpy(dtype=float)
        y_t = np.array([map_risk_tier(v) for v in y], dtype=int)
        p_t = np.array([map_risk_tier(v) for v in p], dtype=int)
        cov = np.nan
        has_bnd = sub["lower_bound"].notna() & sub["upper_bound"].notna()
        if has_bnd.any():
            bsub = sub[has_bnd]
            cov = float(np.mean((bsub["actual_aqi"] >= bsub["lower_bound"]) & (bsub["actual_aqi"] <= bsub["upper_bound"])) * 100.0)
        return {
            "samples": int(len(sub)),
            "mae": round(float(mean_absolute_error(y, p)), 2),
            "rmse": round(float(root_mean_squared_error(y, p)), 2),
            "r2": round(float(r2_score(y, p)), 4) if len(sub) >= 3 and np.std(y) > 1e-6 else None,
            "accuracy_pct": round(float(accuracy_score(y_t, p_t) * 100.0), 2),
            "macro_f1_pct": round(float(f1_score(y_t, p_t, average="macro", zero_division=0) * 100.0), 2),
            "high_risk_recall_pct": round(float(recall_score(y_t == 2, p_t == 2, zero_division=0) * 100.0), 2) if (y_t == 2).any() else None,
            "interval_80_coverage_pct": round(cov, 2) if not np.isnan(cov) else None,
        }

    def compute_data_drift(self) -> Dict[str, Any]:
        """Compare recent 2026 observations against 2015-2023 training baseline via KS & mean shift."""
        cpcb_pq = DATA_PROCESSED_DIR / "xkdr_cpcb_daily_v3.parquet"
        if not cpcb_pq.exists():
            return {"available": False}
        df = pd.read_parquet(cpcb_pq).dropna(subset=["AQI"])
        base = df[df["Date"] <= "2023-12-31"]
        recent = df[df["Date"] >= "2026-09-01"]
        if base.empty or recent.empty:
            return {"available": False}
        drift_items = []
        for col in ["AQI", "PM2.5", "PM10", "NO2", "CO", "O3"]:
            b_v = pd.to_numeric(base[col], errors="coerce").dropna().to_numpy()
            r_v = pd.to_numeric(recent[col], errors="coerce").dropna().to_numpy()
            if len(b_v) < 50 or len(r_v) < 50:
                continue
            ks = ks_2samp(b_v, r_v)
            drift_items.append({
                "feature": col,
                "train_mean": round(float(b_v.mean()), 2),
                "recent_mean": round(float(r_v.mean()), 2),
                "shift": round(float(r_v.mean() - b_v.mean()), 2),
                "ks_stat": round(float(ks.statistic), 4),
                "drift_alert": bool(ks.statistic > 0.15),
            })
        return {
            "available": True,
            "baseline_window": "2015-01-01 .. 2023-12-31",
            "recent_window": f"2026-09-01 .. {df['Date'].max()}",
            "features": drift_items,
            "overall_drift_detected": any(d["drift_alert"] for d in drift_items),
        }

    def get_verification_dashboard(self) -> Dict[str, Any]:
        """Return live operational verification scorecard, rolling 7D/30D metrics, drift & registry state."""
        self.seed_recent_operational_ledger()
        with self._connect() as con:
            df_all = pd.read_sql_query("SELECT * FROM v3_predictions ORDER BY forecast_date DESC, city ASC", con)

        verified = df_all[df_all["actual_aqi"].notna()].copy()
        pending = df_all[df_all["actual_aqi"].isna()].copy()

        rolling_7d = {"samples": 0}
        rolling_30d = {"samples": 0}
        city_scores: List[Dict[str, Any]] = []
        recent_series: List[Dict[str, Any]] = []

        if not verified.empty:
            latest_dt = pd.to_datetime(verified["forecast_date"]).max()
            v_dt = pd.to_datetime(verified["forecast_date"])
            rolling_7d = self._window_metrics(verified[v_dt >= (latest_dt - pd.Timedelta(days=6))])
            rolling_30d = self._window_metrics(verified[v_dt >= (latest_dt - pd.Timedelta(days=29))])
            for c, g in verified.groupby("city"):
                m = self._window_metrics(g)
                city_scores.append({"city": c, **m})
            # Daily aggregated predicted vs actual AQI across verified days (for live dashboard plot)
            daily_agg = (
                verified.groupby("forecast_date", as_index=False)
                .agg(
                    mean_actual=("actual_aqi", "mean"),
                    mean_pred=("predicted_aqi", "mean"),
                    mean_abs_err=("absolute_error", "mean"),
                    cities=("city", "count"),
                )
                .sort_values("forecast_date")
                .tail(35)
            )
            recent_series = [
                {
                    "date": r["forecast_date"],
                    "actual_aqi": round(float(r["mean_actual"]), 2),
                    "predicted_aqi": round(float(r["mean_pred"]), 2),
                    "mae": round(float(r["mean_abs_err"]), 2),
                    "cities": int(r["cities"]),
                }
                for _, r in daily_agg.iterrows()
            ]

        reg_path = Path(ARTIFACTS_DIR) / "champion_registry.json"
        registry = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {"active_champion": "v2"}

        # Performance drift alert threshold: flag if 30D RMSE exceeds 32.2 (+25% above 25.76 test RMSE)
        rmse_30 = rolling_30d.get("rmse")
        perf_drift = bool(rmse_30 is not None and rmse_30 > 32.2)

        by_service_window: Dict[str, Any] = {}
        by_source_and_window: Dict[str, Any] = {}
        by_model_and_window: Dict[str, Any] = {}
        if not df_all.empty:
            sw_col = df_all["service_window"].fillna("23:00_IST_next_day") if "service_window" in df_all.columns else pd.Series("23:00_IST_next_day", index=df_all.index)
            src_col = df_all["source_tier"].fillna("unknown") if "source_tier" in df_all.columns else pd.Series("unknown", index=df_all.index)
            mod_col = df_all["model_version"].fillna("unknown") if "model_version" in df_all.columns else pd.Series("unknown", index=df_all.index)
            for sw_name, g_all in df_all.groupby(sw_col):
                g_ver = g_all[g_all["actual_aqi"].notna()]
                by_service_window[str(sw_name)] = {
                    "total_logged": int(len(g_all)),
                    "verified_count": int(len(g_ver)),
                    "verified_live_non_backtest": int((g_ver["is_backtest"] == 0).sum()) if (not g_ver.empty and "is_backtest" in g_ver.columns) else 0,
                    "pending_count": int(g_all["actual_aqi"].isna().sum()),
                    "metrics": self._window_metrics(g_ver) if not g_ver.empty else {"samples": 0},
                }
            for (sw_name, sr_name), g_all in df_all.groupby([sw_col, src_col]):
                g_ver = g_all[g_all["actual_aqi"].notna()]
                by_source_and_window[f"{sw_name}::{sr_name}"] = {
                    "service_window": str(sw_name),
                    "source_tier": str(sr_name),
                    "total_logged": int(len(g_all)),
                    "verified_count": int(len(g_ver)),
                    "verified_live_non_backtest": int((g_ver["is_backtest"] == 0).sum()) if (not g_ver.empty and "is_backtest" in g_ver.columns) else 0,
                    "pending_count": int(g_all["actual_aqi"].isna().sum()),
                    "metrics": self._window_metrics(g_ver) if not g_ver.empty else {"samples": 0},
                }
            for (sw_name, mv_name), g_all in df_all.groupby([sw_col, mod_col]):
                g_ver = g_all[g_all["actual_aqi"].notna()]
                g_live_ver = g_ver[g_ver["is_backtest"] == 0] if (not g_ver.empty and "is_backtest" in g_ver.columns) else g_ver.iloc[0:0]
                by_model_and_window[f"{sw_name}::{mv_name}"] = {
                    "service_window": str(sw_name),
                    "model_version": str(mv_name),
                    "total_logged": int(len(g_all)),
                    "verified_count": int(len(g_ver)),
                    "verified_live_non_backtest": int(len(g_live_ver)),
                    "pending_count": int(g_all["actual_aqi"].isna().sum()),
                    "live_metrics": self._window_metrics(g_live_ver) if not g_live_ver.empty else {"samples": 0},
                    "all_verified_metrics": self._window_metrics(g_ver) if not g_ver.empty else {"samples": 0},
                }

        pend_cols = ["city", "forecast_date", "predicted_aqi", "predicted_category", "source_tier"]
        if "service_window" in pending.columns:
            pend_cols.append("service_window")

        return {
            "active_registry": registry,
            "counts": {
                "total_logged": int(len(df_all)),
                "verified_forecasts": int(len(verified)),
                "pending_verification": int(len(pending)),
                "verified_live_non_backtest": int((verified["is_backtest"] == 0).sum()) if not verified.empty else 0,
                "verified_backtest": int((verified["is_backtest"] == 1).sum()) if not verified.empty else 0,
            },
            "by_service_window": by_service_window,
            "by_source_and_window": by_source_and_window,
            "by_model_and_window": by_model_and_window,
            "rolling_7d": rolling_7d,
            "rolling_30d": rolling_30d,
            "performance_drift_alert": perf_drift,
            "data_drift": self.compute_data_drift(),
            "recent_daily_verification_series": recent_series,
            "city_operational_verification": sorted(city_scores, key=lambda x: x.get("rmse") or 999),
            "pending_sample": pending[pend_cols].head(10).to_dict(orient="records"),
        }


def rollback_to_v2() -> Dict[str, Any]:
    """Safe model rollback mechanism restoring V2 as active champion in champion_registry.json."""
    reg_path = Path(ARTIFACTS_DIR) / "champion_registry.json"
    if not reg_path.exists():
        return {"ok": False, "error": "champion_registry.json missing"}
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    reg["active_champion"] = "v2"
    reg["rolled_back_at_utc"] = datetime.now(timezone.utc).isoformat()
    reg_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return {"ok": True, "active_champion": "v2"}
