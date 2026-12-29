"""
Verified Location Registry for Air Seva (State -> City -> Optional Monitoring Station).
Explicitly distinguishes trained cities, generalization-validated cities, test-only cities,
and unsupported expansion candidates (e.g. Vijayawada).
"""

import json
import os
from typing import Any, Dict, List, Optional

import pandas as pd

from config import ARTIFACTS_DIR, BASE_DIR, CITY_COORDS, DATA_PROCESSED_DIR, DATA_RAW_DIR, get_active_champion_version


class LocationService:
    """Builds and serves verified Indian States, Cities, Station metadata, and model coverage status."""

    def __init__(self, raw_dir: str = DATA_RAW_DIR, artifacts_dir: str = ARTIFACTS_DIR):
        self.raw_dir = raw_dir
        self.artifacts_dir = artifacts_dir
        self.active_champion = "v3" if get_active_champion_version().startswith("airseva-v3") else "v2"
        st_csv = os.path.join(raw_dir, "stations.csv")
        cd_csv = os.path.join(raw_dir, "city_day.csv")
        self.stations_df = (
            pd.read_csv(st_csv)
            if os.path.exists(st_csv)
            else pd.DataFrame(columns=["StationId", "StationName", "City", "State", "Status"])
        )
        self.city_day_raw = (
            pd.read_csv(cd_csv)
            if os.path.exists(cd_csv)
            else pd.DataFrame(columns=["City", "Date", "AQI"])
        )
        self.xkdr_daily_df: Optional[pd.DataFrame] = None
        self.xkdr_stations_df: Optional[pd.DataFrame] = None
        self.embedded_snapshots: Dict[str, Any] = {}
        self.registry_source: str = "none"
        xkdr_pq = os.path.join(DATA_PROCESSED_DIR, "xkdr_cpcb_daily_v3.parquet")
        xkdr_st_pq = os.path.join(BASE_DIR, "data", "xkdr_cache", "stations.parquet")
        if self.active_champion == "v3" and os.path.exists(xkdr_pq):
            self.xkdr_daily_df = pd.read_parquet(xkdr_pq, columns=["City", "Date", "AQI"])
        elif self.active_champion == "v3" and self.city_day_raw.empty:
            for snap_rel in (
                os.path.join("reports", "v38_opt", "v381_city_history_snapshots.json"),
                os.path.join("artifacts", "v3_champion", "v3_city_history_snapshots.json"),
            ):
                snap_p = os.path.join(BASE_DIR, snap_rel)
                if os.path.exists(snap_p):
                    try:
                        with open(snap_p, "r", encoding="utf-8") as fh:
                            self.embedded_snapshots = json.load(fh)
                        if self.embedded_snapshots:
                            break
                    except Exception:
                        self.embedded_snapshots = {}
        if os.path.exists(xkdr_st_pq):
            self.xkdr_stations_df = pd.read_parquet(xkdr_st_pq)
        self.city_eval_map = self._load_city_eval_metrics()
        self.registry: Dict[str, Dict[str, Any]] = {}
        self.states_hierarchy: List[Dict[str, Any]] = []
        self._build_registry()

    def _load_city_eval_metrics(self) -> Dict[str, Any]:
        if self.active_champion == "v3":
            v3_p = os.path.join(self.artifacts_dir, "v3_champion", "v3_evaluation_summary.json")
            if os.path.exists(v3_p):
                try:
                    with open(v3_p, "r") as f:
                        summary = json.load(f)
                    return {c["city"]: c for c in summary.get("city_wise_test", []) if c.get("city")}
                except Exception:
                    pass
        p = os.path.join(self.artifacts_dir, "evaluation", "city_metrics.json")
        if os.path.exists(p):
            try:
                with open(p, "r") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _build_registry(self) -> None:
        use_xkdr = self.xkdr_daily_df is not None and not self.xkdr_daily_df.empty
        use_embedded_meta = (
            not use_xkdr
            and self.city_day_raw.empty
            and self.active_champion == "v3"
            and bool(self.embedded_snapshots or self.city_eval_map)
        )
        if use_xkdr:
            self.registry_source = "xkdr_parquet"
        elif not self.city_day_raw.empty:
            self.registry_source = "city_day_csv"
        elif use_embedded_meta:
            self.registry_source = "embedded_v3_metadata"
        else:
            self.registry_source = "none"
        cd = (self.xkdr_daily_df if use_xkdr else self.city_day_raw).dropna(subset=["AQI"]).copy()
        cd["Date"] = pd.to_datetime(cd["Date"])

        state_map: Dict[str, List[Dict[str, Any]]] = {}
        self.registry = {}

        for city in sorted(CITY_COORDS.keys()):
            meta = CITY_COORDS[city]
            st_rows = self.stations_df[self.stations_df["City"] == city]
            state_name = meta["state"]
            if not st_rows.empty and pd.notna(st_rows["State"].iloc[0]):
                state_name = str(st_rows["State"].iloc[0])

            if self.xkdr_stations_df is not None:
                xk_rows = self.xkdr_stations_df[(self.xkdr_stations_df["city_name"] == city) & (self.xkdr_stations_df["source"] == "cpcb_caaqm")]
                if not xk_rows.empty:
                    stations_list = [
                        {
                            "station_id": str(r["station_id"]),
                            "station_name": str(r["station_name"]),
                            "status": f"XKDR ({str(r['last_seen'])[:10]})",
                        }
                        for _, r in xk_rows.iterrows()
                    ]
                else:
                    stations_list = []
            else:
                stations_list = [
                    {
                        "station_id": str(r["StationId"]),
                        "station_name": str(r["StationName"]),
                        "status": str(r["Status"]) if pd.notna(r["Status"]) else "Recorded",
                    }
                    for _, r in st_rows.iterrows()
                ]

            c_hist = cd[cd["City"] == city]
            eval_stats = self.city_eval_map.get(city)
            emb_latest = (self.embedded_snapshots.get(city) or {}).get("latest") if use_embedded_meta else None
            if use_embedded_meta and (eval_stats or emb_latest):
                emb_hist = (emb_latest or {}).get("history") or []
                emb_dates = sorted(str(h.get("date"))[:10] for h in emb_hist if h.get("date"))
                snap_end = str((emb_latest or {}).get("date") or "")[:10] or (emb_dates[-1] if emb_dates else None)
                snap_start = emb_dates[0] if emb_dates else snap_end
                hist_range = [snap_start, snap_end] if snap_end else None
                tr_n = 0
                va_n = 0
                te_n = int((eval_stats or {}).get("test_samples") or 0)
                if te_n > 0:
                    coverage_status = "trained_city"
                    coverage_label = (
                        f"XKDR Verified Metadata ({te_n} 2025-26 test; snapshot thru {snap_end}; "
                        "full parquet archive excluded from lightweight release)"
                    )
                else:
                    coverage_status = "trained_historical_archive"
                    coverage_label = (
                        f"Embedded V3.8.1 snapshot metadata (ends {snap_end}; "
                        "full parquet archive excluded from lightweight release)"
                    )
                hist_avail = bool(emb_latest)
            elif c_hist.empty:
                tr_n = va_n = te_n = 0
                hist_range = None
                coverage_status = "unsupported"
                coverage_label = "Unsupported Candidate (No CPCB historical benchmark records yet)"
                hist_avail = False
            elif use_xkdr:
                tr_n = int((c_hist["Date"] <= "2023-12-23").sum())
                va_n = int(((c_hist["Date"] >= "2024-01-01") & (c_hist["Date"] <= "2024-12-23")).sum())
                te_n = int((c_hist["Date"] >= "2025-01-01").sum())
                hist_range = [str(c_hist["Date"].min().date()), str(c_hist["Date"].max().date())]
                if te_n == 0 and tr_n > 0:
                    coverage_status = "trained_historical_archive"
                    coverage_label = f"XKDR Trained ({tr_n} train / {va_n} val / 0 recent CPCB test; ends {hist_range[1]})"
                elif tr_n > 0:
                    coverage_status = "trained_city"
                    coverage_label = f"XKDR Verified ({tr_n} train / {va_n} val / {te_n} 2025-26 test)"
                else:
                    coverage_status = "generalization_validated"
                    coverage_label = f"Validated Generalization (0 train / {va_n} val / {te_n} test)"
                hist_avail = True
            else:
                tr_n = int((c_hist["Date"] <= "2018-12-30").sum())
                va_n = int(((c_hist["Date"] >= "2019-01-01") & (c_hist["Date"] <= "2019-09-29")).sum())
                te_n = int((c_hist["Date"] >= "2019-10-01").sum())
                hist_range = [str(c_hist["Date"].min().date()), str(c_hist["Date"].max().date())]

                if tr_n > 0:
                    coverage_status = "trained_city"
                    coverage_label = f"Trained City ({tr_n} train / {va_n} val / {te_n} test records)"
                elif va_n > 0:
                    coverage_status = "generalization_validated"
                    coverage_label = f"Validated Generalization (0 train / {va_n} val / {te_n} test records)"
                else:
                    coverage_status = "test_only_limited"
                    coverage_label = f"Limited Test-Only Generalization (0 train / 0 val / {te_n} test records)"
                hist_avail = True

            entry = {
                "state": state_name,
                "city": city,
                "lat": meta["lat"],
                "lon": meta["lon"],
                "station_count": len(stations_list),
                "stations": stations_list,
                "historical_data_available": hist_avail,
                "historical_date_range": hist_range,
                "metadata_only": bool(use_embedded_meta),
                "recent_data_source": "XKDR Ground CPCB + Domain-Calibrated Open-Meteo CAMS + Forecast",
                "train_samples": tr_n,
                "val_samples": va_n,
                "test_samples": te_n,
                "coverage_status": coverage_status,
                "coverage_label": coverage_label,
                "supported_for_prediction": coverage_status != "unsupported",
                "city_evaluation": eval_stats,
                "last_updated": hist_range[1] if hist_range else None,
            }
            self.registry[city] = entry
            state_map.setdefault(state_name, []).append(entry)

        self.states_hierarchy = [
            {
                "state": st,
                "cities": sorted(cities, key=lambda x: x["city"]),
            }
            for st, cities in sorted(state_map.items())
        ]

    def get_states(self) -> List[Dict[str, Any]]:
        return [
            {
                "state": s["state"],
                "city_count": len(s["cities"]),
                "supported_count": sum(1 for c in s["cities"] if c["supported_for_prediction"]),
            }
            for s in self.states_hierarchy
        ]

    def get_cities(self, state: Optional[str] = None) -> List[Dict[str, Any]]:
        if state:
            match = next((s for s in self.states_hierarchy if s["state"].lower() == state.strip().lower()), None)
            return match["cities"] if match else []
        return [self.registry[c] for c in sorted(self.registry.keys())]

    def get_location(self, city: str) -> Optional[Dict[str, Any]]:
        return self.registry.get(city)

    def get_locations_payload(self) -> Dict[str, Any]:
        return {
            "states": self.states_hierarchy,
            "registry": self.registry,
        }
