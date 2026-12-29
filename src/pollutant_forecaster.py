"""
Validation-selected independent pollutant-specific next-day forecasters for Air Seva
(PM2.5, PM10, NO2, SO2, CO, O3) & dominant pollutant identification evaluation.

Selects candidate forecasting strategies (HistGB, CatBoost, Blend, vs Persistence)
strictly on Validation data, and evaluates frozen winners on untouched Test holdout.
"""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, r2_score

from config import CORE_DAILY_POLLUTANTS
from src.preprocessing import calc_cpcb_sub_index, compute_cpcb_indian_aqi


def _predict_candidate_pollutant(spec: Any, X_df: pd.DataFrame, pol: str) -> np.ndarray:
    """Predict next-day pollutant array uniformly for Persistence, single ML model, or Blend."""
    if isinstance(spec, dict):
        strat = spec.get("strategy", "persistence")
        if strat == "persistence":
            return np.clip(X_df[pol].astype(float).values, 0.0, None)
        if strat == "blend_hgb_cb":
            p = 0.5 * spec["hgb"].predict(X_df) + 0.5 * spec["catboost"].predict(X_df)
            return np.clip(p, 0.0, None)
        return np.clip(spec["model"].predict(X_df), 0.0, None)
    return np.clip(spec.predict(X_df), 0.0, None)


def train_pollutant_forecasters(
    sup_df: pd.DataFrame,
    X_full: pd.DataFrame,
    train_mask: pd.Series,
    val_opt_mask: pd.Series,
    test_mask: pd.Series,
) -> Dict[str, Any]:
    """
    Train candidate regressors on Train, select winner against Persistence strictly on Validation (`val_opt_mask`),
    and evaluate the frozen selection cleanly on untouched Test (`test_mask`).
    """
    models: Dict[str, Any] = {}
    metrics_by_pollutant: Dict[str, Dict[str, Any]] = {}
    selection_audit: Dict[str, List[Dict[str, Any]]] = {}

    for pol in CORE_DAILY_POLLUTANTS:
        col_target = f"Tomorrow_{pol.replace('.', '')}"
        if col_target not in sup_df.columns:
            continue

        tr_valid = train_mask & sup_df[col_target].notna() & sup_df[pol].notna()
        va_valid = val_opt_mask & sup_df[col_target].notna() & sup_df[pol].notna()
        te_valid = test_mask & sup_df[col_target].notna() & sup_df[pol].notna()
        if tr_valid.sum() < 200 or va_valid.sum() < 50 or te_valid.sum() < 50:
            continue

        y_tr = sup_df.loc[tr_valid, col_target].astype(float).values
        y_va = sup_df.loc[va_valid, col_target].astype(float).values
        y_te = sup_df.loc[te_valid, col_target].astype(float).values

        hgb = HistGradientBoostingRegressor(
            max_iter=200, max_depth=5, learning_rate=0.05, l2_regularization=1.0, random_state=42
        )
        cb = CatBoostRegressor(
            iterations=250, depth=5, learning_rate=0.05, random_seed=42, verbose=0, allow_writing_files=False
        )
        hgb.fit(X_full.loc[tr_valid], y_tr)
        cb.fit(X_full.loc[tr_valid], y_tr)

        candidates = {
            "persistence": {"strategy": "persistence", "pollutant": pol},
            "hgb": {"strategy": "hgb", "model": hgb, "pollutant": pol},
            "catboost": {"strategy": "catboost", "model": cb, "pollutant": pol},
            "blend_hgb_cb": {"strategy": "blend_hgb_cb", "hgb": hgb, "catboost": cb, "pollutant": pol},
        }

        val_rows = []
        best_key = "persistence"
        best_val_rmse = float("inf")
        X_va_sub = X_full.loc[va_valid]
        for key, spec in candidates.items():
            pv = _predict_candidate_pollutant(spec, X_va_sub, pol)
            v_rmse = float(np.sqrt(mean_squared_error(y_va, pv)))
            v_mae = float(mean_absolute_error(y_va, pv))
            val_rows.append({"candidate": key, "val_rmse": round(v_rmse, 3), "val_mae": round(v_mae, 3)})
            if v_rmse < best_val_rmse:
                best_val_rmse = v_rmse
                best_key = key

        selection_audit[pol] = sorted(val_rows, key=lambda r: r["val_rmse"])
        selected_spec = candidates[best_key]
        models[pol] = selected_spec

        # Untouched Test Holdout Evaluation of frozen selected model vs Persistence
        X_te_sub = X_full.loc[te_valid]
        pred_te = _predict_candidate_pollutant(selected_spec, X_te_sub, pol)
        persist_te = sup_df.loc[te_valid, pol].astype(float).values

        mae = float(mean_absolute_error(y_te, pred_te))
        rmse = float(np.sqrt(mean_squared_error(y_te, pred_te)))
        p_rmse = float(np.sqrt(mean_squared_error(y_te, persist_te)))
        r2 = float(r2_score(y_te, pred_te))
        skill = ((p_rmse - rmse) / p_rmse * 100.0) if p_rmse > 0 else 0.0
        val_persist_rmse = next(r["val_rmse"] for r in val_rows if r["candidate"] == "persistence")

        metrics_by_pollutant[pol] = {
            "selected_strategy": best_key,
            "train_samples": int(tr_valid.sum()),
            "val_samples": int(va_valid.sum()),
            "test_samples": int(te_valid.sum()),
            "val_rmse_selected": round(best_val_rmse, 3),
            "val_rmse_persistence": round(val_persist_rmse, 3),
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "persistence_rmse": round(p_rmse, 2),
            "r2": round(r2, 4),
            "skill_vs_persistence_pct": round(skill, 2),
            "unit": "mg/m3" if pol == "CO" else "ug/m3",
            "validation_candidates": selection_audit[pol],
        }

    return {"models": models, "metrics": metrics_by_pollutant}


def predict_tomorrow_pollutants(
    pollutant_bundle: Dict[str, Any],
    X_row: pd.DataFrame,
) -> Dict[str, Any]:
    """Predict tomorrow's pollutant concentrations using validation-selected strategies & rank CPCB sub-indices."""
    models = pollutant_bundle.get("models", {})
    predicted_conc: Dict[str, float] = {}
    predicted_sub_indices: Dict[str, float] = {}
    strategies_used: Dict[str, str] = {}

    for pol, spec in models.items():
        val = float(_predict_candidate_pollutant(spec, X_row, pol)[0])
        predicted_conc[pol] = round(val, 3 if pol == "CO" else 1)
        strategies_used[pol] = spec.get("strategy", "ml") if isinstance(spec, dict) else "ml"
        si = calc_cpcb_sub_index(pol, val)
        if si is not None:
            predicted_sub_indices[pol] = round(float(si), 1)

    dominant = max(predicted_sub_indices, key=lambda k: predicted_sub_indices[k]) if predicted_sub_indices else None
    return {
        "concentrations": predicted_conc,
        "sub_indices": predicted_sub_indices,
        "strategies_used": strategies_used,
        "predicted_dominant_pollutant": dominant,
        "basis": "Validation-selected tomorrow pollutant models ranked under CPCB NAQI sub-indices",
    }


def evaluate_dominant_pollutant_accuracy(
    pollutant_bundle: Dict[str, Any],
    df_eval: pd.DataFrame,
    X_eval: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Evaluate how accurately predicted sub-indices identify Tomorrow's true dominant CPCB pollutant
    compared against a Persistence Dominant Pollutant baseline.
    Evaluated strictly on rows where Tomorrow satisfies CPCB minimum rules (>=3 pollutants incl. PM2.5 or PM10).
    """
    models = pollutant_bundle.get("models", {})
    pred_matrix: Dict[str, np.ndarray] = {}
    for pol, spec in models.items():
        pred_matrix[pol] = _predict_candidate_pollutant(spec, X_eval, pol)

    y_true_dom: List[str] = []
    y_pred_dom: List[str] = []
    y_pers_dom: List[str] = []
    top2_hits = 0

    for pos in range(len(df_eval)):
        row = df_eval.iloc[pos]
        tom_vals = {
            pol: (None if pd.isna(row.get(f"Tomorrow_{pol.replace('.', '')}")) else float(row[f"Tomorrow_{pol.replace('.', '')}"]))
            for pol in CORE_DAILY_POLLUTANTS
        }
        actual_cpcb = compute_cpcb_indian_aqi(tom_vals, enforce_minimum_rule=True)
        if not actual_cpcb["meets_cpcb_minimum"] or not actual_cpcb["dominant_pollutant"]:
            continue

        today_vals = {
            pol: (None if pd.isna(row.get(pol)) else float(row[pol]))
            for pol in CORE_DAILY_POLLUTANTS
        }
        pers_cpcb = compute_cpcb_indian_aqi(today_vals, enforce_minimum_rule=True)
        if not pers_cpcb["dominant_pollutant"]:
            continue

        # Build predicted CPCB sub-indices only over pollutants also present on target day for fair comparison
        pred_subs = {}
        for pol in pred_matrix:
            if tom_vals.get(pol) is not None:
                si = calc_cpcb_sub_index(pol, float(pred_matrix[pol][pos]))
                if si is not None:
                    pred_subs[pol] = si
        if not pred_subs:
            continue

        ranked = sorted(pred_subs.keys(), key=lambda k: pred_subs[k], reverse=True)
        pred_dom = ranked[0]
        act_dom = actual_cpcb["dominant_pollutant"]

        y_true_dom.append(act_dom)
        y_pred_dom.append(pred_dom)
        y_pers_dom.append(pers_cpcb["dominant_pollutant"])
        if act_dom in ranked[:2]:
            top2_hits += 1

    if not y_true_dom:
        return {"evaluated_samples": 0}

    n = len(y_true_dom)
    top1_acc = float(np.mean([a == b for a, b in zip(y_true_dom, y_pred_dom)]) * 100.0)
    pers_acc = float(np.mean([a == b for a, b in zip(y_true_dom, y_pers_dom)]) * 100.0)
    top2_acc = (top2_hits / n) * 100.0
    macro_f1 = float(f1_score(y_true_dom, y_pred_dom, average="macro", zero_division=0) * 100.0)

    labels = [p for p in CORE_DAILY_POLLUTANTS if p in set(y_true_dom) or p in set(y_pred_dom)]
    per_pol = []
    y_t_arr = np.array(y_true_dom)
    y_p_arr = np.array(y_pred_dom)
    for pol in labels:
        tp = int(np.sum((y_t_arr == pol) & (y_p_arr == pol)))
        fp = int(np.sum((y_t_arr != pol) & (y_p_arr == pol)))
        fn = int(np.sum((y_t_arr == pol) & (y_p_arr != pol)))
        sup = int(np.sum(y_t_arr == pol))
        prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        per_pol.append({
            "pollutant": pol,
            "support": sup,
            "precision_pct": round(prec, 2),
            "recall_pct": round(rec, 2),
        })

    cm = confusion_matrix(y_true_dom, y_pred_dom, labels=labels).tolist()
    return {
        "evaluated_samples": n,
        "top1_accuracy_pct": round(top1_acc, 2),
        "top2_hit_rate_pct": round(top2_acc, 2),
        "persistence_top1_accuracy_pct": round(pers_acc, 2),
        "macro_f1_pct": round(macro_f1, 2),
        "labels": labels,
        "confusion_matrix": cm,
        "per_pollutant": per_pol,
        "note": "Computed using daily city_day pollutant averages; actual 8h peak CO/O3 sub-indices can differ from 24h daily mean CO/O3.",
    }
