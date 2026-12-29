"""
Genuine SHAP (TreeExplainer) global and local model attributions for Air Seva.

Uses exact Shapley linearity across active deployed ensemble members (`sum(w_k * shap_k)`
for all members with weight `w_k > 0`) rather than explaining a zero-weight proxy model.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shap

from config import WEATHER_FEATURE_COLS


def _active_weighted_members(
    models: Any,
    weights: Optional[Dict[str, float]] = None,
) -> List[Tuple[str, Any, float]]:
    """Return normalized `(name, estimator, weight)` tuples strictly for active ensemble components (`weight > 0`)."""
    if not isinstance(models, dict):
        return [("model", models, 1.0)]

    w_map = weights or {k: 1.0 / len(models) for k in models}
    active = [
        (str(name), models[name], float(w_map.get(name, 0.0)))
        for name in models
        if float(w_map.get(name, 0.0)) > 0.0
    ]
    total_w = sum(w for _, _, w in active)
    if total_w <= 0.0:
        raise ValueError("Ensemble has no positive-weight components to explain.")
    return [(n, m, w / total_w) for n, m, w in active]


def _extract_regression_shap(model: Any, X: pd.DataFrame) -> Tuple[np.ndarray, float]:
    """Compute regression TreeSHAP values and scalar expected baseline."""
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[0]
    arr = np.asarray(sv, dtype=float)
    exp_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    return arr, exp_val


def compute_ensemble_global_shap(
    models: Any,
    weights: Optional[Dict[str, float]],
    X_sample: pd.DataFrame,
    max_samples: int = 400,
) -> Dict[str, Any]:
    """
    Compute exact global SHAP importances (`mean(|sum_k w_k * phi_k|)`) on the deployed regression ensemble.
    Verifies Shapley additivity directly against the ensemble prediction on `X_sample`.
    """
    sample = X_sample.sample(n=min(max_samples, len(X_sample)), random_state=42)
    members = _active_weighted_members(models, weights)

    ens_shap = np.zeros((len(sample), sample.shape[1]), dtype=float)
    ens_expected = 0.0
    ens_pred = np.zeros(len(sample), dtype=float)
    component_desc = []

    for name, model, w in members:
        sv, ev = _extract_regression_shap(model, sample)
        ens_shap += w * sv
        ens_expected += w * ev
        ens_pred += w * np.asarray(model.predict(sample), dtype=float).reshape(-1)
        component_desc.append(f"{name}:{round(w, 2)}")

    additivity_err = float(np.max(np.abs((ens_shap.sum(axis=1) + ens_expected) - ens_pred)))
    mean_abs = np.mean(np.abs(ens_shap), axis=0)
    total = float(np.sum(mean_abs)) or 1.0
    series = pd.Series(mean_abs, index=sample.columns).sort_values(ascending=False)

    top20 = [
        {
            "feature": str(feat),
            "mean_abs_shap": round(float(val), 4),
            "share_pct": round(float(val / total) * 100.0, 2),
            "modality": (
                "meteorology"
                if feat in WEATHER_FEATURE_COLS
                else ("location" if str(feat).startswith("city_") else "pollutant_or_lag")
            ),
        }
        for feat, val in series.head(20).items()
    ]

    return {
        "ensemble_components": ", ".join(component_desc),
        "active_weights": {n: round(w, 4) for n, _, w in members},
        "base_expected_aqi": round(ens_expected, 2),
        "max_additivity_error_aqi": round(additivity_err, 6),
        "samples_explained": int(len(sample)),
        "top20": top20,
    }


def compute_classifier_high_risk_shap(
    cls_models: Dict[str, Any],
    weights: Dict[str, float],
    X_sample: pd.DataFrame,
    max_samples: int = 300,
) -> Dict[str, Any]:
    """
    Compute global TreeSHAP importances for High-Risk tier (class=2) across compatible deployed classifier members.
    Transparently reports the exact fraction of ensemble weight covered by TreeExplainer.
    """
    sample = X_sample.sample(n=min(max_samples, len(X_sample)), random_state=42)
    members = _active_weighted_members(cls_models, weights)

    covered_members = []
    excluded_members = []
    agg_shap = np.zeros((len(sample), sample.shape[1]), dtype=float)
    covered_weight = 0.0

    for name, model, w in members:
        try:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(sample)
            if isinstance(sv, list):
                sv_hr = np.asarray(sv[2], dtype=float)
            elif getattr(sv, "ndim", 2) == 3:
                sv_hr = np.asarray(sv[:, :, 2], dtype=float)
            else:
                sv_hr = np.asarray(sv, dtype=float)
            agg_shap += w * sv_hr
            covered_weight += w
            covered_members.append(f"{name}:{round(w, 2)}")
        except Exception as exc:
            excluded_members.append({"model": name, "weight": round(w, 2), "reason": str(exc).splitlines()[0][:80]})

    if covered_weight > 0:
        agg_shap /= covered_weight

    mean_abs = np.mean(np.abs(agg_shap), axis=0)
    total = float(np.sum(mean_abs)) or 1.0
    series = pd.Series(mean_abs, index=sample.columns).sort_values(ascending=False)

    return {
        "target_class": "High-Risk Tier (>=301 AQI)",
        "covered_tree_weight_pct": round(covered_weight * 100.0, 1),
        "covered_components": ", ".join(covered_members),
        "excluded_non_tree_components": excluded_members,
        "top15": [
            {
                "feature": str(feat),
                "mean_abs_shap": round(float(val), 4),
                "share_pct": round(float(val / total) * 100.0, 2),
                "modality": (
                    "meteorology"
                    if feat in WEATHER_FEATURE_COLS
                    else ("location" if str(feat).startswith("city_") else "pollutant_or_lag")
                ),
            }
            for feat, val in series.head(15).items()
        ],
    }


def explain_single_prediction_shap(
    models: Any,
    X_row: pd.DataFrame,
    weights: Optional[Dict[str, float]] = None,
    top_k: int = 6,
) -> Dict[str, Any]:
    """
    Compute exact local TreeSHAP contributions for tomorrow's predicted AQI directly from the deployed weighted ensemble.
    """
    members = _active_weighted_members(models, weights)
    row_shap = np.zeros(X_row.shape[1], dtype=float)
    expected_val = 0.0
    ensemble_raw_pred = 0.0
    active_labels = []

    for name, model, w in members:
        sv, ev = _extract_regression_shap(model, X_row)
        row_shap += w * sv.reshape(-1)
        expected_val += w * ev
        ensemble_raw_pred += w * float(np.asarray(model.predict(X_row)).reshape(-1)[0])
        active_labels.append(f"{round(w * 100):.0f}% {name}")

    additivity_error = abs((float(row_shap.sum()) + expected_val) - ensemble_raw_pred)

    items = []
    for col, sv in zip(X_row.columns, row_shap):
        if str(col).startswith("city_") and float(X_row.iloc[0][col]) == 0.0:
            continue
        items.append({
            "feature": str(col),
            "feature_value": round(float(X_row.iloc[0][col]), 3),
            "shap_contribution_aqi": round(float(sv), 2),
            "direction": "increases_aqi" if sv > 0 else "decreases_aqi",
            "modality": (
                "meteorology"
                if col in WEATHER_FEATURE_COLS
                else ("location" if str(col).startswith("city_") else "pollutant_or_lag")
            ),
        })

    items.sort(key=lambda x: abs(x["shap_contribution_aqi"]), reverse=True)
    top_drivers = items[:top_k]

    summary_parts = []
    for d in top_drivers[:3]:
        sign = "+" if d["shap_contribution_aqi"] >= 0 else ""
        summary_parts.append(f"{d['feature']} ({d['feature_value']}): {sign}{d['shap_contribution_aqi']} AQI pts")

    return {
        "method": f"Deployed Ensemble SHAP ({' + '.join(active_labels)})",
        "base_expected_aqi": round(expected_val, 1),
        "raw_ensemble_aqi": round(ensemble_raw_pred, 1),
        "additivity_error_aqi": round(additivity_error, 5),
        "top_contributions": top_drivers,
        "natural_language_summary": (
            f"Deployed ensemble ({' + '.join(active_labels)}, baseline E[AQI]={expected_val:.1f}, "
            f"additivity Δ={additivity_error:.4f}) key statistical drivers: "
            + "; ".join(summary_parts)
            + ". (Statistical TreeSHAP attributions reflect model dependence, not causal toxicity.)"
        ),
    }
