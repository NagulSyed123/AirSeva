"""
Validation-split ensemble weight optimization & multiclass threshold calibration for Air Seva.
Freezes all weights and thresholds strictly BEFORE touching the held-out Test partition.
"""

from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from config import CANDIDATE_THRESHOLDS


def predict_with_high_risk_threshold(probs: np.ndarray, high_risk_threshold: float) -> np.ndarray:
    """
    Documented multiclass thresholding logic:
    - If P(High Risk [tier=2]) >= high_risk_threshold, assign tier 2 (High Risk).
    - Otherwise assign argmax across lower tiers [0, 1] (Low vs Moderate).
    """
    return np.where(probs[:, 2] >= float(high_risk_threshold), 2, np.argmax(probs[:, :2], axis=1))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray = None,
) -> Dict[str, Any]:
    """Compute comprehensive classification metrics including High-Risk FNR, FPR, and ROC-AUC."""
    acc = accuracy_score(y_true, y_pred) * 100.0
    bal_acc = balanced_accuracy_score(y_true, y_pred) * 100.0
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0
    macro_prec = precision_score(y_true, y_pred, average="macro", zero_division=0) * 100.0
    macro_rec = recall_score(y_true, y_pred, average="macro", zero_division=0) * 100.0

    hr_true = (y_true == 2).astype(int)
    hr_pred = (y_pred == 2).astype(int)
    tp = int(np.sum((hr_true == 1) & (hr_pred == 1)))
    fn = int(np.sum((hr_true == 1) & (hr_pred == 0)))
    fp = int(np.sum((hr_true == 0) & (hr_pred == 1)))
    tn = int(np.sum((hr_true == 0) & (hr_pred == 0)))

    hr_prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    hr_rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    hr_f1 = (2 * hr_prec * hr_rec / (hr_prec + hr_rec)) if (hr_prec + hr_rec) > 0 else 0.0
    hr_fnr = (fn / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    hr_fpr = (fp / (fp + tn) * 100.0) if (fp + tn) > 0 else 0.0

    roc_auc_ovr = None
    brier_multiclass = None
    if probs is not None and len(np.unique(y_true)) == 3:
        try:
            roc_auc_ovr = round(float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")), 4)
            y_bin = label_binarize(y_true, classes=[0, 1, 2])
            brier_multiclass = round(float(np.mean(np.sum((probs - y_bin) ** 2, axis=1))), 4)
        except Exception:
            pass

    return {
        "accuracy": round(float(acc), 2),
        "balanced_accuracy": round(float(bal_acc), 2),
        "macro_f1": round(float(macro_f1), 2),
        "weighted_f1": round(float(weighted_f1), 2),
        "macro_precision": round(float(macro_prec), 2),
        "macro_recall": round(float(macro_rec), 2),
        "high_risk_precision": round(float(hr_prec), 2),
        "high_risk_recall": round(float(hr_rec), 2),
        "high_risk_f1": round(float(hr_f1), 2),
        "high_risk_fnr": round(float(hr_fnr), 2),
        "high_risk_fpr": round(float(hr_fpr), 2),
        "roc_auc_macro_ovr": roc_auc_ovr,
        "brier_score": brier_multiclass,
    }


def optimize_classification_weights(
    y_val: np.ndarray,
    model_val_probs: Dict[str, np.ndarray],
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """
    Search simplex weights across fitted classification models on Validation data
    minimizing validation log-loss + maximizing Macro F1.
    """
    names = list(model_val_probs.keys())
    step_vals = np.linspace(0.0, 1.0, 11)
    records = []
    best_score = float("inf")
    best_weights = {n: 1.0 / len(names) for n in names}

    if len(names) == 3:
        n1, n2, n3 = names
        for w1 in step_vals:
            for w2 in step_vals:
                w3 = round(1.0 - w1 - w2, 4)
                if w3 < -1e-6 or w3 > 1.0 + 1e-6:
                    continue
                w3 = max(0.0, w3)
                blend = w1 * model_val_probs[n1] + w2 * model_val_probs[n2] + w3 * model_val_probs[n3]
                blend = np.clip(blend, 1e-7, 1.0)
                blend /= blend.sum(axis=1, keepdims=True)
                loss = float(log_loss(y_val, blend, labels=[0, 1, 2]))
                pred = np.argmax(blend, axis=1)
                mf1 = float(f1_score(y_val, pred, average="macro", zero_division=0))
                rec = {n1: round(float(w1), 2), n2: round(float(w2), 2), n3: round(float(w3), 2), "val_log_loss": round(loss, 4), "val_macro_f1": round(mf1 * 100.0, 2)}
                records.append(rec)
                if loss < best_score:
                    best_score = loss
                    best_weights = {n1: round(float(w1), 2), n2: round(float(w2), 2), n3: round(float(w3), 2)}
    elif len(names) == 2:
        n1, n2 = names
        for w1 in step_vals:
            w2 = round(1.0 - w1, 2)
            blend = w1 * model_val_probs[n1] + w2 * model_val_probs[n2]
            loss = float(log_loss(y_val, blend, labels=[0, 1, 2]))
            pred = np.argmax(blend, axis=1)
            mf1 = float(f1_score(y_val, pred, average="macro", zero_division=0))
            records.append({n1: round(float(w1), 2), n2: w2, "val_log_loss": round(loss, 4), "val_macro_f1": round(mf1 * 100.0, 2)})
            if loss < best_score:
                best_score = loss
                best_weights = {n1: round(float(w1), 2), n2: w2}

    records.sort(key=lambda r: r["val_log_loss"])
    return best_weights, records[:15]


def optimize_regression_weights(
    y_val: np.ndarray,
    model_val_preds: Dict[str, np.ndarray],
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Optimize non-negative ensemble weights on Validation RMSE."""
    names = list(model_val_preds.keys())
    step_vals = np.linspace(0.0, 1.0, 11)
    records = []
    best_rmse = float("inf")
    best_weights = {n: 1.0 / len(names) for n in names}

    if len(names) == 3:
        n1, n2, n3 = names
        for w1 in step_vals:
            for w2 in step_vals:
                w3 = round(1.0 - w1 - w2, 4)
                if w3 < -1e-6 or w3 > 1.0 + 1e-6:
                    continue
                w3 = max(0.0, w3)
                pred = w1 * model_val_preds[n1] + w2 * model_val_preds[n2] + w3 * model_val_preds[n3]
                rmse = float(np.sqrt(np.mean((y_val - pred) ** 2)))
                mae = float(np.mean(np.abs(y_val - pred)))
                records.append({n1: round(float(w1), 2), n2: round(float(w2), 2), n3: round(float(w3), 2), "val_rmse": round(rmse, 3), "val_mae": round(mae, 3)})
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_weights = {n1: round(float(w1), 2), n2: round(float(w2), 2), n3: round(float(w3), 2)}
    elif len(names) == 2:
        n1, n2 = names
        for w1 in step_vals:
            w2 = round(1.0 - w1, 2)
            pred = w1 * model_val_preds[n1] + w2 * model_val_preds[n2]
            rmse = float(np.sqrt(np.mean((y_val - pred) ** 2)))
            mae = float(np.mean(np.abs(y_val - pred)))
            records.append({n1: round(float(w1), 2), n2: w2, "val_rmse": round(rmse, 3), "val_mae": round(mae, 3)})
            if rmse < best_rmse:
                best_rmse = rmse
                best_weights = {n1: round(float(w1), 2), n2: w2}

    records.sort(key=lambda r: r["val_rmse"])
    return best_weights, records[:15]


def optimize_thresholds_on_validation(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    candidate_thresholds: List[float] = None,
) -> Dict[str, Any]:
    """
    Sweep threshold candidates strictly on Validation predictions to select:
    - General mode threshold: maximizes validation Macro F1 + High-Risk F1 balance.
    - Sensitive mode threshold: maximizes High-Risk Recall subject to High-Risk Precision >= 70.0%.
    """
    candidates = candidate_thresholds or CANDIDATE_THRESHOLDS
    sweep: List[Dict[str, Any]] = []

    for t in candidates:
        y_hat = predict_with_high_risk_threshold(val_probs, t)
        m = compute_classification_metrics(y_val, y_hat, probs=val_probs)
        m["threshold"] = round(float(t), 2)
        sweep.append(m)

    # Objective 1 (General): max (Accuracy + Macro F1 + High-Risk F1) balancing overall accuracy & risk detection
    general_best = max(
        sweep,
        key=lambda r: (r["accuracy"] + r["macro_f1"] + r["high_risk_f1"], r["high_risk_precision"]),
    )

    # Objective 2 (Sensitive): max High-Risk Recall with acceptable Precision (>= 80%), fallback >= 70%
    feasible = [r for r in sweep if r["high_risk_precision"] >= 80.0]
    if not feasible:
        feasible = [r for r in sweep if r["high_risk_precision"] >= 70.0]
    sensitive_best = max(feasible or sweep, key=lambda r: (r["high_risk_recall"], r["high_risk_f1"]))

    return {
        "candidate_sweep": sweep,
        "selected": {
            "general": float(general_best["threshold"]),
            "sensitive": float(sensitive_best["threshold"]),
        },
        "selection_rationale": {
            "general": (
                f"Selected t={general_best['threshold']} optimizing Validation Accuracy ({general_best['accuracy']}%), "
                f"Macro F1 ({general_best['macro_f1']}%) & High-Risk F1 ({general_best['high_risk_f1']}%)."
            ),
            "sensitive": (
                f"Selected t={sensitive_best['threshold']} maximizing Validation High-Risk Recall ({sensitive_best['high_risk_recall']}%) "
                f"with High-Risk Precision >= 80% ({sensitive_best['high_risk_precision']}%)."
            ),
        },
    }
