"""
Split-conformal prediction intervals calibrated strictly on Validation residuals
and evaluated honestly on held-out Test observations across regimes & seasons.
"""

from typing import Any, Dict

import numpy as np
import pandas as pd


class SplitConformalIntervalCalibrator:
    """
    Locally-weighted split-conformal predictor calibrated from Validation residuals.
    Normalizes residuals by predicted AQI magnitude (heteroscedastic air quality spread:
    higher pollution exhibits wider absolute variance) so intervals widen realistically in smog peaks
    and narrow cleanly on cleaner days while preserving valid coverage guarantees.
    """

    def __init__(self, alpha_80: float = 0.20, alpha_90: float = 0.10):
        self.alpha_80 = alpha_80
        self.alpha_90 = alpha_90
        self.q80_norm: float = 0.0
        self.q90_norm: float = 0.0
        self.q80_abs: float = 0.0
        self.q90_abs: float = 0.0
        self.scale_floor: float = 35.0
        self.cal_samples: int = 0

    @staticmethod
    def _scale(preds: np.ndarray, floor: float = 35.0) -> np.ndarray:
        return np.maximum(floor, 0.35 * np.maximum(0.0, preds) + floor * 0.6)

    @staticmethod
    def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
        n = len(scores)
        q_level = min(1.0, ((1.0 - alpha) * (n + 1)) / max(1, n))
        return float(np.quantile(scores, q_level, method="higher"))

    def fit(self, y_val: np.ndarray, pred_val: np.ndarray) -> "SplitConformalIntervalCalibrator":
        res_abs = np.abs(y_val - pred_val)
        scales = self._scale(pred_val, self.scale_floor)
        norm_scores = res_abs / scales

        self.cal_samples = int(len(y_val))
        self.q80_norm = self._finite_sample_quantile(norm_scores, self.alpha_80)
        self.q90_norm = self._finite_sample_quantile(norm_scores, self.alpha_90)
        self.q80_abs = self._finite_sample_quantile(res_abs, self.alpha_80)
        self.q90_abs = self._finite_sample_quantile(res_abs, self.alpha_90)
        return self

    def predict_interval(self, pred_val: np.ndarray, confidence: str = "80") -> Dict[str, np.ndarray]:
        q = self.q90_norm if str(confidence) == "90" else self.q80_norm
        half_w = q * self._scale(pred_val, self.scale_floor)
        low = np.clip(pred_val - half_w, 0.0, 500.0)
        high = np.clip(pred_val + half_w, 0.0, 500.0)
        return {"low": low, "high": high, "half_width": half_w}

    def evaluate(
        self,
        y_test: np.ndarray,
        pred_test: np.ndarray,
        cities: pd.Series,
        dates: pd.Series,
    ) -> Dict[str, Any]:
        """Evaluate empirical test coverage, average width, city-wise & high-pollution coverage."""
        res: Dict[str, Any] = {
            "calibration_samples": self.cal_samples,
            "method": "Split-Conformal Locally-Weighted Prediction Intervals (Validation-Calibrated)",
        }
        for label in ("80", "90"):
            iv = self.predict_interval(pred_test, confidence=label)
            covered = (y_test >= iv["low"]) & (y_test <= iv["high"])
            widths = iv["high"] - iv["low"]

            df_eval = pd.DataFrame({
                "city": cities.values,
                "month": pd.to_datetime(dates).dt.month.values,
                "y": y_test,
                "covered": covered,
                "width": widths,
            })

            high_poll = df_eval[df_eval["y"] > 200.0]
            winter = df_eval[df_eval["month"].isin([11, 12, 1, 2])]
            monsoon = df_eval[df_eval["month"].isin([6, 7, 8, 9])]

            res[f"nominal_{label}"] = {
                "target_coverage_pct": float(label),
                "empirical_test_coverage_pct": round(float(covered.mean() * 100.0), 2),
                "average_width_aqi": round(float(widths.mean()), 2),
                "high_pollution_coverage_pct": (
                    round(float(high_poll["covered"].mean() * 100.0), 2) if len(high_poll) else None
                ),
                "high_pollution_samples": int(len(high_poll)),
                "winter_coverage_pct": (
                    round(float(winter["covered"].mean() * 100.0), 2) if len(winter) else None
                ),
                "monsoon_coverage_pct": (
                    round(float(monsoon["covered"].mean() * 100.0), 2) if len(monsoon) else None
                ),
                "city_coverage": {
                    str(c): round(float(g["covered"].mean() * 100.0), 1)
                    for c, g in df_eval.groupby("city")
                },
            }
        return res
