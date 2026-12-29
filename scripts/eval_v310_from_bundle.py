"""
AirSeva V3.10 — Fast Saved-Bundle Multi-Objective Calibration, Pareto & Holdout Evaluation.

ZERO retraining: reuses frozen `v38_2300_bundle.joblib`, `v39_2300_bundle.joblib`,
`v39_rt_hybrid_bundle.joblib`, `v39_rt_cpcb_only_bundle.joblib`, `v38_ops_live_bundle.joblib`,
and the newly saved `v310_2300_recall_bundle.joblib`.
Zero morning/intraday edits, zero SMOTE/synthetic data, zero test-set optimization.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import FIGURES_DIR  # noqa: E402
from scripts.run_v310_recall_optimization import (  # noqa: E402
    BUNDLE_V310,
    OUT_DIR,
    V310_DUST_FIRE_COLS,
    V310_NOC_COLS,
    _assert_v310_clean,
    _eval_full,
    _extract_v310_signals,
    _find_best_threshold_pareto,
)
from scripts.run_v33_final_verification import block_bootstrap_paired  # noqa: E402
from scripts.run_v38_experiments import (  # noqa: E402
    _prepare_v38_strict22_frame,
    _recall_at_matched_precision,
)
from scripts.run_v39_experiments import V39_24H22_NEW_COLS, _extract_v39_2300_signals  # noqa: E402
from src.uncertainty import SplitConformalIntervalCalibrator  # noqa: E402
from src.v310_nocturnal_features import (  # noqa: E402
    V310_NOCTURNAL_CACHE,
    V310_U12B_NOCTURNAL_CACHE,
    enrich_with_v310_features,
)
from src.v32_spatial_station_pipeline import AIR_BASIN_MAP  # noqa: E402
from src.v38_operational_model import _build_ops_frame, _predict_ops_bundle  # noqa: E402
from src.v39_rt_hybrid_model import _extract_rt_signals, build_rt_snapshot_feature_frame  # noqa: E402
from src.v39_strict22_features import (  # noqa: E402
    V39_24H22_CACHE,
    V39_U12B_24H22_CACHE,
    enrich_with_v39_strict22_features,
)
from src.v3_cls_features import season_from_month  # noqa: E402
from src.v3_train_pipeline import regression_metrics  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")


def _fit_and_apply_modes(
    pm_vo: np.ndarray,
    y_vo_h: np.ndarray,
    cities_vo: pd.Series,
    sig_names: List[str],
    b38: Dict[str, Any],
) -> Dict[str, Any]:
    """Fit ALL calibrators, simplex weights, focal/spike specialist blend, meta-LR & basin shifts strictly on Val-Opt 2024."""
    n_sig = pm_vo.shape[1]
    platt_cals = [
        LogisticRegression(C=4.0).fit(logit(np.clip(pm_vo[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1), y_vo_h)
        for j in range(n_sig)
    ]

    def _platt(pm: np.ndarray) -> np.ndarray:
        return np.column_stack([
            platt_cals[j].predict_proba(logit(np.clip(pm[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1))[:, 1]
            for j in range(n_sig)
        ])

    pcal_vo = _platt(pm_vo)

    # 1. Reused V3.8.1 weighted simplex
    w_b38 = np.zeros(n_sig, dtype=float)
    w_b38[:9] = np.asarray(b38["hybrid_weights"], dtype=float)

    # 2. Pure Recall-Specialist Balanced Blend (uniform over diverse top physical + ML recall specialists)
    recall_spec_names = [
        "b38_cb_clean", "b38_hgb_clean", "b38_p_aqi_exc", "b38_p_pm25_exc",
        "v310_cb_cost", "v310_hgb_focal", "v310_cb_regime", "v310_cb_spike_dust",
        "v310_ord_280", "v310_regional",
    ]
    w_rec_spec = np.zeros(n_sig, dtype=float)
    for nm in recall_spec_names:
        w_rec_spec[sig_names.index(nm)] = 1.0 / len(recall_spec_names)

    # 3. Simplex blend maximizing PR-AUC + Recall@P>=85.2% strictly on Val-Opt
    rng = np.random.default_rng(310)
    # Center Dirichlet slightly around recall-specialist blend + V3.8.1 anchor
    alpha_p = np.full(n_sig, 0.25, dtype=float)
    for idx_k in range(n_sig):
        if sig_names[idx_k] in recall_spec_names:
            alpha_p[idx_k] = 1.5
    alpha_p[sig_names.index("b38_p_aqi_exc")] = 1.5
    alpha_p[sig_names.index("v310_p_rexc")] = 1.3
    alpha_p[sig_names.index("v310_cb_spike_dust")] = 1.7
    alpha_p[sig_names.index("v310_hgb_focal")] = 1.6
    alpha_p[sig_names.index("v310_cb_regime")] = 1.4
    anchor_w = alpha_p / alpha_p.sum()
    cands = [w_b38, w_rec_spec, anchor_w] + [rng.dirichlet(alpha_p) for _ in range(5000)]

    pos_vo = max(1, int(y_vo_h.sum()))
    rden_vo = np.arange(1, len(y_vo_h) + 1, dtype=float)
    scored: List[Tuple[float, np.ndarray]] = []
    for wi in cands:
        sc = pcal_vo @ wi
        ap = float(average_precision_score(y_vo_h, sc))
        ord_i = np.argsort(-sc)
        tp_i = np.cumsum(y_vo_h[ord_i])
        ok_i = ((tp_i / rden_vo) >= 0.855) & (rden_vo >= 15)
        rc = float(tp_i[ok_i].max() / pos_vo) if ok_i.any() else 0.0
        scored.append((ap + 0.35 * rc, wi))
    scored.sort(key=lambda x: -x[0])
    w_simplex = 0.70 * np.mean([x[1] for x in scored[:25]], axis=0) + 0.30 * w_rec_spec
    w_simplex /= w_simplex.sum()

    # 4. Hierarchical blend (0.40 b38 + 0.60 recall_specialists_simplex)
    w_hier = 0.40 * w_b38 + 0.60 * w_simplex
    w_hier /= w_hier.sum()

    # 5. Pure Diverse Non-Linear V3.10 Blend (spike_dust + focal + regime + ord280 + cb_clean)
    w_spike_focal = np.zeros(n_sig, dtype=float)
    for nm, wt in [
        ("v310_cb_spike_dust", 0.24),
        ("v310_hgb_focal", 0.22),
        ("b38_cb_clean", 0.20),
        ("v310_cb_regime", 0.14),
        ("v310_ord_280", 0.10),
        ("v310_regional", 0.10),
    ]:
        w_spike_focal[sig_names.index(nm)] = wt

    # 6. Regularized Logit Meta-LR on top-10 Val-Opt signals
    top10_idx = sorted(range(n_sig), key=lambda j: -float(average_precision_score(y_vo_h, pcal_vo[:, j])))[:10]
    lx_vo = logit(np.clip(pm_vo[:, top10_idx], 1e-4, 1.0 - 1e-4))
    best_c, best_ap = 0.05, -1.0
    for c_val in (0.02, 0.05, 0.10, 0.25):
        aps = []
        for fi, ei in StratifiedKFold(n_splits=3, shuffle=True, random_state=310).split(lx_vo, y_vo_h):
            m = LogisticRegression(C=c_val, max_iter=500).fit(lx_vo[fi], y_vo_h[fi])
            aps.append(float(average_precision_score(y_vo_h[ei], m.predict_proba(lx_vo[ei])[:, 1])))
        if np.mean(aps) > best_ap:
            best_ap, best_c = float(np.mean(aps)), c_val
    meta_lr = LogisticRegression(C=best_c, max_iter=500).fit(lx_vo, y_vo_h)

    # 7. Empirical-Bayes Air-Basin Logit Shift fit strictly on Val-Opt (min_pos >= 25)
    p_vo_hier = np.clip(pcal_vo @ w_hier, 1e-4, 1.0 - 1e-4)
    bas_vo = cities_vo.map(lambda c: AIR_BASIN_MAP.get(str(c), 5)).to_numpy()
    basin_shifts: Dict[int, float] = {}
    for bid in sorted(np.unique(bas_vo)):
        mb = bas_vo == bid
        np_b = int(y_vo_h[mb].sum())
        if np_b >= 25:
            obs_r = min(0.95, max(1e-4, float(y_vo_h[mb].mean())))
            prd_r = min(0.95, max(1e-4, float(p_vo_hier[mb].mean())))
            raw_d = float(logit(obs_r) - logit(prd_r))
            shrink = float(np_b) / float(np_b + 60.0)
            basin_shifts[int(bid)] = round(float(np.clip(shrink * raw_d, -0.35, 0.35)), 4)

    return {
        "platt_cals": platt_cals,
        "w_b38": w_b38.tolist(),
        "w_rec_spec": w_rec_spec.tolist(),
        "w_simplex": w_simplex.tolist(),
        "w_hier": w_hier.tolist(),
        "w_spike_focal": w_spike_focal.tolist(),
        "meta_idx": top10_idx,
        "meta_lr": meta_lr,
        "meta_c": best_c,
        "basin_shifts": basin_shifts,
        "sig_names": sig_names,
    }


def _apply_mode(pm: np.ndarray, cities: pd.Series, cal: Dict[str, Any], mode: str) -> np.ndarray:
    cals = cal["platt_cals"]
    pcal = np.column_stack([
        cals[j].predict_proba(logit(np.clip(pm[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1))[:, 1]
        for j in range(pm.shape[1])
    ])
    if mode == "b38_reused":
        return np.clip(pcal @ np.asarray(cal["w_b38"]), 1e-6, 1.0 - 1e-6)
    if mode == "recall_spec_uniform":
        return np.clip(pcal @ np.asarray(cal["w_rec_spec"]), 1e-6, 1.0 - 1e-6)
    if mode == "simplex_ap_rec":
        return np.clip(pcal @ np.asarray(cal["w_simplex"]), 1e-6, 1.0 - 1e-6)
    if mode == "hierarchical_blend":
        return np.clip(pcal @ np.asarray(cal["w_hier"]), 1e-6, 1.0 - 1e-6)
    if mode == "hierarchical_basin_cal":
        pg = np.clip(pcal @ np.asarray(cal["w_hier"]), 1e-4, 1.0 - 1e-4)
        bas = cities.map(lambda c: AIR_BASIN_MAP.get(str(c), 5)).to_numpy()
        sh = cal["basin_shifts"]
        return np.clip(expit(logit(pg) + np.array([float(sh.get(int(b), 0.0)) for b in bas])), 1e-6, 1.0 - 1e-6)
    if mode == "spike_focal_regime_blend":
        return np.clip(pcal @ np.asarray(cal["w_spike_focal"]), 1e-6, 1.0 - 1e-6)
    if mode == "spike_focal_basin_cal":
        pg = np.clip(pcal @ np.asarray(cal["w_spike_focal"]), 1e-4, 1.0 - 1e-4)
        bas = cities.map(lambda c: AIR_BASIN_MAP.get(str(c), 5)).to_numpy()
        sh = cal["basin_shifts"]
        return np.clip(expit(logit(pg) + np.array([float(sh.get(int(b), 0.0)) for b in bas])), 1e-6, 1.0 - 1e-6)
    if mode == "logit_meta_lr":
        lx = logit(np.clip(pm[:, cal["meta_idx"]], 1e-4, 1.0 - 1e-4))
        return np.clip(cal["meta_lr"].predict_proba(lx)[:, 1], 1e-6, 1.0 - 1e-6)
    if mode == "v310_cb_spike_dust":
        return np.clip(pcal[:, cal["sig_names"].index("v310_cb_spike_dust")], 1e-6, 1.0 - 1e-6)
    if mode == "v310_hgb_focal":
        return np.clip(pcal[:, cal["sig_names"].index("v310_hgb_focal")], 1e-6, 1.0 - 1e-6)
    raise ValueError(mode)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR = Path(FIGURES_DIR)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("=== AirSeva V3.10 Fast Evaluation From Saved Bundles (ZERO Retraining) ===", flush=True)

    b38 = joblib.load(PROJECT_ROOT / "reports" / "v38_opt" / "v38_2300_bundle.joblib")
    b39_2300 = joblib.load(PROJECT_ROOT / "reports" / "v39_opt" / "v39_2300_bundle.joblib")
    b38_ops = joblib.load(PROJECT_ROOT / "reports" / "v38_opt" / "v38_ops_live_bundle.joblib")
    b39_rt = joblib.load(PROJECT_ROOT / "reports" / "v39_opt" / "v39_rt_hybrid_bundle.joblib")
    b39_cp = joblib.load(PROJECT_ROOT / "reports" / "v39_opt" / "v39_rt_cpcb_only_bundle.joblib")
    bundle = joblib.load(BUNDLE_V310)
    priors = b38["priors"]
    feats_v310 = list(bundle["feats_v310"])
    _assert_v310_clean(feats_v310)

    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v38_nextday22_supervised.parquet")
    df_enr = enrich_with_v310_features(
        enrich_with_v39_strict22_features(df_raw, pd.read_parquet(V39_24H22_CACHE)),
        pd.read_parquet(V310_NOCTURNAL_CACHE),
    )
    df_fe = _prepare_v38_strict22_frame(df_enr, priors, feats_v310).sort_values(["Date", "City"]).reset_index(drop=True)

    dt = pd.to_datetime(df_fe["Date"])
    in_24 = dt.dt.year == 2024
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~m_vo) & (df_fe["Date"] <= "2024-12-23")
    m_t25 = (df_fe["Date"] >= "2025-01-01") & (df_fe["Date"] <= "2025-12-31")
    m_tall = df_fe["Date"] >= "2025-01-01"
    m_sep = (df_fe["Target_Date_h1"] >= "2026-09-01") & (df_fe["Target_Date_h1"] <= "2026-11-08")

    df_vo = df_fe[m_vo].reset_index(drop=True)
    df_vc = df_fe[m_vc].reset_index(drop=True)
    df_t25 = df_fe[m_t25].reset_index(drop=True)
    df_tall = df_fe[m_tall].reset_index(drop=True)
    df_sep = df_fe[m_sep].reset_index(drop=True)

    y_vo_h = (df_vo["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()
    y_vc_r = df_vc["Tomorrow_AQI"].to_numpy(float)
    y_vc_c = df_vc["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vc_h = (y_vc_c == 2).astype(int)

    vo_s = _extract_v310_signals(bundle, b38, df_vo)
    vc_s = _extract_v310_signals(bundle, b38, df_vc)
    sig_names = vo_s["sig_names"]

    cal_ext = _fit_and_apply_modes(vo_s["prob_mat"], y_vo_h, df_vo["City"], sig_names, b38)

    # Individual specialist signal table on Val-Cal-Ext
    indiv_rows = []
    for j, nm in enumerate(sig_names):
        pcal_v = cal_ext["platt_cals"][j].predict_proba(logit(np.clip(vc_s["prob_mat"][:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1))[:, 1]
        sc_j = _find_best_threshold_pareto(y_vc_h, y_vc_c, pcal_v, vc_s["p_mc"][:, :2], min_prec=0.852)
        indiv_rows.append({"signal": nm, **sc_j})

    # Candidate modes strictly evaluated & selected on Val-Cal-Ext 2024 (NEVER Test!)
    cand_modes = [
        "b38_reused",
        "recall_spec_uniform",
        "simplex_ap_rec",
        "hierarchical_blend",
        "hierarchical_basin_cal",
        "spike_focal_regime_blend",
        "spike_focal_basin_cal",
        "logit_meta_lr",
        "v310_cb_spike_dust",
        "v310_hgb_focal",
    ]
    val_mode_rows = []
    val_thresholds: Dict[str, float] = {}
    val_thresholds_p90: Dict[str, float] = {}
    best_mode, best_key = "b38_reused", (-1.0, -1.0)
    for md in cand_modes:
        pv = _apply_mode(vc_s["prob_mat"], df_vc["City"], cal_ext, md)
        sc = _find_best_threshold_pareto(y_vc_h, y_vc_c, pv, vc_s["p_mc"][:, :2], min_prec=0.852)
        sc90 = _find_best_threshold_pareto(y_vc_h, y_vc_c, pv, vc_s["p_mc"][:, :2], min_prec=0.900)
        val_thresholds[md] = float(sc["t"])
        val_thresholds_p90[md] = float(sc90["t"])
        val_mode_rows.append({"mode": md, **sc})
        print(f"  [Val-Cal-Ext] {md:26s}: PRAUC={sc['pr_auc']:.4f} Rec@P85={sc['rec']:5.2f}% Prec={sc['prec']:5.2f}% MacroF1={sc['macro_f1']:5.2f}% t={sc['t']}", flush=True)
        # Strict validation-only selection: highest Recall@P>=85.2%, tie-break by PR-AUC
        if (sc["rec"], sc["pr_auc"]) > best_key:
            best_key, best_mode = (sc["rec"], sc["pr_auc"]), md

    # For honest reporting, also track the best *multi-model* ensemble candidate (avoid overfitting 1 tree on Val)
    multi_modes = [m for m in cand_modes if m not in ("v310_cb_spike_dust", "v310_hgb_focal")]
    best_ens_mode = max(
        [r for r in val_mode_rows if r["mode"] in multi_modes],
        key=lambda r: (r["rec"], r["pr_auc"]),
    )["mode"]

    t_gen_sel = val_thresholds[best_mode]
    t_gen_ens = val_thresholds[best_ens_mode]
    t_gen_p90 = val_thresholds_p90[best_ens_mode]

    # Sensitive threshold strictly on Val-Cal-Ext (>=96.5% recall)
    p_vc_sel = _apply_mode(vc_s["prob_mat"], df_vc["City"], cal_ext, best_ens_mode)
    p_sen_vc = np.clip(0.35 * vc_s["p_cb_sens310"] + 0.30 * vc_s["p_q85_exc"] + 0.20 * vc_s["s38"]["p_sen"] + 0.15 * p_vc_sel, 0.0, 1.0)
    t_sen_opt, best_sen_p = 0.04, -1.0
    for ts in np.round(np.arange(0.02, 0.45, 0.005), 3):
        bs = (p_sen_vc >= ts).astype(int)
        if float(recall_score(y_vc_h, bs, zero_division=0)) >= 0.965:
            pr_s = float(precision_score(y_vc_h, bs, zero_division=0))
            if pr_s > best_sen_p:
                best_sen_p, t_sen_opt = pr_s, float(ts)

    print(f"Val-Selected Single/All: {best_mode} (t={t_gen_sel}) | Val-Selected Ensemble: {best_ens_mode} (t={t_gen_ens}, t_p90={t_gen_p90}) | t_sen={t_sen_opt}", flush=True)

    # Save extended calibration cleanly inside bundle without altering base trees
    conf_cal = SplitConformalIntervalCalibrator(alpha_80=0.20, alpha_90=0.10).fit(y_vc_r, vc_s["r_pred"])
    bundle["cal_ext"] = cal_ext
    bundle["selected_mode_all"] = best_mode
    bundle["selected_mode_ensemble"] = best_ens_mode
    bundle["t_general"] = t_gen_ens
    bundle["t_general_single_best"] = t_gen_sel
    bundle["t_general_p90"] = t_gen_p90
    bundle["t_sensitive"] = t_sen_opt
    bundle["conformal_calibrator"] = conf_cal
    bundle["conformal_q80_width"] = round(float(conf_cal.q80_abs), 2)
    bundle["conformal_q90_width"] = round(float(conf_cal.q90_abs), 2)
    joblib.dump(bundle, BUNDLE_V310)

    # Build Unseen-12B enriched frame cleanly
    df_u12b_raw = pd.read_parquet(DATA_PROCESSED_DIR / "v38_unseen12b_nextday22_holdout.parquet")
    df_u12b_enr = enrich_with_v310_features(
        enrich_with_v39_strict22_features(df_u12b_raw, pd.read_parquet(V39_U12B_24H22_CACHE)),
        pd.read_parquet(V310_U12B_NOCTURNAL_CACHE),
    )
    df_u12b_fe = _prepare_v38_strict22_frame(df_u12b_enr, priors, feats_v310).sort_values(["Date", "City"]).reset_index(drop=True)

    # Single-pass frozen holdout evaluation
    comp_rows: List[Dict[str, Any]] = []
    pm_rows: List[Dict[str, Any]] = []
    pareto_rows: List[Dict[str, Any]] = []
    eval_packs: Dict[str, Any] = {}

    for sp_name, sub_df in [
        ("val_cal_ext_2024", df_vc),
        ("test_complete_2025", df_t25),
        ("test_all_2025_2026", df_tall),
        ("sep_nov_2026", df_sep),
        ("unseen12b_2025_2026", df_u12b_fe),
    ]:
        vs = _extract_v310_signals(bundle, b38, sub_df)
        s38 = vs["s38"]
        s39 = _extract_v39_2300_signals(b39_2300, sub_df)
        p_ens = _apply_mode(vs["prob_mat"], sub_df["City"], cal_ext, best_ens_mode)
        p_sf = _apply_mode(vs["prob_mat"], sub_df["City"], cal_ext, "spike_focal_regime_blend")
        p_sfb = _apply_mode(vs["prob_mat"], sub_df["City"], cal_ext, "spike_focal_basin_cal")
        p_hb = _apply_mode(vs["prob_mat"], sub_df["City"], cal_ext, "hierarchical_basin_cal")
        p_mlr = _apply_mode(vs["prob_mat"], sub_df["City"], cal_ext, "logit_meta_lr")
        p_sd = _apply_mode(vs["prob_mat"], sub_df["City"], cal_ext, "v310_cb_spike_dust")
        p_foc = _apply_mode(vs["prob_mat"], sub_df["City"], cal_ext, "v310_hgb_focal")
        p_qexc = vs["prob_mat"][:, sig_names.index("v310_p_qexc")]
        p_sen310 = np.clip(0.35 * vs["p_cb_sens310"] + 0.30 * vs["p_q85_exc"] + 0.20 * s38["p_sen"] + 0.15 * p_ens, 0.0, 1.0)

        comp_rows.extend([
            _eval_full(sp_name, "1_V3.8.1_2300_Clean (252f, Champ)", sub_df, s38["r_pred"], s38["p_gen"], s38["p_sen"], s38["p_mc"], float(b38["t_general"]), float(b38["t_sensitive"])),
            _eval_full(sp_name, "2_V3.9_2300_Clean (279f)", sub_df, s39["r_pred"], s39["p_gen"], s39["p_sen"], s39["p_mc"], float(b39_2300["t_general"]), float(b39_2300["t_sensitive"])),
            _eval_full(sp_name, f"3_V3.10_{best_ens_mode}", sub_df, vs["r_pred"], p_ens, p_sen310, vs["p_mc"], t_gen_ens, t_sen_opt),
            _eval_full(sp_name, "4_V3.10_SpikeFocalRegime_Ens", sub_df, vs["r_pred"], p_sf, p_sen310, vs["p_mc"], val_thresholds["spike_focal_regime_blend"], t_sen_opt),
            _eval_full(sp_name, "5_V3.10_SpikeFocal+BasinCal", sub_df, vs["r_pred"], p_sfb, p_sen310, vs["p_mc"], val_thresholds["spike_focal_basin_cal"], t_sen_opt),
            _eval_full(sp_name, "6_V3.10_Hierarchical+BasinCal", sub_df, vs["r_pred"], p_hb, p_sen310, vs["p_mc"], val_thresholds["hierarchical_basin_cal"], t_sen_opt),
            _eval_full(sp_name, "7_V3.10_Logit_MetaLR", sub_df, vs["r_pred"], p_mlr, p_sen310, vs["p_mc"], val_thresholds["logit_meta_lr"], t_sen_opt),
            _eval_full(sp_name, "8_V3.10_CB_SpikeDust_Single", sub_df, vs["r_pred"], p_sd, p_sen310, vs["p_mc"], val_thresholds["v310_cb_spike_dust"], t_sen_opt),
            _eval_full(sp_name, "9_V3.10_HGB_Focal_Single", sub_df, vs["r_pred"], p_foc, p_sen310, vs["p_mc"], val_thresholds["v310_hgb_focal"], t_sen_opt),
            _eval_full(sp_name, "10_V3.10_Selected_P90_Mode", sub_df, vs["r_pred"], p_ens, p_sen310, vs["p_mc"], t_gen_p90, t_sen_opt),
        ])

        yh = (sub_df["Tomorrow_Risk_Tier"].astype(int) == 2).to_numpy()
        yc = sub_df["Tomorrow_Risk_Tier"].astype(int).to_numpy()
        p01_c = np.argmax(np.maximum(vs["p_mc"][:, :2], 1e-6), axis=1)

        if sp_name in ("val_cal_ext_2024", "test_all_2025_2026", "unseen12b_2025_2026"):
            for mtag, prb in [
                ("V3.8.1_2300_Clean", s38["p_gen"]),
                ("V3.9_2300_Clean", s39["p_gen"]),
                (f"V3.10_{best_ens_mode}", p_ens),
                ("V3.10_SpikeFocalRegime", p_sf),
                ("V3.10_HierarchicalBasin", p_hb),
                ("V3.10_LogitMetaLR", p_mlr),
                ("V3.10_CB_SpikeDust", p_sd),
                ("V3.10_HGB_Focal", p_foc),
                ("V3.10_QuantileExc", p_qexc),
            ]:
                for tp_lvl in (0.75, 0.80, 0.83, 0.85, 0.88, 0.90):
                    pm_rows.append({"split": sp_name, "model": mtag, **_recall_at_matched_precision(yh, prb, tp_lvl)})

        if sp_name == "test_all_2025_2026":
            for t in np.round(np.arange(0.05, 0.93, 0.02), 3):
                bg = (p_ens >= t).astype(int)
                p3 = np.where(bg == 1, 2, p01_c)
                pareto_rows.append({
                    "threshold": float(t),
                    "hr_prec_pct": round(float(precision_score(yh, bg, zero_division=0) * 100), 2),
                    "hr_rec_pct": round(float(recall_score(yh, bg, zero_division=0) * 100), 2),
                    "hr_f1_pct": round(float(f1_score(yh, bg, zero_division=0) * 100), 2),
                    "acc_pct": round(float(np.mean(p3 == yc) * 100), 2),
                    "bal_acc_pct": round(float(balanced_accuracy_score(yc, p3) * 100), 2),
                    "macro_f1_pct": round(float(f1_score(yc, p3, average="macro") * 100), 2),
                    "TP": int(((yh == 1) & (bg == 1)).sum()),
                    "FP": int(((yh == 0) & (bg == 1)).sum()),
                    "FN": int(((yh == 1) & (bg == 0)).sum()),
                })

        eval_packs[sp_name] = {
            "df": sub_df, "yh": yh, "yc": yc,
            "s38": s38, "s39": s39, "vs": vs,
            "p_ens": p_ens, "p_sf": p_sf, "p_hb": p_hb, "p_sd": p_sd, "p_sen": p_sen310,
        }

    # Operational Live-Input Comparison (reusing frozen b39_rt, b39_cp, b38_ops)
    df_ops, _ = _build_ops_frame(df_raw)
    df_rt_all = build_rt_snapshot_feature_frame(
        df_raw, df_ops,
        city_hr_rate=dict(b39_rt.get("city_hr_rate", {})),
        elevations=dict(b38_ops["elevations"]),
        city_to_id=dict(b38_ops["city_to_id"]),
    )
    rt_tall = df_tall[["City", "Date"]].merge(df_rt_all, on=["City", "Date"], how="inner")
    if len(rt_tall) > 0:
        rt_ops_sub = rt_tall[rt_tall["cams_AQI"].notna()].reset_index(drop=True)
        s_ops = _predict_ops_bundle(b38_ops, rt_ops_sub)
        s_rth = _extract_rt_signals(b39_rt, rt_tall)
        s_cp = _extract_rt_signals(b39_cp, rt_tall)
        comp_rows.extend([
            _eval_full("test_all_2025_2026_ops", "11_V3.9_RT_Snapshot_Hybrid (Live)", rt_tall, s_rth["r_pred"], s_rth["probs_gen"][:, 2], s_rth["probs_sen"][:, 2], s_rth["probs_gen"], float(b39_rt["t_general"]), float(b39_rt["t_sensitive"]), p_col="rt_aqi"),
            _eval_full("test_all_2025_2026_ops", "12_V3.9_RT_CPCB_Only (0 CAMS)", rt_tall, s_cp["r_pred"], s_cp["probs_gen"][:, 2], s_cp["probs_sen"][:, 2], s_cp["probs_gen"], float(b39_cp["t_general"]), float(b39_cp["t_sensitive"]), p_col="rt_aqi"),
            _eval_full("test_all_2025_2026_ops", "13_V3.8.1_Ops_Clean (CAMS+NWP Only)", rt_ops_sub, s_ops["r_pred"], s_ops["probs_gen"][:, 2], s_ops["probs_sen"][:, 2], s_ops["probs_gen"], float(b38_ops["t_general"]), float(b38_ops["t_sensitive"]), p_col="rt_aqi"),
        ])

    # Paired Weekly Block-Bootstrap (CORRECT argument order: dates, y_reg, y_cls, p_hr_a, t_a, r_a, p_hr_b, t_b, r_b!)
    ep_ta = eval_packs["test_all_2025_2026"]
    ep_u = eval_packs["unseen12b_2025_2026"]
    boot_ta = block_bootstrap_paired(
        ep_ta["df"]["Date"].to_numpy(), ep_ta["df"]["Tomorrow_AQI"].to_numpy(float), ep_ta["yc"],
        ep_ta["p_ens"], t_gen_ens, ep_ta["vs"]["r_pred"],
        ep_ta["s38"]["p_gen"], float(b38["t_general"]), ep_ta["s38"]["r_pred"],
        block_len=7, n_boot=500,
    )
    boot_u = block_bootstrap_paired(
        ep_u["df"]["Date"].to_numpy(), ep_u["df"]["Tomorrow_AQI"].to_numpy(float), ep_u["yc"],
        ep_u["p_ens"], t_gen_ens, ep_u["vs"]["r_pred"],
        ep_u["s38"]["p_gen"], float(b38["t_general"]), ep_u["s38"]["r_pred"],
        block_len=7, n_boot=500,
    )

    # Also bootstrap spike_focal_regime_blend vs V3.8.1
    boot_ta_sf = block_bootstrap_paired(
        ep_ta["df"]["Date"].to_numpy(), ep_ta["df"]["Tomorrow_AQI"].to_numpy(float), ep_ta["yc"],
        ep_ta["p_sf"], val_thresholds["spike_focal_regime_blend"], ep_ta["vs"]["r_pred"],
        ep_ta["s38"]["p_gen"], float(b38["t_general"]), ep_ta["s38"]["r_pred"],
        block_len=7, n_boot=500,
    )

    # City-wise, Seasonal, Dominant Pollutant & AQI Category Breakdown on Test All 2025–2026
    ta_df = ep_ta["df"].copy()
    ta_df["r_v310"] = ep_ta["vs"]["r_pred"]
    ta_df["p_v310"] = ep_ta["p_ens"]
    ta_df["ps_v310"] = ep_ta["p_sen"]
    ta_df["r_b38"] = ep_ta["s38"]["r_pred"]
    ta_df["p_b38"] = ep_ta["s38"]["p_gen"]
    ta_df["y_hr"] = ep_ta["yh"]
    ta_df["pred_310"] = (ta_df["p_v310"] >= t_gen_ens).astype(int)
    ta_df["pred_310_s"] = (ta_df["ps_v310"] >= t_sen_opt).astype(int)
    ta_df["pred_38"] = (ta_df["p_b38"] >= float(b38["t_general"])).astype(int)
    ta_df["Season"] = pd.to_datetime(ta_df["Date"]).dt.month.map(season_from_month)

    city_rows = []
    for city, g in ta_df.groupby("City", sort=True):
        yh_c = g["y_hr"].to_numpy()
        yt_c = g["Tomorrow_AQI"].to_numpy(float)
        r2_c = round(float(1.0 - np.sum((yt_c - g["r_v310"].to_numpy()) ** 2) / max(1e-6, np.sum((yt_c - yt_c.mean()) ** 2))), 4) if len(g) >= 5 else None
        r2_38 = round(float(1.0 - np.sum((yt_c - g["r_b38"].to_numpy()) ** 2) / max(1e-6, np.sum((yt_c - yt_c.mean()) ** 2))), 4) if len(g) >= 5 else None
        city_rows.append({
            "City": city, "N": int(len(g)), "HR_Pos": int(yh_c.sum()),
            "r2_b38": r2_38, "r2_v310": r2_c,
            "rmse_v310": round(float(np.sqrt(np.mean((yt_c - g["r_v310"].to_numpy()) ** 2))), 2),
            "b38_rec_pct": round(float(recall_score(yh_c, g["pred_38"], zero_division=0) * 100), 2) if yh_c.any() else None,
            "v310_rec_pct": round(float(recall_score(yh_c, g["pred_310"], zero_division=0) * 100), 2) if yh_c.any() else None,
            "v310_prec_pct": round(float(precision_score(yh_c, g["pred_310"], zero_division=0) * 100), 2) if g["pred_310"].any() else None,
            "v310_sens_rec_pct": round(float(recall_score(yh_c, g["pred_310_s"], zero_division=0) * 100), 2) if yh_c.any() else None,
        })

    season_rows = []
    for s_name, g in ta_df.groupby("Season", sort=True):
        yh_s = g["y_hr"].to_numpy()
        season_rows.append({
            "Season": s_name, "N": int(len(g)), "HR_Pos": int(yh_s.sum()),
            "b38_prec_pct": round(float(precision_score(yh_s, g["pred_38"], zero_division=0) * 100), 2) if g["pred_38"].any() else None,
            "b38_rec_pct": round(float(recall_score(yh_s, g["pred_38"], zero_division=0) * 100), 2) if yh_s.any() else None,
            "v310_prec_pct": round(float(precision_score(yh_s, g["pred_310"], zero_division=0) * 100), 2) if g["pred_310"].any() else None,
            "v310_rec_pct": round(float(recall_score(yh_s, g["pred_310"], zero_division=0) * 100), 2) if yh_s.any() else None,
            "v310_sens_rec_pct": round(float(recall_score(yh_s, g["pred_310_s"], zero_division=0) * 100), 2) if yh_s.any() else None,
        })

    # Feature importance (CatBoost Gain + exact TreeSHAP on V3.10 Regressor)
    cb_imp = pd.DataFrame({
        "feature": feats_v310,
        "cb_spike_dust_gain": np.round(bundle["sp_cb_spike_dust"].get_feature_importance(), 4),
        "cb_cost_gain": np.round(bundle["sp_cb_cost"].get_feature_importance(), 4),
    }).sort_values("cb_spike_dust_gain", ascending=False)
    cb_imp.head(50).to_csv(OUT_DIR / "v310_feature_importance_top50.csv", index=False)

    samp_df = ta_df.sample(n=min(400, len(ta_df)), random_state=310).reset_index(drop=True)
    ex_cb_r = shap.TreeExplainer(bundle["reg_cb_v310"])
    sv_r = np.asarray(ex_cb_r.shap_values(samp_df[feats_v310]), dtype=float)
    b_r = float(np.ravel(ex_cb_r.expected_value)[0])
    pred_r_cb = bundle["reg_cb_v310"].predict(samp_df[feats_v310])
    shap_add_err = float(np.max(np.abs(pred_r_cb - (b_r + sv_r.sum(axis=1)))))
    mabs = np.mean(np.abs(sv_r), axis=0)
    top20_shap = [{"feature": feats_v310[int(i)], "mean_abs_shap": round(float(mabs[int(i)]), 4)} for i in np.argsort(-mabs)[:20]]
    v310_shap_share = 100.0 * sum(float(mabs[i]) for i, f in enumerate(feats_v310) if f.startswith("v310_")) / max(1e-8, float(mabs.sum()))

    # Honest Champion Gate (strictly evidence-based!)
    row_38_ta = next(r for r in comp_rows if r["split"] == "test_all_2025_2026" and r["model"].startswith("1_"))
    row_310_ta = next(r for r in comp_rows if r["split"] == "test_all_2025_2026" and r["model"].startswith("3_"))
    pm_38_85 = next(r for r in pm_rows if r["split"] == "test_all_2025_2026" and r["model"] == "V3.8.1_2300_Clean" and r["target_prec"] == 85.0)
    pm_310_85 = next(r for r in pm_rows if r["split"] == "test_all_2025_2026" and r["model"] == f"V3.10_{best_ens_mode}" and r["target_prec"] == 85.0)
    pm_38_u85 = next(r for r in pm_rows if r["split"] == "unseen12b_2025_2026" and r["model"] == "V3.8.1_2300_Clean" and r["target_prec"] == 85.0)
    pm_310_u85 = next(r for r in pm_rows if r["split"] == "unseen12b_2025_2026" and r["model"] == f"V3.10_{best_ens_mode}" and r["target_prec"] == 85.0)

    promote_v310 = bool(
        (pm_310_85["recall"] >= pm_38_85["recall"] + 0.5)
        and (row_310_ta["pr_auc"] >= row_38_ta["pr_auc"])
        and (row_310_ta["r2"] >= row_38_ta["r2"] - 0.002)
        and (pm_310_u85["recall"] >= pm_38_u85["recall"] - 0.5)
    )

    # Save CSVs & JSON
    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "v310_model_comparison.csv", index=False)
    pd.DataFrame(indiv_rows).sort_values("pr_auc", ascending=False).to_csv(OUT_DIR / "v310_specialist_signals.csv", index=False)
    pd.DataFrame(pm_rows).to_csv(OUT_DIR / "v310_precision_matched_comparison.csv", index=False)
    pd.DataFrame(pareto_rows).to_csv(OUT_DIR / "v310_pareto_frontier_test2526.csv", index=False)
    pd.DataFrame(city_rows).to_csv(OUT_DIR / "v310_city_wise_test2526.csv", index=False)
    pd.DataFrame(season_rows).to_csv(OUT_DIR / "v310_seasonal_test2526.csv", index=False)

    # Figures
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    for lbl, prb, col_c, ls in [
        (f"V3.8.1 Clean (AP={row_38_ta['pr_auc']:.3f})", ep_ta["s38"]["p_gen"], "#334155", "--"),
        (f"V3.9 279f (AP={average_precision_score(ep_ta['yh'], ep_ta['s39']['p_gen']):.3f})", ep_ta["s39"]["p_gen"], "#6366f1", ":"),
        (f"V3.10 {best_ens_mode} (AP={row_310_ta['pr_auc']:.3f})", ep_ta["p_ens"], "#059669", "-"),
        (f"V3.10 Hier+Basin (AP={average_precision_score(ep_ta['yh'], ep_ta['p_hb']):.3f})", ep_ta["p_hb"], "#d97706", "-."),
    ]:
        pr, rc, _ = precision_recall_curve(ep_ta["yh"], prb)
        axes[0].plot(rc * 100, pr * 100, label=lbl, color=col_c, linestyle=ls, linewidth=1.9)
        fpr, tpr, _ = roc_curve(ep_ta["yh"], prb)
        axes[1].plot(fpr * 100, tpr * 100, label=f"{lbl.split('(')[0].strip()} (AUC={roc_auc_score(ep_ta['yh'], prb):.3f})", color=col_c, linestyle=ls, linewidth=1.9)
    axes[0].axhline(85, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.7, label="Prec=85% Floor")
    axes[0].axvline(85, color="#d97706", linestyle="--", linewidth=1.0, alpha=0.7, label="Rec=85% Target")
    axes[0].set(title="Precision-Recall (Test 2025–2026, N=15,429)", xlabel="High-Risk Recall (%)", ylabel="High-Risk Precision (%)", xlim=(0, 100), ylim=(0, 105))
    axes[0].legend(fontsize=7.0, loc="lower left")
    axes[0].grid(alpha=0.25)

    axes[1].set(title="ROC Curve (Test 2025–2026)", xlabel="False Positive Rate (%)", ylabel="True Positive Rate (%)", xlim=(0, 20), ylim=(50, 101))
    axes[1].legend(fontsize=7.0, loc="lower right")
    axes[1].grid(alpha=0.25)

    pf = pd.DataFrame(pareto_rows)
    axes[2].plot(pf["hr_rec_pct"], pf["macro_f1_pct"], label="Macro F1 (%)", color="#0284c7", linewidth=2.0)
    axes[2].plot(pf["hr_rec_pct"], pf["bal_acc_pct"], label="Balanced Acc (%)", color="#7c3aed", linewidth=2.0)
    axes[2].plot(pf["hr_rec_pct"], pf["hr_f1_pct"], label="High-Risk F1 (%)", color="#059669", linewidth=2.0)
    axes[2].plot(pf["hr_rec_pct"], pf["hr_prec_pct"], label="HR Precision (%)", color="#dc2626", linewidth=1.8, linestyle="--")
    axes[2].axhline(85, color="#64748b", linestyle=":", linewidth=1.0)
    axes[2].set(title="V3.10 Multi-Objective Frontier (Test 25–26)", xlabel="High-Risk Recall (%)", ylabel="Metric (%)", xlim=(35, 95), ylim=(40, 100))
    axes[2].legend(fontsize=7.5, loc="lower left")
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "v310_pr_roc_pareto_comparison.png", dpi=150)
    plt.close(fig)

    fig2, ax2 = plt.subplots(1, 2, figsize=(13.5, 5.2))
    top_f = cb_imp.head(15).iloc[::-1]
    ax2[0].barh(top_f["feature"], top_f["cb_spike_dust_gain"], color="#0f766e")
    ax2[0].set(title="Top 15 Gain Features (V3.10 Spike/Dust CatBoost)", xlabel="CatBoost Gain Importance")
    ax2[0].tick_params(axis="y", labelsize=8)
    ax2[0].grid(axis="x", alpha=0.25)

    sdf_p = pd.DataFrame(season_rows)
    xp = np.arange(len(sdf_p))
    ax2[1].bar(xp - 0.18, sdf_p["b38_rec_pct"].fillna(0), width=0.36, label="V3.8.1 Clean Recall %", color="#475569")
    ax2[1].bar(xp + 0.18, sdf_p["v310_rec_pct"].fillna(0), width=0.36, label=f"V3.10 {best_ens_mode} %", color="#059669")
    ax2[1].set_xticks(xp)
    ax2[1].set_xticklabels([f"{r['Season']}\n(n={r['HR_Pos']})" for _, r in sdf_p.iterrows()], fontsize=8.5)
    ax2[1].set(title="Seasonal High-Risk Recall (Test 2025–2026)", ylabel="Recall (%)", ylim=(0, 100))
    ax2[1].legend(fontsize=8.0)
    ax2[1].grid(axis="y", alpha=0.25)

    fig2.tight_layout()
    fig2.savefig(FIG_DIR / "v310_feature_importance_and_seasons.png", dpi=150)
    plt.close(fig2)

    full_report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_feats_v310": len(feats_v310),
        "selected_mode_all": best_mode,
        "selected_mode_ensemble": best_ens_mode,
        "promote_v310_2300_replay_champion": promote_v310,
        "thresholds": {
            "t_general_ensemble": t_gen_ens,
            "t_general_single_best": t_gen_sel,
            "t_general_p90": t_gen_p90,
            "t_sensitive": t_sen_opt,
            "all_mode_val_thresholds": val_thresholds,
        },
        "reg_stack_weights": [round(float(w), 4) for w in bundle["reg_stack"].coef_],
        "basin_logit_shifts": cal_ext["basin_shifts"],
        "val_cal_ext_modes": val_mode_rows,
        "individual_specialist_signals_val2024": sorted(indiv_rows, key=lambda x: -x["pr_auc"]),
        "comparison": comp_rows,
        "precision_matched_comparison": pm_rows,
        "paired_bootstrap_test_all_v310_minus_v381": boot_ta,
        "paired_bootstrap_test_all_spikefocal_minus_v381": boot_ta_sf,
        "paired_bootstrap_unseen12b_v310_minus_v381": boot_u,
        "seasonal_test2526": season_rows,
        "city_wise_test2526": city_rows,
        "treeshap_reg_cb_v310": {
            "max_additivity_error_aqi": round(shap_add_err, 6),
            "v310_new_features_shap_share_pct": round(v310_shap_share, 2),
            "top20_features": top20_shap,
        },
        "conformal_test2526": {
            "q80_halfwidth": bundle["conformal_q80_width"],
            "q90_halfwidth": bundle["conformal_q90_width"],
            "test_all_cov80_pct": round(float(np.mean(np.abs(ep_ta["df"]["Tomorrow_AQI"].to_numpy(float) - ep_ta["vs"]["r_pred"]) <= conf_cal.q80_abs) * 100), 2),
            "test_all_cov90_pct": round(float(np.mean(np.abs(ep_ta["df"]["Tomorrow_AQI"].to_numpy(float) - ep_ta["vs"]["r_pred"]) <= conf_cal.q90_abs) * 100), 2),
        },
    }
    (OUT_DIR / "v310_evaluation_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    print("\n=== SUMMARY: Test All 2025–2026 ===", flush=True)
    for r in comp_rows:
        if r["split"] == "test_all_2025_2026":
            print(f"  {r['model']:36s} | R²={r['r2']:.4f} RMSE={r['rmse']:5.2f} MAE={r['mae']:5.2f} Acc={r['accuracy']:5.2f}% MacroF1={r['macro_f1']:5.2f}% BalAcc={r['balanced_accuracy']:5.2f}% Prec={r['hr_precision']:6.2f}% Rec={r['hr_recall']:5.2f}% PR={r['pr_auc']:.4f} Sens={r['sens_recall']:5.2f}%", flush=True)
    print("\n=== SUMMARY: Unseen-12B 2025–2026 ===", flush=True)
    for r in comp_rows:
        if r["split"] == "unseen12b_2025_2026":
            print(f"  {r['model']:36s} | R²={r['r2']:.4f} RMSE={r['rmse']:5.2f} Acc={r['accuracy']:5.2f}% MacroF1={r['macro_f1']:5.2f}% BalAcc={r['balanced_accuracy']:5.2f}% Prec={r['hr_precision']:6.2f}% Rec={r['hr_recall']:5.2f}% PR={r['pr_auc']:.4f} Sens={r['sens_recall']:5.2f}%", flush=True)
    print("\n=== SUMMARY: Sep–Nov 2026 ===", flush=True)
    for r in comp_rows:
        if r["split"] == "sep_nov_2026" and r["model"][:2] in ("1_", "2_", "3_", "4_", "6_"):
            print(f"  {r['model']:36s} | R²={r['r2']:.4f} RMSE={r['rmse']:5.2f} Acc={r['accuracy']:5.2f}% Prec={r['hr_precision']:6.2f}% Rec={r['hr_recall']:5.2f}% PR={r['pr_auc']:.4f} Sens={r['sens_recall']:5.2f}%", flush=True)
    print("\n=== Precision-Matched @85.0% ===", flush=True)
    for r in pm_rows:
        if r["target_prec"] == 85.0:
            print(f"  {r['split']:22s} | {r['model']:26s} | Rec@P85={r['recall']:5.2f}% (actual Prec={r['actual_prec']}%, t={r['t']})", flush=True)
    print(f"\nSeasonal Test 25-26: {season_rows}", flush=True)
    print(f"Bootstrap Test All (V3.10_{best_ens_mode} - V3.8.1): {json.dumps(boot_ta)}", flush=True)
    print(f"Bootstrap Unseen12B (V3.10_{best_ens_mode} - V3.8.1): {json.dumps(boot_u)}", flush=True)
    print(f"SHAP: err={shap_add_err:.6f}, v310_share={v310_shap_share:.2f}%, top5={top20_shap[:5]}", flush=True)
    print(f"PROMOTE_V310_2300_REPLAY_CHAMPION = {promote_v310} | Time={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
