# -*- coding: utf-8 -*-
"""Step 09c: Full eICU-Only HF Decision Curve Analysis (DCA), 3-Knot RCS Partial Effects & 7-Day Hazard.

Reproduces all eICU Heart Failure A38 tables strictly from eICU-CRD v2.0 artifacts (zero external databases):
  - dca_curves_grid.csv
  - dca_net_benefit_summary.csv
  - dca_paired_contrasts.csv
  - spline_partial_effects.csv
  - feature_effect_summary.csv
  - time_baseline_hazard_summary.csv
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent / "common"))
from jbhi_common import (  # noqa: E402
    FEATURES,
    ID,
    SPLINE_VARS,
    apply_platt,
    fast_softmax,
    predict_cr_risk,
    prepare_cr_bundle,
)

CLINICAL_META = {
    "age": ("Age", "years"),
    "heartrate_n_hours": ("HR Coverage (0-24h)", "hours"),
    "heartrate_mean": ("Mean Heart Rate", "bpm"),
    "heartrate_min": ("Min Heart Rate", "bpm"),
    "heartrate_max": ("Max Heart Rate", "bpm"),
    "heartrate_last": ("Last Heart Rate (Hour 24)", "bpm"),
    "heartrate_slope": ("HR Slope (0-24h)", "bpm/h"),
    "sao2_n_hours": ("SpO2 Coverage (0-24h)", "hours"),
    "sao2_mean": ("Mean SpO2", "%"),
    "sao2_min": ("Min SpO2", "%"),
    "sao2_max": ("Max SpO2", "%"),
    "sao2_last": ("Last SpO2 (Hour 24)", "%"),
    "sao2_slope": ("SpO2 Slope (0-24h)", "%/h"),
}

MODEL_LABELS = {
    "Treat_All": "Treat All",
    "Treat_None": "Treat None",
    "L2a_pooled_global_rate": "L2a Pooled Rate (Unseen Fallback)",
    "M3_cr_spline_fedavg_nested_cal": "M3 FedAvg CR-Spline",
    "M3_cr_spline_central_nested_cal": "M3 Central CR-Spline",
    "RSF_nested_cal": "Centralized RSF (Nested Cal)",
    "L1b_local_C01_fb_raw": "L1b Local-Only (0-Event Fallback)",
    "L2b_shared_counts_eb_smooth": "L2b Shared-Counts EB",
    "M3_cr_spline_fedavg_C01_cal": "M3 FedAvg CR-Spline (Cal)",
    "M3b_cr_spline_fedavg_R60_budget_cal": "M3b FedAvg R=60 Budget (Cal)",
    "M3_cr_spline_central_C01_cal": "M3 Central CR-Spline (Cal)",
    "RSF_nested_ns80_cal": "Centralized RSF (Locked Cal)",
}

PT_GRID = np.round(np.arange(0.01, 0.305, 0.005), 4)
PT_SUMMARY = [0.05, 0.08, 0.10, 0.15, 0.20]
BOOT_B = 2000
BOOT_SEED = 20261210


def fit_fedavg_cr(bundle: dict, local_steps: int = 5, rounds: int = 150, lr: float = 0.20) -> np.ndarray:
    """Exact sample-weighted FedAvg matching Step 09b (A34a) M3_cr_spline_fedavg_C01."""
    w = bundle["start"].copy()
    pen = float(bundle["penalty"])
    buckets = bundle["buckets"]
    for _ in range(rounds):
        w_new = np.zeros_like(w)
        for x_b, x_b_t, y_b, mask_b, inv_n_b, agg_w_b, _, _, bh in buckets:
            wl = np.broadcast_to(w, (bh, w.shape[0], 3)).copy()
            for _s in range(local_steps):
                logits = np.matmul(x_b, wl)
                logits -= np.max(logits, axis=2, keepdims=True)
                exps = np.exp(logits)
                probs = exps / np.sum(exps, axis=2, keepdims=True)
                diff = (probs - y_b) * mask_b
                grad = np.matmul(x_b_t, diff) * inv_n_b
                grad[:, 1:, :] += pen * wl[:, 1:, :]
                wl -= lr * grad
            w_new += np.sum(wl * agg_w_b, axis=0)
        w = w_new
    return w


def discover_latest_run(base_dir: Path, rel_marker: str, explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if (p / rel_marker).is_file():
            return p
        raise FileNotFoundError(f"Explicit run dir missing {rel_marker}: {p}")
    cands = sorted(
        [d for d in base_dir.glob("*") if d.is_dir() and (d / rel_marker).is_file()],
        key=lambda d: d.name,
    )
    if not cands:
        raise FileNotFoundError(f"No run dir containing {rel_marker} found under {base_dir}")
    return cands[-1]


def design_day(x_std: np.ndarray, day: int) -> np.ndarray:
    n = x_std.shape[0]
    t_cols = np.zeros((n, 6), dtype=float)
    if day >= 2:
        t_cols[:, day - 2] = 1.0
    return np.column_stack([np.ones(n, dtype=float), x_std, t_cols])


def net_benefit_point(y: np.ndarray, p: np.ndarray, pt: float) -> tuple[float, float, float, float]:
    n = float(len(y))
    pos = p >= pt
    tp = float(np.sum(pos & (y == 1)))
    fp = float(np.sum(pos & (y == 0)))
    w = pt / (1.0 - pt) if pt > 0.0 else 0.0
    return (tp / n) - (fp / n) * w, tp / n, fp / n, float(np.mean(pos))


def dca_bootstrap_hospital(
    y: np.ndarray,
    hids: np.ndarray,
    preds: dict[str, np.ndarray],
    thresholds: list[float],
    contrasts: list[tuple[str, str, str]],
) -> tuple[list[dict], list[dict]]:
    uniq_h, inv_h = np.unique(hids, return_inverse=True)
    n_h = len(uniq_h)
    hosp_n = np.bincount(inv_h, minlength=n_h).astype(float)
    hosp_y = np.bincount(inv_h, weights=y, minlength=n_h).astype(float)
    rng = np.random.default_rng(BOOT_SEED)
    mult = rng.multinomial(n_h, np.full(n_h, 1.0 / n_h), size=BOOT_B).astype(float)
    boot_N = mult @ hosp_n
    boot_prev = (mult @ hosp_y) / boot_N

    sum_rows, con_rows = [], []
    prev_pt = float(np.mean(y))
    for pt in thresholds:
        w_fp = pt / (1.0 - pt)
        all_pt = prev_pt - (1.0 - prev_pt) * w_fp
        all_boot = boot_prev - (1.0 - boot_prev) * w_fp
        nb_b = {"Treat_All": all_boot, "Treat_None": np.zeros(BOOT_B, dtype=float)}
        nb_p = {"Treat_All": all_pt, "Treat_None": 0.0}
        for m_name, p_arr in preds.items():
            pos = (p_arr >= pt).astype(float)
            tp_h = np.bincount(inv_h, weights=pos * (y == 1), minlength=n_h).astype(float)
            fp_h = np.bincount(inv_h, weights=pos * (y == 0), minlength=n_h).astype(float)
            nb_p[m_name], _, _, _ = net_benefit_point(y, p_arr, pt)
            nb_b[m_name] = ((mult @ tp_h) - (mult @ fp_h) * w_fp) / boot_N

        a_l, a_h = np.percentile(all_boot, [2.5, 97.5])
        for m_name in ["Treat_All", "Treat_None"] + list(preds.keys()):
            val = nb_p[m_name]
            ci_l, ci_h = np.percentile(nb_b[m_name], [2.5, 97.5])
            da_pt = val - all_pt
            da_l, da_h = np.percentile(nb_b[m_name] - all_boot, [2.5, 97.5])
            sum_rows.append({
                "bootstrap_unit": "hospitalid",
                "B": BOOT_B,
                "threshold": float(pt),
                "model": m_name,
                "model_label": MODEL_LABELS.get(m_name, m_name),
                "nb_point": float(val),
                "nb_ci_low": float(ci_l),
                "nb_ci_high": float(ci_h),
                "treat_all_nb": float(all_pt),
                "treat_all_ci_low": float(a_l),
                "treat_all_ci_high": float(a_h),
                "nb_minus_all": float(da_pt),
                "nb_minus_all_ci_low": float(da_l),
                "nb_minus_all_ci_high": float(da_h),
                "interventions_avoided_per_100": float(da_pt * ((1.0 - pt) / pt) * 100.0),
            })
        for ma, mb, cname in contrasts:
            if ma not in nb_p or mb not in nb_p:
                continue
            d_pt = nb_p[ma] - nb_p[mb]
            d_b = nb_b[ma] - nb_b[mb]
            c_l, c_h = np.percentile(d_b, [2.5, 97.5])
            p_two = min(max(float(2.0 * min(np.mean(d_b >= 0.0), np.mean(d_b <= 0.0))), 1.0 / BOOT_B), 1.0)
            con_rows.append({
                "bootstrap_unit": "hospitalid",
                "B": BOOT_B,
                "threshold": float(pt),
                "contrast": cname,
                "model_a": ma,
                "model_b": mb,
                "delta_nb": float(d_pt),
                "ci_low": float(c_l),
                "ci_high": float(c_h),
                "p_value": p_two,
                "significant_95": bool((c_l > 0.0) or (c_h < 0.0)),
                "net_interventions_avoided_per_100": float(d_pt * ((1.0 - pt) / pt) * 100.0),
            })
    return sum_rows, con_rows


def _make_inner_within_folds_a34a(fit_df: pd.DataFrame, k: int = 3, salt: str = "a34a-dev7495_to_test1331") -> np.ndarray:
    """Exact inner 3-fold assignment matching Step 09b (A34a; single-stay hospitals kept at -1)."""
    assign = np.full(len(fit_df), -1, dtype=int)
    ids_arr = fit_df[ID].to_numpy()
    for hid, pos in fit_df.groupby("hospitalid").indices.items():
        if len(pos) == 1:
            continue
        keys = [hashlib.sha256((salt + "|" + str(ids_arr[p])).encode()).hexdigest() for p in pos]
        order = np.argsort(keys, kind="mergesort")
        offset = int(hashlib.sha256((salt + "-h|" + str(hid)).encode()).hexdigest()[:8], 16) % k
        assign[pos[order]] = (np.arange(len(pos)) + offset) % k
    return assign


def _fit_platt_lbfgsb(p_raw: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    """Exact L-BFGS-B Platt recalibration matching Step 09b (A34a)."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(p_raw, dtype=float), 1e-6, 1.0 - 1e-6)
    lp = np.log(p / (1.0 - p))
    if np.sum(y == 1) == 0 or np.sum(y == 0) == 0 or np.std(lp) < 1e-10:
        return 0.0, 1.0

    def obj(params):
        a, b = params[0], params[1]
        eta = a + b * lp
        diff = expit(eta) - y
        return float(np.mean(np.logaddexp(0.0, eta) - y * eta)), np.array([float(np.mean(diff)), float(np.mean(diff * lp))])

    res = minimize(obj, np.array([0.0, 1.0]), method="L-BFGS-B", jac=True)
    if res.success and np.isfinite(res.x).all():
        return float(res.x[0]), float(res.x[1])
    return 0.0, 1.0


def run_rcs_and_baseline_hazard(eicu_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    clean_dir = eicu_dir / "eicu_A28_clean_freeze/20261201T022247Z_fd2bf8ccf6a3/private_data"
    df_dev = pd.read_csv(clean_dir / "clean_features_train_val_7495.csv.gz")
    pat_file = eicu_dir / "patient.csv.gz" if (eicu_dir / "patient.csv.gz").is_file() else (eicu_dir / "patient.csv")
    pat = pd.read_csv(pat_file, usecols=[ID, "hospitaldischargeoffset"]).set_index(ID)
    df_dev["days_int"] = np.ceil(
        (pd.to_numeric(pat.reindex(df_dev[ID])["hospitaldischargeoffset"], errors="coerce").to_numpy(float) - 1440.0) / 1440.0
    ).clip(1, 7).astype(int)

    # Fit dev7495 M3 FedAvg CR-Spline (C=0.1, E=5, R=150) + inner-3-fold Platt calibration matching Step 09b
    df_dev = df_dev.sort_values(ID).reset_index(drop=True)
    bundle = prepare_cr_bundle(df_dev, df_dev, C_val=0.1, var_denom_mode="total")
    w = fit_fedavg_cr(bundle, local_steps=5, rounds=150, lr=0.20)

    in_f = _make_inner_within_folds_a34a(df_dev, k=3, salt="a34a-dev7495_to_test1331")
    oof = np.zeros(len(df_dev), dtype=float)
    for k in range(3):
        tr_i, va_i = np.where(in_f != k)[0], np.where(in_f == k)[0]
        ib = prepare_cr_bundle(df_dev.iloc[tr_i], df_dev.iloc[va_i], C_val=0.1, var_denom_mode="total")
        wk = fit_fedavg_cr(ib, local_steps=5, rounds=150, lr=0.20)
        oof[va_i] = predict_cr_risk(ib["v"], wk)
    eval_mask = in_f >= 0
    recal_a, recal_b = _fit_platt_lbfgsb(oof[eval_mask], df_dev["event"].eq(1).to_numpy(int)[eval_mask])

    x_dev_std = bundle["x_fit_std"]
    spec = bundle["spec"]
    center = spec["center"]
    scale = spec["scale"]
    knots_map = spec["knots"]
    proto_std = np.zeros((1, x_dev_std.shape[1]), dtype=float)

    def eval_var(var: str, val: float) -> tuple[float, float, float, float, float]:
        idx = FEATURES.index(var)
        z_lin = (val - center[idx]) / scale[idx]
        x_mod = x_dev_std.copy()
        x_mod[:, idx] = z_lin
        x_proto = proto_std.copy()
        x_proto[0, idx] = z_lin
        dlh = (w[1 + idx, 1] - w[1 + idx, 0]) * z_lin
        if var in knots_map:
            sp_idx = 13 + list(SPLINE_VARS).index(var)
            t1, t2, t3 = (float(z) for z in knots_map[var])
            sp_raw = (
                max(val - t1, 0.0) ** 3
                - ((t3 - t1) / (t3 - t2)) * max(val - t2, 0.0) ** 3
                + ((t2 - t1) / (t3 - t2)) * max(val - t3, 0.0) ** 3
            ) / ((t3 - t1) ** 2)
            z_sp = (sp_raw - center[sp_idx]) / scale[sp_idx]
            x_mod[:, sp_idx] = z_sp
            x_proto[0, sp_idx] = z_sp
            dlh += (w[1 + sp_idx, 1] - w[1 + sp_idx, 0]) * z_sp
        cif_pd = apply_platt(predict_cr_risk(x_mod, w), recal_a, recal_b)
        cif_cp = float(apply_platt(predict_cr_risk(x_proto, w), recal_a, recal_b)[0])
        return float(np.mean(cif_pd)), float(np.percentile(cif_pd, 25)), float(np.percentile(cif_pd, 75)), cif_cp, float(dlh)

    curve_rows = []
    for var in SPLINE_VARS:
        clabel, cunit = CLINICAL_META.get(var, (var, ""))
        vals = df_dev[var].to_numpy(float)
        valid = vals[np.isfinite(vals)]
        p5, p10, p25, p50, p75, p90, p95 = [float(x) for x in np.percentile(valid, [5, 10, 25, 50, 75, 90, 95])]
        grid = np.unique(np.sort(np.append(np.linspace(p5, p95, 60), [p10, p50, p90])))
        _, _, _, _, lh_med = eval_var(var, p50)
        t1, t2, t3 = (float(z) for z in knots_map[var])
        for v in grid:
            pm, p25c, p75c, cpv, lhv = eval_var(var, float(v))
            curve_rows.append({
                "variable": var,
                "clinical_label": clabel,
                "unit": cunit,
                "value": float(v),
                "pd_cif_mean": pm,
                "pd_cif_p25": p25c,
                "pd_cif_p75": p75c,
                "cp_cif": cpv,
                "day1_rel_log_hazard_death_vs_stay": float(lhv - lh_med),
                "knot_t1_p10": t1,
                "knot_t2_p50": t2,
                "knot_t3_p90": t3,
                "dev_p5": p5,
                "dev_p25": p25,
                "dev_p50": p50,
                "dev_p75": p75,
                "dev_p95": p95,
            })

    feat_rows = []
    for idx, var in enumerate(FEATURES):
        clabel, cunit = CLINICAL_META.get(var, (var, ""))
        vals = df_dev[var].to_numpy(float)
        miss_pct = float(100.0 * np.mean(~np.isfinite(vals)))
        valid = vals[np.isfinite(vals)]
        p5, p10, p50, p90, p95 = [float(x) for x in np.percentile(valid, [5, 10, 50, 90, 95])]
        pd10, _, _, cp10, _ = eval_var(var, p10)
        pd50, _, _, cp50, _ = eval_var(var, p50)
        pd90, _, _, cp90, _ = eval_var(var, p90)
        w_lin_d = float(w[1 + idx, 1] - w[1 + idx, 0])
        w_lin_a = float(w[1 + idx, 2] - w[1 + idx, 0])
        if var in knots_map:
            sp_idx = 13 + list(SPLINE_VARS).index(var)
            w_sp_d = float(w[1 + sp_idx, 1] - w[1 + sp_idx, 0])
            w_sp_a = float(w[1 + sp_idx, 2] - w[1 + sp_idx, 0])
        else:
            w_sp_d, w_sp_a = np.nan, np.nan
        feat_rows.append({
            "feature_index": idx,
            "variable": var,
            "clinical_label": clabel,
            "unit": cunit,
            "has_spline_basis": var in knots_map,
            "dev_missing_pct": miss_pct,
            "dev_p5": p5,
            "dev_p10": p10,
            "dev_p50": p50,
            "dev_p90": p90,
            "dev_p95": p95,
            "pd_cif_at_p10": pd10,
            "pd_cif_at_p50": pd50,
            "pd_cif_at_p90": pd90,
            "pd_cif_p90_minus_p10_pp": float((pd90 - pd10) * 100.0),
            "cp_cif_p90_minus_p10_pp": float((cp90 - cp10) * 100.0),
            "w_linear_death_vs_stay": w_lin_d,
            "w_linear_discharge_vs_stay": w_lin_a,
            "w_spline_death_vs_stay": w_sp_d,
            "w_spline_discharge_vs_stay": w_sp_a,
        })

    time_rows = []
    rem, cum_d, cum_a = 1.0, 0.0, 0.0
    for day in range(1, 8):
        p_day = fast_softmax(design_day(proto_std, day) @ w)[0]
        hs, hd, ha = float(p_day[0]), float(p_day[1]), float(p_day[2])
        cum_d += rem * hd
        cum_a += rem * ha
        time_rows.append({
            "icu_post_landmark_day": day,
            "hours_from_icu_admit_end": 24 * (day + 1),
            "cond_prob_stay": hs,
            "cond_hazard_death": hd,
            "cond_hazard_alive_discharge": ha,
            "survival_at_day_start": float(rem),
            "raw_cum_cif_death": float(cum_d),
            "raw_cum_cif_alive_discharge": float(cum_a),
        })
        rem *= hs
    return pd.DataFrame(curve_rows), pd.DataFrame(feat_rows), pd.DataFrame(time_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=str, default=".")
    parser.add_argument("--out-dir", type=str, default="./results/A38_repro")
    parser.add_argument("--run-29", type=str, default=None)
    parser.add_argument("--run-30a", type=str, default=None)
    parser.add_argument("--run-30b", type=str, default=None)
    parser.add_argument("--run-34a", type=str, default=None)
    args = parser.parse_args()

    root = Path(args.data_root).expanduser().resolve()
    eicu_dir = root / "eICU"
    out = Path(args.out_dir).expanduser().resolve()
    pub_dir = out / "public_summary"
    pub_dir.mkdir(parents=True, exist_ok=True)

    r30a = discover_latest_run(eicu_dir / "eicu_A30a_nested_models", "private_predictions/predictions_hospital_cv.csv.gz", args.run_30a)
    r34a = discover_latest_run(eicu_dir / "eicu_A34a_final_test_eval", "private_predictions/test_predictions_dev7495_to_test1331.csv.gz", args.run_34a)
    p_hcv = pd.read_csv(r30a / "private_predictions/predictions_hospital_cv.csv.gz").set_index(ID).sort_index()
    p_tst = pd.read_csv(r34a / "private_predictions/test_predictions_dev7495_to_test1331.csv.gz")

    hcv_models = {
        "M3_cr_spline_fedavg_nested_cal": p_hcv["M3_cr_spline_fedavg_nested_cal"].to_numpy(float),
        "M3_cr_spline_central_nested_cal": p_hcv["M3_cr_spline_central_nested_cal"].to_numpy(float),
    }
    try:
        r30b = discover_latest_run(eicu_dir / "eicu_A30b_rsf_nested", "private_predictions/rsf_predictions_hospital_cv.csv.gz", args.run_30b)
        p_30b = pd.read_csv(r30b / "private_predictions/rsf_predictions_hospital_cv.csv.gz").set_index(ID).reindex(p_hcv.index)
        for cand_col in ("RSF_nested_cal", "rsf_nested_cal"):
            if cand_col in p_30b.columns:
                hcv_models["RSF_nested_cal"] = p_30b[cand_col].to_numpy(float)
                break
    except FileNotFoundError:
        pass
    try:
        r29 = discover_latest_run(eicu_dir / "eicu_A29_reference_ladder", "private_predictions/predictions_hospital_cv.csv.gz", args.run_29)
        p_29 = pd.read_csv(r29 / "private_predictions/predictions_hospital_cv.csv.gz").set_index(ID).reindex(p_hcv.index)
        hcv_models["L2a_pooled_global_rate"] = p_29["L2a_pooled_global_rate"].to_numpy(float)
    except FileNotFoundError:
        pass

    tst_models = {
        c: p_tst[c].to_numpy(float)
        for c in [
            "L1b_local_C01_fb_raw",
            "L2b_shared_counts_eb_smooth",
            "M3_cr_spline_fedavg_C01_cal",
            "M3b_cr_spline_fedavg_R60_budget_cal",
            "M3_cr_spline_central_C01_cal",
            "RSF_nested_ns80_cal",
        ]
        if c in p_tst.columns
    }

    specs = [
        (
            "eicu_hospital_cv",
            p_hcv["y_death"].to_numpy(int),
            p_hcv["hospitalid"].to_numpy(int),
            hcv_models,
            [
                ("M3_cr_spline_fedavg_nested_cal", "Treat_All", "fed_vs_treat_all"),
                ("M3_cr_spline_fedavg_nested_cal", "Treat_None", "fed_vs_treat_none"),
                ("M3_cr_spline_fedavg_nested_cal", "M3_cr_spline_central_nested_cal", "fed_minus_central"),
                ("RSF_nested_cal", "M3_cr_spline_fedavg_nested_cal", "rsf_minus_fed"),
            ],
        ),
        (
            "eicu_locked_test",
            p_tst["y_death"].to_numpy(int),
            p_tst["hospitalid"].to_numpy(int),
            tst_models,
            [
                ("M3_cr_spline_fedavg_C01_cal", "L1b_local_C01_fb_raw", "fed_minus_local_L1b"),
                ("M3_cr_spline_fedavg_C01_cal", "L2b_shared_counts_eb_smooth", "fed_minus_eb_L2b"),
                ("M3_cr_spline_fedavg_C01_cal", "Treat_All", "fed_vs_treat_all"),
                ("M3_cr_spline_fedavg_C01_cal", "Treat_None", "fed_vs_treat_none"),
                ("M3_cr_spline_fedavg_C01_cal", "M3_cr_spline_central_C01_cal", "fed_minus_central"),
                ("RSF_nested_ns80_cal", "M3_cr_spline_fedavg_C01_cal", "rsf_minus_fed"),
            ],
        ),
    ]

    grid_rows, sum_all, con_all = [], [], []
    for cohort, y, hids, mods, contrasts in specs:
        prev = float(np.mean(y))
        for pt in PT_GRID:
            pt_f = float(pt)
            all_nb = prev - (1.0 - prev) * (pt_f / (1.0 - pt_f))
            grid_rows.append({"cohort": cohort, "threshold": pt_f, "model": "Treat_All", "net_benefit": all_nb, "treat_all_nb": all_nb})
            grid_rows.append({"cohort": cohort, "threshold": pt_f, "model": "Treat_None", "net_benefit": 0.0, "treat_all_nb": all_nb})
            for m_name, p_arr in mods.items():
                nb, tp_r, fp_r, tr_r = net_benefit_point(y, p_arr, pt_f)
                grid_rows.append({
                    "cohort": cohort,
                    "threshold": pt_f,
                    "model": m_name,
                    "net_benefit": nb,
                    "tp_rate": tp_r,
                    "fp_rate": fp_r,
                    "treated_pct": tr_r,
                    "treat_all_nb": all_nb,
                    "nb_over_treat_all": nb - all_nb,
                    "net_interventions_avoided_per_100": (nb - all_nb) * ((1.0 - pt_f) / pt_f) * 100.0,
                })
        s_rows, c_rows = dca_bootstrap_hospital(y, hids, mods, PT_SUMMARY, contrasts)
        for r in s_rows:
            sum_all.append({"cohort": cohort, **r})
        for r in c_rows:
            con_all.append({"cohort": cohort, **r})

    pd.DataFrame(grid_rows).to_csv(pub_dir / "dca_curves_grid.csv", index=False)
    pd.DataFrame(sum_all).to_csv(pub_dir / "dca_net_benefit_summary.csv", index=False)
    pd.DataFrame(con_all).to_csv(pub_dir / "dca_paired_contrasts.csv", index=False)

    df_curve, df_feat, df_time = run_rcs_and_baseline_hazard(eicu_dir)
    df_curve.to_csv(pub_dir / "spline_partial_effects.csv", index=False)
    df_feat.to_csv(pub_dir / "feature_effect_summary.csv", index=False)
    df_time.to_csv(pub_dir / "time_baseline_hazard_summary.csv", index=False)
    print(f"[DONE] Saved all 6 eICU-only DCA/RCS/Hazard tables -> {pub_dir}")


if __name__ == "__main__":
    main()
