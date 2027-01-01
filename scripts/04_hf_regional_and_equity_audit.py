# -*- coding: utf-8 -*-
"""A46: Heart Failure Multi-Center Institutional Equity, Four-Region LORO IECV,
Academic-Only vs. Zero-Exclusion Federated Equity, and Demographic Subgroup Fairness.

Strict privacy: ONLY aggregate tables & manifest written to public_summary/.
Zero patient or hospital identifiers ever written to disk or stdout.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / 'common'))
from jbhi_common import (  # noqa: E402
    C_FIXED,
    FEATURES,
    ID,
    SPLINE_VARS,
    apply_platt,
    assert_json_privacy_clean,
    assert_privacy_clean,
    build_buckets,
    compute_auroc,
    compute_cal_slope,
    compute_citl,
    eval_metrics_row,
    expand_person_days,
    fast_softmax,
    fit_platt,
    init_cr_weights,
    paired_hosp_bootstrap,
    predict_cr_risk,
    solve_lbfgs,
    write_checksums,
)

LR_GRID = [0.20, 0.10, 0.05, 0.02]
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261246
FEDAVGM_BETA = 0.90
FEDAVGM_E = 5
FEDAVGM_R = 150


def build_features_generic(
    fit_df: pd.DataFrame,
    held_df: pd.DataFrame,
    feat_cols: List[str],
    rcs_cols: List[str],
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    raw_fit_list = [fit_df[feat_cols].to_numpy(dtype=float)]
    raw_held_list = [held_df[feat_cols].to_numpy(dtype=float)]
    for col in rcs_cols:
        fv = fit_df[col].to_numpy(dtype=float)
        hv = held_df[col].to_numpy(dtype=float)
        valid = fv[np.isfinite(fv)]
        if len(valid) < 20:
            continue
        t1, t2, t3 = (float(z) for z in np.percentile(valid, [10.0, 50.0, 90.0]))
        if (t3 - t1) <= 1e-8 or (t3 - t2) <= 1e-8 or (t2 - t1) <= 1e-8:
            continue
        r1 = (t3 - t1) / (t3 - t2)
        r2 = (t2 - t1) / (t3 - t2)
        den = (t3 - t1) ** 2

        def _rcs(a):
            o = np.full(len(a), np.nan, dtype=float)
            ok = np.isfinite(a)
            v = a[ok]
            o[ok] = (
                np.maximum(v - t1, 0.0) ** 3
                - r1 * (np.maximum(v - t2, 0.0) ** 3)
                + r2 * (np.maximum(v - t3, 0.0) ** 3)
            ) / den
            return o

        raw_fit_list.append(_rcs(fv)[:, None])
        raw_held_list.append(_rcs(hv)[:, None])

    raw_fit = np.hstack(raw_fit_list)
    raw_held = np.hstack(raw_held_list)
    groups = fit_df.groupby("hospitalid", sort=True).indices
    moments = np.zeros((3, raw_fit.shape[1]), dtype=float)
    for pos in groups.values():
        a = raw_fit[pos]
        moments[0] += np.isfinite(a).sum(axis=0)
        moments[1] += np.nansum(a, axis=0)
        moments[2] += np.nansum(a * a, axis=0)
    cnt, tot, sq = moments
    center = tot / np.maximum(cnt, 1.0)
    var = np.maximum(sq - tot * center, 0.0) / np.maximum(cnt, 1.0)
    scale = np.where(var > 1e-12, np.sqrt(var), 1.0)
    x_fit = np.where(np.isfinite(raw_fit), (raw_fit - center) / scale, 0.0)
    x_held = np.where(np.isfinite(raw_held), (raw_held - center) / scale, 0.0)
    return x_fit, x_held, groups


def prepare_bundle_generic(
    fit_df: pd.DataFrame,
    held_df: pd.DataFrame,
    feat_cols: List[str],
    rcs_cols: List[str],
    C_val: float = C_FIXED,
) -> Dict:
    x_fit, x_held, groups = build_features_generic(fit_df, held_df, feat_cols, rcs_cols)
    days = fit_df["days_int"].to_numpy(dtype=int)
    ev = fit_df["event"].to_numpy(dtype=int)
    x_all, y_all, counts = expand_person_days(x_fit, days, ev)
    n_rows = len(x_all)
    raw_clients = []
    for pos in groups.values():
        xc, yc, _ = expand_person_days(x_fit[pos], days[pos], ev[pos])
        raw_clients.append((xc, yc))
    return {
        "x": x_all,
        "y": y_all,
        "v": x_held,
        "start": init_cr_weights(x_fit.shape[1], counts),
        "penalty": 1.0 / (float(C_val) * float(n_rows)),
        "n_rows": int(n_rows),
        "n_clients": int(len(raw_clients)),
        "buckets": build_buckets(raw_clients, n_rows),
    }


def solve_fedavgm(
    bundle: Dict,
    E: int = FEDAVGM_E,
    R: int = FEDAVGM_R,
    beta: float = FEDAVGM_BETA,
) -> np.ndarray:
    x_all, y_all, pen = bundle["x"], bundle["y"], bundle["penalty"]
    n_rows = float(bundle["n_rows"])
    buckets = bundle["buckets"]
    start = bundle["start"]
    p_dim = start.shape[0]

    best_loss, best_w = float("inf"), None
    for lr in LR_GRID:
        w = start.copy()
        v_mom = np.zeros_like(w)
        div = False
        for _ in range(R):
            dw = np.zeros_like(w)
            for x_b, x_b_t, y_b, mask_b, inv_n_b, agg_w_b, _nc, _cids, bh in buckets:
                w_exp = np.broadcast_to(w, (bh, p_dim, 3))
                local = w_exp.copy()
                for _s in range(E):
                    logits = np.matmul(x_b, local)
                    shifted = logits - np.max(logits, axis=2, keepdims=True)
                    exps = np.exp(shifted)
                    probs = exps / np.sum(exps, axis=2, keepdims=True)
                    diff = (probs - y_b) * mask_b
                    g = np.matmul(x_b_t, diff) * inv_n_b
                    g[:, 1:, :] += pen * local[:, 1:, :]
                    local = local - lr * g
                dw += np.sum(agg_w_b * (local - w_exp), axis=0)
            v_mom = beta * v_mom + dw
            w = w + v_mom
            if not np.isfinite(w).all() or np.max(np.abs(w)) > 500.0:
                div = True
                break
        if div:
            continue
        logits = x_all @ w
        loss = float(
            np.mean(logsumexp(logits, axis=1) - (y_all * logits).sum(axis=1))
            + 0.5 * pen * np.sum(w[1:] ** 2)
        )
        p_all = fast_softmax(logits)
        g_all = (x_all.T @ (p_all - y_all)) / n_rows
        g_all[1:] += pen * w[1:]
        gnorm = float(np.linalg.norm(g_all))
        if np.isfinite(loss) and loss < best_loss:
            best_loss, best_w = loss, w
        if lr == LR_GRID[0] and gnorm < 0.02:
            break
    if best_w is None:
        return solve_lbfgs(bundle)
    return best_w


def make_hosp_kfolds(df: pd.DataFrame, k: int = 5, salt: str = "a46-hcv5") -> np.ndarray:
    h_sizes = df.groupby("hospitalid").size()
    ordered = sorted(
        h_sizes.index.tolist(),
        key=lambda s: (-int(h_sizes.loc[s]), hashlib.sha256((f"{salt}|{int(s)}").encode()).hexdigest()),
    )
    loads = [0] * k
    cnts = [0] * k
    asgn = {}
    for s in ordered:
        bk = min(range(k), key=lambda i: (loads[i], cnts[i], i))
        asgn[s] = bk
        loads[bk] += int(h_sizes.loc[s])
        cnts[bk] += 1
    return df["hospitalid"].map(asgn).to_numpy(dtype=int)


def fit_predict_calibrated(
    fit_df: pd.DataFrame,
    held_df: pd.DataFrame,
    feat_cols: List[str],
    rcs_cols: List[str],
    method: str = "fedavgm",
    salt: str = "a46-in3",
) -> Tuple[np.ndarray, np.ndarray]:
    b_full = prepare_bundle_generic(fit_df, held_df, feat_cols, rcs_cols)
    w_full = solve_fedavgm(b_full) if method == "fedavgm" else solve_lbfgs(b_full)
    p_raw = predict_cr_risk(b_full["v"], w_full)

    n_hosps = int(fit_df["hospitalid"].nunique())
    k_in = min(3, max(2, n_hosps))
    in_f = make_hosp_kfolds(fit_df, k=k_in, salt=salt)
    oof = np.zeros(len(fit_df), dtype=float)
    for k in range(k_in):
        tr = np.where(in_f != k)[0]
        va = np.where(in_f == k)[0]
        b_k = prepare_bundle_generic(fit_df.iloc[tr], fit_df.iloc[va], feat_cols, rcs_cols)
        w_k = solve_fedavgm(b_k) if method == "fedavgm" else solve_lbfgs(b_k)
        oof[va] = predict_cr_risk(b_k["v"], w_k)
    a, b = fit_platt(oof, fit_df["event"].eq(1).to_numpy(dtype=int))
    return p_raw, apply_platt(p_raw, a, b)


def apply_oof_citl(y: np.ndarray, hids: np.ndarray, p_raw: np.ndarray, salt: str = "a46-citl5") -> np.ndarray:
    """Zero-leakage 5-fold hospital-clustered OOF 1-scalar CITL intercept recalibration."""
    df_tmp = pd.DataFrame({"hospitalid": hids})
    n_h = int(df_tmp["hospitalid"].nunique())
    k_folds = min(5, max(2, n_h))
    folds = make_hosp_kfolds(df_tmp, k=k_folds, salt=salt)
    p_out = np.zeros(len(y), dtype=float)
    p_c = np.clip(np.asarray(p_raw, dtype=float), 1e-6, 1.0 - 1e-6)
    lp = np.log(p_c / (1.0 - p_c))
    for k in range(k_folds):
        tr = np.where(folds != k)[0]
        va = np.where(folds == k)[0]
        a_hat = compute_citl(y[tr], p_c[tr])
        p_out[va] = expit(a_hat + lp[va])
    return p_out


def single_hosp_bootstrap(
    y: np.ndarray,
    hids: np.ndarray,
    p: np.ndarray,
    seed: int = BOOTSTRAP_SEED,
    B: int = BOOTSTRAP_B,
) -> Dict[str, float]:
    y_i = np.asarray(y, dtype=int)
    y_f = y_i.astype(float)
    p_f = np.asarray(p, dtype=float)
    uniq_h = np.unique(hids)
    H = len(uniq_h)
    h_idx = [np.where(hids == h)[0] for h in uniq_h]
    sq = (p_f - y_f) ** 2
    n_h = np.array([len(ix) for ix in h_idx], dtype=float)
    sum_sq_h = np.array([float(np.sum(sq[ix])) for ix in h_idx], dtype=float)
    mean_sq_h = sum_sq_h / n_h
    sum_y_h = np.array([float(np.sum(y_f[ix])) for ix in h_idx], dtype=float)
    sum_p_h = np.array([float(np.sum(p_f[ix])) for ix in h_idx], dtype=float)

    rng = np.random.RandomState(seed)
    draws = rng.randint(0, H, size=(B, H))
    weights = np.zeros((B, H), dtype=float)
    r_idx = np.repeat(np.arange(B), H)
    np.add.at(weights, (r_idx, draws.ravel()), 1.0)
    b_pat = (weights @ sum_sq_h) / (weights @ n_h)
    b_hosp = (weights @ mean_sq_h) / float(H)
    b_oe = (weights @ sum_y_h) / np.maximum(weights @ sum_p_h, 1e-12)

    b_auc = []
    for b in range(B):
        sel = np.concatenate([h_idx[h] for h in draws[b]])
        a = compute_auroc(y_i[sel], p_f[sel])
        if np.isfinite(a):
            b_auc.append(a)
    va = np.asarray(b_auc, dtype=float)

    return {
        "brier_pat_ci_lo": float(np.percentile(b_pat, 2.5)),
        "brier_pat_ci_hi": float(np.percentile(b_pat, 97.5)),
        "brier_hosp_ci_lo": float(np.percentile(b_hosp, 2.5)),
        "brier_hosp_ci_hi": float(np.percentile(b_hosp, 97.5)),
        "auroc_ci_lo": float(np.percentile(va, 2.5)) if len(va) >= 10 else float("nan"),
        "auroc_ci_hi": float(np.percentile(va, 97.5)) if len(va) >= 10 else float("nan"),
        "oe_ci_lo": float(np.percentile(b_oe, 2.5)),
        "oe_ci_hi": float(np.percentile(b_oe, 97.5)),
    }


def load_hf_8826_with_hospital_meta(ws_root: Path, eicu_dir: Path | None = None) -> pd.DataFrame:
    eicu = eicu_dir if eicu_dir is not None else (ws_root / "eICU")
    df = pd.read_csv(eicu / "eicu_A40_feature_pareto/private_data/hf_8826_ext_features.csv.gz")
    tv = pd.read_csv(
        eicu / "eicu_A28_clean_freeze/20261201T022247Z_fd2bf8ccf6a3/private_data/clean_features_train_val_7495.csv.gz",
        usecols=[ID, "fold_within", "fold_hospital", "event"],
    ).set_index(ID)
    pat_file = eicu / "patient.csv.gz" if (eicu / "patient.csv.gz").is_file() else (eicu / "patient.csv")
    hosp_file = eicu / "hospital.csv.gz" if (eicu / "hospital.csv.gz").is_file() else (eicu / "hospital.csv")
    pat = pd.read_csv(
        pat_file,
        usecols=[ID, "hospitaldischargeoffset", "hospitaldischargestatus"],
    ).set_index(ID)
    hosp = pd.read_csv(hosp_file)

    df = df.set_index(ID, verify_integrity=True)
    df["fold_within"] = tv["fold_within"].reindex(df.index).fillna(-1).astype(int)
    df["fold_hospital"] = tv["fold_hospital"].reindex(df.index).fillna(-1).astype(int)
    df["event"] = tv["event"].reindex(df.index)

    all_pat = pat.reindex(df.index)
    all_exit = pd.to_numeric(all_pat["hospitaldischargeoffset"], errors="coerce").to_numpy(dtype=float)
    df["days_int"] = np.ceil((all_exit - 1440.0) / 1440.0).clip(1, 7).astype(int)

    t_mask = df["split"].eq("test")
    tp = pat.reindex(df.index[t_mask])
    exit_t = pd.to_numeric(tp["hospitaldischargeoffset"], errors="coerce").to_numpy(dtype=float)
    st = tp["hospitaldischargestatus"].astype(str).str.strip().str.lower().to_numpy()
    df.loc[t_mask, "event"] = np.where(exit_t > 11520.0, 0, np.where(st == "expired", 1, 2))
    df["event"] = df["event"].astype(int)
    df = df.reset_index()

    df = df.merge(hosp, on="hospitalid", how="left")
    ts_norm = df["teachingstatus"].astype(str).str.strip().str.lower()
    df["teaching_label"] = ts_norm.map({
        "t": "Teaching", "true": "Teaching", "1": "Teaching",
        "f": "Non-Teaching", "false": "Non-Teaching", "0": "Non-Teaching",
    }).fillna("Unknown")
    df["beds_label"] = df["numbedscategory"].fillna("Unknown")
    df["region_label"] = df["region"].fillna("Unknown")
    df["age_group"] = np.where(df["age"] < 65.0, "<65", np.where(df["age"] < 80.0, "65-79", ">=80"))
    df["sex_label"] = np.where(df["is_male"] == 1.0, "Male", np.where(df["is_male"] == 0.0, "Female", "Unknown"))
    return df


def compare_against_ref(pub_dir: Path, ref_dir: Path) -> None:
    print(f"\n[VERIFY] Comparing {pub_dir} vs reference {ref_dir} ...", flush=True)
    csv_names = [
        "a46_hf_hospital_equity_profile.csv",
        "a46_hf_loro_regional_iecv.csv",
        "a46_hf_loro_paired_tests.csv",
        "a46_hf_teaching_to_community_equity.csv",
        "a46_hf_demographic_subgroup_fairness.csv",
    ]
    all_ok = True
    for name in csv_names:
        cur = pd.read_csv(pub_dir / name)
        ref = pd.read_csv(ref_dir / name)
        assert list(cur.columns) == list(ref.columns) and len(cur) == len(ref), f"Shape mismatch in {name}"
        max_diff = 0.0
        for col in cur.columns:
            if pd.api.types.is_numeric_dtype(cur[col]):
                diff = float(np.nanmax(np.abs(cur[col].to_numpy(dtype=float) - ref[col].to_numpy(dtype=float))))
                if diff > max_diff:
                    max_diff = diff
        ok = max_diff <= 1e-12
        all_ok = all_ok and ok
        print(f"  [{'PASS' if ok else 'DIFF'}] {name}: rows={len(cur)}, max_diff={max_diff:.3e}", flush=True)
    print(f"[VERIFY RESULT] {'ALL 5/5 TABLES EXACT MATCH!' if all_ok else 'FOUND NUMERIC DIFF'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="A46: HF Institutional Equity, 4-Region LORO IECV & Fairness Audit")
    parser.add_argument(
        "--data-root",
        type=str,
        default=".",
        help="Workspace root containing eICU/ directory (default: current working directory)",
    )
    parser.add_argument(
        "--eicu-dir",
        type=str,
        default=None,
        help="Optional override for eICU directory (default: <data-root>/eICU)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output root directory (default: jbhi_experiments/results/A46_hf_regional_and_equity_audit)",
    )
    parser.add_argument(
        "--compare-ref",
        type=str,
        default=None,
        help="Optional reference public_summary dir to verify bit-for-bit reproducibility (max_diff)",
    )
    args = parser.parse_args()

    t0 = perf_counter()
    ws_root = Path(args.data_root).expanduser().resolve()
    eicu_dir = Path(args.eicu_dir).expanduser().resolve() if args.eicu_dir else (ws_root / "eICU")
    req_upstream = [
        (eicu_dir / "eicu_A40_feature_pareto/private_data/hf_8826_ext_features.csv.gz", "scripts/02_extract_vitals_and_tiers.py"),
        (eicu_dir / "eicu_A40_feature_pareto/private_predictions/preds_B1_full_hospital_cv.csv.gz", "scripts/03_feature_contract_pareto.py"),
        (eicu_dir / "eicu_A39_fl_optimizer_ablation/private_predictions/preds_hospital_cv.csv.gz", "scripts/05_hf_optimizer_regimes.py"),
    ]
    for req_p, producer in req_upstream:
        if not req_p.is_file():
            raise FileNotFoundError(
                f"Missing required upstream file {req_p}. Please run {producer} before 04_hf_regional_and_equity_audit.py (see README Stage 2)."
            )
    out_root = Path(args.out_dir) if args.out_dir else (ws_root / "jbhi_experiments/results/A46_hf_regional_and_equity_audit")
    pub_dir = out_root / "public_summary"
    pub_dir.mkdir(parents=True, exist_ok=True)
    print(f"[START A46] output -> {pub_dir}", flush=True)

    df = load_hf_8826_with_hospital_meta(ws_root, eicu_dir=eicu_dir)
    assert len(df) == 8826 and df["hospitalid"].nunique() == 196, "Unexpected HF cohort size"
    y_all = df["event"].eq(1).to_numpy(dtype=int)
    hids_all = df["hospitalid"].to_numpy(dtype=int)

    # Identify the 14 zero-APACHE hospitals (in memory only, never exported)
    aps_by_h = df["acutephysiologyscore"].notna().groupby(df["hospitalid"]).mean()
    zero_aps_h = set(aps_by_h[aps_by_h == 0.0].index.tolist())
    assert len(zero_aps_h) == 14, f"Expected 14 zero-APACHE hospitals, got {len(zero_aps_h)}"
    df["is_zero_apache_hosp"] = df["hospitalid"].isin(zero_aps_h)

    # Tier completeness flags (matching A40 Track A exactly)
    req_f1 = ["age", "heartrate_mean", "sao2_mean"]
    req_f3 = req_f1 + ["is_male", "admissionheight", "admissionweight", "respiration_mean"]
    req_f4a = req_f3 + ["temperature_mean"]
    req_f4b = req_f3 + ["systemicmean_mean"]
    req_f5a = req_f1 + ["acutephysiologyscore"]
    df["ok_f1"] = df[req_f1].notna().all(axis=1)
    df["ok_f3"] = df[req_f3].notna().all(axis=1)
    df["ok_f4a"] = df[req_f4a].notna().all(axis=1)
    df["ok_f4b"] = df[req_f4b].notna().all(axis=1)
    df["ok_f5a"] = df[req_f5a].notna().all(axis=1)

    # =========================================================================
    # AUDIT 1: Hospital Institutional & Regional Equity Profile (N=8,826, K=196)
    # =========================================================================
    prof_rows = []
    strata_defs = [
        ("Overall", "All HF Hospitals", np.ones(len(df), dtype=bool)),
        ("TeachingStatus", "Teaching", df["teaching_label"].eq("Teaching").to_numpy()),
        ("TeachingStatus", "Non-Teaching", df["teaching_label"].eq("Non-Teaching").to_numpy()),
        ("BedCapacity", "<100", df["beds_label"].eq("<100").to_numpy()),
        ("BedCapacity", "100 - 249", df["beds_label"].eq("100 - 249").to_numpy()),
        ("BedCapacity", "250 - 499", df["beds_label"].eq("250 - 499").to_numpy()),
        ("BedCapacity", ">= 500", df["beds_label"].eq(">= 500").to_numpy()),
        ("BedCapacity", "Unknown", df["beds_label"].eq("Unknown").to_numpy()),
        ("Region", "Midwest", df["region_label"].eq("Midwest").to_numpy()),
        ("Region", "South", df["region_label"].eq("South").to_numpy()),
        ("Region", "West", df["region_label"].eq("West").to_numpy()),
        ("Region", "Northeast", df["region_label"].eq("Northeast").to_numpy()),
        ("Region", "Unknown", df["region_label"].eq("Unknown").to_numpy()),
        ("APACHEStatus", "Zero-APACHE Hospitals (14)", df["is_zero_apache_hosp"].to_numpy()),
        ("APACHEStatus", "APACHE-Reporting Hospitals (182)", (~df["is_zero_apache_hosp"]).to_numpy()),
    ]
    for grp, val, mask in strata_defs:
        sub = df.loc[mask]
        h_deaths = sub.groupby("hospitalid")["event"].apply(lambda s: int((s == 1).sum()))
        h_zero_ap = sub.groupby("hospitalid")["is_zero_apache_hosp"].first()
        n_h = int(len(h_deaths))
        n_p = int(len(sub))
        n_d = int(sub["event"].eq(1).sum())
        n_lt10 = int((h_deaths < 10).sum())
        n_0d = int((h_deaths == 0).sum())
        n_zap = int(h_zero_ap.sum())
        f4a_h0 = int((sub.groupby("hospitalid")["ok_f4a"].mean() == 0.0).sum())
        f4b_h0 = int((sub.groupby("hospitalid")["ok_f4b"].mean() == 0.0).sum())
        f5a_h0 = int((sub.groupby("hospitalid")["ok_f5a"].mean() == 0.0).sum())
        prof_rows.append({
            "stratum_group": grp,
            "stratum_value": val,
            "n_hospitals": n_h,
            "hosp_share_pct": round(100.0 * n_h / 196.0, 2),
            "n_patients": n_p,
            "pat_share_pct": round(100.0 * n_p / 8826.0, 2),
            "n_deaths": n_d,
            "mortality_pct": round(100.0 * n_d / max(n_p, 1), 2),
            "n_hosps_lt10_deaths": n_lt10,
            "pct_hosps_lt10_deaths": round(100.0 * n_lt10 / max(n_h, 1), 2),
            "n_hosps_0_deaths": n_0d,
            "pct_hosps_0_deaths": round(100.0 * n_0d / max(n_h, 1), 2),
            "n_zero_apache_hosps": n_zap,
            "pct_zero_apache_hosps": round(100.0 * n_zap / max(n_h, 1), 2),
            "f1_complete_pct": round(100.0 * float(sub["ok_f1"].mean()), 2),
            "f3_complete_pct": round(100.0 * float(sub["ok_f3"].mean()), 2),
            "f4a_complete_pct": round(100.0 * float(sub["ok_f4a"].mean()), 2),
            "f4b_complete_pct": round(100.0 * float(sub["ok_f4b"].mean()), 2),
            "f5a_complete_pct": round(100.0 * float(sub["ok_f5a"].mean()), 2),
            "f4a_hosps_excluded_0pct": f4a_h0,
            "f4b_hosps_excluded_0pct": f4b_h0,
            "f5a_hosps_excluded_0pct": f5a_h0,
        })
    prof_df = pd.DataFrame(prof_rows)
    assert_privacy_clean(prof_df, "a46_hf_hospital_equity_profile")
    prof_df.to_csv(pub_dir / "a46_hf_hospital_equity_profile.csv", index=False)
    print(f"[Audit 1/4 done] Institutional equity profile ({perf_counter() - t0:.1f}s)", flush=True)

    # =========================================================================
    # AUDIT 2: Four-Region Leave-One-Region-Out (LORO) Geographic IECV
    # =========================================================================
    named_regions = ["Midwest", "South", "West", "Northeast"]
    f5a_feats = FEATURES + ["acutephysiologyscore"]
    f5a_rcs = SPLINE_VARS + ["acutephysiologyscore"]

    loro_rows = []
    loro_pred_fed = np.full(len(df), np.nan, dtype=float)
    loro_pred_citl = np.full(len(df), np.nan, dtype=float)
    loro_pred_cen = np.full(len(df), np.nan, dtype=float)
    loro_pred_f5a_obs = np.full(len(df), np.nan, dtype=float)

    for reg in named_regions:
        te_mask = df["region_label"].eq(reg).to_numpy()
        tr_mask = ~te_mask
        tr_df = df.loc[tr_mask].reset_index(drop=True)
        te_df = df.loc[te_mask].reset_index(drop=True)
        y_te = te_df["event"].eq(1).to_numpy(dtype=int)
        h_te = te_df["hospitalid"].to_numpy(dtype=int)

        _, p_fed_cal = fit_predict_calibrated(tr_df, te_df, FEATURES, SPLINE_VARS, method="fedavgm", salt=f"a46-loro-fed-{reg}")
        _, p_cen_cal = fit_predict_calibrated(tr_df, te_df, FEATURES, SPLINE_VARS, method="central", salt=f"a46-loro-cen-{reg}")
        p_fed_citl = apply_oof_citl(y_te, h_te, p_fed_cal, salt=f"a46-loro-citl-{reg}")

        loro_pred_fed[te_mask] = p_fed_cal
        loro_pred_citl[te_mask] = p_fed_citl
        loro_pred_cen[te_mask] = p_cen_cal

        # F5a trained on APS-observed non-reg stays, evaluated ONLY on APS-observed reg stays
        tr_obs = tr_df.loc[tr_df["ok_f5a"]].reset_index(drop=True)
        te_obs_mask = te_df["ok_f5a"].to_numpy()
        te_obs = te_df.loc[te_obs_mask].reset_index(drop=True)
        _, p_f5a_obs = fit_predict_calibrated(tr_obs, te_obs, f5a_feats, f5a_rcs, method="fedavgm", salt=f"a46-loro-f5a-{reg}")
        idx_te_global = np.where(te_mask)[0]
        loro_pred_f5a_obs[idx_te_global[te_obs_mask]] = p_f5a_obs

        reg_f5a_excl_pat_pct = round(100.0 * float((~te_obs_mask).mean()), 2)
        reg_f5a_excl_hosp_n = int((te_df.groupby("hospitalid")["ok_f5a"].mean() == 0.0).sum())

        for model_name, p_vec, y_v, h_v, excl_pat_pct, excl_h_n in [
            ("FedAvgM_F1_zeroshot", p_fed_cal, y_te, h_te, 0.0, 0),
            ("FedAvgM_F1_citl_oof", p_fed_citl, y_te, h_te, 0.0, 0),
            ("Central_F1_zeroshot", p_cen_cal, y_te, h_te, 0.0, 0),
            ("FedAvgM_F5a_obs_only", p_f5a_obs, te_obs["event"].eq(1).to_numpy(dtype=int), te_obs["hospitalid"].to_numpy(dtype=int), reg_f5a_excl_pat_pct, reg_f5a_excl_hosp_n),
        ]:
            m = eval_metrics_row(y_v, h_v, p_vec)
            ci = single_hosp_bootstrap(y_v, h_v, p_vec, seed=BOOTSTRAP_SEED + len(loro_rows))
            loro_rows.append({
                "heldout_region": reg,
                "model": model_name,
                "n_train_hospitals": int(tr_df["hospitalid"].nunique()) if "F5a" not in model_name else int(tr_obs["hospitalid"].nunique()),
                "n_train_patients": int(len(tr_df)) if "F5a" not in model_name else int(len(tr_obs)),
                "pct_patients_excluded": excl_pat_pct,
                "n_hospitals_excluded_0pct": excl_h_n,
                **m,
                **ci,
            })

    # Pooled 4-Region LORO (174 hospitals / 8,205 stays)
    m4 = df["region_label"].isin(named_regions).to_numpy()
    y_m4, h_m4 = y_all[m4], hids_all[m4]
    m4_obs = m4 & df["ok_f5a"].to_numpy()
    f5a_m4_excl_pct = round(100.0 * float((m4 & (~df["ok_f5a"].to_numpy())).sum()) / float(m4.sum()), 2)
    f5a_m4_excl_h = int((df.loc[m4].groupby("hospitalid")["ok_f5a"].mean() == 0.0).sum())

    for model_name, p_vec, y_v, h_v, excl_pat_pct, excl_h_n in [
        ("FedAvgM_F1_zeroshot", loro_pred_fed[m4], y_m4, h_m4, 0.0, 0),
        ("FedAvgM_F1_citl_oof", loro_pred_citl[m4], y_m4, h_m4, 0.0, 0),
        ("Central_F1_zeroshot", loro_pred_cen[m4], y_m4, h_m4, 0.0, 0),
        ("FedAvgM_F5a_obs_only", loro_pred_f5a_obs[m4_obs], y_all[m4_obs], hids_all[m4_obs], f5a_m4_excl_pct, f5a_m4_excl_h),
    ]:
        m = eval_metrics_row(y_v, h_v, p_vec)
        ci = single_hosp_bootstrap(y_v, h_v, p_vec, seed=BOOTSTRAP_SEED + 100 + len(loro_rows))
        loro_rows.append({
            "heldout_region": "Pooled_4Regions",
            "model": model_name,
            "n_train_hospitals": 196,
            "n_train_patients": 8826,
            "pct_patients_excluded": excl_pat_pct,
            "n_hospitals_excluded_0pct": excl_h_n,
            **m,
            **ci,
        })

    loro_df = pd.DataFrame(loro_rows)
    assert_privacy_clean(loro_df, "a46_hf_loro_regional_iecv")
    loro_df.to_csv(pub_dir / "a46_hf_loro_regional_iecv.csv", index=False)

    # Paired LORO tests on Pooled_4Regions
    loro_paired = []
    for cmp_name, p_ref, p_tgt in [
        ("FedAvgM_F1_zeroshot_vs_Central_F1_zeroshot", loro_pred_cen[m4], loro_pred_fed[m4]),
        ("FedAvgM_F1_citl_oof_vs_FedAvgM_F1_zeroshot", loro_pred_fed[m4], loro_pred_citl[m4]),
    ]:
        pb = paired_hosp_bootstrap(y_m4, h_m4, p_ref, p_tgt, seed=BOOTSTRAP_SEED + 200 + len(loro_paired))
        loro_paired.append({"comparison": cmp_name, "n_eval": int(m4.sum()), "n_hospitals": int(len(np.unique(h_m4))), **pb})
    loro_paired_df = pd.DataFrame(loro_paired)
    assert_privacy_clean(loro_paired_df, "a46_hf_loro_paired_tests")
    loro_paired_df.to_csv(pub_dir / "a46_hf_loro_paired_tests.csv", index=False)
    print(f"[Audit 2/4 done] Four-Region LORO geographic IECV ({perf_counter() - t0:.1f}s)", flush=True)

    # =========================================================================
    # AUDIT 3: Academic-Only (Teaching) & Large-Only (>=250) vs Zero-Exclusion
    #          Federated (5-fold Hospital CV on all 8,826 / 196 hosps)
    # =========================================================================
    # 3A: Zero-Exclusion FedAvgM 5-fold hospital-clustered CV on all 8,826 stays
    folds_5h = make_hosp_kfolds(df, k=5, salt="a46-full8826-hcv5")
    pred_zeroexcl_f1 = np.zeros(len(df), dtype=float)
    pred_zeroexcl_cen = np.zeros(len(df), dtype=float)
    for k in range(5):
        tr = np.where(folds_5h != k)[0]
        va = np.where(folds_5h == k)[0]
        _, p_f = fit_predict_calibrated(df.iloc[tr].reset_index(drop=True), df.iloc[va].reset_index(drop=True), FEATURES, SPLINE_VARS, method="fedavgm", salt=f"a46-hcv5-fed-f{k}")
        _, p_c = fit_predict_calibrated(df.iloc[tr].reset_index(drop=True), df.iloc[va].reset_index(drop=True), FEATURES, SPLINE_VARS, method="central", salt=f"a46-hcv5-cen-f{k}")
        pred_zeroexcl_f1[va] = p_f
        pred_zeroexcl_cen[va] = p_c

    # 3B: Academic-Only (Teaching, 18 hospitals / 2,000 stays) -> evaluate on Non-Teaching & Community
    teach_mask = df["teaching_label"].eq("Teaching").to_numpy()
    nonteach_mask = df["teaching_label"].eq("Non-Teaching").to_numpy()
    _, pred_teach_on_nonteach = fit_predict_calibrated(
        df.loc[teach_mask].reset_index(drop=True),
        df.loc[nonteach_mask].reset_index(drop=True),
        FEATURES,
        SPLINE_VARS,
        method="fedavgm",
        salt="a46-teach-only",
    )
    pred_teach_only = np.full(len(df), np.nan, dtype=float)
    pred_teach_only[nonteach_mask] = pred_teach_on_nonteach

    # 3C: Large-Hospital-Only (>=250 beds: 58 hosps / 5,300 stays) -> evaluate on <250 beds (102 hosps / 2,621 stays)
    large_mask = df["beds_label"].isin(["250 - 499", ">= 500"]).to_numpy()
    smallmed_mask = df["beds_label"].isin(["<100", "100 - 249"]).to_numpy()
    _, pred_large_on_sm = fit_predict_calibrated(
        df.loc[large_mask].reset_index(drop=True),
        df.loc[smallmed_mask].reset_index(drop=True),
        FEATURES,
        SPLINE_VARS,
        method="fedavgm",
        salt="a46-large-only",
    )
    pred_large_only = np.full(len(df), np.nan, dtype=float)
    pred_large_only[smallmed_mask] = pred_large_on_sm

    eq_rows = []
    # Compare Zero-Exclusion vs Academic-Only across Non-Teaching strata
    teach_strata = [
        ("All Non-Teaching", nonteach_mask),
        ("Non-Teaching <100 beds", nonteach_mask & df["beds_label"].eq("<100").to_numpy()),
        ("Non-Teaching 100-249 beds", nonteach_mask & df["beds_label"].eq("100 - 249").to_numpy()),
        ("Non-Teaching <250 beds", nonteach_mask & smallmed_mask),
        ("Non-Teaching >=250 beds", nonteach_mask & large_mask),
        ("Non-Teaching Zero-APACHE", nonteach_mask & df["is_zero_apache_hosp"].to_numpy()),
    ]
    for sname, smask in teach_strata:
        y_s, h_s = y_all[smask], hids_all[smask]
        p_ref = pred_teach_only[smask]
        p_tgt = pred_zeroexcl_f1[smask]
        m_ref = eval_metrics_row(y_s, h_s, p_ref)
        m_tgt = eval_metrics_row(y_s, h_s, p_tgt)
        pb = paired_hosp_bootstrap(y_s, h_s, p_ref, p_tgt, seed=BOOTSTRAP_SEED + 300 + len(eq_rows))
        eq_rows.append({
            "comparison_regime": "ZeroExclusion_FedAvgM_vs_TeachingOnly",
            "target_stratum": sname,
            "n_eval": m_tgt["n_eval"],
            "n_hospitals": m_tgt["n_hospitals"],
            "n_deaths": m_tgt["n_deaths"],
            "ref_brier_patient": m_ref["brier_patient"],
            "tgt_brier_patient": m_tgt["brier_patient"],
            "ref_brier_hosp": m_ref["brier_hosp_equal"],
            "tgt_brier_hosp": m_tgt["brier_hosp_equal"],
            "ref_auroc": m_ref["auroc"],
            "tgt_auroc": m_tgt["auroc"],
            "ref_citl": m_ref["citl"],
            "tgt_citl": m_tgt["citl"],
            "ref_cal_slope": m_ref["cal_slope"],
            "tgt_cal_slope": m_tgt["cal_slope"],
            "ref_oe": m_ref["o_over_e"],
            "tgt_oe": m_tgt["o_over_e"],
            "f5a_complete_pct": round(100.0 * float(df.loc[smask, "ok_f5a"].mean()), 2),
            **pb,
        })

    # Compare Zero-Exclusion vs Large-Hospital-Only (>=250 beds) on <250 beds community strata
    for sname, smask in [
        ("Community <100 beds (all)", df["beds_label"].eq("<100").to_numpy()),
        ("Community 100-249 beds (all)", df["beds_label"].eq("100 - 249").to_numpy()),
        ("Community <250 beds (all)", smallmed_mask),
    ]:
        y_s, h_s = y_all[smask], hids_all[smask]
        p_ref = pred_large_only[smask]
        p_tgt = pred_zeroexcl_f1[smask]
        m_ref = eval_metrics_row(y_s, h_s, p_ref)
        m_tgt = eval_metrics_row(y_s, h_s, p_tgt)
        pb = paired_hosp_bootstrap(y_s, h_s, p_ref, p_tgt, seed=BOOTSTRAP_SEED + 400 + len(eq_rows))
        eq_rows.append({
            "comparison_regime": "ZeroExclusion_FedAvgM_vs_Large250PlusOnly",
            "target_stratum": sname,
            "n_eval": m_tgt["n_eval"],
            "n_hospitals": m_tgt["n_hospitals"],
            "n_deaths": m_tgt["n_deaths"],
            "ref_brier_patient": m_ref["brier_patient"],
            "tgt_brier_patient": m_tgt["brier_patient"],
            "ref_brier_hosp": m_ref["brier_hosp_equal"],
            "tgt_brier_hosp": m_tgt["brier_hosp_equal"],
            "ref_auroc": m_ref["auroc"],
            "tgt_auroc": m_tgt["auroc"],
            "ref_citl": m_ref["citl"],
            "tgt_citl": m_tgt["citl"],
            "ref_cal_slope": m_ref["cal_slope"],
            "tgt_cal_slope": m_tgt["cal_slope"],
            "ref_oe": m_ref["o_over_e"],
            "tgt_oe": m_tgt["o_over_e"],
            "f5a_complete_pct": round(100.0 * float(df.loc[smask, "ok_f5a"].mean()), 2),
            **pb,
        })

    eq_df = pd.DataFrame(eq_rows)
    assert_privacy_clean(eq_df, "a46_hf_teaching_to_community_equity")
    eq_df.to_csv(pub_dir / "a46_hf_teaching_to_community_equity.csv", index=False)
    print(f"[Audit 3/4 done] Teaching/Large-Only vs Zero-Exclusion equity ({perf_counter() - t0:.1f}s)", flush=True)

    # =========================================================================
    # AUDIT 4: Patient Demographic & Institutional Subgroup Fairness
    #   4a: Full N=8,826 5-fold hospital-CV (ZeroExclusion_FedAvgM_F1 & Central)
    #   4b: Exact A39/A40 hospital_cv (N=6,168, 196 hosps) for F1 FedAvgM & F5a_pure
    # =========================================================================
    fair_rows = []
    subgroups_8826 = [
        ("Overall", "All HF (N=8,826)", np.ones(len(df), dtype=bool)),
        ("Age", "<65", df["age_group"].eq("<65").to_numpy()),
        ("Age", "65-79", df["age_group"].eq("65-79").to_numpy()),
        ("Age", ">=80", df["age_group"].eq(">=80").to_numpy()),
        ("Sex", "Female", df["sex_label"].eq("Female").to_numpy()),
        ("Sex", "Male", df["sex_label"].eq("Male").to_numpy()),
        ("TeachingStatus", "Teaching", df["teaching_label"].eq("Teaching").to_numpy()),
        ("TeachingStatus", "Non-Teaching", df["teaching_label"].eq("Non-Teaching").to_numpy()),
        ("BedCapacity", "<100", df["beds_label"].eq("<100").to_numpy()),
        ("BedCapacity", "100 - 249", df["beds_label"].eq("100 - 249").to_numpy()),
        ("BedCapacity", "250 - 499", df["beds_label"].eq("250 - 499").to_numpy()),
        ("BedCapacity", ">= 500", df["beds_label"].eq(">= 500").to_numpy()),
        ("Region", "Midwest", df["region_label"].eq("Midwest").to_numpy()),
        ("Region", "South", df["region_label"].eq("South").to_numpy()),
        ("Region", "West", df["region_label"].eq("West").to_numpy()),
        ("Region", "Northeast", df["region_label"].eq("Northeast").to_numpy()),
        ("APACHEStatus", "Zero-APACHE Hospitals (14)", df["is_zero_apache_hosp"].to_numpy()),
        ("APACHEStatus", "APACHE-Reporting Hospitals (182)", (~df["is_zero_apache_hosp"]).to_numpy()),
    ]
    for grp, val, smask in subgroups_8826:
        y_s, h_s = y_all[smask], hids_all[smask]
        for mname, p_s in [("ZeroExclusion_FedAvgM_F1_hcv5", pred_zeroexcl_f1[smask]), ("Central_F1_hcv5", pred_zeroexcl_cen[smask])]:
            m = eval_metrics_row(y_s, h_s, p_s)
            ci = single_hosp_bootstrap(y_s, h_s, p_s, seed=BOOTSTRAP_SEED + 500 + len(fair_rows))
            fair_rows.append({
                "cohort_scope": "Full_8826_5fold_HospCV",
                "model": mname,
                "subgroup_axis": grp,
                "subgroup_value": val,
                "mortality_pct": round(100.0 * float(y_s.mean()), 2),
                **m,
                **ci,
            })

    # Also evaluate exact A39 FedAvgM & A40 F5a_pure on A39/A40 hospital_cv (N=6,168, 196 hosps)
    a39_p = pd.read_csv(
        eicu_dir / "eicu_A39_fl_optimizer_ablation/private_predictions/preds_hospital_cv.csv.gz",
        usecols=[ID, "E5_q100_fedavgm_R150_cal", "central_cal"],
    )
    a40_p = pd.read_csv(
        eicu_dir / "eicu_A40_feature_pareto/private_predictions/preds_B1_full_hospital_cv.csv.gz",
        usecols=[ID, "F1_min13_cal", "F5a_aps_on_F1_pure_cal"],
    )
    hcv_df = df.merge(a39_p, on=ID, how="inner").merge(a40_p, on=ID, how="inner")
    assert len(hcv_df) == 6168, f"Expected 6168 A39/A40 hcv rows, got {len(hcv_df)}"
    y_hcv = hcv_df["event"].eq(1).to_numpy(dtype=int)
    h_hcv = hcv_df["hospitalid"].to_numpy(dtype=int)

    for grp, val, smask in [
        ("Overall", "All HCV (N=6,168)", np.ones(len(hcv_df), dtype=bool)),
        ("Age", "<65", hcv_df["age_group"].eq("<65").to_numpy()),
        ("Age", "65-79", hcv_df["age_group"].eq("65-79").to_numpy()),
        ("Age", ">=80", hcv_df["age_group"].eq(">=80").to_numpy()),
        ("Sex", "Female", hcv_df["sex_label"].eq("Female").to_numpy()),
        ("Sex", "Male", hcv_df["sex_label"].eq("Male").to_numpy()),
        ("TeachingStatus", "Teaching", hcv_df["teaching_label"].eq("Teaching").to_numpy()),
        ("TeachingStatus", "Non-Teaching", hcv_df["teaching_label"].eq("Non-Teaching").to_numpy()),
        ("BedCapacity", "<100", hcv_df["beds_label"].eq("<100").to_numpy()),
        ("BedCapacity", "100 - 249", hcv_df["beds_label"].eq("100 - 249").to_numpy()),
        ("BedCapacity", "250 - 499", hcv_df["beds_label"].eq("250 - 499").to_numpy()),
        ("BedCapacity", ">= 500", hcv_df["beds_label"].eq(">= 500").to_numpy()),
        ("APACHEStatus", "Zero-APACHE Hospitals (14)", hcv_df["is_zero_apache_hosp"].to_numpy()),
        ("APACHEStatus", "APACHE-Reporting Hospitals (182)", (~hcv_df["is_zero_apache_hosp"]).to_numpy()),
    ]:
        y_s, h_s = y_hcv[smask], h_hcv[smask]
        for mname, col in [
            ("A39_FedAvgM_F1_cal", "E5_q100_fedavgm_R150_cal"),
            ("A40_F5a_aps_pure_cal", "F5a_aps_on_F1_pure_cal"),
        ]:
            p_s = hcv_df.loc[smask, col].to_numpy(dtype=float)
            m = eval_metrics_row(y_s, h_s, p_s)
            ci = single_hosp_bootstrap(y_s, h_s, p_s, seed=BOOTSTRAP_SEED + 700 + len(fair_rows))
            fair_rows.append({
                "cohort_scope": "A39_A40_HCV_6168",
                "model": mname,
                "subgroup_axis": grp,
                "subgroup_value": val,
                "mortality_pct": round(100.0 * float(y_s.mean()), 2),
                **m,
                **ci,
            })

    fair_df = pd.DataFrame(fair_rows)
    assert_privacy_clean(fair_df, "a46_hf_demographic_subgroup_fairness")
    fair_df.to_csv(pub_dir / "a46_hf_demographic_subgroup_fairness.csv", index=False)

    # Write manifest & checksums
    files_meta = write_checksums(pub_dir, out_root)
    manifest = {
        "experiment_id": "A46_hf_regional_and_equity_audit",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "cohort_n": 8826,
        "cohort_hospitals": 196,
        "zero_apache_hospitals_n": 14,
        "bootstrap_B": BOOTSTRAP_B,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "elapsed_seconds": round(perf_counter() - t0, 2),
        "public_files": files_meta,
    }
    assert_json_privacy_clean(manifest, "manifest")
    (pub_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Audit 4/4 done] Demographic & APACHE subgroup fairness ({perf_counter() - t0:.1f}s)", flush=True)
    print(f"[DONE A46] elapsed={perf_counter() - t0:.1f}s -> {pub_dir}", flush=True)
    if args.compare_ref:
        compare_against_ref(pub_dir, Path(args.compare_ref))


if __name__ == "__main__":
    main()
