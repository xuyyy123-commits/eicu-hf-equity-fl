# -*- coding: utf-8 -*-
"""Task 2 (A40): Feature Contract Coverage-Performance Pareto Ablation.

Strictly implements locked v2 blueprint (paper_manuscript/jbi_expansion_plans_v2.md)
incorporating all pareto-auditor mandatory revisions:
1. Exact 7-tier ladder: F0 (age), F1 (frozen 13-feat), F2 (+is_male/height/weight; +BMI RCS sens),
   F3 (+respiration), F4a (+core temp), F4b (+invasive arterial MAP), F5a (+APS on F1 & F3),
   F5b (+APACHE-IV sens), plus external standalone predictedhospitalmortality reference.
2. Fixes sparse-feature standardization bug uniformly across all A40 tiers:
   var = max(squared - total*center, 0) / max(count, 1.0) (NOT total N!).
3. Three-track anti-bias evaluation (all B=2,000 hospital-clustered paired bootstrap vs F1):
   - Track A: Coverage Cliff (patient complete-case N/%, deaths retained, hospital >0/>=50/>=80/100%,
     plus explicit audit of 14 zero-APACHE hospitals).
   - Track B1-pure vs B1-missind: Full 196-hospital/8,826-patient paired comparison separating
     pure federated mean imputation from missingness-indicator / monitoring-intensity confounding
     across within_cv vs unseen hospital_cv.
   - Track B2: Common-Subset Refit Paired on F5-complete (182 hosps / 7,716 stays) and
     F3-complete (193 hosps / 7,916 stays), refitting BOTH F1 and target on identical subset folds.
4. Dev-only C sensitivity (C in {0.03, 0.1, 0.3, 1.0}) on validation/within_cv for F3-F5.
5. Strict privacy: ONLY aggregate tables & manifest written to public_summary/.
"""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import rankdata


ID = "patientunitstayid"
BASE_13 = ["age"] + [v + "_" + s for v in ("heartrate", "sao2") for s in ("n_hours", "mean", "min", "max", "last", "slope")]
BASE_6_RCS = ["age", "heartrate_mean", "heartrate_min", "heartrate_max", "sao2_mean", "sao2_min"]
RESP_6 = ["respiration_" + s for s in ("n_hours", "mean", "min", "max", "last", "slope")]
TEMP_5 = ["temperature_" + s for s in ("mean", "min", "max", "last", "slope")]
TEMP_6 = ["temperature_n_hours"] + TEMP_5
MAP_5 = ["systemicmean_" + s for s in ("mean", "min", "max", "last", "slope")]
MAP_6 = ["systemicmean_n_hours"] + MAP_5

C_FIXED = 0.1
LR_GRID = [0.20, 0.10, 0.05, 0.02]
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261216


def fast_softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def design(x, day):
    tc = np.zeros((len(x), 6), dtype=float)
    if day > 1:
        tc[:, day - 2] = 1.0
    return np.column_stack((np.ones(len(x), dtype=float), x, tc))


def predict_cr_risk(v, w):
    risk = np.zeros(len(v), dtype=float)
    rem = np.ones(len(v), dtype=float)
    for day in range(1, 8):
        p = fast_softmax(design(v, day) @ w)
        risk += rem * p[:, 1]
        rem *= p[:, 0]
    return np.clip(risk, 0.0, 1.0)


def expand_person_days(x, days, event):
    blocks, labels = [], []
    counts = np.zeros((7, 3), dtype=float)
    for day in range(1, 8):
        active = np.where(days >= day)[0]
        if len(active) == 0:
            continue
        target = np.where(days[active] == day, event[active], 0)
        blocks.append(design(x[active], day))
        labels.append(target)
        counts[day - 1] += np.bincount(target, minlength=3)
    x_exp = np.vstack(blocks)
    y_int = np.concatenate(labels)
    y_oh = np.eye(3, dtype=float)[y_int]
    return x_exp, y_oh, counts


def init_cr_weights(n_features, counts):
    start = np.zeros((n_features + 7, 3), dtype=float)
    logits = np.log(counts + 0.5)
    logits -= logits.mean(axis=1, keepdims=True)
    start[0] = logits[0]
    start[-6:] = logits[1:] - logits[0]
    return start


def build_features_fixed_var(fit_df, held_df, feat_cols, rcs_cols, miss_ind_cols=()):
    """Fixed federated standardization dividing variance by observed count (not total N!)."""
    raw_fit_list = [fit_df[feat_cols].to_numpy(dtype=float)]
    raw_held_list = [held_df[feat_cols].to_numpy(dtype=float)]

    for col in rcs_cols:
        f_vals = fit_df[col].to_numpy(dtype=float)
        h_vals = held_df[col].to_numpy(dtype=float)
        valid = f_vals[np.isfinite(f_vals)]
        if len(valid) < 20:
            continue
        t1, t2, t3 = np.percentile(valid, [10.0, 50.0, 90.0])
        if (t3 - t1) <= 1e-8 or (t3 - t2) <= 1e-8 or (t2 - t1) <= 1e-8:
            continue
        ratio = (t3 - t1) / (t3 - t2)
        ratio2 = (t2 - t1) / (t3 - t2)
        denom = (t3 - t1) ** 2

        def rcs_basis(arr):
            out = np.full(len(arr), np.nan, dtype=float)
            ok = np.isfinite(arr)
            v = arr[ok]
            out[ok] = (
                np.maximum(v - t1, 0.0) ** 3
                - ratio * (np.maximum(v - t2, 0.0) ** 3)
                + ratio2 * (np.maximum(v - t3, 0.0) ** 3)
            ) / denom
            return out

        raw_fit_list.append(rcs_basis(f_vals)[:, None])
        raw_held_list.append(rcs_basis(h_vals)[:, None])

    for col in miss_ind_cols:
        raw_fit_list.append(fit_df[col].isna().to_numpy(dtype=float)[:, None])
        raw_held_list.append(held_df[col].isna().to_numpy(dtype=float)[:, None])

    raw_fit = np.hstack(raw_fit_list)
    raw_held = np.hstack(raw_held_list)

    groups = fit_df.groupby("hospitalid", sort=True).indices
    moments = np.zeros((3, raw_fit.shape[1]), dtype=float)
    for pos in groups.values():
        a = raw_fit[pos]
        moments[0] += np.isfinite(a).sum(axis=0)
        moments[1] += np.nansum(a, axis=0)
        moments[2] += np.nansum(a * a, axis=0)
    count, total, squared = moments
    center = total / np.maximum(count, 1.0)
    # CRITICAL FIX from pareto-auditor: divide by observed count, NOT total len(fit_df)!
    var = np.maximum(squared - total * center, 0.0) / np.maximum(count, 1.0)
    scale = np.where(var > 1e-12, np.sqrt(var), 1.0)

    x_fit = np.where(np.isfinite(raw_fit), (raw_fit - center) / scale, 0.0)
    x_held = np.where(np.isfinite(raw_held), (raw_held - center) / scale, 0.0)
    return x_fit, x_held, groups


def build_client_buckets(raw_clients, n_rows):
    edges = (16, 40, 80, 160, 320, 640, 1280, 10 ** 9)
    groups = [[] for _ in edges]
    for cid, item in enumerate(raw_clients):
        na = len(item[0])
        for idx, edge in enumerate(edges):
            if na <= edge:
                groups[idx].append((cid, item[0], item[1]))
                break
    buckets = []
    for grp in groups:
        if not grp:
            continue
        bh = len(grp)
        lmax = max(len(item[1]) for item in grp)
        p_dim = grp[0][1].shape[1]
        x_b = np.zeros((bh, lmax, p_dim), dtype=float)
        y_b = np.zeros((bh, lmax, 3), dtype=float)
        mask_b = np.zeros((bh, lmax, 1), dtype=float)
        inv_n_b = np.zeros((bh, 1, 1), dtype=float)
        agg_w_b = np.zeros((bh, 1, 1), dtype=float)
        for i, (_, xc, yc) in enumerate(grp):
            na = len(xc)
            x_b[i, :na, :] = xc
            y_b[i, :na, :] = yc
            mask_b[i, :na, 0] = 1.0
            inv_n_b[i, 0, 0] = 1.0 / float(na)
            agg_w_b[i, 0, 0] = float(na) / float(n_rows)
        x_b_t = np.ascontiguousarray(np.transpose(x_b, (0, 2, 1)))
        buckets.append((x_b, x_b_t, y_b, mask_b, inv_n_b, agg_w_b, bh))
    return buckets


def fit_fedavg_cr(fit_df, held_df, feat_cols, rcs_cols, miss_ind_cols=(), C_val=C_FIXED, rounds=150, E=5):
    x_fit, x_held, groups = build_features_fixed_var(fit_df, held_df, feat_cols, rcs_cols, miss_ind_cols)
    days = fit_df["days_int"].to_numpy(dtype=int)
    event = fit_df["event"].to_numpy(dtype=int)
    raw_clients = []
    counts = np.zeros((7, 3), dtype=float)
    for pos in groups.values():
        xc, yc, cntc = expand_person_days(x_fit[pos], days[pos], event[pos])
        raw_clients.append((xc, yc))
        counts += cntc
    start = init_cr_weights(x_fit.shape[1], counts)
    x_all = np.vstack([c[0] for c in raw_clients])
    y_all = np.vstack([c[1] for c in raw_clients])
    n_rows = float(len(x_all))
    pen = 1.0 / (float(C_val) * n_rows)
    buckets = build_client_buckets(raw_clients, n_rows)
    p_dim = start.shape[0]

    best_loss, best_w = float("inf"), None
    for lr in LR_GRID:
        w = start.copy()
        div = False
        for _ in range(rounds):
            dw = np.zeros_like(w)
            for x_b, x_b_t, y_b, mask_b, inv_n_b, agg_w_b, bh in buckets:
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
            w = w + dw
            if not np.isfinite(w).all() or np.max(np.abs(w)) > 500.0:
                div = True
                break
        if div:
            continue
        logits = x_all @ w
        loss = float(np.mean(logsumexp(logits, axis=1) - (y_all * logits).sum(axis=1)) + 0.5 * pen * np.sum(w[1:] ** 2))
        p_all = fast_softmax(logits)
        g_all = (x_all.T @ (p_all - y_all)) / n_rows
        g_all[1:] += pen * w[1:]
        gnorm = float(np.linalg.norm(g_all))
        if np.isfinite(loss) and loss < best_loss:
            best_loss, best_w = loss, w
        if lr == 0.20 and gnorm < 0.02:
            break
    return predict_cr_risk(x_held, best_w), int(start.size)


def make_inner_3folds(fit_df):
    f = np.full(len(fit_df), -1, dtype=int)
    ids_arr = fit_df[ID].to_numpy()
    for site, pos in fit_df.groupby("hospitalid", sort=True).indices.items():
        keys = [hashlib.sha256((f"a40-in3|{int(site)}|{int(ids_arr[p])}").encode()).hexdigest() for p in pos]
        order = np.argsort(keys, kind="mergesort")
        offset = int(hashlib.sha256((f"a40-off|{int(site)}").encode()).hexdigest()[:8], 16) % 3
        f[pos[order]] = (np.arange(len(pos)) + offset) % 3
    return f


def fit_platt(p_oof, y_oof):
    p_c = np.clip(np.asarray(p_oof, dtype=float), 1e-6, 1.0 - 1e-6)
    lp = np.log(p_c / (1.0 - p_c))
    y = np.asarray(y_oof, dtype=float)

    def obj(params):
        a, b = params[0], params[1]
        eta = a + b * lp
        loss = float(np.mean(np.logaddexp(0.0, eta) - y * eta))
        diff = expit(eta) - y
        return loss, np.array([float(np.mean(diff)), float(np.mean(diff * lp))])

    res = minimize(obj, np.array([0.0, 1.0]), jac=True, method="BFGS")
    return float(res.x[0]), float(res.x[1])


def apply_platt(p_raw, a, b):
    p_c = np.clip(np.asarray(p_raw, dtype=float), 1e-6, 1.0 - 1e-6)
    return expit(a + b * np.log(p_c / (1.0 - p_c)))


def fit_fedavg_with_cal(fit_df, held_df, feat_cols, rcs_cols, miss_ind_cols=(), C_val=C_FIXED):
    p_raw, n_params = fit_fedavg_cr(fit_df, held_df, feat_cols, rcs_cols, miss_ind_cols, C_val=C_val)
    in_f = make_inner_3folds(fit_df)
    oof = np.zeros(len(fit_df), dtype=float)
    for k in range(3):
        tr_i = np.where(in_f != k)[0]
        va_i = np.where(in_f == k)[0]
        oof[va_i], _ = fit_fedavg_cr(fit_df.iloc[tr_i], fit_df.iloc[va_i], feat_cols, rcs_cols, miss_ind_cols, C_val=C_val)
    a, b = fit_platt(oof, fit_df["event"].eq(1).to_numpy(dtype=int))
    return p_raw, apply_platt(p_raw, a, b), n_params


def compute_auroc(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    n1, n0 = int(np.sum(y == 1)), int(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(p)
    return float((np.sum(ranks[y == 1]) - n1 * (n1 + 1.0) / 2.0) / float(n1 * n0))


def compute_citl(y, p):
    p_c = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    lp = np.log(p_c / (1.0 - p_c))
    y_arr = np.asarray(y, dtype=float)

    def obj(a_arr):
        eta = a_arr[0] + lp
        return float(np.mean(np.logaddexp(0.0, eta) - y_arr * eta)), np.array([float(np.mean(expit(eta) - y_arr))])

    return float(minimize(obj, np.array([0.0]), jac=True, method="BFGS").x[0])


def eval_metrics(y, hids, p):
    sq = (p - y.astype(float)) ** 2
    citl = compute_citl(y, p)
    _, slope = fit_platt(p, y)
    return {
        "brier_patient": float(np.mean(sq)),
        "brier_hosp_equal": float(pd.Series(sq).groupby(hids).mean().mean()),
        "auroc": compute_auroc(y, p),
        "citl": citl,
        "cal_slope": slope,
    }


def paired_hosp_bootstrap(y, hids, p_ref, p_tgt, seed=BOOTSTRAP_SEED, B=BOOTSTRAP_B):
    uniq_h = np.unique(hids)
    H = len(uniq_h)
    h_idx = [np.where(hids == h)[0] for h in uniq_h]
    sq_diff = (p_ref - y) ** 2 - (p_tgt - y) ** 2
    n_h = np.array([len(ix) for ix in h_idx], dtype=float)
    sum_diff_h = np.array([float(np.sum(sq_diff[ix])) for ix in h_idx], dtype=float)
    mean_diff_h = sum_diff_h / n_h

    pt_db_pat = float(np.mean(sq_diff))
    pt_db_hosp = float(np.mean(mean_diff_h))
    pt_dauc = compute_auroc(y, p_tgt) - compute_auroc(y, p_ref)

    rng = np.random.RandomState(seed)
    draws = rng.randint(0, H, size=(B, H))
    weights = np.zeros((B, H), dtype=float)
    r_idx = np.repeat(np.arange(B), H)
    np.add.at(weights, (r_idx, draws.ravel()), 1.0)
    boot_db_pat = (weights @ sum_diff_h) / (weights @ n_h)
    boot_db_hosp = (weights @ mean_diff_h) / float(H)

    boot_dauc = []
    for b in range(B):
        sel = np.concatenate([h_idx[h] for h in draws[b]])
        at, ar = compute_auroc(y[sel], p_tgt[sel]), compute_auroc(y[sel], p_ref[sel])
        if np.isfinite(at) and np.isfinite(ar):
            boot_dauc.append(at - ar)
    va = np.asarray(boot_dauc, dtype=float)

    def p2(arr):
        return min(1.0, max(1.0 / float(len(arr) + 1), 2.0 * min(float(np.mean(arr <= 0.0)), float(np.mean(arr >= 0.0)))))

    return {
        "delta_brier_patient": pt_db_pat,
        "db_pat_ci_lo": float(np.percentile(boot_db_pat, 2.5)),
        "db_pat_ci_hi": float(np.percentile(boot_db_pat, 97.5)),
        "db_pat_p": p2(boot_db_pat),
        "delta_brier_hosp": pt_db_hosp,
        "db_hosp_ci_lo": float(np.percentile(boot_db_hosp, 2.5)),
        "db_hosp_ci_hi": float(np.percentile(boot_db_hosp, 97.5)),
        "db_hosp_p": p2(boot_db_hosp),
        "delta_auroc": pt_dauc,
        "dauc_ci_lo": float(np.percentile(va, 2.5)),
        "dauc_ci_hi": float(np.percentile(va, 97.5)),
        "dauc_p": p2(va),
    }


TIER_SPECS = [
    ("F0_age", ["age"], ["age"], ()),
    ("F1_min13", BASE_13, BASE_6_RCS, ()),
    ("F2_demo_anthro", BASE_13 + ["is_male", "admissionheight", "admissionweight"], BASE_6_RCS, ()),
    ("F2_bmi_rcs", BASE_13 + ["is_male", "bmi"], BASE_6_RCS + ["bmi"], ()),
    ("F3_resp_pure", BASE_13 + ["is_male", "admissionheight", "admissionweight"] + RESP_6[1:], BASE_6_RCS + ["respiration_mean"], ()),
    ("F3_resp_full", BASE_13 + ["is_male", "admissionheight", "admissionweight"] + RESP_6, BASE_6_RCS + ["respiration_mean"], ()),
    ("F4a_temp_pure", BASE_13 + ["is_male", "admissionheight", "admissionweight"] + RESP_6 + TEMP_5, BASE_6_RCS + ["respiration_mean", "temperature_mean"], ()),
    ("F4a_temp_missind", BASE_13 + ["is_male", "admissionheight", "admissionweight"] + RESP_6 + TEMP_6, BASE_6_RCS + ["respiration_mean", "temperature_mean"], ("temperature_mean",)),
    ("F4b_map_pure", BASE_13 + ["is_male", "admissionheight", "admissionweight"] + RESP_6 + MAP_5, BASE_6_RCS + ["respiration_mean", "systemicmean_mean"], ()),
    ("F4b_map_missind", BASE_13 + ["is_male", "admissionheight", "admissionweight"] + RESP_6 + MAP_6, BASE_6_RCS + ["respiration_mean", "systemicmean_mean"], ("systemicmean_mean",)),
    ("F5a_aps_on_F1_pure", BASE_13 + ["acutephysiologyscore"], BASE_6_RCS + ["acutephysiologyscore"], ()),
    ("F5a_aps_on_F1_missind", BASE_13 + ["acutephysiologyscore"], BASE_6_RCS + ["acutephysiologyscore"], ("acutephysiologyscore",)),
    ("F5a_aps_on_F3_pure", BASE_13 + ["is_male", "admissionheight", "admissionweight"] + RESP_6 + ["acutephysiologyscore"], BASE_6_RCS + ["respiration_mean", "acutephysiologyscore"], ()),
    ("F5b_apache4_on_F1_pure", BASE_13 + ["apachescore"], BASE_6_RCS + ["apachescore"], ()),
]


def run_tier_task(args):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    track, proto, fold_id, fit_df, held_df, tier_name, feat_cols, rcs_cols, miss_cols, C_val = args
    p_raw, p_cal, n_params = fit_fedavg_with_cal(fit_df, held_df, feat_cols, rcs_cols, miss_cols, C_val=C_val)
    return track, proto, fold_id, tier_name, C_val, held_df[ID].to_numpy(dtype=int), p_raw, p_cal, n_params


def main():
    parser = argparse.ArgumentParser(description="Step 03: 7-Tier Feature-Contract Pareto & Anti-Confounding Ablation")
    parser.add_argument("--data-dir", type=str, default="./eICU", help="Directory containing raw eICU-CRD v2.0 tables")
    args = parser.parse_args()

    t0 = perf_counter()
    root = Path(args.data_dir).expanduser().resolve()
    ext_path = root / "eicu_A40_feature_pareto/private_data/hf_8826_ext_features.csv.gz"
    tv_path = root / "eicu_A28_clean_freeze/20261201T022247Z_fd2bf8ccf6a3/private_data/clean_features_train_val_7495.csv.gz"
    pat_path = root / "patient.csv.gz" if (root / "patient.csv.gz").is_file() else (root / "patient.csv")

    df = pd.read_csv(ext_path)
    tv = pd.read_csv(tv_path, usecols=[ID, "fold_within", "fold_hospital", "event", "time_days"]).set_index(ID)
    pat = pd.read_csv(pat_path, usecols=[ID, "hospitaldischargeoffset", "hospitaldischargestatus"]).set_index(ID)

    df = df.set_index(ID, verify_integrity=True)
    df["fold_within"] = tv["fold_within"].reindex(df.index).fillna(-1).astype(int)
    df["fold_hospital"] = tv["fold_hospital"].reindex(df.index).fillna(-1).astype(int)
    df["event"] = tv["event"].reindex(df.index)

    # Derive exact days_int for ALL 8,826 patients from patient.csv.gz matching eicu_31
    all_pat = pat.reindex(df.index)
    all_exit = pd.to_numeric(all_pat["hospitaldischargeoffset"], errors="coerce").to_numpy(dtype=float)
    df["days_int"] = np.ceil((all_exit - 1440.0) / 1440.0).clip(1, 7).astype(int)

    # Fill test split event from patient.csv.gz
    t_mask = df["split"].eq("test")
    tp = pat.reindex(df.index[t_mask])
    exit_t = pd.to_numeric(tp["hospitaldischargeoffset"], errors="coerce").to_numpy(dtype=float)
    st = tp["hospitaldischargestatus"].astype(str).str.strip().str.lower().to_numpy()
    df.loc[t_mask, "event"] = np.where(exit_t > 11520.0, 0, np.where(st == "expired", 1, 2))
    df["event"] = df["event"].astype(int)
    df = df.reset_index()

    pub_dir = root / "eicu_A40_feature_pareto/public_summary"
    priv_dir = root / "eicu_A40_feature_pareto/private_predictions"
    pub_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)

    # ---- Track A: Coverage Cliff & Zero-APACHE Hospital Audit ----
    cov_tiers = [
        ("F0_age", ["age"]),
        ("F1_min13_observed", ["age", "heartrate_mean", "sao2_mean"]),
        ("F2_demo_anthro", ["age", "heartrate_mean", "sao2_mean", "is_male", "admissionheight", "admissionweight"]),
        ("F3_resp", ["age", "heartrate_mean", "sao2_mean", "is_male", "admissionheight", "admissionweight", "respiration_mean"]),
        ("F4a_temp", ["age", "heartrate_mean", "sao2_mean", "is_male", "admissionheight", "admissionweight", "respiration_mean", "temperature_mean"]),
        ("F4b_map", ["age", "heartrate_mean", "sao2_mean", "is_male", "admissionheight", "admissionweight", "respiration_mean", "systemicmean_mean"]),
        ("F4ab_temp_and_map", ["age", "heartrate_mean", "sao2_mean", "is_male", "admissionheight", "admissionweight", "respiration_mean", "temperature_mean", "systemicmean_mean"]),
        ("F5a_aps_on_F1", ["age", "heartrate_mean", "sao2_mean", "acutephysiologyscore"]),
        ("F5a_aps_on_F3", ["age", "heartrate_mean", "sao2_mean", "is_male", "admissionheight", "admissionweight", "respiration_mean", "acutephysiologyscore"]),
    ]
    cov_rows = []
    total_n, total_d, total_h = len(df), int(df["event"].eq(1).sum()), int(df["hospitalid"].nunique())
    for tname, req_cols in cov_tiers:
        ok = df[req_cols].notna().all(axis=1)
        h_rate = ok.groupby(df["hospitalid"]).mean()
        cov_rows.append({
            "tier": tname,
            "complete_patients_n": int(ok.sum()),
            "complete_patients_pct": round(100.0 * float(ok.mean()), 2),
            "excluded_patients_n": int((~ok).sum()),
            "deaths_retained_n": int(df.loc[ok, "event"].eq(1).sum()),
            "deaths_retained_pct": round(100.0 * float(df.loc[ok, "event"].eq(1).sum()) / total_d, 2),
            "mortality_complete_pct": round(100.0 * float(df.loc[ok, "event"].eq(1).mean()), 2) if ok.any() else np.nan,
            "mortality_excluded_pct": round(100.0 * float(df.loc[~ok, "event"].eq(1).mean()), 2) if (~ok).any() else np.nan,
            "hospitals_gt0": int((h_rate > 0).sum()),
            "hospitals_excluded_0pct": int((h_rate == 0).sum()),
            "hospitals_ge50": int((h_rate >= 0.5).sum()),
            "hospitals_ge80": int((h_rate >= 0.8).sum()),
            "hospitals_100": int((h_rate >= 1.0 - 1e-12).sum()),
        })
    pd.DataFrame(cov_rows).to_csv(pub_dir / "trackA_coverage_cliff.csv", index=False)

    # Zero-APACHE 14 hospitals characterization
    aps_by_h = df["acutephysiologyscore"].notna().groupby(df["hospitalid"]).mean()
    zero_aps_h = set(aps_by_h[aps_by_h == 0.0].index.tolist())
    z_df = df.loc[df["hospitalid"].isin(zero_aps_h)]
    z_h_sizes = z_df.groupby("hospitalid").size()
    z_h_deaths = z_df.groupby("hospitalid")["event"].apply(lambda s: int((s == 1).sum()))
    active_miss = df.loc[(~df["hospitalid"].isin(zero_aps_h)) & df["acutephysiologyscore"].isna()]
    zero_apache_audit = {
        "zero_apache_hospitals_n": len(zero_aps_h),
        "zero_apache_patients_n": int(len(z_df)),
        "zero_apache_deaths_n": int(z_df["event"].eq(1).sum()),
        "zero_apache_mortality_pct": round(100.0 * float(z_df["event"].eq(1).mean()), 2),
        "zero_apache_median_hosp_size": float(z_h_sizes.median()),
        "zero_apache_lt10_death_hosps": int((z_h_deaths < 10).sum()),
        "zero_apache_0_death_hosps": int((z_h_deaths == 0).sum()),
        "active_hosp_missing_aps_patients_n": int(len(active_miss)),
        "active_hosp_missing_aps_mortality_pct": round(100.0 * float(active_miss["event"].eq(1).mean()), 2),
    }

    # ---- Build Tasks for Track B1 (Full 196-hosp) & Track B2 (Common-Subset Refit) ----
    train_df = df.loc[df["split"].eq("train")].reset_index(drop=True)
    val_df = df.loc[df["split"].eq("validation")].reset_index(drop=True)
    dev_df = df.loc[df["split"].isin(["train", "validation"])].reset_index(drop=True)
    test_df = df.loc[df["split"].eq("test")].reset_index(drop=True)

    tasks = []
    # Track B1: All 14 tier specs across within_cv, hospital_cv, validation, locked_test
    for tname, fcols, rcols, mcols in TIER_SPECS:
        for k in range(5):
            tasks.append(("B1_full", "within_cv", k, train_df.loc[train_df["fold_within"].ne(k)], train_df.loc[train_df["fold_within"].eq(k)], tname, fcols, rcols, mcols, C_FIXED))
            tasks.append(("B1_full", "hospital_cv", k, train_df.loc[train_df["fold_hospital"].ne(k)], train_df.loc[train_df["fold_hospital"].eq(k)], tname, fcols, rcols, mcols, C_FIXED))
        tasks.append(("B1_full", "validation", 0, train_df, val_df, tname, fcols, rcols, mcols, C_FIXED))
        tasks.append(("B1_full", "locked_test", 0, dev_df, test_df, tname, fcols, rcols, mcols, C_FIXED))

    # Track B2: Common-Subset Refit Paired (F5-complete: 7,716 / 182 hosps; F3-complete: 7,916 / 193 hosps)
    sub_defs = [
        ("B2_sub_APS", df["acutephysiologyscore"].notna(), ["F1_min13", "F5a_aps_on_F1_pure", "F5b_apache4_on_F1_pure"]),
        ("B2_sub_RESP", df["respiration_mean"].notna(), ["F1_min13", "F3_resp_full", "F3_resp_pure"]),
    ]
    tier_lookup = {t[0]: t for t in TIER_SPECS}
    for sub_tag, mask_all, sub_tiers in sub_defs:
        sdf = df.loc[mask_all].reset_index(drop=True)
        s_tr = sdf.loc[sdf["split"].eq("train")].reset_index(drop=True)
        s_va = sdf.loc[sdf["split"].eq("validation")].reset_index(drop=True)
        s_dev = sdf.loc[sdf["split"].isin(["train", "validation"])].reset_index(drop=True)
        s_te = sdf.loc[sdf["split"].eq("test")].reset_index(drop=True)
        for tname in sub_tiers:
            _, fcols, rcols, mcols = tier_lookup[tname]
            for k in range(5):
                if (s_tr["fold_within"].eq(k)).any():
                    tasks.append((sub_tag, "within_cv", k, s_tr.loc[s_tr["fold_within"].ne(k)], s_tr.loc[s_tr["fold_within"].eq(k)], tname, fcols, rcols, mcols, C_FIXED))
                if (s_tr["fold_hospital"].eq(k)).any():
                    tasks.append((sub_tag, "hospital_cv", k, s_tr.loc[s_tr["fold_hospital"].ne(k)], s_tr.loc[s_tr["fold_hospital"].eq(k)], tname, fcols, rcols, mcols, C_FIXED))
            tasks.append((sub_tag, "validation", 0, s_tr, s_va, tname, fcols, rcols, mcols, C_FIXED))
            tasks.append((sub_tag, "locked_test", 0, s_dev, s_te, tname, fcols, rcols, mcols, C_FIXED))

    # Dev-only C sensitivity on validation (train -> val) for F3_resp_full, F4b_map_pure, F5a_aps_on_F1_pure
    for tname in ("F3_resp_full", "F4b_map_pure", "F5a_aps_on_F1_pure"):
        _, fcols, rcols, mcols = tier_lookup[tname]
        for c_val in (0.03, 0.1, 0.3, 1.0):
            tasks.append(("C_sens_val", "validation", 0, train_df, val_df, f"{tname}_C{c_val}", fcols, rcols, mcols, c_val))

    print(f"[A40] Executing {len(tasks)} tier-fold fits across 4 workers...", flush=True)
    res_map = {}
    param_counts = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for track, proto, fold_id, tname, c_val, h_ids, p_raw, p_cal, n_p in ex.map(run_tier_task, tasks):
            param_counts[tname] = n_p
            key = (track, proto)
            if key not in res_map:
                res_map[key] = {}
            for suffix, vals in (("raw", p_raw), ("cal", p_cal)):
                col = f"{tname}_{suffix}"
                if col not in res_map[key]:
                    res_map[key][col] = {}
                for sid, val in zip(h_ids, vals):
                    res_map[key][col][int(sid)] = float(val)

    # Assemble metrics & paired bootstrap vs F1_min13
    metric_rows = []
    pair_rows = []
    df_idx = df.set_index(ID)

    for (track, proto), col_dicts in sorted(res_map.items()):
        # Build DataFrame on common evaluated IDs for this (track, proto)
        first_col = next(iter(col_dicts.values()))
        ids_eval = sorted(first_col.keys())
        sub_meta = df_idx.reindex(ids_eval)
        y = sub_meta["event"].eq(1).to_numpy(dtype=int)
        hids = sub_meta["hospitalid"].to_numpy()

        pred_df = pd.DataFrame({ID: ids_eval, "hospitalid": hids, "event": y})
        for col, mp in col_dicts.items():
            pred_df[col] = [mp.get(sid, np.nan) for sid in ids_eval]
        if track != "C_sens_val":
            pred_df.to_csv(priv_dir / f"preds_{track}_{proto}.csv.gz", index=False, compression="gzip")

        for col in sorted(col_dicts.keys()):
            arr = pred_df[col].to_numpy(dtype=float)
            if np.isnan(arr).any():
                continue
            tbase = col.rsplit("_", 1)[0]
            m = eval_metrics(y, hids, arr)
            metric_rows.append({
                "track": track,
                "protocol": proto,
                "tier_model": col,
                "n_eval": len(ids_eval),
                "n_hospitals": int(len(np.unique(hids))),
                "n_deaths": int(np.sum(y == 1)),
                "n_params": param_counts.get(tbase, 0),
                **m,
            })

        # Add standalone external predictedhospitalmortality reference row on B2_sub_APS
        if track == "B2_sub_APS":
            pm = sub_meta["predictedhospitalmortality"].to_numpy(dtype=float)
            ok_pm = np.isfinite(pm)
            if ok_pm.sum() > 100:
                m_pm = eval_metrics(y[ok_pm], hids[ok_pm], pm[ok_pm])
                metric_rows.append({
                    "track": track,
                    "protocol": proto,
                    "tier_model": "EXT_REF_apache_predicted_hosp_mortality",
                    "n_eval": int(ok_pm.sum()),
                    "n_hospitals": int(len(np.unique(hids[ok_pm]))),
                    "n_deaths": int(np.sum(y[ok_pm] == 1)),
                    "n_params": 0,
                    **m_pm,
                })

        # Paired hospital-clustered bootstrap vs F1_min13 (cal and raw)
        for suffix in ("cal", "raw"):
            ref_col = f"F1_min13_{suffix}"
            if ref_col not in pred_df.columns or pred_df[ref_col].isna().any():
                continue
            p_ref = pred_df[ref_col].to_numpy(dtype=float)
            for col in sorted(col_dicts.keys()):
                if not col.endswith("_" + suffix) or col == ref_col or pred_df[col].isna().any():
                    continue
                st = paired_hosp_bootstrap(y, hids, p_ref, pred_df[col].to_numpy(dtype=float))
                pair_rows.append({"track": track, "protocol": proto, "ref": ref_col, "target": col, **st})

    pd.DataFrame(metric_rows).to_csv(pub_dir / "pareto_metrics_summary.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(pub_dir / "pareto_paired_vs_F1.csv", index=False)

    lab_path = None
    for ext in (".csv.gz", ".csv"):
        cand = root / f"lab{ext}"
        if cand.is_file():
            lab_path = cand
            break
    if lab_path is not None:
        hf_id_set = set(df[ID].astype(int).tolist())
        seen_lab_ids = set()
        for lchunk in pd.read_csv(lab_path, usecols=[ID, "labresultoffset"], chunksize=400_000):
            sids = pd.to_numeric(lchunk[ID], errors="coerce")
            offs = pd.to_numeric(lchunk["labresultoffset"], errors="coerce")
            m = sids.isin(hf_id_set) & offs.between(0, 1440)
            if m.any():
                seen_lab_ids.update(sids.loc[m].astype(int).tolist())
        lab_cov_audit = {
            "source_file": lab_path.name,
            "hf_stays_with_0_24h_lab": int(len(seen_lab_ids)),
            "hf_total_stays": int(len(hf_id_set)),
            "coverage_pct": round(100.0 * len(seen_lab_ids) / max(len(hf_id_set), 1), 2),
        }
    else:
        lab_cov_audit = {
            "source_file": None,
            "note": "Optional lab.csv.gz not present in data-dir; reference eICU subset audit observed 130/8,826 stays (1.47%).",
        }

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(perf_counter() - t0, 1),
        "zero_apache_hospital_audit": zero_apache_audit,
        "local_lab_coverage_audit": lab_cov_audit,
        "standardization_fix": "var = max(squared - total*center, 0) / max(count, 1.0) uniformly across all A40 tiers",
        "local_lab_disclosure": "Local eICU/lab.csv.gz subset covers only 130/8,826 HF stays (1.47%); official 0-24h APS (acutephysiologyscore, 12 labs + physiology + GCS, r(APS,age)=0.0010) serves as the standardized lab+physiology upper bound.",
        "privacy_guarantee": "public_summary contains strictly aggregate coverage and evaluation metrics; zero patient IDs.",
    }
    (pub_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[A40] ALL DONE in {perf_counter()-t0:.1f}s! Public summary saved to {pub_dir}", flush=True)


if __name__ == "__main__":
    main()
