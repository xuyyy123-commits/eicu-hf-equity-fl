# -*- coding: utf-8 -*-
"""Task 3 (A41): Second Sparse Clinical Cohort Cross-Task Generalization (eICU Sepsis).

Strictly implements locked v2 blueprint (paper_manuscript/jbi_expansion_plans_v2.md)
incorporating all cohort-auditor mandatory revisions:
1. Primary Cohort: Zero-HF-Overlap 0-24h ICD-only Sepsis (excluding all 9,009 HF uniquepids
   and bare R78.81 bacteremia: N=12,272, 193 hospitals, 1,350 7-day deaths [11.00%]).
2. Sensitivity Cohort: Full 0-24h ICD-only Sepsis (N=13,880, 194 hospitals, 1,542 deaths [11.11%]).
3. Strict Zero-Retuning Transfer of frozen HF hyperparameters:
   78-param 3-knot RCS on identical 6 SPLINE_VARS, C=0.1, E=5, R=150, lr=0.20 (with guard),
   M3b early-stop R=60, M3c partial q=0.25 (5 seeds [101..505]), L1b local CR-Linear (C=0.1,
   0-fallback), L2b LOO-selected Empirical Bayes counts, and M3 Central L-BFGS-B.
   Fold-internal refit artifacts: RCS knots, federated standardization, daily logit init,
   and inner-3-fold OOF Platt recalibration. Communication MB computed with actual M hospitals.
4. Full evaluation across within_cv, unseen hospital_cv, validation, and 1-shot dev -> locked_test:
   - Four-tier collaboration ladder & central parity (B=2,000 hospital-clustered bootstrap).
   - Sparsity stratification (<10 deaths vs >=10 deaths & 0-death paradox).
   - Pre-registered OPEN diagnostic site residual drift audit (V_h >= 1.0: I^2, Cochran Q,
     and cross-split Within-CV -> Validation Spearman rho).
5. Strict privacy: ONLY aggregate CSVs and manifest saved to public_summary/.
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
from scipy.stats import chi2, rankdata, spearmanr


ID = "patientunitstayid"
FEATURES = ["age"] + [v + "_" + s for v in ("heartrate", "sao2") for s in ("n_hours", "mean", "min", "max", "last", "slope")]
SPLINE_VARS = ["age", "heartrate_mean", "heartrate_min", "heartrate_max", "sao2_mean", "sao2_min"]
EB_M_GRID = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0, 200.0, 500.0, float("inf")]
C_FIXED = 0.1
LR_GRID = [0.20, 0.10, 0.05]
PARTIAL_SEEDS = [101, 202, 303, 404, 505]
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261217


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


def build_features(fit_df, held_df, use_splines=True):
    raw_fit = fit_df[FEATURES].to_numpy(dtype=float)
    raw_held = held_df[FEATURES].to_numpy(dtype=float)
    if use_splines:
        sp_f, sp_h = [], []
        for col in SPLINE_VARS:
            fv = fit_df[col].to_numpy(dtype=float)
            hv = held_df[col].to_numpy(dtype=float)
            valid = fv[np.isfinite(fv)]
            t1, t2, t3 = np.percentile(valid, [10.0, 50.0, 90.0])
            r1 = (t3 - t1) / (t3 - t2)
            r2 = (t2 - t1) / (t3 - t2)
            den = (t3 - t1) ** 2

            def rcs(a):
                o = np.full(len(a), np.nan, dtype=float)
                ok = np.isfinite(a)
                v = a[ok]
                o[ok] = (np.maximum(v - t1, 0.0) ** 3 - r1 * (np.maximum(v - t2, 0.0) ** 3) + r2 * (np.maximum(v - t3, 0.0) ** 3)) / den
                return o

            sp_f.append(rcs(fv))
            sp_h.append(rcs(hv))
        raw_fit = np.column_stack([raw_fit] + sp_f)
        raw_held = np.column_stack([raw_held] + sp_h)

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


def build_buckets(raw_clients, n_rows):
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
        n_c_b = np.zeros((bh, 1, 1), dtype=float)
        cids_b = np.zeros(bh, dtype=int)
        for i, (cid, xc, yc) in enumerate(grp):
            na = len(xc)
            x_b[i, :na, :] = xc
            y_b[i, :na, :] = yc
            mask_b[i, :na, 0] = 1.0
            inv_n_b[i, 0, 0] = 1.0 / float(na)
            agg_w_b[i, 0, 0] = float(na) / float(n_rows)
            n_c_b[i, 0, 0] = float(na)
            cids_b[i] = cid
        x_b_t = np.ascontiguousarray(np.transpose(x_b, (0, 2, 1)))
        buckets.append((x_b, x_b_t, y_b, mask_b, inv_n_b, agg_w_b, n_c_b, cids_b, bh))
    return buckets


def solve_lbfgs(x_all, y_all, start, pen):
    n_rows = float(len(x_all))
    shape = start.shape

    def obj(flat):
        w = flat.reshape(shape)
        logits = x_all @ w
        loss = float(np.mean(logsumexp(logits, axis=1) - (y_all * logits).sum(axis=1)) + 0.5 * pen * np.sum(w[1:] ** 2))
        p = fast_softmax(logits)
        g = (x_all.T @ (p - y_all)) / n_rows
        g[1:] += pen * w[1:]
        return loss, g.ravel()

    res = minimize(obj, start.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-12})
    return res.x.reshape(shape)


def fit_local_l1b(fit_df, held_df):
    """Tier 1: Local CR-Linear per hospital (C=0.1, 0-death fallback = raw local rate 0.0)."""
    preds = np.full(len(held_df), np.nan, dtype=float)
    fit_groups = fit_df.groupby("hospitalid", sort=True).indices
    held_groups = held_df.groupby("hospitalid", sort=True).indices

    for h, h_pos in held_groups.items():
        if h not in fit_groups:
            continue  # Unseen hospital -> N/A
        f_pos = fit_groups[h]
        sub_f = fit_df.iloc[f_pos]
        sub_h = held_df.iloc[h_pos]
        deaths = int(sub_f["event"].eq(1).sum())
        if deaths == 0 or len(sub_f) < 5:
            preds[h_pos] = float(deaths) / float(len(sub_f))
            continue
        raw_f = sub_f[FEATURES].to_numpy(dtype=float)
        raw_h = sub_h[FEATURES].to_numpy(dtype=float)
        cnt = np.isfinite(raw_f).sum(axis=0)
        tot = np.nansum(raw_f, axis=0)
        sq = np.nansum(raw_f * raw_f, axis=0)
        ctr = np.where(cnt > 0, tot / np.maximum(cnt, 1.0), 0.0)
        var = np.where(cnt > 0, np.maximum(sq - tot * ctr, 0.0) / np.maximum(cnt, 1.0), 0.0)
        sc = np.where(var > 1e-12, np.sqrt(var), 1.0)
        xf = np.where(np.isfinite(raw_f), (raw_f - ctr) / sc, 0.0)
        xh = np.where(np.isfinite(raw_h), (raw_h - ctr) / sc, 0.0)
        xc, yc, cnts = expand_person_days(xf, sub_f["days_int"].to_numpy(dtype=int), sub_f["event"].to_numpy(dtype=int))
        st = init_cr_weights(xf.shape[1], cnts)
        w = solve_lbfgs(xc, yc, st, 1.0 / (C_FIXED * float(len(xc))))
        preds[h_pos] = predict_cr_risk(xh, w)
    return preds


def fit_eb_l2b(fit_df, held_df):
    """Tier 2: LOO-selected Empirical Bayes shared-counts smoothing."""
    y_fit = fit_df["event"].eq(1).to_numpy(dtype=float)
    h_fit = fit_df["hospitalid"].to_numpy()
    n_tot = float(len(y_fit))
    d_tot = float(np.sum(y_fit))

    h_n = fit_df.groupby("hospitalid").size().to_dict()
    h_d = fit_df.groupby("hospitalid")["event"].apply(lambda s: float((s == 1).sum())).to_dict()

    nh_i = np.array([h_n[h] for h in h_fit], dtype=float) - 1.0
    dh_i = np.array([h_d[h] for h in h_fit], dtype=float) - y_fit
    p_glob_loo = (d_tot - y_fit) / max(n_tot - 1.0, 1.0)

    best_m, best_br = float("inf"), float("inf")
    for m in EB_M_GRID:
        if np.isinf(m):
            pred_loo = p_glob_loo
        else:
            den = nh_i + m
            pred_loo = np.where(den > 0, (dh_i + m * p_glob_loo) / np.maximum(den, 1e-12), p_glob_loo)
        br = float(np.mean((pred_loo - y_fit) ** 2))
        if br < best_br - 1e-12:
            best_br, best_m = br, m

    p_glob = d_tot / max(n_tot, 1.0)
    out = np.zeros(len(held_df), dtype=float)
    for i, h in enumerate(held_df["hospitalid"].to_numpy()):
        if np.isinf(best_m) or h not in h_n:
            out[i] = p_glob
        else:
            out[i] = (h_d[h] + best_m * p_glob) / (h_n[h] + best_m)
    return out


def prepare_cr_bundle(fit_df, held_df):
    x_fit, x_held, groups = build_features(fit_df, held_df, use_splines=True)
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
    return {
        "buckets": build_buckets(raw_clients, n_rows),
        "x": x_all,
        "y": y_all,
        "start": start,
        "v": x_held,
        "n_rows": n_rows,
        "n_clients": len(raw_clients),
        "penalty": 1.0 / (C_FIXED * n_rows),
    }


def run_fedavg(bundle, rounds=150, E=5, q=1.0, seed_tag=None, checkpoints=(60, 150)):
    buckets = bundle["buckets"]
    pen = bundle["penalty"]
    n_clients = bundle["n_clients"]
    p_dim = bundle["start"].shape[0]
    ckpt_set = set(checkpoints)

    sched = None
    if q < 1.0 - 1e-12:
        k = max(1, int(round(q * n_clients)))
        rng = np.random.RandomState(int(hashlib.sha256(seed_tag.encode()).hexdigest()[:8], 16))
        sched = []
        for _ in range(rounds):
            c = np.zeros(n_clients, dtype=bool)
            c[rng.choice(n_clients, size=k, replace=False)] = True
            sched.append(c)

    best_loss, best_saved = float("inf"), None
    for lr in LR_GRID:
        w = bundle["start"].copy()
        saved = {}
        div = False
        for r in range(1, rounds + 1):
            chosen = None if sched is None else sched[r - 1]
            dw_num = np.zeros_like(w)
            n_sel = 0.0
            for x_b, x_b_t, y_b, mask_b, inv_n_b, agg_w_b, n_c_b, cids_b, bh in buckets:
                if chosen is not None:
                    sub = chosen[cids_b]
                    if not np.any(sub):
                        continue
                    x_u, xt_u, y_u, m_u, inv_u, nc_u = x_b[sub], x_b_t[sub], y_b[sub], mask_b[sub], inv_n_b[sub], n_c_b[sub]
                    n_u = int(np.sum(sub))
                else:
                    x_u, xt_u, y_u, m_u, inv_u, nc_u = x_b, x_b_t, y_b, mask_b, inv_n_b, n_c_b
                    n_u = bh
                w_exp = np.broadcast_to(w, (n_u, p_dim, 3))
                local = w_exp.copy()
                for _s in range(E):
                    logits = np.matmul(x_u, local)
                    shifted = logits - np.max(logits, axis=2, keepdims=True)
                    exps = np.exp(shifted)
                    probs = exps / np.sum(exps, axis=2, keepdims=True)
                    g = np.matmul(xt_u, (probs - y_u) * m_u) * inv_u
                    g[:, 1:, :] += pen * local[:, 1:, :]
                    local = local - lr * g
                if chosen is None:
                    dw_num += np.sum(agg_w_b * (local - w_exp), axis=0)
                else:
                    dw_num += np.sum(nc_u * (local - w_exp), axis=0)
                    n_sel += float(np.sum(nc_u))
            w = w + (dw_num if chosen is None else dw_num / max(n_sel, 1.0))
            if not np.isfinite(w).all() or np.max(np.abs(w)) > 500.0:
                div = True
                break
            if r in ckpt_set:
                saved[r] = w.copy()
        if div or rounds not in saved:
            continue
        logits = bundle["x"] @ saved[rounds]
        loss = float(np.mean(logsumexp(logits, axis=1) - (bundle["y"] * logits).sum(axis=1)) + 0.5 * pen * np.sum(saved[rounds][1:] ** 2))
        if np.isfinite(loss) and loss < best_loss:
            best_loss, best_saved = loss, saved
        if lr == 0.20:
            break
    return best_saved


def make_inner_3folds(fit_df, group_by_hospital=False):
    if group_by_hospital:
        h_sizes = fit_df.groupby("hospitalid").size()
        ordered = sorted(
            h_sizes.index.tolist(),
            key=lambda s: (-int(h_sizes.loc[s]), hashlib.sha256((f"a41-in3h|{int(s)}").encode()).hexdigest()),
        )
        loads, cnts, asgn = [0, 0, 0], [0, 0, 0], {}
        for s in ordered:
            bk = min(range(3), key=lambda k: (loads[k], cnts[k], k))
            asgn[s] = bk
            loads[bk] += int(h_sizes.loc[s])
            cnts[bk] += 1
        return fit_df["hospitalid"].map(asgn).to_numpy(dtype=int)
    f = np.full(len(fit_df), -1, dtype=int)
    ids_arr = fit_df[ID].to_numpy()
    for site, pos in fit_df.groupby("hospitalid", sort=True).indices.items():
        keys = [hashlib.sha256((f"a41-in3|{int(site)}|{int(ids_arr[p])}").encode()).hexdigest() for p in pos]
        order = np.argsort(keys, kind="mergesort")
        offset = int(hashlib.sha256((f"a41-off|{int(site)}").encode()).hexdigest()[:8], 16) % 3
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


def compute_auroc(y, p):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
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
        return max(1.0 / float(len(arr) + 1), 2.0 * min(float(np.mean(arr <= 0.0)), float(np.mean(arr >= 0.0))))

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
        "dauc_ci_lo": float(np.percentile(va, 2.5)) if len(va) >= 10 else np.nan,
        "dauc_ci_hi": float(np.percentile(va, 97.5)) if len(va) >= 10 else np.nan,
        "dauc_p": p2(va) if len(va) >= 10 else np.nan,
    }


def site_drift_audit(y, hids, p_pred):
    """Pre-registered OPEN diagnostic site residual drift audit (V_h >= 1.0)."""
    df_r = pd.DataFrame({"h": hids, "y": y.astype(float), "p": p_pred.astype(float)})
    rows = []
    for h, g in df_r.groupby("h"):
        n_h = len(g)
        p_h = g["p"].to_numpy()
        y_h = g["y"].to_numpy()
        v_h = float(np.sum(p_h * (1.0 - p_h)))
        resid_mean = float(np.mean(y_h - p_h))
        var_mean = v_h / float(n_h ** 2)
        rows.append({"h": h, "n": n_h, "v_h": v_h, "resid_mean": resid_mean, "var_mean": var_mean})
    rdf = pd.DataFrame(rows)
    scr = rdf.loc[rdf["v_h"].ge(1.0)].copy()
    K = len(scr)
    w = 1.0 / scr["var_mean"].to_numpy()
    theta = scr["resid_mean"].to_numpy()
    mu_fe = float(np.sum(w * theta) / np.sum(w))
    Q = float(np.sum(w * ((theta - mu_fe) ** 2)))
    df_q = max(K - 1, 1)
    q_p = float(1.0 - chi2.cdf(Q, df_q))
    I2 = max(0.0, (Q - df_q) / Q) * 100.0 if Q > 0 else 0.0
    obs_ms = float(np.mean(theta ** 2))
    exp_noise = float(np.mean(scr["var_mean"].to_numpy()))
    return {
        "n_sites_total": int(len(rdf)),
        "n_sites_vh_ge1": int(K),
        "Q_stat": Q,
        "Q_df": int(df_q),
        "Q_p": q_p,
        "I2_pct": I2,
        "obs_site_resid_ms": obs_ms,
        "exp_binom_noise_ms": exp_noise,
    }, rdf.set_index("h")


def run_fold_worker(args):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    cohort_tag, proto, fold_id, fit_df, held_df = args
    t0 = perf_counter()

    preds = {}
    preds["L1b_local"] = fit_local_l1b(fit_df, held_df)
    preds["L2b_eb_counts"] = fit_eb_l2b(fit_df, held_df)

    outer_b = prepare_cr_bundle(fit_df, held_df)
    w_cent = solve_lbfgs(outer_b["x"], outer_b["y"], outer_b["start"], outer_b["penalty"])
    saved_fed = run_fedavg(outer_b, rounds=150, E=5, q=1.0, checkpoints=(60, 150))

    p_cent_raw = predict_cr_risk(outer_b["v"], w_cent)
    p_fed150_raw = predict_cr_risk(outer_b["v"], saved_fed[150])
    p_fed60_raw = predict_cr_risk(outer_b["v"], saved_fed[60])

    # Inner-3-fold OOF Platt recalibration for Central, M3 R150, M3b R60, M3c q=0.25 (seed 101)
    in_f = make_inner_3folds(fit_df, group_by_hospital=(proto == "hospital_cv"))
    y_fit = fit_df["event"].eq(1).to_numpy(dtype=int)
    oof_c = np.zeros(len(fit_df))
    oof_f150 = np.zeros(len(fit_df))
    oof_f60 = np.zeros(len(fit_df))
    oof_q25 = np.zeros(len(fit_df))
    for k in range(3):
        tr_i, va_i = np.where(in_f != k)[0], np.where(in_f == k)[0]
        ib = prepare_cr_bundle(fit_df.iloc[tr_i], fit_df.iloc[va_i])
        wc_in = solve_lbfgs(ib["x"], ib["y"], ib["start"], ib["penalty"])
        sf_in = run_fedavg(ib, rounds=150, E=5, q=1.0, checkpoints=(60, 150))
        sq_in = run_fedavg(ib, rounds=150, E=5, q=0.25, seed_tag=f"{cohort_tag}|{proto}|f{fold_id}|in{k}|s101", checkpoints=(150,))
        oof_c[va_i] = predict_cr_risk(ib["v"], wc_in)
        oof_f150[va_i] = predict_cr_risk(ib["v"], sf_in[150])
        oof_f60[va_i] = predict_cr_risk(ib["v"], sf_in[60])
        oof_q25[va_i] = predict_cr_risk(ib["v"], sq_in[150])

    preds["M3_central_raw"] = p_cent_raw
    preds["M3_central_cal"] = apply_platt(p_cent_raw, *fit_platt(oof_c, y_fit))
    preds["M3_fedavg_R150_raw"] = p_fed150_raw
    preds["M3_fedavg_R150_cal"] = apply_platt(p_fed150_raw, *fit_platt(oof_f150, y_fit))
    preds["M3b_fedavg_R60_raw"] = p_fed60_raw
    preds["M3b_fedavg_R60_cal"] = apply_platt(p_fed60_raw, *fit_platt(oof_f60, y_fit))

    a_q, b_q = fit_platt(oof_q25, y_fit)
    for seed in PARTIAL_SEEDS:
        sq = run_fedavg(outer_b, rounds=150, E=5, q=0.25, seed_tag=f"{cohort_tag}|{proto}|f{fold_id}|s{seed}", checkpoints=(150,))
        pq_raw = predict_cr_risk(outer_b["v"], sq[150])
        preds[f"M3c_q25_s{seed}_raw"] = pq_raw
        if seed == 101:
            preds["M3c_q25_s101_cal"] = apply_platt(pq_raw, a_q, b_q)

    print(f"  [A41] {cohort_tag} {proto} fold={fold_id} done in {perf_counter()-t0:.1f}s", flush=True)
    return cohort_tag, proto, fold_id, held_df[ID].to_numpy(dtype=int), preds


def main():
    parser = argparse.ArgumentParser(description="Step 06: Zero-HF-Overlap Sepsis Cross-Syndrome Generalization & Drift Audit")
    parser.add_argument("--data-dir", type=str, default="./eICU", help="Directory containing raw eICU-CRD v2.0 tables")
    args = parser.parse_args()

    t0 = perf_counter()
    root = Path(args.data_dir).expanduser().resolve()
    data_path = root / "eicu_A41_sepsis_generalization/private_data/sepsis_cohort_13feat.csv.gz"
    pub_dir = root / "eicu_A41_sepsis_generalization/public_summary"
    priv_dir = root / "eicu_A41_sepsis_generalization/private_predictions"
    pub_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)

    full_df = pd.read_csv(data_path)
    cohort_defs = [
        ("sepsis_zero_hf_primary", full_df.loc[full_df["is_zero_hf_overlap"].eq(1)].copy(), "split_nohf", "within_fold_nohf", "hospital_fold_nohf"),
        ("sepsis_full_sensitivity", full_df.copy(), "split_full", "within_fold_full", "hospital_fold_full"),
    ]

    tasks = []
    cohort_meta = {}
    for ctag, cdf, sp_col, wf_col, hf_col in cohort_defs:
        cdf = cdf.reset_index(drop=True)
        tr = cdf.loc[cdf[sp_col].eq("train")].reset_index(drop=True)
        va = cdf.loc[cdf[sp_col].eq("validation")].reset_index(drop=True)
        dev = cdf.loc[cdf[sp_col].isin(["train", "validation"])].reset_index(drop=True)
        te = cdf.loc[cdf[sp_col].eq("test")].reset_index(drop=True)
        cohort_meta[ctag] = {
            "df": cdf, "tr": tr, "va": va, "dev": dev, "te": te,
            "sp_col": sp_col, "wf_col": wf_col, "hf_col": hf_col,
            "M_hospitals": int(cdf["hospitalid"].nunique()),
        }
        for k in range(5):
            tasks.append((ctag, "within_cv", k, tr.loc[tr[wf_col].ne(k)], tr.loc[tr[wf_col].eq(k)]))
            tasks.append((ctag, "hospital_cv", k, tr.loc[tr[hf_col].ne(k)], tr.loc[tr[hf_col].eq(k)]))
        tasks.append((ctag, "validation", 0, tr, va))
        tasks.append((ctag, "locked_test", 0, dev, te))

    print(f"[A41] Running {len(tasks)} fold tasks across 4 workers...", flush=True)
    raw_res = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for ctag, proto, fold_id, h_ids, preds in ex.map(run_fold_worker, tasks):
            key = (ctag, proto)
            if key not in raw_res:
                raw_res[key] = {}
            for col, arr in preds.items():
                if col not in raw_res[key]:
                    raw_res[key][col] = {}
                for sid, val in zip(h_ids, arr):
                    raw_res[key][col][int(sid)] = float(val)

    metric_rows, pair_rows, strata_rows, drift_rows, cross_split_rows = [], [], [], [], []
    for ctag, meta in cohort_meta.items():
        cdf = meta["df"].set_index(ID)
        M_h = meta["M_hospitals"]
        # Dev death tier per hospital (train for within_cv/val; dev for locked_test)
        tr_h_deaths = meta["tr"].groupby("hospitalid")["event"].apply(lambda s: int((s == 1).sum())).to_dict()
        dev_h_deaths = meta["dev"].groupby("hospitalid")["event"].apply(lambda s: int((s == 1).sum())).to_dict()

        drift_tables = {}
        for proto in ("within_cv", "hospital_cv", "validation", "locked_test"):
            col_map = raw_res[(ctag, proto)]
            ids_eval = sorted(next(iter(col_map.values())).keys())
            sub = cdf.reindex(ids_eval)
            y = sub["event"].eq(1).to_numpy(dtype=int)
            hids = sub["hospitalid"].to_numpy()
            pdf = pd.DataFrame({ID: ids_eval, "hospitalid": hids, "event": y})
            for col, mp in col_map.items():
                pdf[col] = [mp.get(sid, np.nan) for sid in ids_eval]
            pdf.to_csv(priv_dir / f"preds_{ctag}_{proto}.csv.gz", index=False, compression="gzip")

            # Metrics
            mb_map = {
                "M3_fedavg_R150": round(2.0 * M_h * 78 * 8 * 150 / 1e6, 4),
                "M3b_fedavg_R60": round(2.0 * M_h * 78 * 8 * 60 / 1e6, 4),
                "M3c_q25": round(2.0 * int(round(0.25 * M_h)) * 78 * 8 * 150 / 1e6, 4),
            }
            for col in sorted(col_map.keys()):
                if pdf[col].isna().any():
                    continue
                mb = 0.0
                for pref, val in mb_map.items():
                    if col.startswith(pref):
                        mb = val
                m = eval_metrics(y, hids, pdf[col].to_numpy(dtype=float))
                metric_rows.append({
                    "cohort": ctag, "protocol": proto, "model": col, "comm_mb": mb,
                    "n_eval": len(ids_eval), "n_hospitals": int(len(np.unique(hids))),
                    "n_deaths": int(np.sum(y == 1)), **m,
                })
            # 5-seed summary for M3c
            q_cols = [f"M3c_q25_s{s}_raw" for s in PARTIAL_SEEDS]
            ms = [eval_metrics(y, hids, pdf[c].to_numpy(dtype=float)) for c in q_cols]
            metric_rows.append({
                "cohort": ctag, "protocol": proto, "model": "M3c_q25_5seed_mean_raw", "comm_mb": mb_map["M3c_q25"],
                "n_eval": len(ids_eval), "n_hospitals": int(len(np.unique(hids))), "n_deaths": int(np.sum(y == 1)),
                "brier_patient": float(np.mean([x["brier_patient"] for x in ms])),
                "brier_hosp_equal": float(np.mean([x["brier_hosp_equal"] for x in ms])),
                "auroc": float(np.mean([x["auroc"] for x in ms])),
                "citl": float(np.mean([x["citl"] for x in ms])),
                "cal_slope": float(np.mean([x["cal_slope"] for x in ms])),
            })

            # Paired ladder comparisons
            pairs = [
                ("L1b_local", "L2b_eb_counts", "step1_local_to_eb"),
                ("L2b_eb_counts", "M3_fedavg_R150_cal", "step2_eb_to_fedavg_cal"),
                ("L1b_local", "M3_fedavg_R150_cal", "total_local_to_fedavg_cal"),
                ("M3_central_cal", "M3_fedavg_R150_cal", "decent_fedavg_vs_central_cal"),
                ("M3_central_cal", "M3b_fedavg_R60_cal", "decent_R60_vs_central_cal"),
                ("M3_central_cal", "M3c_q25_s101_cal", "decent_q25_vs_central_cal"),
            ]
            for rc, tc, lbl in pairs:
                if rc in pdf.columns and tc in pdf.columns and not pdf[rc].isna().any() and not pdf[tc].isna().any():
                    st = paired_hosp_bootstrap(y, hids, pdf[rc].to_numpy(dtype=float), pdf[tc].to_numpy(dtype=float))
                    pair_rows.append({"cohort": ctag, "protocol": proto, "comparison": lbl, **st})

            # Sparsity stratification (within_cv, validation, locked_test where L1b exists)
            if proto in ("within_cv", "validation", "locked_test"):
                hd_map = dev_h_deaths if proto == "locked_test" else tr_h_deaths
                h_d_arr = np.array([hd_map.get(h, 0) for h in hids], dtype=int)
                tier_masks = [
                    ("0_deaths", h_d_arr == 0),
                    ("1_to_4_deaths", (h_d_arr >= 1) & (h_d_arr <= 4)),
                    ("5_to_9_deaths", (h_d_arr >= 5) & (h_d_arr <= 9)),
                    ("lt10_deaths_all", h_d_arr < 10),
                    ("ge10_deaths", h_d_arr >= 10),
                ]
                for tlbl, mk in tier_masks:
                    if mk.sum() < 10 or len(np.unique(hids[mk])) < 2:
                        continue
                    st = paired_hosp_bootstrap(y[mk], hids[mk], pdf["L1b_local"].to_numpy()[mk], pdf["M3_fedavg_R150_cal"].to_numpy()[mk])
                    st_f = paired_hosp_bootstrap(y[mk], hids[mk], pdf["L2b_eb_counts"].to_numpy()[mk], pdf["M3_fedavg_R150_cal"].to_numpy()[mk])
                    strata_rows.append({
                        "cohort": ctag, "protocol": proto, "stratum": tlbl,
                        "n_patients": int(mk.sum()), "n_hospitals": int(len(np.unique(hids[mk]))),
                        "n_deaths": int(np.sum(y[mk] == 1)),
                        "total_gain_db_pat": st["delta_brier_patient"], "total_gain_ci_lo": st["db_pat_ci_lo"], "total_gain_ci_hi": st["db_pat_ci_hi"], "total_gain_p": st["db_pat_p"],
                        "total_gain_db_hosp": st["delta_brier_hosp"],
                        "pure_feat_gain_db_pat": st_f["delta_brier_patient"], "pure_feat_ci_lo": st_f["db_pat_ci_lo"], "pure_feat_ci_hi": st_f["db_pat_ci_hi"], "pure_feat_p": st_f["db_pat_p"],
                    })

            # Open diagnostic site residual drift audit on M3_fedavg_R150_cal
            d_sum, d_tbl = site_drift_audit(y, hids, pdf["M3_fedavg_R150_cal"].to_numpy(dtype=float))
            drift_rows.append({"cohort": ctag, "protocol": proto, **d_sum})
            drift_tables[proto] = d_tbl

        # Cross-split residual repeatability (within_cv -> validation)
        common_h = sorted(set(drift_tables["within_cv"].index) & set(drift_tables["validation"].index))
        r_w = drift_tables["within_cv"].loc[common_h, "resid_mean"].to_numpy()
        r_v = drift_tables["validation"].loc[common_h, "resid_mean"].to_numpy()
        rho_all, p_all = spearmanr(r_w, r_v)
        n_w = drift_tables["within_cv"].loc[common_h, "n"].to_numpy()
        n_v = drift_tables["validation"].loc[common_h, "n"].to_numpy()
        big = (n_w >= 10) & (n_v >= 5)
        rho_big, p_big = spearmanr(r_w[big], r_v[big]) if big.sum() >= 5 else (np.nan, np.nan)
        cross_split_rows.append({
            "cohort": ctag,
            "n_common_hospitals": len(common_h),
            "spearman_rho_all": float(rho_all),
            "spearman_p_all": float(p_all),
            "n_larger_hospitals": int(big.sum()),
            "spearman_rho_larger": float(rho_big),
            "spearman_p_larger": float(p_big),
        })

    pd.DataFrame(metric_rows).to_csv(pub_dir / "sepsis_metrics_summary.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(pub_dir / "sepsis_paired_comparisons.csv", index=False)
    pd.DataFrame(strata_rows).to_csv(pub_dir / "sepsis_sparsity_stratification.csv", index=False)
    pd.DataFrame(drift_rows).to_csv(pub_dir / "sepsis_site_drift_audit.csv", index=False)
    pd.DataFrame(cross_split_rows).to_csv(pub_dir / "sepsis_cross_split_repeatability.csv", index=False)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(perf_counter() - t0, 1),
        "primary_cohort": "Zero-HF-Overlap 0-24h ICD-only Sepsis (excluding all 9,009 HF uniquepids & bare R78.81)",
        "sensitivity_cohort": "Full 0-24h ICD-only Sepsis (excluding bare R78.81)",
        "zero_retuning_frozen_hparams": {"C": C_FIXED, "E": 5, "R": 150, "R_early": 60, "q_partial": 0.25, "spline_vars": SPLINE_VARS},
        "privacy_guarantee": "public_summary contains strictly aggregate statistics; zero patient IDs or patient rows.",
    }
    (pub_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[A41] ALL DONE in {perf_counter()-t0:.1f}s! Public summary saved to {pub_dir}", flush=True)


if __name__ == "__main__":
    main()
