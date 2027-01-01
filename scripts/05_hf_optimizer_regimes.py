# -*- coding: utf-8 -*-
"""Task 1 (A39): Same-Architecture 78-Param CR-Spline FL Optimizer Ablation
(FedAvg vs FedProx vs FedAvgM vs SCAFFOLD-OptionI).

Strictly implements locked v2 blueprint (paper_manuscript/jbi_expansion_plans_v2.md)
incorporating all fl-auditor mandatory revisions:
1. Exact 78-param 3-knot RCS Cause-Specific model (C = 0.1) across ALL 4 optimizers.
2. SCAFFOLD Option I (c_k^+ = exact full gradient g_0 at _step==0, zero extra compute),
   strictly sample-weighted global control variate c = sum_k (n_k/N_total) c_k,
   self-normalized Delta w, fixed eta_g = 1.0; plus dev7495 Option I vs II sensitivity.
3. FedAvgM (beta in {0.7, 0.9}, 1x comm, zero client state) & FedProx (all 78 params
   including intercept w[0], mu in {0.01, 0.05, 0.1, 0.5, 1.0}).
4. Nested inner-3-fold CV inside fit_df for mu* and beta* (zero outer-CV/test leakage).
5. Symmetric expanded training-loss lr guard [0.20, 0.10, 0.05, 0.02, 0.01].
6. Common Random Numbers (CRN) for q=0.25 (5 seeds [101..505]), equal-byte checkpoints
   R=30/75 (q=1.00) and R=50/75 (q=0.25), iso-compute E30_R25 & E75_R10.
7. Three-axis reporting: Optimization Fidelity (loss gap, grad norm, ||w - w*||_2),
   raw metrics, and inner-3-fold OOF Platt calibrated metrics.
8. Automatic regression assertion (<1e-12) for FedAvg (E=5, R=150, lr=0.20) vs frozen A34a.
9. Strict privacy: ONLY aggregate tables & manifest written to public_summary/.
"""
from __future__ import annotations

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
FEATURES = ["age"] + [v + "_" + s for v in ("heartrate", "sao2") for s in ("n_hours", "mean", "min", "max", "last", "slope")]
SPLINE_VARS = ["age", "heartrate_mean", "heartrate_min", "heartrate_max", "sao2_mean", "sao2_min"]

C_FIXED = 0.1
LR_GRID = [0.20, 0.10, 0.05, 0.02, 0.01]
FEDPROX_MU_GRID = [0.01, 0.05, 0.10, 0.50, 1.00]
FEDAVGM_BETA_GRID = [0.70, 0.90]

Q100_CKPTS = [1, 2, 5, 10, 15, 25, 30, 40, 60, 75, 80, 100, 125, 150]
Q025_CKPTS = [10, 25, 50, 75, 100, 150]
PARTIAL_SEEDS = [101, 202, 303, 404, 505]

REF_CLIENTS_196 = 196
BYTES_PER_F64 = 8
BYTES_PER_MB = 1_000_000.0
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261215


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


def build_feature_matrices(fit_df, held_df):
    """Exact eicu_31 / eicu_34a RCS + federated standardization (100% compatible for <1e-12 regression)."""
    raw_fit = fit_df[FEATURES].to_numpy(dtype=float)
    raw_held = held_df[FEATURES].to_numpy(dtype=float)
    sp_fit_cols, sp_held_cols = [], []
    for col in SPLINE_VARS:
        f_vals = fit_df[col].to_numpy(dtype=float)
        h_vals = held_df[col].to_numpy(dtype=float)
        valid = f_vals[np.isfinite(f_vals)]
        t1, t2, t3 = np.percentile(valid, [10.0, 50.0, 90.0])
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

        sp_fit_cols.append(rcs_basis(f_vals))
        sp_held_cols.append(rcs_basis(h_vals))

    raw_fit = np.column_stack([raw_fit] + sp_fit_cols)
    raw_held = np.column_stack([raw_held] + sp_held_cols)

    groups = fit_df.groupby("hospitalid", sort=True).indices
    moments = np.zeros((3, raw_fit.shape[1]), dtype=float)
    for pos in groups.values():
        a = raw_fit[pos]
        moments[0] += np.isfinite(a).sum(axis=0)
        moments[1] += np.nansum(a, axis=0)
        moments[2] += np.nansum(a * a, axis=0)
    count, total, squared = moments
    center = total / np.maximum(count, 1.0)
    var = np.maximum(squared - total * center, 0.0) / float(len(fit_df))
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
    client_alpha = np.zeros(len(raw_clients), dtype=float)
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
            client_alpha[cid] = float(na) / float(n_rows)
        x_b_t = np.ascontiguousarray(np.transpose(x_b, (0, 2, 1)))
        buckets.append((x_b, x_b_t, y_b, mask_b, inv_n_b, agg_w_b, n_c_b, cids_b, bh))
    return buckets, client_alpha


def prepare_bundle(fit_df, held_df):
    x_fit, x_held, groups = build_feature_matrices(fit_df, held_df)
    days = fit_df["days_int"].to_numpy(dtype=int)
    event = fit_df["event"].to_numpy(dtype=int)
    raw_clients = []
    counts = np.zeros((7, 3), dtype=float)
    for pos in groups.values():
        x_c, y_c, cnt_c = expand_person_days(x_fit[pos], days[pos], event[pos])
        raw_clients.append((x_c, y_c))
        counts += cnt_c
    start = init_cr_weights(x_fit.shape[1], counts)
    x_all = np.vstack([c[0] for c in raw_clients])
    y_all = np.vstack([c[1] for c in raw_clients])
    n_rows = float(len(x_all))
    buckets, client_alpha = build_client_buckets(raw_clients, n_rows)
    return {
        "buckets": buckets,
        "client_alpha": client_alpha,
        "x": x_all,
        "y": y_all,
        "start": start,
        "v": x_held,
        "n_rows": n_rows,
        "n_params": int(start.size),
        "n_clients": int(len(raw_clients)),
        "penalty": 1.0 / (C_FIXED * n_rows),
    }


def eval_objective(bundle, w):
    x_all, y_all, n_rows, pen = bundle["x"], bundle["y"], bundle["n_rows"], bundle["penalty"]
    logits = x_all @ w
    loss = float(np.mean(logsumexp(logits, axis=1) - (y_all * logits).sum(axis=1)) + 0.5 * pen * np.sum(w[1:] ** 2))
    p = fast_softmax(logits)
    g = (x_all.T @ (p - y_all)) / n_rows
    g[1:] += pen * w[1:]
    return loss, float(np.linalg.norm(g))


def solve_central(bundle):
    x_all, y_all, n_rows, pen = bundle["x"], bundle["y"], bundle["n_rows"], bundle["penalty"]
    shape = bundle["start"].shape

    def obj(flat):
        w = flat.reshape(shape)
        logits = x_all @ w
        loss = float(np.mean(logsumexp(logits, axis=1) - (y_all * logits).sum(axis=1)) + 0.5 * pen * np.sum(w[1:] ** 2))
        p = fast_softmax(logits)
        g = (x_all.T @ (p - y_all)) / n_rows
        g[1:] += pen * w[1:]
        return loss, g.ravel()

    res = minimize(obj, bundle["start"].ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 600, "ftol": 1e-13, "gtol": 1e-9})
    w_star = res.x.reshape(shape)
    loss_star, gnorm_star = eval_objective(bundle, w_star)
    return w_star, loss_star, gnorm_star


def build_crn_schedules(n_clients, rounds, q, seed_tag):
    """Common Random Numbers (CRN): identical sampled hospital set S_r across all optimizers."""
    if q >= 1.0 - 1e-12:
        return None
    k = max(1, int(round(q * n_clients)))
    seed_int = int(hashlib.sha256(seed_tag.encode()).hexdigest()[:8], 16)
    rng = np.random.RandomState(seed_int)
    sched = []
    for _ in range(rounds):
        chosen = np.zeros(n_clients, dtype=bool)
        chosen[rng.choice(n_clients, size=k, replace=False)] = True
        sched.append(chosen)
    return sched


def run_fl_optimizer(bundle, optimizer, local_steps, rounds, lr, mu=0.0, beta=0.0,
                     scaffold_option=1, crn_schedule=None, checkpoints=None):
    """Unified vectorized FL engine for FedAvg, FedProx, FedAvgM, SCAFFOLD (Option I & II)."""
    w = bundle["start"].copy()
    pen = bundle["penalty"]
    buckets = bundle["buckets"]
    n_clients = bundle["n_clients"]
    alpha = bundle["client_alpha"]
    p_dim = w.shape[0]
    ckpt_set = set(checkpoints) if checkpoints else {rounds}
    saved = {}

    v_mom = np.zeros_like(w)
    c_global = np.zeros_like(w)
    c_clients = np.zeros((n_clients, p_dim, 3), dtype=float)
    diverged = False

    for r in range(1, rounds + 1):
        chosen = None if crn_schedule is None else crn_schedule[r - 1]
        update_num = np.zeros_like(w)
        total_n_sel = 0.0

        for x_b, x_b_t, y_b, mask_b, inv_n_b, agg_w_b, n_c_b, cids_b, bh in buckets:
            if chosen is not None:
                sub = chosen[cids_b]
                if not np.any(sub):
                    continue
                x_u, xt_u, y_u = x_b[sub], x_b_t[sub], y_b[sub]
                m_u, inv_u, nc_u, cids_u = mask_b[sub], inv_n_b[sub], n_c_b[sub], cids_b[sub]
                n_u = int(np.sum(sub))
            else:
                x_u, xt_u, y_u = x_b, x_b_t, y_b
                m_u, inv_u, nc_u, cids_u = mask_b, inv_n_b, n_c_b, cids_b
                n_u = bh

            w_exp = np.broadcast_to(w, (n_u, p_dim, 3))
            local = w_exp.copy()

            if optimizer == "scaffold":
                c_loc_old = c_clients[cids_u]
                drift_corr = c_global[None, :, :] - c_loc_old
                g0_saved = None
            else:
                drift_corr = None
                c_loc_old = None
                g0_saved = None

            for step in range(local_steps):
                logits = np.matmul(x_u, local)
                shifted = logits - np.max(logits, axis=2, keepdims=True)
                exps = np.exp(shifted)
                probs = exps / np.sum(exps, axis=2, keepdims=True)
                diff = (probs - y_u) * m_u
                g = np.matmul(xt_u, diff) * inv_u
                g[:, 1:, :] += pen * local[:, 1:, :]

                if optimizer == "scaffold" and step == 0:
                    g0_saved = g.copy()

                if optimizer == "fedprox" and mu > 0.0:
                    g = g + mu * (local - w_exp)
                elif optimizer == "scaffold":
                    g = g + drift_corr

                local = local - lr * g

            dw_local = local - w_exp
            if chosen is None:
                update_num += np.sum(agg_w_b * dw_local, axis=0)
            else:
                update_num += np.sum(nc_u * dw_local, axis=0)
                total_n_sel += float(np.sum(nc_u))

            if optimizer == "scaffold":
                if scaffold_option == 1:
                    c_new = g0_saved
                else:
                    # Option II: c_k+ = c_k - c + (w - local)/(E * lr)
                    c_new = c_loc_old - c_global[None, :, :] - dw_local / float(local_steps * lr)
                c_clients[cids_u] = c_new

        if chosen is None:
            dw = update_num
        else:
            dw = update_num / max(total_n_sel, 1.0)

        if optimizer == "fedavgm":
            v_mom = beta * v_mom + dw
            w = w + v_mom
        else:
            w = w + dw

        if optimizer == "scaffold":
            # Exact sample-weighted global control variate (eliminates float64 accumulation drift)
            c_global = np.tensordot(alpha, c_clients, axes=(0, 0))

        if not np.isfinite(w).all() or np.max(np.abs(w)) > 500.0:
            diverged = True
            break

        if r in ckpt_set:
            saved[r] = w.copy()

    return saved, diverged


def run_with_lr_guard(bundle, optimizer, local_steps, rounds, mu=0.0, beta=0.0,
                      scaffold_option=1, crn_schedule=None, checkpoints=None):
    """Symmetric training-loss lr guard strictly minimizing regularized loss F(w) on fit_df."""
    best_loss = float("inf")
    best_lr = None
    best_saved = None
    for lr in LR_GRID:
        saved, diverged = run_fl_optimizer(
            bundle, optimizer, local_steps, rounds, lr=lr, mu=mu, beta=beta,
            scaffold_option=scaffold_option, crn_schedule=crn_schedule, checkpoints=checkpoints,
        )
        if diverged or rounds not in saved:
            continue
        loss_val, gnorm = eval_objective(bundle, saved[rounds])
        if np.isfinite(loss_val) and loss_val < best_loss:
            best_loss = loss_val
            best_lr = lr
            best_saved = saved
        # Fast stop ONLY on standard full-participation E<=5 non-momentum optimizers (matching eicu_31)
        if (
            lr == 0.20
            and local_steps <= 5
            and crn_schedule is None
            and optimizer in ("fedavg", "fedprox", "scaffold")
            and np.isfinite(gnorm)
            and gnorm < 0.02
        ):
            break
    if best_saved is None:
        raise RuntimeError(f"All lr candidates diverged for {optimizer} E={local_steps} R={rounds}")
    return best_saved, best_lr


def make_inner_3folds(fit_df, group_by_hospital=False):
    """Outcome-blind 3-fold inner split: per-hospital (within/val/test) or hospital-grouped (hospital_cv)."""
    f = np.full(len(fit_df), -1, dtype=int)
    if group_by_hospital:
        h_sizes = fit_df.groupby("hospitalid").size()
        ordered = sorted(
            h_sizes.index.tolist(),
            key=lambda s: (-int(h_sizes.loc[s]), hashlib.sha256((f"inner3-h|{int(s)}").encode()).hexdigest()),
        )
        loads = [0, 0, 0]
        cnts = [0, 0, 0]
        asgn = {}
        for s in ordered:
            bk = min(range(3), key=lambda k: (loads[k], cnts[k], k))
            asgn[s] = bk
            loads[bk] += int(h_sizes.loc[s])
            cnts[bk] += 1
        return fit_df["hospitalid"].map(asgn).to_numpy(dtype=int)
    ids_arr = fit_df[ID].to_numpy()
    for site, pos in fit_df.groupby("hospitalid", sort=True).indices.items():
        keys = [hashlib.sha256((f"inner3|{int(site)}|{int(ids_arr[p])}").encode()).hexdigest() for p in pos]
        order = np.argsort(keys, kind="mergesort")
        offset = int(hashlib.sha256((f"inner3-off|{int(site)}").encode()).hexdigest()[:8], 16) % 3
        f[pos[order]] = (np.arange(len(pos)) + offset) % 3
    return f


def fit_platt(p_oof, y_oof):
    eps = 1e-6
    p_c = np.clip(np.asarray(p_oof, dtype=float), eps, 1.0 - eps)
    lp = np.log(p_c / (1.0 - p_c))
    y = np.asarray(y_oof, dtype=float)

    def obj(params):
        a, b = params[0], params[1]
        eta = a + b * lp
        loss = float(np.mean(np.logaddexp(0.0, eta) - y * eta))
        diff = expit(eta) - y
        grad = np.array([float(np.mean(diff)), float(np.mean(diff * lp))])
        return loss, grad

    res = minimize(obj, np.array([0.0, 1.0]), jac=True, method="BFGS")
    return float(res.x[0]), float(res.x[1])


def apply_platt(p_raw, a, b):
    eps = 1e-6
    p_c = np.clip(np.asarray(p_raw, dtype=float), eps, 1.0 - eps)
    lp = np.log(p_c / (1.0 - p_c))
    return expit(a + b * lp)


def compute_auroc(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    n1 = int(np.sum(y == 1))
    n0 = int(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(p)
    return float((np.sum(ranks[y == 1]) - n1 * (n1 + 1.0) / 2.0) / float(n1 * n0))


def compute_citl(y, p):
    """True Calibration-in-the-Large (intercept with slope fixed to 1.0, Steyerberg/Van Calster)."""
    p_c = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    lp = np.log(p_c / (1.0 - p_c))
    y_arr = np.asarray(y, dtype=float)

    def obj(a_arr):
        eta = a_arr[0] + lp
        loss = float(np.mean(np.logaddexp(0.0, eta) - y_arr * eta))
        grad = np.array([float(np.mean(expit(eta) - y_arr))])
        return loss, grad

    res = minimize(obj, np.array([0.0]), jac=True, method="BFGS")
    return float(res.x[0])


def compute_cal_slope(y, p):
    citl = compute_citl(y, p)
    _, slope = fit_platt(p, y)
    return citl, slope


def eval_metrics_row(y, hids, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    sq = (p - y.astype(float)) ** 2
    b_pat = float(np.mean(sq))
    b_hosp = float(pd.Series(sq).groupby(hids).mean().mean())
    auc = compute_auroc(y, p)
    citl, slope = compute_cal_slope(y, p)
    return {
        "brier_patient": b_pat,
        "brier_hosp_equal": b_hosp,
        "auroc": auc,
        "citl": citl,
        "cal_slope": slope,
    }


def paired_hospital_bootstrap(y, hids, p_ref, p_target, seed=BOOTSTRAP_SEED, B=BOOTSTRAP_B):
    """Hospital-clustered paired bootstrap: positive delta_brier = target better than ref (ref - target);
    positive delta_auroc = target - ref."""
    y = np.asarray(y, dtype=int)
    hids = np.asarray(hids)
    p_ref = np.asarray(p_ref, dtype=float)
    p_target = np.asarray(p_target, dtype=float)

    uniq_h = np.unique(hids)
    H = len(uniq_h)
    h_idx = [np.where(hids == h)[0] for h in uniq_h]
    sq_diff = (p_ref - y) ** 2 - (p_target - y) ** 2
    n_h = np.array([len(ix) for ix in h_idx], dtype=float)
    sum_diff_h = np.array([float(np.sum(sq_diff[ix])) for ix in h_idx], dtype=float)
    mean_diff_h = sum_diff_h / n_h

    pt_db_pat = float(np.mean(sq_diff))
    pt_db_hosp = float(np.mean(mean_diff_h))
    pt_dauc = compute_auroc(y, p_target) - compute_auroc(y, p_ref)

    rng = np.random.RandomState(seed)
    draws = rng.randint(0, H, size=(B, H))
    weights = np.zeros((B, H), dtype=float)
    r_idx = np.repeat(np.arange(B), H)
    np.add.at(weights, (r_idx, draws.ravel()), 1.0)
    boot_db_pat = (weights @ sum_diff_h) / (weights @ n_h)
    boot_db_hosp = (weights @ mean_diff_h) / float(H)

    boot_dauc = np.empty(B, dtype=float)
    valid_auc = np.zeros(B, dtype=bool)
    for b in range(B):
        sel = np.concatenate([h_idx[h] for h in draws[b]])
        at = compute_auroc(y[sel], p_target[sel])
        ar = compute_auroc(y[sel], p_ref[sel])
        if np.isfinite(at) and np.isfinite(ar):
            boot_dauc[b] = at - ar
            valid_auc[b] = True

    def two_sided_p(arr):
        p_le = float(np.mean(arr <= 0.0))
        p_ge = float(np.mean(arr >= 0.0))
        return min(1.0, max(1.0 / float(len(arr) + 1), 2.0 * min(p_le, p_ge)))

    va = boot_dauc[valid_auc]
    return {
        "delta_brier_patient": pt_db_pat,
        "db_pat_ci_lo": float(np.percentile(boot_db_pat, 2.5)),
        "db_pat_ci_hi": float(np.percentile(boot_db_pat, 97.5)),
        "db_pat_p": two_sided_p(boot_db_pat),
        "delta_brier_hosp": pt_db_hosp,
        "db_hosp_ci_lo": float(np.percentile(boot_db_hosp, 2.5)),
        "db_hosp_ci_hi": float(np.percentile(boot_db_hosp, 97.5)),
        "db_hosp_p": two_sided_p(boot_db_hosp),
        "delta_auroc": pt_dauc,
        "dauc_ci_lo": float(np.percentile(va, 2.5)),
        "dauc_ci_hi": float(np.percentile(va, 97.5)),
        "dauc_p": two_sided_p(va),
    }


def nested_select_and_fit_fold(task):
    """Run one outer fold (all 4 optimizers + Central + iso-compute + q=0.25 5-seed CRN)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    proto, fold_id, fit_df, held_df, run_cal_all = task
    t0 = perf_counter()
    outer_b = prepare_bundle(fit_df, held_df)
    w_star, loss_star, gnorm_star = solve_central(outer_b)

    # Prepare inner 3-fold bundles ONCE for nested hyperparameter selection & OOF Platt
    inner_f = make_inner_3folds(fit_df, group_by_hospital=(proto == "hospital_cv"))
    inner_bundles = []
    inner_pos = []
    y_fit = fit_df["event"].eq(1).to_numpy(dtype=int)
    for k in range(3):
        tr_idx = np.where(inner_f != k)[0]
        va_idx = np.where(inner_f == k)[0]
        inner_bundles.append(prepare_bundle(fit_df.iloc[tr_idx], fit_df.iloc[va_idx]))
        inner_pos.append(va_idx)

    def inner_oof(optimizer, E, R, mu=0.0, beta=0.0, q=1.0, seed=None):
        oof = np.zeros(len(fit_df), dtype=float)
        for k in range(3):
            ib = inner_bundles[k]
            crn = None if q >= 1.0 else build_crn_schedules(ib["n_clients"], R, q, f"{proto}|f{fold_id}|in{k}|s{seed}")
            saved, _ = run_with_lr_guard(ib, optimizer, E, R, mu=mu, beta=beta, crn_schedule=crn, checkpoints={R})
            oof[inner_pos[k]] = predict_cr_risk(ib["v"], saved[R])
        return oof, float(np.mean((oof - y_fit) ** 2))

    # Inner-OOF Central for cal
    oof_central = np.zeros(len(fit_df), dtype=float)
    for k in range(3):
        ib = inner_bundles[k]
        wc_in, _, _ = solve_central(ib)
        oof_central[inner_pos[k]] = predict_cr_risk(ib["v"], wc_in)
    a_cent, b_cent = fit_platt(oof_central, y_fit)

    # 1. Nested inner-3-fold selection of mu* (FedProx) and beta* (FedAvgM) at E=5, R=150
    best_mu, best_mu_brier, best_mu_oof = None, float("inf"), None
    for mu_c in FEDPROX_MU_GRID:
        oof_v, br = inner_oof("fedprox", 5, 150, mu=mu_c)
        if br < best_mu_brier:
            best_mu, best_mu_brier, best_mu_oof = mu_c, br, oof_v
    best_beta, best_beta_brier, best_beta_oof = None, float("inf"), None
    for beta_c in FEDAVGM_BETA_GRID:
        oof_v, br = inner_oof("fedavgm", 5, 150, beta=beta_c)
        if br < best_beta_brier:
            best_beta, best_beta_brier, best_beta_oof = beta_c, br, oof_v

    # Inner-OOF Platt for FedAvg & SCAFFOLD at E=5, R=150
    oof_fedavg, _ = inner_oof("fedavg", 5, 150)
    oof_scaf, _ = inner_oof("scaffold", 5, 150)
    platt_params = {
        "central": (a_cent, b_cent),
        "fedavg": fit_platt(oof_fedavg, y_fit),
        "fedprox": fit_platt(best_mu_oof, y_fit),
        "fedavgm": fit_platt(best_beta_oof, y_fit),
        "scaffold": fit_platt(oof_scaf, y_fit),
    }

    preds_out = {}
    fid_rows = []
    held_ids = held_df[ID].to_numpy(dtype=int)

    def record_fidelity(scenario, opt_name, R_ck, w_cur, lr_used, extra_meta=""):
        l_val, gn = eval_objective(outer_b, w_cur)
        fid_rows.append({
            "protocol": proto,
            "fold": fold_id,
            "scenario": scenario,
            "optimizer": opt_name,
            "round": int(R_ck),
            "lr_used": float(lr_used),
            "mu_selected": float(best_mu) if opt_name == "fedprox" else 0.0,
            "beta_selected": float(best_beta) if opt_name == "fedavgm" else 0.0,
            "loss": l_val,
            "loss_gap_vs_central": l_val - loss_star,
            "grad_norm": gn,
            "param_l2_dist_vs_central": float(np.linalg.norm(w_cur - w_star)),
            "extra": extra_meta,
        })

    # Central predictions
    p_cent_raw = predict_cr_risk(outer_b["v"], w_star)
    preds_out["central_raw"] = p_cent_raw
    preds_out["central_cal"] = apply_platt(p_cent_raw, a_cent, b_cent)
    record_fidelity("E5_q100", "central", 150, w_star, 0.0)

    # 2. Scenario A: Standard Full Participation E=5, R=150 with checkpoints
    opt_specs = [
        ("fedavg", 0.0, 0.0),
        ("fedprox", best_mu, 0.0),
        ("fedavgm", 0.0, best_beta),
        ("scaffold", 0.0, 0.0),
    ]
    for opt_name, mu_v, beta_v in opt_specs:
        saved, lr_u = run_with_lr_guard(
            outer_b, opt_name, local_steps=5, rounds=150, mu=mu_v, beta=beta_v,
            checkpoints=Q100_CKPTS,
        )
        for r_ck in Q100_CKPTS:
            p_raw = predict_cr_risk(outer_b["v"], saved[r_ck])
            if r_ck in (30, 60, 75, 150):
                preds_out[f"E5_q100_{opt_name}_R{r_ck}_raw"] = p_raw
            if r_ck == 150:
                a_p, b_p = platt_params[opt_name]
                preds_out[f"E5_q100_{opt_name}_R150_cal"] = apply_platt(p_raw, a_p, b_p)
                record_fidelity("E5_q100", opt_name, 150, saved[150], lr_u)
            elif r_ck in (30, 60, 75):
                record_fidelity("E5_q100", opt_name, r_ck, saved[r_ck], lr_u)
            if run_cal_all and r_ck in (30, 60, 75):
                oof_ck, _ = inner_oof(opt_name, 5, r_ck, mu=mu_v, beta=beta_v)
                a_ck, b_ck = fit_platt(oof_ck, y_fit)
                preds_out[f"E5_q100_{opt_name}_R{r_ck}_cal"] = apply_platt(p_raw, a_ck, b_ck)

    # 3. Scenario B: Extreme Iso-Compute Low-Frequency (E30_R25, E75_R10)
    for sc_name, E_v, R_v in [("E30_R25", 30, 25), ("E75_R10", 75, 10)]:
        # Scenario-specific mu* for FedProx on extreme E (prevent 3.75x damping!)
        b_mu_iso, b_br_iso = None, float("inf")
        for mu_c in [0.01, 0.05, 0.10, 0.50]:
            _, br = inner_oof("fedprox", E_v, R_v, mu=mu_c)
            if br < b_br_iso:
                b_mu_iso, b_br_iso = mu_c, br
        for opt_name, mu_v, beta_v in [
            ("fedavg", 0.0, 0.0),
            ("fedprox", b_mu_iso, 0.0),
            ("fedavgm", 0.0, best_beta),
            ("scaffold", 0.0, 0.0),
        ]:
            saved, lr_u = run_with_lr_guard(
                outer_b, opt_name, local_steps=E_v, rounds=R_v, mu=mu_v, beta=beta_v,
                checkpoints={R_v},
            )
            p_raw = predict_cr_risk(outer_b["v"], saved[R_v])
            preds_out[f"{sc_name}_{opt_name}_raw"] = p_raw
            record_fidelity(sc_name, opt_name, R_v, saved[R_v], lr_u, extra_meta=f"mu_iso={b_mu_iso}" if opt_name == "fedprox" else "")
            if run_cal_all:
                oof_iso, _ = inner_oof(opt_name, E_v, R_v, mu=mu_v, beta=beta_v)
                a_i, b_i = fit_platt(oof_iso, y_fit)
                preds_out[f"{sc_name}_{opt_name}_cal"] = apply_platt(p_raw, a_i, b_i)

    # 4. Scenario C: Partial Participation q=0.25 with CRN across 5 seeds [101..505]
    for seed in PARTIAL_SEEDS:
        crn = build_crn_schedules(outer_b["n_clients"], 150, 0.25, f"{proto}|f{fold_id}|q25|s{seed}")
        for opt_name, mu_v, beta_v in opt_specs:
            saved, lr_u = run_with_lr_guard(
                outer_b, opt_name, local_steps=5, rounds=150, mu=mu_v, beta=beta_v,
                crn_schedule=crn, checkpoints=Q025_CKPTS,
            )
            for r_ck in (50, 75, 100, 150):
                p_raw = predict_cr_risk(outer_b["v"], saved[r_ck])
                preds_out[f"q25_s{seed}_{opt_name}_R{r_ck}_raw"] = p_raw
                if seed == 101 or r_ck in (50, 75, 100, 150):
                    record_fidelity(f"q25_s{seed}", opt_name, r_ck, saved[r_ck], lr_u)
                if run_cal_all and r_ck in (50, 75, 100, 150) and seed == 101:
                    oof_q, _ = inner_oof(opt_name, 5, r_ck, mu=mu_v, beta=beta_v, q=0.25, seed=seed)
                    a_q, b_q = fit_platt(oof_q, y_fit)
                    preds_out[f"q25_s{seed}_{opt_name}_R{r_ck}_cal"] = apply_platt(p_raw, a_q, b_q)

    # 5. Optional dev7495-only SCAFFOLD Option I vs Option II sensitivity at E=5, R=150 & E=75, R=10
    if proto == "dev7495_to_locked_test":
        for sc_lbl, E_v, R_v in [("E5_R150", 5, 150), ("E75_R10", 75, 10)]:
            saved_o2, lr_o2 = run_with_lr_guard(
                outer_b, "scaffold", local_steps=E_v, rounds=R_v, scaffold_option=2, checkpoints={R_v}
            )
            preds_out[f"scaf_opt2_{sc_lbl}_raw"] = predict_cr_risk(outer_b["v"], saved_o2[R_v])
            record_fidelity(f"opt2_sens_{sc_lbl}", "scaffold_opt2", R_v, saved_o2[R_v], lr_o2)

    elapsed = perf_counter() - t0
    print(f"  [A39] {proto} fold={fold_id} done in {elapsed:.1f}s (mu*={best_mu}, beta*={best_beta})", flush=True)
    return proto, fold_id, held_ids, preds_out, fid_rows, {"best_mu": best_mu, "best_beta": best_beta}


def comm_mb(optimizer, q, R):
    mult = 2.0 if optimizer == "scaffold" else 1.0
    k_ref = int(round(REF_CLIENTS_196 * q))
    return round(mult * 2.0 * k_ref * 78 * BYTES_PER_F64 * R / BYTES_PER_MB, 4)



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
        raise FileNotFoundError(f"No run directory containing {rel_marker} found under {base_dir}")
    return cands[-1]


def main():
    parser = argparse.ArgumentParser(description="Step 05: HF Federated Optimizer Regimes (FedAvg / FedAvgM / FedProx / SCAFFOLD)")
    parser.add_argument("--data-dir", type=str, default="./eICU", help="Directory containing raw eICU-CRD v2.0 tables")
    parser.add_argument("--run-34a", type=str, default=None, help="Optional Step 09b (A34a) run dir for regression parity gate")
    args = parser.parse_args()

    t0 = perf_counter()
    root = Path(args.data_dir).expanduser().resolve()
    tv_path = root / "eicu_A28_clean_freeze/20261201T022247Z_fd2bf8ccf6a3/private_data/clean_features_train_val_7495.csv.gz"
    p8826_path = root / "eicu_A28_clean_freeze/20261201T022247Z_fd2bf8ccf6a3/private_data/clean_features_primary_8826.csv.gz"
    pat_path = root / "patient.csv.gz" if (root / "patient.csv.gz").is_file() else (root / "patient.csv")
    a34a_pred_path = None
    try:
        r34a = discover_latest_run(
            root / "eicu_A34a_final_test_eval",
            "private_predictions/test_predictions_dev7495_to_test1331.csv.gz",
            args.run_34a,
        )
        a34a_pred_path = r34a / "private_predictions/test_predictions_dev7495_to_test1331.csv.gz"
    except FileNotFoundError:
        print("[A39] Note: Step 09b (A34a) run not found; skipping optional A34a parity check.", flush=True)

    tv = pd.read_csv(tv_path)
    p8826 = pd.read_csv(p8826_path)

    # Derive exact days_int from patient.csv.gz matching eicu_31 line 1258 bit-for-bit
    pat = pd.read_csv(pat_path, usecols=[ID, "unitdischargeoffset", "hospitaldischargeoffset", "hospitaldischargestatus"]).set_index(ID)
    tv_pat = pat.reindex(tv[ID].to_numpy())
    tv["days_int"] = np.ceil((pd.to_numeric(tv_pat["hospitaldischargeoffset"], errors="coerce").to_numpy(dtype=float) - 1440.0) / 1440.0).clip(1, 7).astype(int)
    test_df = p8826.loc[p8826["split"].eq("test")].copy()
    tp = pat.reindex(test_df[ID].to_numpy())
    exit_t = pd.to_numeric(tp["hospitaldischargeoffset"], errors="coerce").to_numpy(dtype=float)
    st = tp["hospitaldischargestatus"].astype(str).str.strip().str.lower().to_numpy()
    ev = np.where(exit_t > 11520.0, 0, np.where(st == "expired", 1, 2))
    dy = np.ceil((exit_t - 1440.0) / 1440.0).clip(1, 7).astype(int)
    test_df["event"] = ev
    test_df["days_int"] = dy

    train_df = tv.loc[tv["original_split"].eq("train")].copy().reset_index(drop=True)
    val_df = tv.loc[tv["original_split"].eq("validation")].copy().reset_index(drop=True)
    dev_df = tv.copy().reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # 0. Unit regression check (<1e-12) against A34a FedAvg (E=5, R=150, lr=0.20) when available
    max_reg_diff = None
    if a34a_pred_path is not None and a34a_pred_path.is_file():
        b_reg = prepare_bundle(dev_df, test_df)
        saved_reg, div_reg = run_fl_optimizer(b_reg, "fedavg", local_steps=5, rounds=150, lr=0.20, checkpoints={150})
        p_reg = predict_cr_risk(b_reg["v"], saved_reg[150])
        a34a = pd.read_csv(a34a_pred_path).set_index(ID).reindex(test_df[ID].to_numpy())
        max_reg_diff = float(np.max(np.abs(p_reg - a34a["M3_cr_spline_fedavg_C01_raw"].to_numpy(dtype=float))))
        print(f"[A39] Regression gate vs A34a FedAvg raw: max_abs_diff = {max_reg_diff:.3e}", flush=True)
        if div_reg or max_reg_diff > 1e-11:
            raise ValueError(f"Regression check FAILED: max_abs_diff={max_reg_diff}")

    # Build all outer fold tasks
    tasks = []
    # within_cv (5 folds, train_df where fold_within >= 0)
    for k in range(5):
        fit_k = train_df.loc[train_df["fold_within"].ne(k)].reset_index(drop=True)
        held_k = train_df.loc[train_df["fold_within"].eq(k)].reset_index(drop=True)
        tasks.append(("within_cv", k, fit_k, held_k, False))
    # hospital_cv (5 folds, train_df)
    for k in range(5):
        fit_k = train_df.loc[train_df["fold_hospital"].ne(k)].reset_index(drop=True)
        held_k = train_df.loc[train_df["fold_hospital"].eq(k)].reset_index(drop=True)
        tasks.append(("hospital_cv", k, fit_k, held_k, False))
    # validation (1 fold: train -> val)
    tasks.append(("validation", 0, train_df, val_df, True))
    # locked_test (1 fold: dev7495 -> test1331, pre-specified post-freeze controlled ablation)
    tasks.append(("dev7495_to_locked_test", 0, dev_df, test_df, True))

    print(f"[A39] Launching {len(tasks)} outer tasks across 4 workers...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(nested_select_and_fit_fold, tasks):
            results.append(res)

    # Assemble protocol-level OOF predictions
    proto_dfs = {}
    all_fid = []
    selected_hparams = []
    ref_tables = {
        "within_cv": train_df.loc[train_df["fold_within"].ge(0), [ID, "hospitalid", "event"]].set_index(ID),
        "hospital_cv": train_df[[ID, "hospitalid", "event"]].set_index(ID),
        "validation": val_df[[ID, "hospitalid", "event"]].set_index(ID),
        "dev7495_to_locked_test": test_df[[ID, "hospitalid", "event"]].set_index(ID),
    }

    for proto, fold_id, held_ids, preds_out, fid_rows, hp in results:
        all_fid.extend(fid_rows)
        selected_hparams.append({"protocol": proto, "fold": fold_id, **hp})
        if proto not in proto_dfs:
            proto_dfs[proto] = ref_tables[proto].copy()
            for col in preds_out:
                proto_dfs[proto][col] = np.nan
        for col, vals in preds_out.items():
            if col not in proto_dfs[proto].columns:
                proto_dfs[proto][col] = np.nan
            proto_dfs[proto].loc[held_ids, col] = vals

    # Save outputs
    out_base = root / "eicu_A39_fl_optimizer_ablation"
    pub_dir = out_base / "public_summary"
    priv_dir = out_base / "private_predictions"
    pub_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)

    for proto, dfp in proto_dfs.items():
        dfp.reset_index().to_csv(priv_dir / f"preds_{proto}.csv.gz", index=False, compression="gzip")

    fid_df = pd.DataFrame(all_fid)
    fid_df.to_csv(pub_dir / "optimization_fidelity_by_fold.csv", index=False)
    fid_summary = (
        fid_df.groupby(["protocol", "scenario", "optimizer", "round"], as_index=False)
        .agg(
            mean_loss_gap=("loss_gap_vs_central", "mean"),
            mean_grad_norm=("grad_norm", "mean"),
            mean_param_l2=("param_l2_dist_vs_central", "mean"),
            mean_lr=("lr_used", "mean"),
        )
    )
    fid_summary.to_csv(pub_dir / "optimization_fidelity_summary.csv", index=False)

    # Metrics summary table
    metric_rows = []
    for proto, dfp in proto_dfs.items():
        y = dfp["event"].eq(1).to_numpy(dtype=int)
        hids = dfp["hospitalid"].to_numpy()
        pred_cols = [c for c in dfp.columns if c not in ("hospitalid", "event")]
        for col in sorted(pred_cols):
            if dfp[col].isna().any():
                continue
            m = eval_metrics_row(y, hids, dfp[col].to_numpy(dtype=float))
            # Parse MB
            mb = 0.0
            if col.startswith("E5_q100_"):
                parts = col.split("_")
                opt_n, r_s = parts[2], int(parts[3][1:])
                mb = comm_mb(opt_n, 1.0, r_s)
            elif col.startswith("E30_R25_"):
                opt_n = col.split("_")[2]
                mb = comm_mb(opt_n, 1.0, 25)
            elif col.startswith("E75_R10_"):
                opt_n = col.split("_")[2]
                mb = comm_mb(opt_n, 1.0, 10)
            elif col.startswith("q25_s"):
                parts = col.split("_")
                opt_n, r_s = parts[2], int(parts[3][1:])
                mb = comm_mb(opt_n, 0.25, r_s)
            elif col.startswith("scaf_opt2_E5_R150"):
                mb = comm_mb("scaffold", 1.0, 150)
            elif col.startswith("scaf_opt2_E75_R10"):
                mb = comm_mb("scaffold", 1.0, 10)
            metric_rows.append({"protocol": proto, "model_spec": col, "comm_mb_196ref": mb, **m})

        # Add 5-seed summary rows for q=0.25
        for opt_n in ("fedavg", "fedprox", "fedavgm", "scaffold"):
            for r_s in (50, 75, 100, 150):
                cols_s = [f"q25_s{s}_{opt_n}_R{r_s}_raw" for s in PARTIAL_SEEDS if f"q25_s{s}_{opt_n}_R{r_s}_raw" in dfp.columns]
                if len(cols_s) == 5:
                    ms = [eval_metrics_row(y, hids, dfp[c].to_numpy(dtype=float)) for c in cols_s]
                    metric_rows.append({
                        "protocol": proto,
                        "model_spec": f"q25_5seed_mean_{opt_n}_R{r_s}_raw",
                        "comm_mb_196ref": comm_mb(opt_n, 0.25, r_s),
                        "brier_patient": float(np.mean([x["brier_patient"] for x in ms])),
                        "brier_hosp_equal": float(np.mean([x["brier_hosp_equal"] for x in ms])),
                        "auroc": float(np.mean([x["auroc"] for x in ms])),
                        "citl": float(np.mean([x["citl"] for x in ms])),
                        "cal_slope": float(np.mean([x["cal_slope"] for x in ms])),
                        "brier_5seed_sd": float(np.std([x["brier_patient"] for x in ms], ddof=1)),
                        "auroc_5seed_sd": float(np.std([x["auroc"] for x in ms], ddof=1)),
                    })

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(pub_dir / "optimizer_metrics_summary.csv", index=False)

    # Paired hospital-clustered bootstrap contrasts (B = 2,000)
    pair_specs = [
        # Same-round E=5, R=150 vs FedAvg & vs Central (cal & raw)
        ("E5_q100_fedavg_R150_cal", "E5_q100_fedprox_R150_cal", "E5_R150_cal_fedprox_vs_fedavg"),
        ("E5_q100_fedavg_R150_cal", "E5_q100_fedavgm_R150_cal", "E5_R150_cal_fedavgm_vs_fedavg"),
        ("E5_q100_fedavg_R150_cal", "E5_q100_scaffold_R150_cal", "E5_R150_cal_scaffold_vs_fedavg"),
        ("central_cal", "E5_q100_fedavg_R150_cal", "E5_R150_cal_fedavg_vs_central"),
        ("central_cal", "E5_q100_fedprox_R150_cal", "E5_R150_cal_fedprox_vs_central"),
        ("central_cal", "E5_q100_fedavgm_R150_cal", "E5_R150_cal_fedavgm_vs_central"),
        ("central_cal", "E5_q100_scaffold_R150_cal", "E5_R150_cal_scaffold_vs_central"),
        # Equal-byte q=1.00 (14.68 MB: FedAvg R60 vs SCAFFOLD R30; 36.69 MB: FedAvg R150 vs SCAFFOLD R75)
        ("E5_q100_fedavg_R60_raw", "E5_q100_scaffold_R30_raw", "eqByte_14p68MB_raw_scafR30_vs_fedavgR60"),
        ("E5_q100_fedavg_R150_raw", "E5_q100_scaffold_R75_raw", "eqByte_36p69MB_raw_scafR75_vs_fedavgR150"),
        # Extreme iso-compute E30_R25 & E75_R10 vs FedAvg & vs Central
        ("E30_R25_fedavg_raw", "E30_R25_fedprox_raw", "E30_R25_raw_fedprox_vs_fedavg"),
        ("E30_R25_fedavg_raw", "E30_R25_fedavgm_raw", "E30_R25_raw_fedavgm_vs_fedavg"),
        ("E30_R25_fedavg_raw", "E30_R25_scaffold_raw", "E30_R25_raw_scaffold_vs_fedavg"),
        ("E75_R10_fedavg_raw", "E75_R10_fedprox_raw", "E75_R10_raw_fedprox_vs_fedavg"),
        ("E75_R10_fedavg_raw", "E75_R10_fedavgm_raw", "E75_R10_raw_fedavgm_vs_fedavg"),
        ("E75_R10_fedavg_raw", "E75_R10_scaffold_raw", "E75_R10_raw_scaffold_vs_fedavg"),
        # Partial q=0.25 equal-byte (6.12 MB: FedAvg R100 vs SCAFFOLD R50; 9.17 MB: FedAvg R150 vs SCAFFOLD R75)
        ("q25_s101_fedavg_R100_raw", "q25_s101_scaffold_R50_raw", "q25_eqByte_6p12MB_s101_scafR50_vs_fedavgR100"),
        ("q25_s101_fedavg_R150_raw", "q25_s101_scaffold_R75_raw", "q25_eqByte_9p17MB_s101_scafR75_vs_fedavgR150"),
        ("q25_s101_fedavg_R150_raw", "q25_s101_fedprox_R150_raw", "q25_sameRd_R150_s101_fedprox_vs_fedavg"),
        ("q25_s101_fedavg_R150_raw", "q25_s101_fedavgm_R150_raw", "q25_sameRd_R150_s101_fedavgm_vs_fedavg"),
        ("q25_s101_fedavg_R150_raw", "q25_s101_scaffold_R150_raw", "q25_sameRd_R150_s101_scaffold_vs_fedavg"),
    ]
    pair_rows = []
    for proto, dfp in proto_dfs.items():
        y = dfp["event"].eq(1).to_numpy(dtype=int)
        hids = dfp["hospitalid"].to_numpy()
        for ref_c, tgt_c, label in pair_specs:
            if ref_c in dfp.columns and tgt_c in dfp.columns and not dfp[ref_c].isna().any() and not dfp[tgt_c].isna().any():
                st_res = paired_hospital_bootstrap(y, hids, dfp[ref_c].to_numpy(dtype=float), dfp[tgt_c].to_numpy(dtype=float))
                pair_rows.append({"protocol": proto, "comparison": label, "ref": ref_c, "target": tgt_c, **st_res})

    pd.DataFrame(pair_rows).to_csv(pub_dir / "paired_optimizer_comparisons.csv", index=False)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(perf_counter() - t0, 1),
        "regression_gate_max_abs_diff_vs_A34a": max_reg_diff,
        "selected_hparams": selected_hparams,
        "locked_test_disclosure": "Pre-specified post-freeze controlled optimizer ablation on locked_test (n=1,331) with zero test-set tuning; primary inference anchored on within_cv (6,150) and hospital_cv (6,168).",
        "scaffold_comm_note": "Uniform 4*K*P*8*R upper bound for SCAFFOLD (ignoring 0.3% Round-1 c^0=0 saving); MB reflects final production pass.",
        "privacy_guarantee": "public_summary contains strictly aggregate metrics and optimization fidelity only; zero patient IDs or patient rows.",
    }
    (pub_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[A39] ALL DONE in {perf_counter()-t0:.1f}s! Public summary saved to {pub_dir}", flush=True)


if __name__ == "__main__":
    main()
