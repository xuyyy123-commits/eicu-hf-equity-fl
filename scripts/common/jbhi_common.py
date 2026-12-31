# -*- coding: utf-8 -*-
"""Shared verified statistical, modeling, bootstrap, and privacy utilities for JBHI A42-A45."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import rankdata

ID = "patientunitstayid"
FEATURES = ["age"] + [
    v + "_" + s
    for v in ("heartrate", "sao2")
    for s in ("n_hours", "mean", "min", "max", "last", "slope")
]
SPLINE_VARS = [
    "age",
    "heartrate_mean",
    "heartrate_min",
    "heartrate_max",
    "sao2_mean",
    "sao2_min",
]
FORBIDDEN_PRIVACY_COLS = {
    "patientunitstayid",
    "uniquepid",
    "hospitalid",
    "subject_id",
    "hadm_id",
    "stay_id",
    "patienthealthsystemstayid",
}
C_FIXED = 0.1


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_privacy_clean(df: pd.DataFrame, name: str) -> None:
    lower_cols = {c.strip().lower() for c in df.columns}
    hit = lower_cols & FORBIDDEN_PRIVACY_COLS
    if hit:
        raise ValueError(f"[PRIVACY VIOLATION] {name} contains forbidden columns: {sorted(hit)}")


def assert_json_privacy_clean(obj, name: str) -> None:
    txt = json.dumps(obj, ensure_ascii=False).lower()
    for bad in ("patientunitstayid", "uniquepid", "subject_id", "hadm_id", "stay_id"):
        if bad in txt:
            raise ValueError(f"[PRIVACY VIOLATION] {name} mentions forbidden token: {bad}")


def fast_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def design(x: np.ndarray, day: int) -> np.ndarray:
    tc = np.zeros((len(x), 6), dtype=float)
    if day > 1:
        tc[:, day - 2] = 1.0
    return np.column_stack((np.ones(len(x), dtype=float), x, tc))


def predict_cr_risk(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    risk = np.zeros(len(v), dtype=float)
    rem = np.ones(len(v), dtype=float)
    for day in range(1, 8):
        p = fast_softmax(design(v, day) @ w)
        risk += rem * p[:, 1]
        rem *= p[:, 0]
    return np.clip(risk, 0.0, 1.0)


def expand_person_days(x: np.ndarray, days: np.ndarray, event: np.ndarray):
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


def init_cr_weights(n_features: int, counts: np.ndarray) -> np.ndarray:
    start = np.zeros((n_features + 7, 3), dtype=float)
    logits = np.log(counts + 0.5)
    logits -= logits.mean(axis=1, keepdims=True)
    start[0] = logits[0]
    start[-6:] = logits[1:] - logits[0]
    return start


def build_features(fit_df: pd.DataFrame, held_df: pd.DataFrame, use_splines: bool = True, var_denom_mode: str = "count"):
    """Exact federated standardization + 3-knot RCS matching A41 (var_denom_mode='count') or A34a ('total')."""
    raw_fit = fit_df[FEATURES].to_numpy(dtype=float)
    raw_held = held_df[FEATURES].to_numpy(dtype=float)
    knots_info: Dict[str, Tuple[float, float, float]] = {}

    if use_splines:
        sp_f, sp_h = [], []
        for col in SPLINE_VARS:
            fv = fit_df[col].to_numpy(dtype=float)
            hv = held_df[col].to_numpy(dtype=float)
            valid = fv[np.isfinite(fv)]
            t1, t2, t3 = (float(z) for z in np.percentile(valid, [10.0, 50.0, 90.0]))
            knots_info[col] = (t1, t2, t3)
            r1 = (t3 - t1) / (t3 - t2)
            r2 = (t2 - t1) / (t3 - t2)
            den = (t3 - t1) ** 2

            def rcs(a):
                o = np.full(len(a), np.nan, dtype=float)
                ok = np.isfinite(a)
                v = a[ok]
                o[ok] = (
                    np.maximum(v - t1, 0.0) ** 3
                    - r1 * (np.maximum(v - t2, 0.0) ** 3)
                    + r2 * (np.maximum(v - t3, 0.0) ** 3)
                ) / den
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
    denom = np.maximum(cnt, 1.0) if var_denom_mode == "count" else float(len(fit_df))
    var = np.maximum(sq - tot * center, 0.0) / denom
    scale = np.where(var > 1e-12, np.sqrt(var), 1.0)
    x_fit = np.where(np.isfinite(raw_fit), (raw_fit - center) / scale, 0.0)
    x_held = np.where(np.isfinite(raw_held), (raw_held - center) / scale, 0.0)
    spec = {
        "feature_cols": list(FEATURES),
        "spline_vars": list(SPLINE_VARS) if use_splines else [],
        "knots": knots_info,
        "center": center,
        "scale": scale,
    }
    return x_fit, x_held, groups, spec


def build_buckets(raw_clients, n_rows: int):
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


def prepare_cr_bundle(fit_df: pd.DataFrame, held_df: pd.DataFrame, C_val: float = C_FIXED, var_denom_mode: str = "count") -> Dict:
    x_fit, x_held, groups, spec = build_features(fit_df, held_df, use_splines=True, var_denom_mode=var_denom_mode)
    days = fit_df["days_int"].to_numpy(dtype=int)
    ev = fit_df["event"].to_numpy(dtype=int)
    x_all, y_all, counts = expand_person_days(x_fit, days, ev)
    n_rows = len(x_all)
    raw_clients = []
    client_rows = []
    client_hids = []
    for hid, pos in groups.items():
        xc, yc, _ = expand_person_days(x_fit[pos], days[pos], ev[pos])
        raw_clients.append((xc, yc))
        client_rows.append(float(len(xc)))
        client_hids.append(int(hid))
    client_alpha = np.asarray(client_rows, dtype=float) / float(n_rows)
    return {
        "x": x_all,
        "y": y_all,
        "v": x_held,
        "start": init_cr_weights(x_fit.shape[1], counts),
        "penalty": 1.0 / (float(C_val) * float(n_rows)),
        "n_rows": int(n_rows),
        "n_clients": int(len(raw_clients)),
        "client_alpha": client_alpha,
        "client_hids": client_hids,
        "raw_clients": raw_clients,
        "buckets": build_buckets(raw_clients, n_rows),
        "spec": spec,
        "x_fit_std": x_fit,
    }


def eval_objective(bundle: Dict, w: np.ndarray) -> Tuple[float, float]:
    x_all, y_all, pen = bundle["x"], bundle["y"], bundle["penalty"]
    n_rows = float(bundle["n_rows"])
    logits = x_all @ w
    loss = float(np.mean(logsumexp(logits, axis=1) - (y_all * logits).sum(axis=1)) + 0.5 * pen * np.sum(w[1:] ** 2))
    p = fast_softmax(logits)
    g = (x_all.T @ (p - y_all)) / n_rows
    g[1:] += pen * w[1:]
    return loss, float(np.linalg.norm(g))


def solve_lbfgs(bundle: Dict) -> np.ndarray:
    x_all, y_all, start, pen = bundle["x"], bundle["y"], bundle["start"], bundle["penalty"]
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


def make_inner_3folds(fit_df: pd.DataFrame, group_by_hospital: bool = False, salt: str = "a41") -> np.ndarray:
    """Outcome-blind 3-fold inner split matching A41 (salt='a41') or A39 (salt='inner3') bit-for-bit."""
    if group_by_hospital:
        prefix = "a41-in3h" if salt == "a41" else f"{salt}-h"
        h_sizes = fit_df.groupby("hospitalid").size()
        ordered = sorted(
            h_sizes.index.tolist(),
            key=lambda s: (-int(h_sizes.loc[s]), hashlib.sha256((f"{prefix}|{int(s)}").encode()).hexdigest()),
        )
        loads, cnts, asgn = [0, 0, 0], [0, 0, 0], {}
        for s in ordered:
            bk = min(range(3), key=lambda k: (loads[k], cnts[k], k))
            asgn[s] = bk
            loads[bk] += int(h_sizes.loc[s])
            cnts[bk] += 1
        return fit_df["hospitalid"].map(asgn).to_numpy(dtype=int)

    p_item = "a41-in3" if salt == "a41" else salt
    p_off = "a41-off" if salt == "a41" else f"{salt}-off"
    f = np.full(len(fit_df), -1, dtype=int)
    ids_arr = fit_df[ID].to_numpy()
    for site, pos in fit_df.groupby("hospitalid", sort=True).indices.items():
        keys = [hashlib.sha256((f"{p_item}|{int(site)}|{int(ids_arr[p])}").encode()).hexdigest() for p in pos]
        order = np.argsort(keys, kind="mergesort")
        offset = int(hashlib.sha256((f"{p_off}|{int(site)}").encode()).hexdigest()[:8], 16) % 3
        f[pos[order]] = (np.arange(len(pos)) + offset) % 3
    return f


def fit_platt(p_raw: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    p_c = np.clip(np.asarray(p_raw, dtype=float), 1e-6, 1.0 - 1e-6)
    lp = np.log(p_c / (1.0 - p_c))
    y_arr = np.asarray(y, dtype=float)

    def obj(params):
        a, b = params[0], params[1]
        eta = a + b * lp
        loss = float(np.mean(np.logaddexp(0.0, eta) - y_arr * eta))
        diff = expit(eta) - y_arr
        return loss, np.array([float(np.mean(diff)), float(np.mean(diff * lp))])

    res = minimize(obj, np.array([0.0, 1.0]), jac=True, method="BFGS")
    return float(res.x[0]), float(res.x[1])


def apply_platt(p_raw: np.ndarray, a: float, b: float) -> np.ndarray:
    p_c = np.clip(np.asarray(p_raw, dtype=float), 1e-6, 1.0 - 1e-6)
    return expit(a + b * np.log(p_c / (1.0 - p_c)))


def compute_auroc(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    n1, n0 = int(np.sum(y == 1)), int(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(p)
    return float((np.sum(ranks[y == 1]) - n1 * (n1 + 1.0) / 2.0) / float(n1 * n0))


def compute_citl(y: np.ndarray, p: np.ndarray) -> float:
    p_c = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    lp = np.log(p_c / (1.0 - p_c))
    y_arr = np.asarray(y, dtype=float)

    def obj(a_arr):
        eta = a_arr[0] + lp
        return float(np.mean(np.logaddexp(0.0, eta) - y_arr * eta)), np.array([float(np.mean(expit(eta) - y_arr))])

    return float(minimize(obj, np.array([0.0]), jac=True, method="BFGS").x[0])


def compute_cal_slope(y: np.ndarray, p: np.ndarray) -> float:
    _, b = fit_platt(p, y)
    return float(b)


def eval_metrics_row(y: np.ndarray, hids: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    y_f = np.asarray(y, dtype=float)
    p_f = np.asarray(p, dtype=float)
    sq = (p_f - y_f) ** 2
    o_e = float(np.sum(y_f) / max(float(np.sum(p_f)), 1e-12))
    return {
        "n_eval": int(len(y_f)),
        "n_hospitals": int(len(np.unique(hids))),
        "n_deaths": int(np.sum(y_f == 1.0)),
        "brier_patient": float(np.mean(sq)),
        "brier_hosp_equal": float(pd.Series(sq).groupby(hids).mean().mean()),
        "auroc": compute_auroc(y, p_f),
        "citl": compute_citl(y, p_f),
        "cal_slope": compute_cal_slope(y, p_f),
        "o_over_e": o_e,
    }


def paired_hosp_bootstrap(y: np.ndarray, hids: np.ndarray, p_ref: np.ndarray, p_tgt: np.ndarray, seed: int = 20261224, B: int = 2000) -> Dict[str, float]:
    """Positive delta_brier means target improves over reference (ref_brier - tgt_brier > 0)."""
    y_i = np.asarray(y, dtype=int)
    y_f = y_i.astype(float)
    uniq_h = np.unique(hids)
    H = len(uniq_h)
    h_idx = [np.where(hids == h)[0] for h in uniq_h]
    sq_diff = (p_ref - y_f) ** 2 - (p_tgt - y_f) ** 2
    n_h = np.array([len(ix) for ix in h_idx], dtype=float)
    sum_diff_h = np.array([float(np.sum(sq_diff[ix])) for ix in h_idx], dtype=float)
    mean_diff_h = sum_diff_h / n_h

    pt_db_pat = float(np.mean(sq_diff))
    pt_db_hosp = float(np.mean(mean_diff_h))
    pt_dauc = compute_auroc(y_i, p_tgt) - compute_auroc(y_i, p_ref)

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
        at, ar = compute_auroc(y_i[sel], p_tgt[sel]), compute_auroc(y_i[sel], p_ref[sel])
        if np.isfinite(at) and np.isfinite(ar):
            boot_dauc.append(at - ar)
    va = np.asarray(boot_dauc, dtype=float)

    def p2(arr):
        if len(arr) < 10:
            return float("nan")
        if np.all(arr == 0.0):
            return 1.0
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
        "dauc_ci_lo": float(np.percentile(va, 2.5)) if len(va) >= 10 else float("nan"),
        "dauc_ci_hi": float(np.percentile(va, 97.5)) if len(va) >= 10 else float("nan"),
        "dauc_p": p2(va) if len(va) >= 10 else float("nan"),
    }


def write_checksums(pub_dir: Path, out_root: Path) -> Dict[str, Dict]:
    lines = []
    meta = {}
    for fp in sorted(pub_dir.iterdir()):
        if not fp.is_file() or fp.name == "checksums.sha256":
            continue
        if fp.suffix == ".csv":
            assert_privacy_clean(pd.read_csv(fp, nrows=5), fp.name)
        h = sha256_file(fp)
        rel = fp.relative_to(out_root).as_posix()
        lines.append(f"{h}  {rel}")
        meta[rel] = {"bytes": int(fp.stat().st_size), "sha256": h}
    (out_root / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return meta
