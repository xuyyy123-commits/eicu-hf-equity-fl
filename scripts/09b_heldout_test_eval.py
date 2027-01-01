# -*- coding: utf-8 -*-
"""第34a步：一次性锁箱测试集（test, 1,331人）最终验证。

兼容 Python 3.7；仅依赖原环境已有的 numpy / pandas / scipy（可选调用 eicu_34a_rsf_test.R 运行锁定 RSF）。
核心原则：
1. 仅评测截至第32步已全部锁定的模型规格、超参数（C=0.1, mu=0.5, nodesize=80 等）与预算变体，
   不在测试集上做任何网格搜索或重新选参。
2. 运行两套锁定评测协议：
   - dev7495_to_test1331（主验证：train + validation 共 7,495 人训练 -> test 1,331 人评测）
   - train6168_to_test1331（敏感性验证：仅 train 6,168 人训练 -> test 1,331 人评测，便于与前序CV对照）
3. 全部 _cal 重校准模型的 Platt 参数 (a, b) 严格仅从各自训练集的“内层院内分层3折（inner-OOF）”学习，绝不偷看测试集。
4. 逐人测试集预测仅保留在服务器 private_predictions/；回传 ZIP 仅包含 5 张聚合统计表与 manifest.json，
   并在 manifest 中透明披露历史第9步曾触碰旧特征测试集的背景。
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import rankdata


VERSION = "A34a-final-test-eval-v1"
ID = "patientunitstayid"
VARIABLES = ("heartrate", "sao2")
SUFFIXES = ("n_hours", "mean", "min", "max", "last", "slope")
FEATURES = ["age"] + [var + "_" + name for var in VARIABLES for name in SUFFIXES]
SPLINE_VARS = ["age", "heartrate_mean", "heartrate_min", "heartrate_max", "sao2_mean", "sao2_min"]

LANDMARK_MIN = 1440.0
HORIZON_END_MIN = 11520.0
EB_M_GRID = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0, 200.0, 500.0, float("inf")]

BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261206

MODEL_META = [
    ("L1_local", "L1b_local_C01_fb_raw", "raw", 0.0),
    ("L1_local", "L1c_local_C01_fb_jeffreys", "raw", 0.0),
    ("L2_counts", "L2a_pooled_global_rate", "raw", 0.0),
    ("L2_counts", "L2b_shared_counts_eb_smooth", "raw", 0.0),
    ("L3_federated", "M1_cr_linear_fedavg_C10_raw", "raw", 28.224),
    ("L3_federated", "M2_cr_linear_fedprox_C01_raw", "raw", 28.224),
    ("L3_federated", "M2_cr_linear_fedprox_C01_cal", "calibrated", 28.224),
    ("L3_federated", "M3_cr_spline_fedavg_C01_raw", "raw", 36.6912),
    ("L3_federated", "M3_cr_spline_fedavg_C01_cal", "calibrated", 36.6912),
    ("L3_federated_budget", "M3b_cr_spline_fedavg_R60_budget_raw", "raw", 14.67648),
    ("L3_federated_budget", "M3b_cr_spline_fedavg_R60_budget_cal", "calibrated", 14.67648),
    ("L3_federated_partial", "M3c_cr_spline_fedavg_q25_R150_raw", "raw", 9.1728),
    ("L3_federated_partial", "M3c_cr_spline_fedavg_q25_R150_cal", "calibrated", 9.1728),
    ("L3_federated_binary", "M4_bin7d_linear_fedavg_C01_raw", "raw", 6.5856),
    ("L3_federated_binary", "M4_bin7d_linear_fedavg_C01_cal", "calibrated", 6.5856),
    ("L4_central", "M1_cr_linear_central_C10_raw", "raw", 0.0),
    ("L4_central", "M2_cr_linear_central_C01_raw", "raw", 0.0),
    ("L4_central", "M2_cr_linear_central_C01_cal", "calibrated", 0.0),
    ("L4_central", "M3_cr_spline_central_C01_raw", "raw", 0.0),
    ("L4_central", "M3_cr_spline_central_C01_cal", "calibrated", 0.0),
    ("L4_central_binary", "M4_bin7d_linear_central_C01_raw", "raw", 0.0),
    ("L4_central_binary", "M4_bin7d_linear_central_C01_cal", "calibrated", 0.0),
    ("L4_central_rsf", "RSF_fixed_ns15_raw", "raw", 0.0),
    ("L4_central_rsf", "RSF_fixed_ns15_cal", "calibrated", 0.0),
    ("L4_central_rsf", "RSF_nested_ns80_raw", "raw", 0.0),
    ("L4_central_rsf", "RSF_nested_ns80_cal", "calibrated", 0.0),
]

PAIRED_SPECS = [
    ("L1b_local_C01_fb_raw", "L2b_shared_counts_eb_smooth", "step1_gain_local_to_eb_counts"),
    ("L2b_shared_counts_eb_smooth", "M3_cr_spline_fedavg_C01_cal", "step2_gain_eb_to_fed_spline_cal"),
    ("L1b_local_C01_fb_raw", "M3_cr_spline_fedavg_C01_cal", "total_gain_local_to_fed_spline_cal"),
    ("L1b_local_C01_fb_raw", "M1_cr_linear_fedavg_C10_raw", "total_gain_local_to_fed_linear_C10"),
    ("L1c_local_C01_fb_jeffreys", "M3_cr_spline_fedavg_C01_cal", "total_gain_local_jeffreys_to_fed_spline_cal"),
    ("M1_cr_linear_fedavg_C10_raw", "M2_cr_linear_fedprox_C01_raw", "fed_tuning_gain_M1_to_M2_raw"),
    ("M2_cr_linear_fedprox_C01_cal", "M3_cr_spline_fedavg_C01_cal", "spline_vs_linear_fed_cal"),
    ("M4_bin7d_linear_fedavg_C01_cal", "M2_cr_linear_fedprox_C01_cal", "cr_linear_vs_bin7d_fed_cal"),
    ("M4_bin7d_linear_fedavg_C01_cal", "M3_cr_spline_fedavg_C01_cal", "cr_spline_vs_bin7d_fed_cal"),
    ("M3_cr_spline_fedavg_C01_raw", "M3_cr_spline_fedavg_C01_cal", "recal_gain_fed_spline"),
    ("M3_cr_spline_fedavg_C01_cal", "M3_cr_spline_central_C01_cal", "decent_gap_fed_minus_central_spline_cal"),
    ("M3_cr_spline_fedavg_C01_raw", "M3_cr_spline_central_C01_raw", "decent_gap_fed_minus_central_spline_raw"),
    ("M2_cr_linear_fedprox_C01_cal", "M2_cr_linear_central_C01_cal", "decent_gap_fed_minus_central_linear_cal"),
    ("M1_cr_linear_fedavg_C10_raw", "M1_cr_linear_central_C10_raw", "decent_gap_fed_minus_central_linear_C10_raw"),
    ("M3b_cr_spline_fedavg_R60_budget_cal", "M3_cr_spline_fedavg_C01_cal", "budget_R60_minus_R150_spline_cal"),
    ("M3b_cr_spline_fedavg_R60_budget_cal", "M3_cr_spline_central_C01_cal", "budget_R60_minus_central_spline_cal"),
    ("M3c_cr_spline_fedavg_q25_R150_cal", "M3_cr_spline_fedavg_C01_cal", "partial_q25_minus_full_spline_cal"),
    ("M3c_cr_spline_fedavg_q25_R150_cal", "M3_cr_spline_central_C01_cal", "partial_q25_minus_central_spline_cal"),
    ("RSF_fixed_ns15_raw", "RSF_nested_ns80_cal", "rsf_total_tuning_and_recal_gain"),
    ("RSF_nested_ns80_cal", "M3_cr_spline_fedavg_C01_cal", "rsf_nested_cal_minus_fed_spline_cal"),
    ("RSF_nested_ns80_cal", "M3_cr_spline_central_C01_cal", "rsf_nested_cal_minus_central_spline_cal"),
    ("RSF_nested_ns80_cal", "M3b_cr_spline_fedavg_R60_budget_cal", "rsf_nested_cal_minus_budget_R60_cal"),
]

SUBGROUP_CONTRASTS = [
    ("L1b_local_C01_fb_raw", "M3_cr_spline_fedavg_C01_cal", "collab_gain_local_to_fed_spline_cal"),
    ("L1b_local_C01_fb_raw", "L2b_shared_counts_eb_smooth", "step1_gain_local_to_eb_counts"),
    ("L2b_shared_counts_eb_smooth", "M3_cr_spline_fedavg_C01_cal", "step2_gain_eb_to_fed_spline_cal"),
    ("M3_cr_spline_fedavg_C01_cal", "M3_cr_spline_central_C01_cal", "decent_gap_fed_minus_central_spline_cal"),
    ("RSF_nested_ns80_cal", "M3_cr_spline_fedavg_C01_cal", "rsf_nested_cal_minus_fed_spline_cal"),
]

CALIBRATION_BIN_MODELS = [
    "L1b_local_C01_fb_raw",
    "M3_cr_spline_fedavg_C01_raw",
    "M3_cr_spline_fedavg_C01_cal",
    "M3_cr_spline_central_C01_cal",
    "M3b_cr_spline_fedavg_R60_budget_cal",
    "RSF_nested_ns80_cal",
]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_table(root, name, required=True):
    for suffix in (".csv.gz", ".csv"):
        candidate = root / (name + suffix)
        if candidate.is_file():
            return candidate
    if required:
        raise ValueError("找不到数据表：" + name + ".csv.gz 或 .csv")
    return None


def resolve_rscript(root, rscript_arg):
    if rscript_arg:
        return rscript_arg
    hint = root / "eicu_A26_Rscript_path.txt"
    if hint.is_file():
        cand = hint.read_text(encoding="utf-8-sig").strip().splitlines()[0].strip()
        if cand and Path(cand).is_file():
            return cand
    return "Rscript"


def fast_softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def design(x, day):
    time_columns = np.zeros((len(x), 6), dtype=float)
    if day > 1:
        time_columns[:, day - 2] = 1.0
    return np.column_stack((np.ones(len(x), dtype=float), x, time_columns))


def predict_cr_risk(v, w):
    risk = np.zeros(len(v), dtype=float)
    remaining = np.ones(len(v), dtype=float)
    for day in range(1, 8):
        p = fast_softmax(design(v, day) @ w)
        risk += remaining * p[:, 1]
        remaining *= p[:, 0]
    if not np.isfinite(risk).all() or ((risk < -1e-10) | (risk > 1.0 + 1e-10)).any():
        raise ValueError("竞争风险预测异常")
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
    return x_exp, y_oh, y_int, counts


def init_cr_weights(n_features, counts):
    start = np.zeros((n_features + 7, 3), dtype=float)
    logits = np.log(counts + 0.5)
    logits -= logits.mean(axis=1, keepdims=True)
    start[0] = logits[0]
    start[-6:] = logits[1:] - logits[0]
    return start


def build_feature_matrices(fit_df, held_df, feature_cols, use_splines=False):
    """严格仅用 fit_df 计算样条结点及联邦一/二阶矩标准化，绝不触碰 held_df。"""
    raw_fit = fit_df[feature_cols].to_numpy(dtype=float)
    raw_held = held_df[feature_cols].to_numpy(dtype=float)

    if use_splines:
        sp_fit_cols = []
        sp_held_cols = []
        for col in SPLINE_VARS:
            f_vals = fit_df[col].to_numpy(dtype=float)
            h_vals = held_df[col].to_numpy(dtype=float)
            valid = f_vals[np.isfinite(f_vals)]
            if len(valid) < 10:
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
                u1 = np.maximum(v - t1, 0.0) ** 3
                u2 = np.maximum(v - t2, 0.0) ** 3
                u3 = np.maximum(v - t3, 0.0) ** 3
                out[ok] = (u1 - ratio * u2 + ratio2 * u3) / denom
                return out

            sp_fit_cols.append(rcs_basis(f_vals))
            sp_held_cols.append(rcs_basis(h_vals))
        if sp_fit_cols:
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


def build_client_buckets(raw_clients, n_rows, is_multiclass=True):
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
        mask_b = np.zeros((bh, lmax, 1), dtype=float)
        inv_n_b = np.zeros((bh, 1, 1), dtype=float)
        agg_w_b = np.zeros((bh, 1, 1), dtype=float)
        n_c_b = np.zeros((bh, 1, 1), dtype=float)
        client_ids_b = np.zeros(bh, dtype=int)
        if is_multiclass:
            y_b = np.zeros((bh, lmax, 3), dtype=float)
        else:
            y_b = np.zeros((bh, lmax, 1), dtype=float)

        for i, (cid, xc, yc) in enumerate(grp):
            na = len(xc)
            x_b[i, :na, :] = xc
            if is_multiclass:
                y_b[i, :na, :] = yc
            else:
                y_b[i, :na, 0] = yc
            mask_b[i, :na, 0] = 1.0
            inv_n_b[i, 0, 0] = 1.0 / float(na)
            agg_w_b[i, 0, 0] = float(na) / float(n_rows)
            n_c_b[i, 0, 0] = float(na)
            client_ids_b[i] = cid
        x_b_t = np.ascontiguousarray(np.transpose(x_b, (0, 2, 1)))
        buckets.append((x_b, x_b_t, y_b, mask_b, inv_n_b, agg_w_b, n_c_b, client_ids_b, bh))
    return buckets


def prepare_cr_bundle(fit_df, held_df, feature_cols, use_splines=False):
    x_fit, x_held, groups = build_feature_matrices(fit_df, held_df, feature_cols, use_splines=use_splines)
    days = fit_df["days_int"].to_numpy(dtype=int)
    event = fit_df["event"].to_numpy(dtype=int)

    raw_clients = []
    counts = np.zeros((7, 3), dtype=float)
    for pos in groups.values():
        x_c, y_c, _, cnt_c = expand_person_days(x_fit[pos], days[pos], event[pos])
        raw_clients.append((x_c, y_c))
        counts += cnt_c

    start = init_cr_weights(x_fit.shape[1], counts)
    x_all = np.vstack([c[0] for c in raw_clients])
    y_all = np.vstack([c[1] for c in raw_clients])
    n_rows = float(len(x_all))
    buckets = build_client_buckets(raw_clients, n_rows, is_multiclass=True)
    return {
        "buckets": buckets, "x": x_all, "y": y_all, "start": start, "v": x_held,
        "n_rows": n_rows, "n_features": int(x_fit.shape[1]),
        "n_params": int(start.size), "n_clients": int(len(raw_clients)),
    }


def prepare_bin7d_bundle(fit_df, held_df, feature_cols, use_splines=False):
    x_fit, x_held, groups = build_feature_matrices(fit_df, held_df, feature_cols, use_splines=use_splines)
    y_bin = fit_df["event"].eq(1).to_numpy(dtype=float)

    x_fit_d = np.column_stack((np.ones(len(x_fit), dtype=float), x_fit))
    x_held_d = np.column_stack((np.ones(len(x_held), dtype=float), x_held))

    raw_clients = [(x_fit_d[pos], y_bin[pos]) for pos in groups.values()]
    n_rows = float(len(x_fit_d))
    buckets = build_client_buckets(raw_clients, n_rows, is_multiclass=False)

    p0 = float(np.clip(np.mean(y_bin), 1e-5, 1.0 - 1e-5))
    start = np.zeros(x_fit_d.shape[1], dtype=float)
    start[0] = np.log(p0 / (1.0 - p0))
    return {
        "buckets": buckets, "x": x_fit_d, "y": y_bin, "start": start, "v": x_held_d,
        "n_rows": n_rows, "n_features": int(x_fit.shape[1]),
        "n_params": int(start.size), "n_clients": int(len(raw_clients)),
    }


def eval_cr_objective(bundle, w, penalty):
    x_all, y_all, n_rows = bundle["x"], bundle["y"], bundle["n_rows"]
    logits = x_all @ w
    loss_val = float(
        np.mean(logsumexp(logits, axis=1) - (y_all * logits).sum(axis=1))
        + 0.5 * penalty * np.sum(w[1:] ** 2)
    )
    g_all = (x_all.T @ (fast_softmax(logits) - y_all)) / n_rows
    g_all[1:] += penalty * w[1:]
    return loss_val, float(np.linalg.norm(g_all))


def eval_bin7d_objective(bundle, w, penalty):
    x_all, y_all, n_rows = bundle["x"], bundle["y"], bundle["n_rows"]
    eta = x_all @ w
    loss_val = float(np.mean(np.logaddexp(0.0, eta) - y_all * eta) + 0.5 * penalty * np.sum(w[1:] ** 2))
    g_all = (x_all.T @ (expit(eta) - y_all)) / n_rows
    g_all[1:] += penalty * w[1:]
    return loss_val, float(np.linalg.norm(g_all))


def fit_cr_model(bundle, mode, C_val=1.0, mu=0.0, rounds=150, local_steps=5, lr=0.20,
                 checkpoints=None, participation_frac=1.0, rng=None):
    start = bundle["start"]
    x_all, y_all, n_rows = bundle["x"], bundle["y"], bundle["n_rows"]
    penalty = 1.0 / (float(C_val) * n_rows)

    began = perf_counter()
    ckpt_out = {}
    if mode == "central":
        x_t = x_all.T

        def objective(flat):
            w_loc = flat.reshape(start.shape)
            logits = x_all @ w_loc
            loss = np.mean(logsumexp(logits, axis=1) - (y_all * logits).sum(axis=1))
            grad = (x_t @ (fast_softmax(logits) - y_all)) / n_rows
            loss_reg = loss + 0.5 * penalty * np.sum(w_loc[1:] ** 2)
            grad[1:] += penalty * w_loc[1:]
            return float(loss_reg), grad.ravel()

        res = minimize(
            objective, start.ravel(), method="L-BFGS-B", jac=True,
            options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-7}
        )
        if not res.success and res.nit < 5:
            raise RuntimeError("CR central L-BFGS-B 失败：" + str(res.message))
        w = res.x.reshape(start.shape)
        loss_val, g_flat = objective(w.ravel())
        gnorm = float(np.linalg.norm(g_flat))
        risk = predict_cr_risk(bundle["v"], w)
    elif mode in ("fedavg", "fedprox"):
        w = start.copy()
        p_dim = w.shape[0]
        mu_f = float(mu) if mode == "fedprox" else 0.0
        buckets = bundle["buckets"]
        n_clients = bundle["n_clients"]
        is_partial = float(participation_frac) < 1.0 - 1e-12
        k_per_round = max(1, int(round(float(participation_frac) * n_clients))) if is_partial else n_clients
        ckpt_set = set(checkpoints) if checkpoints is not None else set()

        for r in range(1, int(rounds) + 1):
            w_exp = w[None, :, :]
            if not is_partial:
                update = np.zeros_like(w)
                for x_b, x_b_t, y_b, mask_b, inv_n_b, agg_w_b, _nc, _cids, bh in buckets:
                    local = np.broadcast_to(w_exp, (bh, p_dim, 3)).copy()
                    for _step in range(int(local_steps)):
                        z = np.matmul(x_b, local)
                        z -= np.max(z, axis=2, keepdims=True)
                        ez = np.exp(z)
                        p = ez / np.sum(ez, axis=2, keepdims=True)
                        diff = (p - y_b) * mask_b
                        g = np.matmul(x_b_t, diff) * inv_n_b
                        g[:, 1:, :] += penalty * local[:, 1:, :]
                        if mu_f > 0.0:
                            g += mu_f * (local - w_exp)
                        local -= lr * g
                    update += np.sum(agg_w_b * (local - w_exp), axis=0)
                w += update
            else:
                chosen = rng.choice(n_clients, size=k_per_round, replace=False)
                selected = np.zeros(n_clients, dtype=bool)
                selected[chosen] = True
                update_num = np.zeros_like(w)
                total_n = 0.0
                for x_b, x_b_t, y_b, mask_b, inv_n_b, _agg, n_c_b, client_ids_b, _bh in buckets:
                    sub = np.flatnonzero(selected[client_ids_b])
                    if len(sub) == 0:
                        continue
                    x_s, x_s_t, y_s = x_b[sub], x_b_t[sub], y_b[sub]
                    mask_s, inv_n_s, nc_s = mask_b[sub], inv_n_b[sub], n_c_b[sub]
                    local = np.broadcast_to(w_exp, (len(sub), p_dim, 3)).copy()
                    for _step in range(int(local_steps)):
                        z = np.matmul(x_s, local)
                        z -= np.max(z, axis=2, keepdims=True)
                        ez = np.exp(z)
                        p = ez / np.sum(ez, axis=2, keepdims=True)
                        diff = (p - y_s) * mask_s
                        g = np.matmul(x_s_t, diff) * inv_n_s
                        g[:, 1:, :] += penalty * local[:, 1:, :]
                        if mu_f > 0.0:
                            g += mu_f * (local - w_exp)
                        local -= lr * g
                    update_num += np.sum(nc_s * (local - w_exp), axis=0)
                    total_n += float(np.sum(nc_s))
                w += update_num / total_n

            if not np.isfinite(w).all():
                raise ValueError("CR 联邦训练出现非有限值")
            if r in ckpt_set:
                l_r, g_r = eval_cr_objective(bundle, w, penalty)
                ckpt_out[r] = {"risk": predict_cr_risk(bundle["v"], w), "loss": l_r, "grad_norm": g_r}

        if int(rounds) in ckpt_out:
            risk = ckpt_out[int(rounds)]["risk"]
            loss_val = ckpt_out[int(rounds)]["loss"]
            gnorm = ckpt_out[int(rounds)]["grad_norm"]
        else:
            loss_val, gnorm = eval_cr_objective(bundle, w, penalty)
            risk = predict_cr_risk(bundle["v"], w)
    else:
        raise ValueError("未知 CR 模式：" + mode)

    return risk, float(perf_counter() - began), float(loss_val), float(gnorm), ckpt_out


def fit_bin7d_model(bundle, mode, C_val=1.0, mu=0.0, rounds=150, local_steps=5, lr=0.20):
    start = bundle["start"]
    x_all, y_all, n_rows = bundle["x"], bundle["y"], bundle["n_rows"]
    penalty = 1.0 / (float(C_val) * n_rows)

    began = perf_counter()
    if mode == "central":
        x_t = x_all.T

        def objective(w_loc):
            eta = x_all @ w_loc
            loss = np.mean(np.logaddexp(0.0, eta) - y_all * eta)
            grad = (x_t @ (expit(eta) - y_all)) / n_rows
            loss_reg = loss + 0.5 * penalty * np.sum(w_loc[1:] ** 2)
            grad[1:] += penalty * w_loc[1:]
            return float(loss_reg), grad

        res = minimize(
            objective, start.copy(), method="L-BFGS-B", jac=True,
            options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-7}
        )
        if not res.success and res.nit < 5:
            raise RuntimeError("Bin7d central L-BFGS-B 失败：" + str(res.message))
        w = res.x
        loss_val, grad_v = objective(w)
        gnorm = float(np.linalg.norm(grad_v))
    elif mode in ("fedavg", "fedprox"):
        w = start.copy()
        p_dim = len(w)
        mu_f = float(mu) if mode == "fedprox" else 0.0
        buckets = bundle["buckets"]
        for _ in range(int(rounds)):
            update = np.zeros(p_dim, dtype=float)
            w_exp = w[None, :, None]
            for x_b, x_b_t, y_b, mask_b, inv_n_b, agg_w_b, _nc, _cids, bh in buckets:
                local = np.broadcast_to(w_exp, (bh, p_dim, 1)).copy()
                for _step in range(int(local_steps)):
                    p = expit(np.matmul(x_b, local))
                    diff = (p - y_b) * mask_b
                    g = np.matmul(x_b_t, diff) * inv_n_b
                    g[:, 1:, :] += penalty * local[:, 1:, :]
                    if mu_f > 0.0:
                        g += mu_f * (local - w_exp)
                    local -= lr * g
                update += np.sum(agg_w_b * (local - w_exp), axis=0)[:, 0]
            w += update
            if not np.isfinite(w).all():
                raise ValueError("Bin7d 联邦训练出现非有限值")
        loss_val, gnorm = eval_bin7d_objective(bundle, w, penalty)
    else:
        raise ValueError("未知二分类模式：" + mode)

    risk = np.clip(expit(bundle["v"] @ w), 0.0, 1.0)
    return risk, float(perf_counter() - began), float(loss_val), float(gnorm)


def fit_single_hospital_local_model(local_fit, local_held, feature_cols, C_val):
    """严格对齐第29步单院本地 L2 正则离散时间竞争风险拟合。"""
    raw_fit = local_fit[feature_cols].to_numpy(dtype=float)
    raw_held = local_held[feature_cols].to_numpy(dtype=float)
    count = np.isfinite(raw_fit).sum(axis=0)
    total = np.nansum(raw_fit, axis=0)
    squared = np.nansum(raw_fit * raw_fit, axis=0)
    center = total / np.maximum(count, 1.0)
    var = np.maximum(squared - total * center, 0.0) / float(len(local_fit))
    scale = np.where(var > 1e-12, np.sqrt(var), 1.0)

    x_fit = np.where(np.isfinite(raw_fit), (raw_fit - center) / scale, 0.0)
    x_held = np.where(np.isfinite(raw_held), (raw_held - center) / scale, 0.0)

    days = local_fit["days_int"].to_numpy(dtype=int)
    event = local_fit["event"].to_numpy(dtype=int)
    x_exp, y_oh, _, counts = expand_person_days(x_fit, days, event)
    start = init_cr_weights(x_fit.shape[1], counts)
    n_rows = float(len(x_exp))
    x_t = x_exp.T
    penalty = 1.0 / (float(C_val) * n_rows)

    def objective(flat):
        w = flat.reshape(start.shape)
        logits = x_exp @ w
        loss = np.mean(logsumexp(logits, axis=1) - (y_oh * logits).sum(axis=1))
        grad = (x_t @ (fast_softmax(logits) - y_oh)) / n_rows
        loss_reg = loss + 0.5 * penalty * np.sum(w[1:] ** 2)
        grad[1:] += penalty * w[1:]
        return float(loss_reg), grad.ravel()

    res = minimize(
        objective, start.ravel(), method="L-BFGS-B", jac=True,
        options={"maxiter": 600, "ftol": 1e-11, "gtol": 1e-6}
    )
    if not res.success and res.nit < 3:
        raise RuntimeError("单院本地模型失败：" + str(res.message))
    return predict_cr_risk(x_held, res.x.reshape(start.shape))


def fit_local_and_count_tiers(fit_df, held_df, feature_cols):
    """第29步 L1b/L1c 纯本地与 L2a/L2b 跨院计数共享模型。"""
    n_held = len(held_df)
    out = {
        "L1b_local_C01_fb_raw": np.full(n_held, np.nan, dtype=float),
        "L1c_local_C01_fb_jeffreys": np.full(n_held, np.nan, dtype=float),
        "L2a_pooled_global_rate": np.full(n_held, np.nan, dtype=float),
        "L2b_shared_counts_eb_smooth": np.full(n_held, np.nan, dtype=float),
    }

    fit_deaths_bin = fit_df["event"].eq(1).to_numpy(dtype=float)
    total_n = float(len(fit_df))
    total_d = float(fit_deaths_bin.sum())
    global_rate = total_d / total_n

    hosp_fit_stats = fit_df.groupby("hospitalid")["event"].agg(n="size", deaths=lambda s: int((s == 1).sum()))
    fit_hids = fit_df["hospitalid"].to_numpy()
    fit_nh = pd.Series(fit_hids).map(hosp_fit_stats["n"]).to_numpy(dtype=float)
    fit_dh = pd.Series(fit_hids).map(hosp_fit_stats["deaths"]).to_numpy(dtype=float)

    best_m = float("inf")
    best_loo_brier = float("inf")
    for m in EB_M_GRID:
        p_global_loo = (total_d - fit_deaths_bin) / (total_n - 1.0)
        nh_loo = fit_nh - 1.0
        dh_loo = fit_dh - fit_deaths_bin
        if np.isinf(m):
            pred_loo = p_global_loo
        else:
            denom = nh_loo + m
            pred_loo = np.where(denom > 0, (dh_loo + m * p_global_loo) / np.maximum(denom, 1e-12), p_global_loo)
        brier_loo = float(np.mean((pred_loo - fit_deaths_bin) ** 2))
        if brier_loo < best_loo_brier - 1e-12:
            best_loo_brier = brier_loo
            best_m = m

    out["L2a_pooled_global_rate"][:] = global_rate
    fit_groups = fit_df.groupby("hospitalid").indices
    held_groups = held_df.groupby("hospitalid").indices

    for hid, held_pos in held_groups.items():
        if hid not in fit_groups:
            out["L2b_shared_counts_eb_smooth"][held_pos] = global_rate
            continue
        local_fit = fit_df.iloc[fit_groups[hid]]
        local_held = held_df.iloc[held_pos]
        nh = float(len(local_fit))
        dh = float(local_fit["event"].eq(1).sum())
        p_raw = dh / nh
        p_jeff = (dh + 0.5) / (nh + 1.0)
        if np.isinf(best_m):
            out["L2b_shared_counts_eb_smooth"][held_pos] = global_rate
        else:
            out["L2b_shared_counts_eb_smooth"][held_pos] = (dh + best_m * global_rate) / (nh + best_m)

        if dh >= 1.0:
            pred_c01 = fit_single_hospital_local_model(local_fit, local_held, feature_cols, C_val=0.1)
            out["L1b_local_C01_fb_raw"][held_pos] = pred_c01
            out["L1c_local_C01_fb_jeffreys"][held_pos] = pred_c01
        else:
            out["L1b_local_C01_fb_raw"][held_pos] = p_raw
            out["L1c_local_C01_fb_jeffreys"][held_pos] = p_jeff

    return out, ("inf" if np.isinf(best_m) else float(best_m)), float(best_loo_brier)


def make_inner_within_folds(fit_df, k=3, salt="a34a"):
    """按医院内患者 ID 哈希生成确定性内层 3 折（单例医院保持 -1 仅参与内层训练）。"""
    assign = np.full(len(fit_df), -1, dtype=int)
    ids_arr = fit_df.index.to_numpy()
    for hid, pos in fit_df.groupby("hospitalid").indices.items():
        if len(pos) == 1:
            continue
        keys = [hashlib.sha256((salt + "|" + str(ids_arr[p])).encode()).hexdigest() for p in pos]
        order = np.argsort(keys, kind="mergesort")
        offset = int(hashlib.sha256((salt + "-h|" + str(hid)).encode()).hexdigest()[:8], 16) % k
        assign[pos[order]] = (np.arange(len(pos)) + offset) % k
    return assign


def fit_recalibration_params(y_true, p_raw):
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


def apply_recalibration(p_raw, a, b):
    p = np.clip(np.asarray(p_raw, dtype=float), 1e-6, 1.0 - 1e-6)
    lp = np.log(p / (1.0 - p))
    return np.clip(expit(a + b * lp), 0.0, 1.0)


def compute_auroc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(y_score)
    return float((np.sum(ranks[y_true == 1]) - n_pos * (n_pos + 1.0) / 2.0) / float(n_pos * n_neg))


def compute_calibration(y_true, y_prob):
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    lp = np.log(p / (1.0 - p))
    if np.sum(y == 1) == 0 or np.sum(y == 0) == 0:
        return None, None

    def obj_citl(a):
        eta = a[0] + lp
        return float(np.mean(np.logaddexp(0.0, eta) - y * eta)), np.array([float(np.mean(expit(eta) - y))])

    res_a = minimize(obj_citl, np.array([0.0]), method="L-BFGS-B", jac=True)
    citl = float(res_a.x[0]) if res_a.success and np.isfinite(res_a.x[0]) else None
    if np.std(lp) < 1e-10:
        return citl, None

    def obj_slope(params):
        a, b = params[0], params[1]
        eta = a + b * lp
        diff = expit(eta) - y
        return float(np.mean(np.logaddexp(0.0, eta) - y * eta)), np.array([float(np.mean(diff)), float(np.mean(diff * lp))])

    res_ab = minimize(obj_slope, np.array([0.0, 1.0]), method="L-BFGS-B", jac=True)
    slope = float(res_ab.x[1]) if res_ab.success and np.isfinite(res_ab.x[1]) else None
    return citl, slope


def bootstrap_single_model_metrics(y_true, p_prob, hids, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED):
    """按医院整群自助法计算单模型 Brier 与 AUROC 的 95% 置信区间。"""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p_prob, dtype=float)
    sq = (p - y.astype(float)) ** 2
    b_pat = float(np.mean(sq))
    b_hosp = float(pd.Series(sq).groupby(hids).mean().mean())
    auroc_pt = compute_auroc(y, p)

    df_tmp = pd.DataFrame({"hid": hids, "y": y, "p": p, "sq": sq})
    grp = df_tmp.groupby("hid", sort=True)
    h_indices = list(grp.indices.values())
    H = len(h_indices)
    n_h = grp["sq"].size().to_numpy(dtype=float)
    sum_sq_h = grp["sq"].sum().to_numpy(dtype=float)

    if H <= 1:
        return b_pat, b_pat, b_pat, b_hosp, auroc_pt, auroc_pt, auroc_pt

    rng = np.random.RandomState(seed)
    draws = rng.randint(0, H, size=(B, H))
    weights = np.zeros((B, H), dtype=float)
    row_idx = np.repeat(np.arange(B), H)
    np.add.at(weights, (row_idx, draws.ravel()), 1.0)
    boot_brier = (weights @ sum_sq_h) / (weights @ n_h)

    boot_auroc = []
    for b_row in draws:
        sel = np.concatenate([h_indices[h] for h in b_row])
        auc_b = compute_auroc(y[sel], p[sel])
        if auc_b is not None:
            boot_auroc.append(auc_b)

    auc_lo = float(np.percentile(boot_auroc, 2.5)) if len(boot_auroc) >= 10 else np.nan
    auc_hi = float(np.percentile(boot_auroc, 97.5)) if len(boot_auroc) >= 10 else np.nan
    return (
        b_pat, float(np.percentile(boot_brier, 2.5)), float(np.percentile(boot_brier, 97.5)),
        b_hosp, auroc_pt, auc_lo, auc_hi
    )


def hospital_cluster_bootstrap_diff(y_true, p_ref, p_target, hids, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED):
    y = np.asarray(y_true, dtype=float)
    sq_ref = (np.asarray(p_ref, dtype=float) - y) ** 2
    sq_tgt = (np.asarray(p_target, dtype=float) - y) ** 2
    diff = sq_ref - sq_tgt

    df_tmp = pd.DataFrame({"hid": hids, "diff": diff, "sq_ref": sq_ref, "sq_tgt": sq_tgt})
    grp = df_tmp.groupby("hid", sort=True)
    n_h = grp["diff"].size().to_numpy(dtype=float)
    sum_diff_h = grp["diff"].sum().to_numpy(dtype=float)
    mean_diff_h = sum_diff_h / n_h
    H = len(n_h)

    pt_pat = float(np.sum(sum_diff_h) / np.sum(n_h))
    pt_hosp = float(np.mean(mean_diff_h))
    if H <= 1:
        ci_p_lo, ci_p_hi, ci_h_lo, ci_h_hi = pt_pat, pt_pat, pt_hosp, pt_hosp
    else:
        rng = np.random.RandomState(seed)
        draws = rng.randint(0, H, size=(B, H))
        weights = np.zeros((B, H), dtype=float)
        row_idx = np.repeat(np.arange(B), H)
        np.add.at(weights, (row_idx, draws.ravel()), 1.0)
        boot_pat = (weights @ sum_diff_h) / (weights @ n_h)
        boot_hosp = (weights @ mean_diff_h) / float(H)
        ci_p_lo, ci_p_hi = float(np.percentile(boot_pat, 2.5)), float(np.percentile(boot_pat, 97.5))
        ci_h_lo, ci_h_hi = float(np.percentile(boot_hosp, 2.5)), float(np.percentile(boot_hosp, 97.5))

    return {
        "patients": int(len(y)),
        "hospitals": int(H),
        "ref_brier_patient": float(np.mean(sq_ref)),
        "target_brier_patient": float(np.mean(sq_tgt)),
        "diff_patient": pt_pat,
        "ci95_low_patient": ci_p_lo,
        "ci95_high_patient": ci_p_hi,
        "ref_brier_hospital": float(grp["sq_ref"].mean().mean()),
        "target_brier_hospital": float(grp["sq_tgt"].mean().mean()),
        "diff_hospital": pt_hosp,
        "ci95_low_hospital": ci_h_lo,
        "ci95_high_hospital": ci_h_hi,
        "hospitals_improved": int(np.sum(mean_diff_h > 1e-12)),
        "hospitals_worsened": int(np.sum(mean_diff_h < -1e-12)),
    }


def derive_all_outcomes(df_all, patient_path):
    """用第28b步规则独立重算全部 8,826 人的 7 天竞争风险结局与天数，并交叉核对。"""
    pat = pd.read_csv(patient_path, usecols=[ID, "hospitaldischargeoffset", "hospitaldischargestatus"])
    pat = pat.loc[pat[ID].isin(df_all.index)].set_index(ID, verify_integrity=True).reindex(df_all.index)
    if pat["hospitaldischargeoffset"].isna().any():
        raise ValueError("patient 表存在缺失 hospitaldischargeoffset")

    hosp_off = pd.to_numeric(pat["hospitaldischargeoffset"], errors="coerce")
    st_norm = pat["hospitaldischargestatus"].fillna("").astype(str).str.strip().str.lower()

    event = pd.Series(-1, index=df_all.index, dtype=int)
    event.loc[hosp_off.gt(HORIZON_END_MIN)] = 0
    in_win = hosp_off.gt(LANDMARK_MIN) & hosp_off.le(HORIZON_END_MIN)
    event.loc[in_win & st_norm.eq("expired")] = 1
    event.loc[in_win & st_norm.eq("alive")] = 2
    if (event < 0).any() or hosp_off.le(LANDMARK_MIN).any():
        raise ValueError("存在未定或<=24小时出院结局，与第28b步审计不符")

    days_int = np.ceil((hosp_off.to_numpy(dtype=float) - LANDMARK_MIN) / 1440.0).clip(1, 7).astype(int)
    time_days_cont = np.clip((hosp_off.to_numpy(dtype=float) - LANDMARK_MIN) / 1440.0, 1e-6, 7.0)
    return event, pd.Series(days_int, index=df_all.index, dtype=int), pd.Series(time_days_cont, index=df_all.index, dtype=float)


def compute_dev_hospital_strata(fit_df, test_hids):
    """严格仅按当前开发集（dev7495 或 train6168）的样本量与死亡数给测试集医院分档。"""
    grp = fit_df.groupby("hospitalid")["event"].agg(n="size", deaths=lambda s: int((s == 1).sum()))
    n_map = grp["n"].to_dict()
    d_map = grp["deaths"].to_dict()

    d4_list, dbin_list, s4_list = [], [], []
    for hid in test_hids:
        n_v = int(n_map.get(int(hid), 0))
        d_v = int(d_map.get(int(hid), 0))
        if d_v == 0:
            d4_list.append("0_deaths")
        elif d_v <= 4:
            d4_list.append("1_to_4_deaths")
        elif d_v <= 9:
            d4_list.append("5_to_9_deaths")
        else:
            d4_list.append("ge_10_deaths")
        dbin_list.append("lt_10_deaths" if d_v < 10 else "ge_10_deaths")
        if n_v < 15:
            s4_list.append("lt_15_patients")
        elif n_v <= 29:
            s4_list.append("15_to_29_patients")
        elif n_v <= 59:
            s4_list.append("30_to_59_patients")
        else:
            s4_list.append("ge_60_patients")
    return pd.DataFrame({"death_tier_4": d4_list, "death_tier_binary": dbin_list, "size_tier_4": s4_list})


def run_locked_python_models(fit_df, test_df, inner_assign, proto_name, feature_cols):
    """在一个锁定评测协议下拟合全部分层 Python 模型并生成无泄漏内层折外重校准预测。"""
    t0 = perf_counter()
    inner_eval_mask = inner_assign >= 0
    y_fit_bin = fit_df["event"].eq(1).to_numpy(dtype=float)
    n_fit = len(fit_df)
    n_test = len(test_df)

    # 预构建 3 个内层折数据包 + 外层全量数据包
    inner_cr_lin, inner_cr_sp, inner_bin = [], [], []
    for inf in range(3):
        itr = inner_assign != inf
        iva = inner_assign == inf
        f_sub, v_sub = fit_df.iloc[itr], fit_df.iloc[iva]
        inner_cr_lin.append((inf, iva, prepare_cr_bundle(f_sub, v_sub, feature_cols, use_splines=False)))
        inner_cr_sp.append((inf, iva, prepare_cr_bundle(f_sub, v_sub, feature_cols, use_splines=True)))
        inner_bin.append((inf, iva, prepare_bin7d_bundle(f_sub, v_sub, feature_cols, use_splines=False)))

    outer_cr_lin = prepare_cr_bundle(fit_df, test_df, feature_cols, use_splines=False)
    outer_cr_sp = prepare_cr_bundle(fit_df, test_df, feature_cols, use_splines=True)
    outer_bin = prepare_bin7d_bundle(fit_df, test_df, feature_cols, use_splines=False)

    preds = {}
    logs = []

    # 1. Layer 1 & Layer 2 (无重校准版本)
    l12_preds, eb_best_m, eb_loo_brier = fit_local_and_count_tiers(fit_df, test_df, feature_cols)
    preds.update(l12_preds)
    logs.append({
        "protocol": proto_name, "model_base": "L2b_shared_counts_eb_smooth", "model_family": "EB_counts",
        "locked_C": np.nan, "locked_mu": np.nan, "locked_rounds": 0, "locked_q": 1.0,
        "eb_best_m": str(eb_best_m), "inner_oof_brier": eb_loo_brier,
        "recal_intercept": np.nan, "recal_slope": np.nan,
        "outer_fit_seconds": np.nan, "outer_final_loss": np.nan, "outer_grad_norm": np.nan,
    })

    def run_pair_with_optional_recal(base_name, fam, inner_bundles, outer_bundle, fit_fn,
                                     mode, c_val, mu_val=0.0, rounds=150, q=1.0, do_recal=True,
                                     extra_ckpt_60=None):
        oof = np.full(n_fit, np.nan, dtype=float)
        oof_ck60 = np.full(n_fit, np.nan, dtype=float) if extra_ckpt_60 is not None else None

        if do_recal:
            for inf, iva, bnd in inner_bundles:
                if fit_fn is fit_cr_model:
                    seed_in = int(hashlib.sha256(("%s|%s|in%d" % (proto_name, base_name, inf)).encode()).hexdigest()[:8], 16)
                    rng_in = np.random.RandomState(seed_in) if q < 1.0 - 1e-12 else None
                    ck_list = [60] if extra_ckpt_60 is not None else None
                    p_in, _, _, _, ck_d = fit_cr_model(
                        bnd, mode, C_val=c_val, mu=mu_val, rounds=rounds, local_steps=5, lr=0.20,
                        checkpoints=ck_list, participation_frac=q, rng=rng_in
                    )
                    oof[iva] = p_in
                    if extra_ckpt_60 is not None:
                        oof_ck60[iva] = ck_d[60]["risk"]
                else:
                    p_in, _, _, _ = fit_bin7d_model(
                        bnd, mode, C_val=c_val, mu=mu_val, rounds=rounds, local_steps=5, lr=0.20
                    )
                    oof[iva] = p_in
            in_brier = float(np.mean((oof[inner_eval_mask] - y_fit_bin[inner_eval_mask]) ** 2))
            a_cal, b_cal = fit_recalibration_params(y_fit_bin[inner_eval_mask], oof[inner_eval_mask])
        else:
            in_brier, a_cal, b_cal = np.nan, np.nan, np.nan

        if fit_fn is fit_cr_model:
            # 对部分参与使用固定测试阶段 seed=101（与第31步首种子一致）
            seed_out = 101 if q < 1.0 - 1e-12 else 0
            rng_out = np.random.RandomState(seed_out) if q < 1.0 - 1e-12 else None
            ck_list = [60] if extra_ckpt_60 is not None else None
            p_raw, sec, loss_v, gnorm, ck_out = fit_cr_model(
                outer_bundle, mode, C_val=c_val, mu=mu_val, rounds=rounds, local_steps=5, lr=0.20,
                checkpoints=ck_list, participation_frac=q, rng=rng_out
            )
        else:
            p_raw, sec, loss_v, gnorm = fit_bin7d_model(
                outer_bundle, mode, C_val=c_val, mu=mu_val, rounds=rounds, local_steps=5, lr=0.20
            )
            ck_out = {}

        preds[base_name + "_raw"] = p_raw
        if do_recal:
            preds[base_name + "_cal"] = apply_recalibration(p_raw, a_cal, b_cal)

        logs.append({
            "protocol": proto_name, "model_base": base_name, "model_family": fam,
            "locked_C": float(c_val), "locked_mu": float(mu_val), "locked_rounds": int(rounds) if mode != "central" else 0,
            "locked_q": float(q), "eb_best_m": "", "inner_oof_brier": in_brier,
            "recal_intercept": a_cal, "recal_slope": b_cal,
            "outer_fit_seconds": sec, "outer_final_loss": loss_v, "outer_grad_norm": gnorm,
        })

        if extra_ckpt_60 is not None:
            in_brier_60 = float(np.mean((oof_ck60[inner_eval_mask] - y_fit_bin[inner_eval_mask]) ** 2))
            a_60, b_60 = fit_recalibration_params(y_fit_bin[inner_eval_mask], oof_ck60[inner_eval_mask])
            p_60_raw = ck_out[60]["risk"]
            preds[extra_ckpt_60 + "_raw"] = p_60_raw
            preds[extra_ckpt_60 + "_cal"] = apply_recalibration(p_60_raw, a_60, b_60)
            logs.append({
                "protocol": proto_name, "model_base": extra_ckpt_60, "model_family": fam + "_budget",
                "locked_C": float(c_val), "locked_mu": float(mu_val), "locked_rounds": 60,
                "locked_q": float(q), "eb_best_m": "", "inner_oof_brier": in_brier_60,
                "recal_intercept": a_60, "recal_slope": b_60,
                "outer_fit_seconds": 0.0, "outer_final_loss": ck_out[60]["loss"], "outer_grad_norm": ck_out[60]["grad_norm"],
            })

    # M1 (C=1.0 raw 历史锚点)
    run_pair_with_optional_recal("M1_cr_linear_fedavg_C10", "CR_linear", inner_cr_lin, outer_cr_lin,
                                 fit_cr_model, "fedavg", 1.0, 0.0, 150, 1.0, do_recal=False)
    run_pair_with_optional_recal("M1_cr_linear_central_C10", "CR_linear", inner_cr_lin, outer_cr_lin,
                                 fit_cr_model, "central", 1.0, 0.0, 0, 1.0, do_recal=False)

    # M2 (C=0.1, FedProx mu=0.5 / Central)
    run_pair_with_optional_recal("M2_cr_linear_fedprox_C01", "CR_linear", inner_cr_lin, outer_cr_lin,
                                 fit_cr_model, "fedprox", 0.1, 0.5, 150, 1.0, do_recal=True)
    run_pair_with_optional_recal("M2_cr_linear_central_C01", "CR_linear", inner_cr_lin, outer_cr_lin,
                                 fit_cr_model, "central", 0.1, 0.0, 0, 1.0, do_recal=True)

    # M3 (CR_spline C=0.1, FedAvg R=150 + R=60 budget knee, Partial q=0.25, Central)
    run_pair_with_optional_recal("M3_cr_spline_fedavg_C01", "CR_spline", inner_cr_sp, outer_cr_sp,
                                 fit_cr_model, "fedavg", 0.1, 0.0, 150, 1.0, do_recal=True,
                                 extra_ckpt_60="M3b_cr_spline_fedavg_R60_budget")
    run_pair_with_optional_recal("M3c_cr_spline_fedavg_q25_R150", "CR_spline_partial", inner_cr_sp, outer_cr_sp,
                                 fit_cr_model, "fedavg", 0.1, 0.0, 150, 0.25, do_recal=True)
    run_pair_with_optional_recal("M3_cr_spline_central_C01", "CR_spline", inner_cr_sp, outer_cr_sp,
                                 fit_cr_model, "central", 0.1, 0.0, 0, 1.0, do_recal=True)

    # M4 (Bin7d_linear C=0.1, FedAvg & Central)
    run_pair_with_optional_recal("M4_bin7d_linear_fedavg_C01", "Bin7d_linear", inner_bin, outer_bin,
                                 fit_bin7d_model, "fedavg", 0.1, 0.0, 150, 1.0, do_recal=True)
    run_pair_with_optional_recal("M4_bin7d_linear_central_C01", "Bin7d_linear", inner_bin, outer_bin,
                                 fit_bin7d_model, "central", 0.1, 0.0, 0, 1.0, do_recal=True)

    print("  [{} | Python 模型] 完成（耗时 {:.1f}s | test={} 人）".format(
        proto_name, perf_counter() - t0, n_test
    ), flush=True)
    return preds, logs


def reserve_output(root, identity):
    parent = root / "eicu_A34a_final_test_eval"
    if parent.is_symlink() or (parent.exists() and parent.resolve().parent != root):
        raise ValueError("新输出目录指向研究目录外，已停止")
    parent.mkdir(exist_ok=True)
    base = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + identity
    for i in range(1000):
        label = base if i == 0 else base + "_" + str(i + 1)
        directory = parent / label
        archive = root / ("eicu_A34a_final_test_eval_" + label + ".zip")
        if directory.exists() or archive.exists():
            continue
        try:
            directory.mkdir()
            (directory / "private_predictions").mkdir()
            (directory / "public_summary").mkdir()
            return directory, archive
        except FileExistsError:
            pass
    raise ValueError("无法创建新的结果目录")


def run(root, clean_dir, r_script_path, rscript_bin, cores, skip_rsf=False):
    root = Path(root).expanduser().resolve()
    clean_dir = Path(clean_dir).expanduser().resolve()
    r_script_path = Path(r_script_path).expanduser().resolve()

    clean_prim_path = clean_dir / "clean_features_primary_8826.csv.gz"
    clean_tv_path = clean_dir / "clean_features_train_val_7495.csv.gz"
    feat_txt_path = clean_dir / "features.txt"
    patient_path = find_table(root, "patient", required=True)
    required_files = [clean_prim_path, clean_tv_path, feat_txt_path, patient_path]
    if not skip_rsf:
        required_files.append(r_script_path)
    for p in required_files:
        if not p.is_file():
            raise ValueError("缺少必要输入文件：" + str(p))

    listed = feat_txt_path.read_text(encoding="utf-8-sig").splitlines()
    if listed != FEATURES:
        raise ValueError("冻结特征列表与 13 特征定义不一致")

    df_prim = pd.read_csv(clean_prim_path).set_index(ID, verify_integrity=True).sort_index()
    df_tv = pd.read_csv(clean_tv_path).set_index(ID, verify_integrity=True).sort_index()
    if len(df_prim) != 8826 or len(df_tv) != 7495:
        raise ValueError("冻结数据人数校验失败：{}/{}".format(len(df_prim), len(df_tv)))

    split_counts = {str(k): int(v) for k, v in df_prim["split"].value_counts().items()}
    if split_counts != {"train": 6168, "validation": 1327, "test": 1331}:
        raise ValueError("主分析划分人数异常：" + str(split_counts))

    event_s, days_int_s, time_cont_s = derive_all_outcomes(df_prim, patient_path)
    if not np.array_equal(event_s.reindex(df_tv.index).to_numpy(dtype=int), df_tv["event"].to_numpy(dtype=int)):
        raise ValueError("独立派生结局与 clean_features_train_val_7495.csv.gz 不一致")

    if "time_days" in df_tv.columns:
        td_tv = df_tv["time_days"].to_numpy(dtype=float)
        if np.allclose(td_tv, time_cont_s.reindex(df_tv.index).to_numpy(dtype=float), atol=1e-6):
            time_days_s = time_cont_s
        elif np.allclose(td_tv, days_int_s.reindex(df_tv.index).to_numpy(dtype=float), atol=1e-6):
            time_days_s = days_int_s.astype(float)
        else:
            raise ValueError("df_tv.time_days 口径无法识别")
    else:
        time_days_s = time_cont_s

    d_all = df_prim[["hospitalid", "split"] + FEATURES].copy()
    d_all["event"] = event_s
    d_all["days_int"] = days_int_s
    d_all["time_days"] = time_days_s

    deaths_by_split = {sp: int(d_all.loc[d_all["split"].eq(sp), "event"].eq(1).sum()) for sp in ("train", "validation", "test")}
    if deaths_by_split != {"train": 495, "validation": 103, "test": 106}:
        raise ValueError("各划分7天死亡人数非预期 495/103/106：" + str(deaths_by_split))

    source_hashes = {
        "clean_features_primary_8826": file_hash(clean_prim_path),
        "clean_features_train_val_7495": file_hash(clean_tv_path),
        "features_txt": file_hash(feat_txt_path),
        "patient": file_hash(patient_path),
    }
    if not skip_rsf:
        source_hashes["r_script"] = file_hash(r_script_path)

    script_hash = file_hash(Path(__file__))
    identity = hashlib.sha256((json.dumps(source_hashes, sort_keys=True) + script_hash).encode()).hexdigest()[:12]
    directory, archive = reserve_output(root, identity)

    t_all = perf_counter()

    # 构建两套锁定协议及确定性内层 3 折（绝不接触 test）
    protocol_defs = [
        ("dev7495_to_test1331", d_all["split"].ne("test"), d_all["split"].eq("test")),
        ("train6168_to_test1331", d_all["split"].eq("train"), d_all["split"].eq("test")),
    ]
    inner_by_proto = {}
    r_input_df = d_all.copy()
    for p_name, tr_mask, _ in protocol_defs:
        fit_sub = d_all.loc[tr_mask]
        in_assign = make_inner_within_folds(fit_sub, k=3, salt="a34a-" + p_name)
        inner_by_proto[p_name] = in_assign
        col = "inner_" + p_name
        r_input_df[col] = -2
        r_input_df.loc[fit_sub.index, col] = in_assign

    # 1. 可选运行 R 锁定 RSF（非 --skip-rsf 模式）
    rsf_outer_df, rsf_inner_df, rsf_timing_df = None, None, None
    if not skip_rsf:
        tmp_r_dir = directory / "_tmp_rsf_work"
        tmp_r_dir.mkdir(exist_ok=True)
        r_input_csv = tmp_r_dir / "rsf_input_test.csv"
        r_input_df.reset_index().to_csv(str(r_input_csv), index=False)

        print("使用 Rscript：", rscript_bin, flush=True)
        cmd = [str(rscript_bin), str(r_script_path), str(r_input_csv), str(feat_txt_path), str(tmp_r_dir), str(int(cores))]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, bufsize=1)
        for line in proc.stdout:
            print("  " + line.rstrip(), flush=True)
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError("RSF 测试集 R 脚本运行失败，退出码：%d" % ret)

        rsf_outer_df = pd.read_csv(tmp_r_dir / "rsf_test_outer.csv")
        rsf_inner_df = pd.read_csv(tmp_r_dir / "rsf_test_inner_oof.csv")
        rsf_timing_df = pd.read_csv(tmp_r_dir / "rsf_test_timing.csv")

        for f_tmp in tmp_r_dir.glob("*"):
            f_tmp.unlink()
        tmp_r_dir.rmdir()

    # 2. 运行 Python 模型 + 合并 RSF 重校准 + 生成 5 张公开结果表
    metric_rows = []
    paired_rows = []
    subgroup_rows = []
    calbin_rows = []
    fitlog_rows = []
    private_manifest = {}

    for p_name, tr_mask, te_mask in protocol_defs:
        fit_df = d_all.loc[tr_mask]
        test_df = d_all.loc[te_mask]
        preds_dict, p_logs = run_locked_python_models(fit_df, test_df, inner_by_proto[p_name], p_name, FEATURES)
        fitlog_rows.extend(p_logs)

        test_df_out = pd.DataFrame(index=test_df.index)
        test_df_out["hospitalid"] = test_df["hospitalid"].astype(int)
        test_df_out["y_death"] = test_df["event"].eq(1).astype(int)
        for k, v in preds_dict.items():
            test_df_out[k] = v

        # 合并 RSF 原始预测并执行无泄漏内层折外 Platt 重校准
        if rsf_outer_df is not None:
            r_out = rsf_outer_df.loc[rsf_outer_df["protocol"].eq(p_name)].set_index(ID, verify_integrity=True).reindex(test_df.index)
            if r_out["RSF_fixed_ns15_raw"].isna().any() or not np.array_equal(r_out["y_death"].to_numpy(dtype=int), test_df_out["y_death"].to_numpy(dtype=int)):
                raise ValueError("RSF 测试集输出与主表未对齐：" + p_name)
            r_in = rsf_inner_df.loc[rsf_inner_df["protocol"].eq(p_name)]
            y_in = r_in["y_death"].to_numpy(dtype=float)

            for rsf_base in ("RSF_fixed_ns15", "RSF_nested_ns80"):
                oof_col = rsf_base + "_inner_oof"
                raw_col = rsf_base + "_raw"
                a_r, b_r = fit_recalibration_params(y_in, r_in[oof_col].to_numpy(dtype=float))
                p_r_raw = r_out[raw_col].to_numpy(dtype=float)
                test_df_out[raw_col] = p_r_raw
                test_df_out[rsf_base + "_cal"] = apply_recalibration(p_r_raw, a_r, b_r)

                tm_row = rsf_timing_df.loc[rsf_timing_df["protocol"].eq(p_name) & rsf_timing_df["model_id"].eq(rsf_base)].iloc[0]
                fitlog_rows.append({
                    "protocol": p_name, "model_base": rsf_base, "model_family": "RSF_CR",
                    "locked_C": np.nan, "locked_mu": np.nan, "locked_rounds": 0, "locked_q": 1.0,
                    "eb_best_m": "ns=%d,mtry=%d,ntree=%d" % (int(tm_row["nodesize"]), int(tm_row["mtry"]), int(tm_row["ntree_outer"])),
                    "inner_oof_brier": float(tm_row["inner_oof_brier"]),
                    "recal_intercept": a_r, "recal_slope": b_r,
                    "outer_fit_seconds": float(tm_row["outer_fit_seconds"]),
                    "outer_final_loss": np.nan, "outer_grad_norm": np.nan,
                })

        # 保存服务器逐人测试预测（不进 ZIP）
        priv_p = directory / "private_predictions" / ("test_predictions_" + p_name + ".csv.gz")
        test_df_out.reset_index().to_csv(str(priv_p), index=False, compression="gzip")
        private_manifest[priv_p.name] = {"path": str(priv_p), "sha256": file_hash(priv_p), "rows": int(len(test_df_out))}

        y_test = test_df_out["y_death"].to_numpy(dtype=int)
        h_test = test_df_out["hospitalid"].to_numpy(dtype=int)
        n_test_tot = int(len(y_test))

        # 表 1：test_metrics_summary.csv
        for tier, m_col, stage, comm_mb in MODEL_META:
            if m_col not in test_df_out.columns:
                continue
            p_all = test_df_out[m_col].to_numpy(dtype=float)
            fin = np.isfinite(p_all)
            y_cov, p_cov, h_cov = y_test[fin], p_all[fin], h_test[fin]
            b_pat, b_lo, b_hi, b_hosp, auc_pt, auc_lo, auc_hi = bootstrap_single_model_metrics(y_cov, p_cov, h_cov)
            citl, slope = compute_calibration(y_cov, p_cov)
            metric_rows.append({
                "protocol": p_name, "tier": tier, "model_col": m_col, "calibration_stage": stage,
                "comm_mb_196clients_ref": float(comm_mb),
                "patients_total": n_test_tot, "patients_covered": int(len(y_cov)),
                "coverage_pct": float(100.0 * len(y_cov) / float(n_test_tot)),
                "hospitals_covered": int(pd.Series(h_cov).nunique()),
                "observed_death_rate": float(np.mean(y_cov)),
                "mean_pred_risk": float(np.mean(p_cov)),
                "brier_patient": b_pat, "brier_ci95_low_patient": b_lo, "brier_ci95_high_patient": b_hi,
                "brier_hospital_equal": b_hosp,
                "auroc": auc_pt, "auroc_ci95_low": auc_lo, "auroc_ci95_high": auc_hi,
                "citl": citl, "cal_slope": slope,
            })

        # 表 2：test_paired_comparisons.csv
        for ref_c, tgt_c, lbl in PAIRED_SPECS:
            if ref_c not in test_df_out.columns or tgt_c not in test_df_out.columns:
                continue
            p_r = test_df_out[ref_c].to_numpy(dtype=float)
            p_t = test_df_out[tgt_c].to_numpy(dtype=float)
            fin = np.isfinite(p_r) & np.isfinite(p_t)
            res = hospital_cluster_bootstrap_diff(y_test[fin], p_r[fin], p_t[fin], h_test[fin])
            res.update({"protocol": p_name, "comparison_label": lbl, "ref_model": ref_c, "target_model": tgt_c})
            paired_rows.append(res)

        # 表 3：test_stratified_subgroups.csv（严格按当前协议开发集的事件数与样本量分档）
        strata_df = compute_dev_hospital_strata(fit_df, h_test)
        stratum_defs = [
            ("death_tier_4", ["0_deaths", "1_to_4_deaths", "5_to_9_deaths", "ge_10_deaths"]),
            ("death_tier_binary", ["lt_10_deaths", "ge_10_deaths"]),
            ("size_tier_4", ["lt_15_patients", "15_to_29_patients", "30_to_59_patients", "ge_60_patients"]),
        ]
        for ref_c, tgt_c, lbl in SUBGROUP_CONTRASTS:
            if ref_c not in test_df_out.columns or tgt_c not in test_df_out.columns:
                continue
            p_r = test_df_out[ref_c].to_numpy(dtype=float)
            p_t = test_df_out[tgt_c].to_numpy(dtype=float)
            for sc_name, sc_labels in stratum_defs:
                for slbl in sc_labels:
                    m_sub = strata_df[sc_name].eq(slbl).to_numpy() & np.isfinite(p_r) & np.isfinite(p_t)
                    if not m_sub.any():
                        continue
                    res_s = hospital_cluster_bootstrap_diff(y_test[m_sub], p_r[m_sub], p_t[m_sub], h_test[m_sub])
                    res_s.update({
                        "protocol": p_name, "stratum_scheme": sc_name, "stratum_label": slbl,
                        "contrast_label": lbl, "ref_model": ref_c, "target_model": tgt_c,
                    })
                    subgroup_rows.append(res_s)

        # 表 4：test_calibration_bins.csv（10 分位校准图数据）
        for m_col in CALIBRATION_BIN_MODELS:
            if m_col not in test_df_out.columns:
                continue
            p_all = test_df_out[m_col].to_numpy(dtype=float)
            fin = np.isfinite(p_all)
            y_c, p_c = y_test[fin], p_all[fin]
            if len(y_c) < 10:
                continue
            bins = pd.qcut(p_c, q=10, labels=False, duplicates="drop")
            tmp_b = pd.DataFrame({"bin_id": bins, "y": y_c, "p": p_c})
            for b_id, grp_b in tmp_b.groupby("bin_id", sort=True):
                nb = int(len(grp_b))
                db = int(grp_b["y"].sum())
                obs_r = float(db) / float(nb)
                se = float(np.sqrt(max(obs_r * (1.0 - obs_r), 0.0) / float(nb)))
                calbin_rows.append({
                    "protocol": p_name, "model_col": m_col, "bin_id": int(b_id),
                    "n_patients": nb, "n_deaths": db,
                    "mean_pred_risk": float(grp_b["p"].mean()),
                    "observed_death_rate": obs_r,
                    "obs_se": se,
                    "obs_ci95_low": float(max(0.0, obs_r - 1.96 * se)),
                    "obs_ci95_high": float(min(1.0, obs_r + 1.96 * se)),
                })

    total_seconds = perf_counter() - t_all
    pub_dir = directory / "public_summary"
    pub_tables = {
        "test_metrics_summary.csv": pd.DataFrame(metric_rows),
        "test_paired_comparisons.csv": pd.DataFrame(paired_rows),
        "test_stratified_subgroups.csv": pd.DataFrame(subgroup_rows),
        "test_calibration_bins.csv": pd.DataFrame(calbin_rows),
        "test_locked_recal_and_fit_log.csv": pd.DataFrame(fitlog_rows),
    }

    for name, frame in pub_tables.items():
        if ID in frame.columns or "hospitalid" in frame.columns:
            raise ValueError("隐私审计拦截：聚合表中不得出现患者或医院原始ID：" + name)
        frame.to_csv(str(pub_dir / name), index=False, encoding="utf-8-sig")

    manifest = {
        "version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Step 34a one-shot locked-box final evaluation on clean held-out test set (n=1,331, 106 7-day deaths) using pre-specified locked configurations only.",
        "protocols": ["dev7495_to_test1331 (primary)", "train6168_to_test1331 (sensitivity)"],
        "rsf_included": bool(not skip_rsf),
        "bootstrap": {"B": BOOTSTRAP_B, "unit": "hospitalid", "seed": BOOTSTRAP_SEED},
        "source_sha256": source_hashes,
        "script_sha256": script_hash,
        "clean_dir": str(clean_dir),
        "private_predictions_NOT_IN_ZIP": private_manifest,
        "total_runtime_seconds": float(total_seconds),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__},
        "locked_box_test_evaluation": True,
        "test_set_touched": True,
        "original_files_modified": False,
        "historical_transparency_note": "In early Step 9 prior to QC correction and Route-A lock, an earlier feature version of the test split was viewed; from Step 28b clean freeze through Step 32, test (n=1,331) remained untouched until this single pre-specified Step 34a run.",
        "zip_privacy_guarantee": "ZIP contains only public_summary aggregate tables and manifest.json; NO patient IDs, NO hospital IDs, NO per-patient predictions.",
    }
    (pub_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    with zipfile.ZipFile(str(archive), "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in list(pub_tables) + ["manifest.json"]:
            bundle.write(str(pub_dir / name), arcname=name)
    with zipfile.ZipFile(str(archive), "r") as bundle:
        if bundle.testzip() is not None:
            raise ValueError("结果 ZIP 校验失败")

    return pub_tables, manifest, directory, archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="./eICU")
    parser.add_argument("--clean-dir", default="eicu_A28_clean_freeze/20261201T022247Z_fd2bf8ccf6a3/private_data", help="Step 00 private_data directory")
    parser.add_argument("--r-script", default=str(Path(__file__).resolve().parent / "rsf" / "eicu_34a_rsf_test.R"))
    parser.add_argument("--rscript", default="")
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--skip-rsf", action="store_true", help="跳过R随机森林（仅用于无R环境的本地快速测试）")
    args = parser.parse_args()

    root = Path(args.data_dir).expanduser().resolve()

    def resolve_path(val):
        p = Path(val).expanduser()
        return p.resolve() if (p.is_absolute() or p.exists()) else (root / p).resolve()

    rscript_bin = resolve_rscript(root, args.rscript)
    print("脚本版本：", VERSION)
    print("实际脚本：", str(Path(__file__).resolve()), flush=True)
    try:
        pub_tables, manifest, directory, archive = run(
            root, resolve_path(args.clean_dir), resolve_path(args.r_script), rscript_bin, args.cores, skip_rsf=args.skip_rsf
        )
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as error:
        print("本次未完成：", str(error), flush=True)
        return 1

    print("\n=== 第34a步：锁箱测试集最终验证完成（总耗时 {:.1f} 秒） ===".format(
        manifest["total_runtime_seconds"]), flush=True)

    m_df = pub_tables["test_metrics_summary.csv"]
    for proto in ("dev7495_to_test1331", "train6168_to_test1331"):
        print("\n【{} | 核心模型测试集表现】".format(proto), flush=True)
        sub = m_df.loc[m_df["protocol"].eq(proto)]
        for row in sub.to_dict("records"):
            print("  {:38s} | Brier {:.6f} | 院等权 {:.6f} | AUROC {:.4f} | Slope {}".format(
                row["model_col"], row["brier_patient"], row["brier_hospital_equal"], row["auroc"],
                "{:.3f}".format(row["cal_slope"]) if pd.notna(row["cal_slope"]) else "NA"
            ), flush=True)

    p_df = pub_tables["test_paired_comparisons.csv"]
    print("\n【dev7495_to_test1331 | 核心配对检验（正数=目标模型 Brier 更低）】", flush=True)
    for row in p_df.loc[p_df["protocol"].eq("dev7495_to_test1331")].to_dict("records"):
        print("  {:42s} | 患者差 {:+.6f} [{:+.6f}, {:+.6f}]".format(
            row["comparison_label"], row["diff_patient"], row["ci95_low_patient"], row["ci95_high_patient"]
        ), flush=True)

    print("\n服务器私密测试预测目录（未打进ZIP）：")
    print(" ", str(directory / "private_predictions"))
    print("请提供这个聚合结果ZIP：")
    print(" ", str(archive), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
