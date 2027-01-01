# -*- coding: utf-8 -*-
"""第30a步：嵌套交叉验证中的有限模型优化、内层折外重校准、低复杂度样条非线性与固定7天窗二分类对照。

兼容 Python 3.7；仅依赖原环境已有的 numpy / pandas / scipy。
核心设计：
1. 基于第28b步冻结的干净特征表 clean_features_train_val_7495.csv.gz（绝不触碰测试集）。
2. 在三个固定外层方案（within_cv 6,150人、hospital_cv 6,168人、validation 1,327人）上，
   严格在内层3折（与外层同协议：院内分层3折 / 整院留出3折）完成：
   - 有限超参选择：
       * M1: 固定 C=1.0 线性离散时间竞争风险（Central / FedAvg）作为锚点
       * M2: 嵌套调参线性离散时间竞争风险（Central 选 C；FedProx 选 C 与 mu in {0, 0.05, 0.2, 0.5}）
       * M3: 低复杂度 3-knot 限制性三次样条竞争风险（6个核心生理变量各+1非线性项，Central / FedAvg 各自内层选 C）
       * M4: 固定7天窗二分类正则化 Logistic 回归（Central / FedAvg 各自内层选 C，检验逐日竞争风险的增量价值）
   - 内层折外 Logistic 重校准（raw vs calibrated 同表对比，绝不偷看外层标签）。
3. 附加 2 次新随机种子的重复外层五折敏感性探索（分别报告3次划分各自指标，不合并缩小CI）。
4. 严守隐私与审计规范：逐人预测仅留在服务器 private_predictions/，回传 ZIP 仅含聚合统计与 manifest.json。
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import rankdata


VERSION = "A30a-nested-models-v1"
ID = "patientunitstayid"
VARIABLES = ("heartrate", "sao2")
SUFFIXES = ("n_hours", "mean", "min", "max", "last", "slope")
FEATURES = ["age"] + [var + "_" + name for var in VARIABLES for name in SUFFIXES]
SPLINE_VARS = ["age", "heartrate_mean", "heartrate_min", "heartrate_max", "sao2_mean", "sao2_min"]

C_GRID = [0.1, 0.3, 1.0, 3.0]
MU_GRID = [0.0, 0.05, 0.2, 0.5]
FED_ROUNDS = 150
FED_LOCAL_STEPS = 5
FED_LR_CR = 0.20
FED_LR_BIN = 0.20

BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261202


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
    return x_exp, y_oh, counts


def init_cr_weights(n_features, counts):
    start = np.zeros((n_features + 7, 3), dtype=float)
    logits = np.log(counts + 0.5)
    logits -= logits.mean(axis=1, keepdims=True)
    start[0] = logits[0]
    start[-6:] = logits[1:] - logits[0]
    return start


def build_feature_matrices(fit_df, held_df, feature_cols, use_splines=False):
    """严格仅用 fit_df 计算样条结点及联邦一/二阶矩标准化，绝不触碰 held_df 统计量。"""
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

    # 严格沿用 eicu_26_core.py 的按医院矩聚合标准化与均值填补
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
    """按医院行数细粒度分桶打包为 3D 张量，减少 padding 浪费且与逐院更新数学恒等。"""
    edges = (16, 40, 80, 160, 320, 640, 1280, 10**9)
    groups = [[] for _ in edges]
    for item in raw_clients:
        na = len(item[0])
        for idx, edge in enumerate(edges):
            if na <= edge:
                groups[idx].append(item)
                break

    buckets = []
    for grp in groups:
        if not grp:
            continue
        bh = len(grp)
        lmax = max(len(item[0]) for item in grp)
        p_dim = grp[0][0].shape[1]
        x_b = np.zeros((bh, lmax, p_dim), dtype=float)
        mask_b = np.zeros((bh, lmax, 1), dtype=float)
        inv_n_b = np.zeros((bh, 1, 1), dtype=float)
        agg_w_b = np.zeros((bh, 1, 1), dtype=float)
        if is_multiclass:
            y_b = np.zeros((bh, lmax, 3), dtype=float)
        else:
            y_b = np.zeros((bh, lmax, 1), dtype=float)
        for i, (xc, yc) in enumerate(grp):
            na = len(xc)
            x_b[i, :na, :] = xc
            if is_multiclass:
                y_b[i, :na, :] = yc
            else:
                y_b[i, :na, 0] = yc
            mask_b[i, :na, 0] = 1.0
            inv_n_b[i, 0, 0] = 1.0 / float(na)
            agg_w_b[i, 0, 0] = float(na) / float(n_rows)
        x_b_t = np.ascontiguousarray(np.transpose(x_b, (0, 2, 1)))
        buckets.append((x_b, x_b_t, y_b, mask_b, inv_n_b, agg_w_b, bh))
    return buckets


def prepare_cr_bundle(fit_df, held_df, feature_cols, use_splines=False):
    x_fit, x_held, groups = build_feature_matrices(fit_df, held_df, feature_cols, use_splines=use_splines)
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
    buckets = build_client_buckets(raw_clients, n_rows, is_multiclass=True)
    return {
        "buckets": buckets, "x": x_all, "y": y_all, "start": start,
        "v": x_held, "n_rows": n_rows, "n_features": x_fit.shape[1],
    }


def fit_cr_model(bundle, mode, C_val=1.0, mu=0.0):
    """BLAS 分桶批处理加速版离散时间竞争风险模型（数学与 eicu_26_core.py 恒等）。"""
    start = bundle["start"]
    x_all, y_all = bundle["x"], bundle["y"]
    n_rows = bundle["n_rows"]
    penalty = 1.0 / (float(C_val) * n_rows)

    began = perf_counter()
    if mode == "central":
        x_t = x_all.T

        def objective(flat):
            w = flat.reshape(start.shape)
            logits = x_all @ w
            loss = np.mean(logsumexp(logits, axis=1) - (y_all * logits).sum(axis=1))
            grad = (x_t @ (fast_softmax(logits) - y_all)) / n_rows
            loss_reg = loss + 0.5 * penalty * np.sum(w[1:] ** 2)
            grad[1:] += penalty * w[1:]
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
    elif mode in ("fedavg", "fedprox"):
        w = start.copy()
        p_dim = w.shape[0]
        lr = FED_LR_CR
        mu_f = float(mu) if mode == "fedprox" else 0.0
        buckets = bundle["buckets"]
        for _ in range(FED_ROUNDS):
            update = np.zeros_like(w)
            w_exp = w[None, :, :]
            for x_b, x_b_t, y_b, mask_b, inv_n_b, agg_w_b, bh in buckets:
                local = np.broadcast_to(w_exp, (bh, p_dim, 3)).copy()
                for _step in range(FED_LOCAL_STEPS):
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
            if not np.isfinite(w).all():
                raise ValueError("CR 联邦训练出现非有限值")
        logits = x_all @ w
        loss_val = float(np.mean(logsumexp(logits, axis=1) - (y_all * logits).sum(axis=1))
                         + 0.5 * penalty * np.sum(w[1:] ** 2))
        g_all = (x_all.T @ (fast_softmax(logits) - y_all)) / n_rows
        g_all[1:] += penalty * w[1:]
        gnorm = float(np.linalg.norm(g_all))
    else:
        raise ValueError("未知 CR 模式：" + mode)

    seconds = perf_counter() - began
    risk = predict_cr_risk(bundle["v"], w)
    return risk, seconds, loss_val, gnorm


def prepare_bin7d_bundle(fit_df, held_df, feature_cols, use_splines=False):
    """固定7天窗二分类 Logistic 回归数据结构（相同特征标准化与客户端划分）。"""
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
        "buckets": buckets, "x": x_fit_d, "y": y_bin, "start": start,
        "v": x_held_d, "n_rows": n_rows, "n_features": x_fit.shape[1],
    }


def fit_bin7d_model(bundle, mode, C_val=1.0, mu=0.0):
    """固定7天窗二分类正则化 Logistic 回归（Central / FedAvg / FedProx）。"""
    start = bundle["start"]
    x_all, y_all = bundle["x"], bundle["y"]
    n_rows = bundle["n_rows"]
    penalty = 1.0 / (float(C_val) * n_rows)

    began = perf_counter()
    if mode == "central":
        x_t = x_all.T

        def objective(w):
            eta = x_all @ w
            loss = np.mean(np.logaddexp(0.0, eta) - y_all * eta)
            grad = (x_t @ (expit(eta) - y_all)) / n_rows
            loss_reg = loss + 0.5 * penalty * np.sum(w[1:] ** 2)
            grad[1:] += penalty * w[1:]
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
        lr = FED_LR_BIN
        mu_f = float(mu) if mode == "fedprox" else 0.0
        buckets = bundle["buckets"]
        for _ in range(FED_ROUNDS):
            update = np.zeros(p_dim, dtype=float)
            w_exp = w[None, :, None]
            for x_b, x_b_t, y_b, mask_b, inv_n_b, agg_w_b, bh in buckets:
                local = np.broadcast_to(w_exp, (bh, p_dim, 1)).copy()
                for _step in range(FED_LOCAL_STEPS):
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
        eta = x_all @ w
        loss_val = float(np.mean(np.logaddexp(0.0, eta) - y_all * eta) + 0.5 * penalty * np.sum(w[1:] ** 2))
        g_all = (x_all.T @ (expit(eta) - y_all)) / n_rows
        g_all[1:] += penalty * w[1:]
        gnorm = float(np.linalg.norm(g_all))
    else:
        raise ValueError("未知二分类模式：" + mode)

    seconds = perf_counter() - began
    risk = np.clip(expit(bundle["v"] @ w), 0.0, 1.0)
    return risk, seconds, loss_val, gnorm


def make_inner_folds(fit_df, protocol_name, k=3, salt="inner30a"):
    """生成严格对齐外层协议语义的确定性内层 k 折划分。"""
    n = len(fit_df)
    assign = np.full(n, -1, dtype=int)
    if protocol_name == "hospital_cv":
        # 整院留出内层划分：按医院总人数降序蛇形平衡分配（确保各折样本数均衡且整院隔离）
        h_sizes = fit_df.groupby("hospitalid").size().sort_values(ascending=False)
        # 同人数按哈希确定排序
        h_order = sorted(
            h_sizes.index.tolist(),
            key=lambda h: (-int(h_sizes.loc[h]), hashlib.sha256((salt + "|" + str(h)).encode()).hexdigest())
        )
        fold_loads = [0] * k
        h_to_fold = {}
        for h in h_order:
            f_min = int(np.argmin(fold_loads))
            h_to_fold[h] = f_min
            fold_loads[f_min] += int(h_sizes.loc[h])
        assign = fit_df["hospitalid"].map(h_to_fold).to_numpy(dtype=int)
    else:
        # 院内分层内层划分：单例医院保持 -1 始终参与内层训练；多患者医院按 ID 哈希轮询分折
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
    """仅用内层折外预测拟合 Platt/Logistic 重校准 logit(p_cal) = a + b * logit(p_raw)。"""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(p_raw, dtype=float), 1e-6, 1.0 - 1e-6)
    lp = np.log(p / (1.0 - p))
    if np.sum(y == 1) == 0 or np.sum(y == 0) == 0 or np.std(lp) < 1e-10:
        return 0.0, 1.0

    def obj(params):
        a, b = params[0], params[1]
        eta = a + b * lp
        mu = expit(eta)
        loss = np.mean(np.logaddexp(0.0, eta) - y * eta)
        diff = mu - y
        grad = np.array([float(np.mean(diff)), float(np.mean(diff * lp))])
        return float(loss), grad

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


def hospital_cluster_bootstrap_diff(y_true, p_ref, p_target, hids, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED):
    y = np.asarray(y_true, dtype=float)
    sq_ref = (p_ref - y) ** 2
    sq_tgt = (p_target - y) ** 2
    diff = sq_ref - sq_tgt

    df_tmp = pd.DataFrame({"hid": hids, "diff": diff, "sq_ref": sq_ref, "sq_tgt": sq_tgt})
    grp = df_tmp.groupby("hid", sort=True)
    n_h = grp["diff"].size().to_numpy(dtype=float)
    sum_diff_h = grp["diff"].sum().to_numpy(dtype=float)
    mean_diff_h = sum_diff_h / n_h
    H = len(n_h)

    rng = np.random.RandomState(seed)
    draws = rng.randint(0, H, size=(B, H))
    weights = np.zeros((B, H), dtype=float)
    row_idx = np.repeat(np.arange(B), H)
    np.add.at(weights, (row_idx, draws.ravel()), 1.0)

    boot_pat = (weights @ sum_diff_h) / (weights @ n_h)
    boot_hosp = (weights @ mean_diff_h) / float(H)

    return {
        "patients": int(len(y)),
        "hospitals": int(H),
        "ref_brier_patient": float(np.mean(sq_ref)),
        "target_brier_patient": float(np.mean(sq_tgt)),
        "diff_patient": float(np.sum(sum_diff_h) / np.sum(n_h)),
        "ci95_low_patient": float(np.percentile(boot_pat, 2.5)),
        "ci95_high_patient": float(np.percentile(boot_pat, 97.5)),
        "ref_brier_hospital": float(grp["sq_ref"].mean().mean()),
        "target_brier_hospital": float(grp["sq_tgt"].mean().mean()),
        "diff_hospital": float(np.mean(mean_diff_h)),
        "ci95_low_hospital": float(np.percentile(boot_hosp, 2.5)),
        "ci95_high_hospital": float(np.percentile(boot_hosp, 97.5)),
        "hospitals_improved": int(np.sum(mean_diff_h > 1e-12)),
        "hospitals_worsened": int(np.sum(mean_diff_h < -1e-12)),
    }


def run_single_outer_fold(fit_df, held_df, protocol_name, fold_id, feature_cols):
    """在一个外层折内完成全部 8 个核心模型的内层选参、内层折外校准拟合与外层预测。"""
    inner_assign = make_inner_folds(fit_df, protocol_name, k=3, salt="a30a-%s-f%d" % (protocol_name, fold_id))
    inner_eval_mask = inner_assign >= 0
    y_fit_bin = fit_df["event"].eq(1).to_numpy(dtype=float)

    # 预构建 3 个内层折的数据包（线性CR、样条CR、二分类）
    inner_cr_lin, inner_cr_sp, inner_bin = [], [], []
    for inf in range(3):
        itr = inner_assign != inf
        iva = inner_assign == inf
        f_sub = fit_df.iloc[itr]
        v_sub = fit_df.iloc[iva]
        inner_cr_lin.append((iva, prepare_cr_bundle(f_sub, v_sub, feature_cols, use_splines=False)))
        inner_cr_sp.append((iva, prepare_cr_bundle(f_sub, v_sub, feature_cols, use_splines=True)))
        inner_bin.append((iva, prepare_bin7d_bundle(f_sub, v_sub, feature_cols, use_splines=False)))

    # 预构建外层数据包
    outer_cr_lin = prepare_cr_bundle(fit_df, held_df, feature_cols, use_splines=False)
    outer_cr_sp = prepare_cr_bundle(fit_df, held_df, feature_cols, use_splines=True)
    outer_bin = prepare_bin7d_bundle(fit_df, held_df, feature_cols, use_splines=False)

    def eval_inner_oof(bundles, fit_fn, mode, c_val, mu_val=0.0):
        oof = np.full(len(fit_df), np.nan, dtype=float)
        for iva, bnd in bundles:
            p, _, _, _ = fit_fn(bnd, mode, C_val=c_val, mu=mu_val)
            oof[iva] = p
        brier = float(np.mean((oof[inner_eval_mask] - y_fit_bin[inner_eval_mask]) ** 2))
        return oof, brier

    preds_out = {}
    param_logs = []

    def record_model(name, oof_vec, inner_brier, c_sel, mu_sel, outer_bundle, fit_fn, mode):
        a_cal, b_cal = fit_recalibration_params(y_fit_bin[inner_eval_mask], oof_vec[inner_eval_mask])
        p_raw, sec, loss_v, gnorm = fit_fn(outer_bundle, mode, C_val=c_sel, mu=mu_sel)
        p_cal = apply_recalibration(p_raw, a_cal, b_cal)
        preds_out[name + "_raw"] = p_raw
        preds_out[name + "_cal"] = p_cal
        param_logs.append({
            "protocol": protocol_name, "fold": fold_id, "model": name,
            "selected_C": float(c_sel), "selected_mu": float(mu_sel),
            "inner_oof_brier": inner_brier, "recal_intercept": a_cal, "recal_slope": b_cal,
            "outer_fit_seconds": sec, "outer_final_loss": loss_v, "outer_grad_norm": gnorm,
        })

    # --- 1. 线性 CR 固定锚点 (C=1.0) & 嵌套调参 (Central / FedProx) ---
    oof_cache_cr_lin_c = {}
    best_c_cent, best_b_cent = 1.0, float("inf")
    for c_cand in C_GRID:
        oof_v, br = eval_inner_oof(inner_cr_lin, fit_cr_model, "central", c_cand, 0.0)
        oof_cache_cr_lin_c[c_cand] = (oof_v, br)
        if br < best_b_cent - 1e-12:
            best_b_cent, best_c_cent = br, c_cand

    record_model("M1_cr_linear_central_fixed", oof_cache_cr_lin_c[1.0][0], oof_cache_cr_lin_c[1.0][1],
                 1.0, 0.0, outer_cr_lin, fit_cr_model, "central")
    record_model("M2_cr_linear_central_nested", oof_cache_cr_lin_c[best_c_cent][0], best_b_cent,
                 best_c_cent, 0.0, outer_cr_lin, fit_cr_model, "central")

    # 联邦线性 CR：内层先选 C (mu=0 即 FedAvg)，再在最优 C* 上选 mu in {0, 0.05, 0.2, 0.5}
    oof_cache_cr_lin_f = {}
    best_c_fed, best_b_fed = 1.0, float("inf")
    for c_cand in C_GRID:
        oof_v, br = eval_inner_oof(inner_cr_lin, fit_cr_model, "fedavg", c_cand, 0.0)
        oof_cache_cr_lin_f[c_cand] = (oof_v, br)
        if br < best_b_fed - 1e-12:
            best_b_fed, best_c_fed = br, c_cand

    record_model("M1_cr_linear_fedavg_fixed", oof_cache_cr_lin_f[1.0][0], oof_cache_cr_lin_f[1.0][1],
                 1.0, 0.0, outer_cr_lin, fit_cr_model, "fedavg")

    best_mu_fed, best_b_fp, best_oof_fp = 0.0, best_b_fed, oof_cache_cr_lin_f[best_c_fed][0]
    for mu_cand in MU_GRID:
        if mu_cand == 0.0:
            continue
        oof_v, br = eval_inner_oof(inner_cr_lin, fit_cr_model, "fedprox", best_c_fed, mu_cand)
        if br < best_b_fp - 1e-12:
            best_b_fp, best_mu_fed, best_oof_fp = br, mu_cand, oof_v

    record_model("M2_cr_linear_fedprox_nested", best_oof_fp, best_b_fp,
                 best_c_fed, best_mu_fed, outer_cr_lin, fit_cr_model,
                 "fedprox" if best_mu_fed > 0.0 else "fedavg")

    # --- 2. 低复杂度样条非线性 CR (Central & FedAvg 嵌套选 C) ---
    best_c_sp_c, best_b_sp_c, best_oof_sp_c = 1.0, float("inf"), None
    for c_cand in C_GRID:
        oof_v, br = eval_inner_oof(inner_cr_sp, fit_cr_model, "central", c_cand, 0.0)
        if br < best_b_sp_c - 1e-12:
            best_b_sp_c, best_c_sp_c, best_oof_sp_c = br, c_cand, oof_v
    record_model("M3_cr_spline_central_nested", best_oof_sp_c, best_b_sp_c,
                 best_c_sp_c, 0.0, outer_cr_sp, fit_cr_model, "central")

    best_c_sp_f, best_b_sp_f, best_oof_sp_f = 1.0, float("inf"), None
    for c_cand in C_GRID:
        oof_v, br = eval_inner_oof(inner_cr_sp, fit_cr_model, "fedavg", c_cand, 0.0)
        if br < best_b_sp_f - 1e-12:
            best_b_sp_f, best_c_sp_f, best_oof_sp_f = br, c_cand, oof_v
    record_model("M3_cr_spline_fedavg_nested", best_oof_sp_f, best_b_sp_f,
                 best_c_sp_f, 0.0, outer_cr_sp, fit_cr_model, "fedavg")

    # --- 3. 固定7天窗二分类 Logistic 回归对照 (Central & FedAvg 嵌套选 C) ---
    best_c_bin_c, best_b_bin_c, best_oof_bin_c = 1.0, float("inf"), None
    for c_cand in C_GRID:
        oof_v, br = eval_inner_oof(inner_bin, fit_bin7d_model, "central", c_cand, 0.0)
        if br < best_b_bin_c - 1e-12:
            best_b_bin_c, best_c_bin_c, best_oof_bin_c = br, c_cand, oof_v
    record_model("M4_bin7d_linear_central_nested", best_oof_bin_c, best_b_bin_c,
                 best_c_bin_c, 0.0, outer_bin, fit_bin7d_model, "central")

    best_c_bin_f, best_b_bin_f, best_oof_bin_f = 1.0, float("inf"), None
    for c_cand in C_GRID:
        oof_v, br = eval_inner_oof(inner_bin, fit_bin7d_model, "fedavg", c_cand, 0.0)
        if br < best_b_bin_f - 1e-12:
            best_b_bin_f, best_c_bin_f, best_oof_bin_f = br, c_cand, oof_v
    record_model("M4_bin7d_linear_fedavg_nested", best_oof_bin_f, best_b_bin_f,
                 best_c_bin_f, 0.0, outer_bin, fit_bin7d_model, "fedavg")

    return preds_out, param_logs


def evaluate_protocol(df_tv, protocol_name, feature_cols):
    print("\n--- 开始运行嵌套协议：{} ---".format(protocol_name), flush=True)
    if protocol_name == "within_cv":
        eval_mask = df_tv["fold_within"].isin([0, 1, 2, 3, 4])
        folds = [
            (f, df_tv["original_split"].eq("train") & df_tv["fold_within"].ne(f),
             df_tv["fold_within"].eq(f))
            for f in range(5)
        ]
    elif protocol_name == "hospital_cv":
        eval_mask = df_tv["fold_hospital"].isin([0, 1, 2, 3, 4])
        folds = [
            (f, df_tv["original_split"].eq("train") & df_tv["fold_hospital"].ne(f),
             df_tv["fold_hospital"].eq(f))
            for f in range(5)
        ]
    elif protocol_name == "validation":
        eval_mask = df_tv["original_split"].eq("validation")
        folds = [(0, df_tv["original_split"].eq("train"), df_tv["original_split"].eq("validation"))]
    else:
        raise ValueError("未知协议：" + protocol_name)

    eval_ids = df_tv.index[eval_mask]
    meta = pd.DataFrame(index=eval_ids)
    meta["hospitalid"] = df_tv.loc[eval_ids, "hospitalid"]
    meta["y_death"] = df_tv.loc[eval_ids, "event"].eq(1).astype(int)
    meta["fold"] = -1

    preds_df = None
    all_param_logs = []
    for f_id, tr_mask, va_mask in folds:
        t0 = perf_counter()
        fit_df = df_tv.loc[tr_mask]
        held_df = df_tv.loc[va_mask]
        h_idx = held_df.index
        meta.loc[h_idx, "fold"] = f_id

        fold_preds, p_logs = run_single_outer_fold(fit_df, held_df, protocol_name, f_id, feature_cols)
        if preds_df is None:
            preds_df = pd.DataFrame(index=eval_ids, columns=list(fold_preds.keys()), dtype=float)
        for col, vec in fold_preds.items():
            preds_df.loc[h_idx, col] = vec
        all_param_logs.extend(p_logs)

        y_h = meta.loc[h_idx, "y_death"].to_numpy(dtype=float)
        print("  [{} fold {}] 耗时 {:.1f}s | CR_Fed_Nest {:.6f} | Spline_Fed {:.6f} | Bin7d_Fed {:.6f}".format(
            protocol_name, f_id, perf_counter() - t0,
            float(np.mean((preds_df.loc[h_idx, "M2_cr_linear_fedprox_nested_raw"] - y_h) ** 2)),
            float(np.mean((preds_df.loc[h_idx, "M3_cr_spline_fedavg_nested_raw"] - y_h) ** 2)),
            float(np.mean((preds_df.loc[h_idx, "M4_bin7d_linear_fedavg_nested_raw"] - y_h) ** 2)),
        ), flush=True)

    return preds_df, meta, all_param_logs


def summarize_protocol(protocol_name, preds_df, meta):
    y = meta["y_death"].to_numpy(dtype=int)
    hids = meta["hospitalid"].to_numpy(dtype=int)
    metric_rows = []
    for col in preds_df.columns:
        p = preds_df[col].to_numpy(dtype=float)
        sq = (p - y) ** 2
        b_pat = float(np.mean(sq))
        b_hosp = float(pd.Series(sq).groupby(hids).mean().mean())
        auroc = compute_auroc(y, p)
        citl, slope = compute_calibration(y, p)
        base_name = col[:-4] if (col.endswith("_raw") or col.endswith("_cal")) else col
        stage = "calibrated" if col.endswith("_cal") else "raw"
        metric_rows.append({
            "protocol": protocol_name, "model_base": base_name, "calibration_stage": stage, "model_col": col,
            "patients": int(len(y)), "hospitals": int(pd.Series(hids).nunique()),
            "observed_death_rate": float(np.mean(y)), "mean_pred_risk": float(np.mean(p)),
            "brier_patient": b_pat, "brier_hospital_equal": b_hosp,
            "auroc": auroc, "citl": citl, "cal_slope": slope,
        })

    pair_specs = [
        # 1. 嵌套调参 vs 固定参数
        ("M1_cr_linear_central_fixed_raw", "M2_cr_linear_central_nested_raw", "nested_vs_fixed_cr_central_raw"),
        ("M1_cr_linear_fedavg_fixed_raw", "M2_cr_linear_fedprox_nested_raw", "nested_vs_fixed_cr_fed_raw"),
        # 2. 低复杂度样条 vs 线性
        ("M2_cr_linear_central_nested_raw", "M3_cr_spline_central_nested_raw", "spline_vs_linear_central_raw"),
        ("M2_cr_linear_fedprox_nested_raw", "M3_cr_spline_fedavg_nested_raw", "spline_vs_linear_fed_raw"),
        ("M2_cr_linear_fedprox_nested_cal", "M3_cr_spline_fedavg_nested_cal", "spline_vs_linear_fed_cal"),
        # 3. 逐日竞争风险 vs 固定7天窗二分类（正数表示竞争风险优于二分类）
        ("M4_bin7d_linear_central_nested_raw", "M2_cr_linear_central_nested_raw", "cr_vs_bin7d_central_raw"),
        ("M4_bin7d_linear_fedavg_nested_raw", "M2_cr_linear_fedprox_nested_raw", "cr_vs_bin7d_fed_raw"),
        ("M4_bin7d_linear_fedavg_nested_cal", "M2_cr_linear_fedprox_nested_cal", "cr_vs_bin7d_fed_cal"),
        # 4. 内层重校准前后对比（正数表示重校准改善）
        ("M1_cr_linear_fedavg_fixed_raw", "M1_cr_linear_fedavg_fixed_cal", "recal_gain_cr_fedavg_fixed"),
        ("M2_cr_linear_fedprox_nested_raw", "M2_cr_linear_fedprox_nested_cal", "recal_gain_cr_fedprox_nested"),
        ("M3_cr_spline_fedavg_nested_raw", "M3_cr_spline_fedavg_nested_cal", "recal_gain_cr_spline_fedavg"),
        ("M4_bin7d_linear_fedavg_nested_raw", "M4_bin7d_linear_fedavg_nested_cal", "recal_gain_bin7d_fedavg"),
        # 5. 同模型类别下 联邦 vs 集中式（正数表示联邦更低误差）
        ("M2_cr_linear_central_nested_raw", "M2_cr_linear_fedprox_nested_raw", "central_minus_fed_cr_linear_nested_raw"),
        ("M3_cr_spline_central_nested_raw", "M3_cr_spline_fedavg_nested_raw", "central_minus_fed_cr_spline_nested_raw"),
        ("M4_bin7d_linear_central_nested_raw", "M4_bin7d_linear_fedavg_nested_raw", "central_minus_fed_bin7d_nested_raw"),
    ]
    comp_rows = []
    for ref_c, tgt_c, lbl in pair_specs:
        res = hospital_cluster_bootstrap_diff(
            y, preds_df[ref_c].to_numpy(dtype=float), preds_df[tgt_c].to_numpy(dtype=float), hids
        )
        res["protocol"] = protocol_name
        res["comparison_label"] = lbl
        res["ref_model"] = ref_c
        res["target_model"] = tgt_c
        comp_rows.append(res)

    return metric_rows, comp_rows


def run_repeat_split_sensitivity(df_tv, feature_cols, base_metrics, n_repeats=2):
    """补充 n_repeats 次新随机种子的外层五折划分敏感性探索（分别报告每次划分各自指标，不合并缩小CI）。"""
    print("\n--- 开始运行重复外层五折分折敏感性探索（新增 {} 次随机划分） ---".format(n_repeats), flush=True)
    train_df = df_tv.loc[df_tv["original_split"].eq("train")].copy()
    rows = []

    target_models = [
        "M1_cr_linear_central_fixed_raw", "M1_cr_linear_fedavg_fixed_raw",
        "M2_cr_linear_central_nested_raw", "M2_cr_linear_fedprox_nested_raw",
        "M3_cr_spline_fedavg_nested_raw", "M4_bin7d_linear_fedavg_nested_raw",
    ]
    for r in base_metrics:
        if r["protocol"] in ("within_cv", "hospital_cv") and r["model_col"] in target_models:
            rows.append({
                "protocol": r["protocol"], "repeat_id": 0, "split_source": "original_fixed_cv",
                "model_col": r["model_col"], "patients": r["patients"],
                "brier_patient": r["brier_patient"], "brier_hospital_equal": r["brier_hospital_equal"],
                "auroc": r["auroc"], "cal_slope": r["cal_slope"],
            })

    for rep in range(1, n_repeats + 1):
        for proto in ("within_cv", "hospital_cv"):
            salt = "a30a-rep%d-%s" % (rep, proto)
            fold_assign = make_inner_folds(train_df, proto, k=5, salt=salt)
            eval_mask = fold_assign >= 0
            eval_ids = train_df.index[eval_mask]
            y_all = train_df.loc[eval_ids, "event"].eq(1).to_numpy(dtype=int)
            hids_all = train_df.loc[eval_ids, "hospitalid"].to_numpy(dtype=int)
            preds_rep = pd.DataFrame(index=eval_ids, columns=target_models, dtype=float)

            t0 = perf_counter()
            for f in range(5):
                fit_sub = train_df.iloc[fold_assign != f]
                held_sub = train_df.iloc[fold_assign == f]
                fold_p, _ = run_single_outer_fold(fit_sub, held_sub, proto, f, feature_cols)
                for col in target_models:
                    preds_rep.loc[held_sub.index, col] = fold_p[col]

            print("  [repeat {} | {}] 完成（{:.1f}s）| CR_Fed_Nest {:.6f} | Bin7d_Fed {:.6f}".format(
                rep, proto, perf_counter() - t0,
                float(np.mean((preds_rep["M2_cr_linear_fedprox_nested_raw"] - y_all) ** 2)),
                float(np.mean((preds_rep["M4_bin7d_linear_fedavg_nested_raw"] - y_all) ** 2)),
            ), flush=True)

            for col in target_models:
                p = preds_rep[col].to_numpy(dtype=float)
                sq = (p - y_all) ** 2
                _, slope = compute_calibration(y_all, p)
                rows.append({
                    "protocol": proto, "repeat_id": rep, "split_source": "repeat_seed_%d" % rep,
                    "model_col": col, "patients": int(len(y_all)),
                    "brier_patient": float(np.mean(sq)),
                    "brier_hospital_equal": float(pd.Series(sq).groupby(hids_all).mean().mean()),
                    "auroc": compute_auroc(y_all, p), "cal_slope": slope,
                })
    return pd.DataFrame(rows)


def reserve_output(root, identity):
    parent = root / "eicu_A30a_nested_models"
    if parent.is_symlink() or (parent.exists() and parent.resolve().parent != root):
        raise ValueError("新输出目录指向研究目录外，已停止")
    parent.mkdir(exist_ok=True)
    base = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + identity
    for i in range(1000):
        label = base if i == 0 else base + "_" + str(i + 1)
        directory = parent / label
        archive = root / ("eicu_A30a_nested_models_" + label + ".zip")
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


def run(root, clean_dir, n_repeats=0):
    root = Path(root).expanduser().resolve()
    clean_dir = Path(clean_dir).expanduser().resolve()

    clean_tv_path = clean_dir / "clean_features_train_val_7495.csv.gz"
    feat_txt_path = clean_dir / "features.txt"
    patient_path = find_table(root, "patient", required=True)
    for p in (clean_tv_path, feat_txt_path, patient_path):
        if not p.is_file():
            raise ValueError("缺少必要输入文件：" + str(p))

    listed = feat_txt_path.read_text(encoding="utf-8-sig").splitlines()
    if listed != FEATURES:
        raise ValueError("冻结特征列表与 13 特征定义不一致")

    df_tv = pd.read_csv(clean_tv_path).set_index(ID, verify_integrity=True).sort_index()
    if len(df_tv) != 7495:
        raise ValueError("冻结特征人数非 7495：" + str(len(df_tv)))

    pat_off = pd.read_csv(patient_path, usecols=[ID, "hospitaldischargeoffset"])
    pat_off = pat_off.loc[pat_off[ID].isin(df_tv.index)].set_index(ID, verify_integrity=True).reindex(df_tv.index)
    days_from_pat = np.ceil((pat_off["hospitaldischargeoffset"].to_numpy(dtype=float) - 1440.0) / 1440.0).clip(1, 7).astype(int)
    df_tv["days_int"] = days_from_pat

    source_hashes = {
        "clean_features_train_val_7495": file_hash(clean_tv_path),
        "features_txt": file_hash(feat_txt_path),
        "patient": file_hash(patient_path),
    }

    t_all = perf_counter()
    all_metrics, all_comps, all_params = [], [], []
    preds_by_proto, meta_by_proto = {}, {}

    for proto in ("within_cv", "hospital_cv", "validation"):
        preds_df, meta, p_logs = evaluate_protocol(df_tv, proto, FEATURES)
        preds_by_proto[proto] = preds_df
        meta_by_proto[proto] = meta
        m_rows, c_rows = summarize_protocol(proto, preds_df, meta)
        all_metrics.extend(m_rows)
        all_comps.extend(c_rows)
        all_params.extend(p_logs)

    if n_repeats <= 0:
        repeat_df = pd.DataFrame()
    else:
        repeat_df = run_repeat_split_sensitivity(df_tv, FEATURES, all_metrics, n_repeats=n_repeats)

    total_seconds = perf_counter() - t_all
    script_hash = file_hash(Path(__file__))
    identity = hashlib.sha256((json.dumps(source_hashes, sort_keys=True) + script_hash).encode()).hexdigest()[:12]
    directory, archive = reserve_output(root, identity)

    # 保存逐人预测至服务器 private_predictions/（不进 ZIP）
    priv_dir = directory / "private_predictions"
    private_manifest = {}
    for proto in ("within_cv", "hospital_cv", "validation"):
        merged = pd.concat([meta_by_proto[proto], preds_by_proto[proto]], axis=1).reset_index()
        out_p = priv_dir / ("predictions_" + proto + ".csv.gz")
        merged.to_csv(str(out_p), index=False, compression="gzip")
        private_manifest[out_p.name] = {"path": str(out_p), "sha256": file_hash(out_p), "rows": int(len(merged))}

    # 保存聚合统计至 public_summary/ 并打包 ZIP
    pub_dir = directory / "public_summary"
    pub_tables = {
        "model_metrics_summary.csv": pd.DataFrame(all_metrics),
        "paired_model_comparisons.csv": pd.DataFrame(all_comps),
        "inner_cv_selected_params.csv": pd.DataFrame(all_params),
        "repeat_split_sensitivity.csv": repeat_df,
    }
    for name, frame in pub_tables.items():
        frame.to_csv(str(pub_dir / name), index=False, encoding="utf-8-sig")

    manifest = {
        "version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Step 30a nested CV hyperparameter optimization, inner-OOF recalibration, 3-knot RCS nonlinear CR models, and 7-day binary logistic benchmark.",
        "c_grid": C_GRID,
        "mu_grid": MU_GRID,
        "spline_vars": SPLINE_VARS,
        "fed_settings": {"rounds": FED_ROUNDS, "local_steps": FED_LOCAL_STEPS, "lr_cr": FED_LR_CR, "lr_bin": FED_LR_BIN},
        "repeat_splits_count": int(n_repeats),
        "bootstrap": {"B": BOOTSTRAP_B, "unit": "hospitalid", "seed": BOOTSTRAP_SEED},
        "source_sha256": source_hashes,
        "script_sha256": script_hash,
        "clean_dir": str(clean_dir),
        "private_predictions_NOT_IN_ZIP": private_manifest,
        "total_runtime_seconds": total_seconds,
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__},
        "test_set_touched": False,
        "original_files_modified": False,
        "zip_privacy_guarantee": "ZIP contains only public_summary aggregate tables and manifest.json; NO patient IDs, NO per-patient predictions.",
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
    parser.add_argument("--repeats", type=int, default=0, help="额外重复外层五折次数（默认0先完成主嵌套方案；可设为2）")
    args = parser.parse_args()

    root = Path(args.data_dir).expanduser().resolve()
    clean_dir = Path(args.clean_dir).expanduser()
    clean_dir = clean_dir.resolve() if (clean_dir.is_absolute() or clean_dir.exists()) else (root / clean_dir).resolve()

    print("脚本版本：", VERSION)
    print("实际脚本：", str(Path(__file__).resolve()), flush=True)
    try:
        pub_tables, manifest, directory, archive = run(root, clean_dir, n_repeats=args.repeats)
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as error:
        print("本次未完成：", str(error), flush=True)
        return 1

    print("\n=== 第30a步：嵌套模型优化、样条非线性与二分类对照完成（总耗时 {:.1f} 秒） ===".format(
        manifest["total_runtime_seconds"]), flush=True)

    m_df = pub_tables["model_metrics_summary.csv"]
    for proto in ("within_cv", "hospital_cv"):
        print("\n【{} 核心模型表现】".format(proto), flush=True)
        sub = m_df.loc[m_df["protocol"].eq(proto)]
        for row in sub.to_dict("records"):
            print("  {:38s} | Brier {:.6f} | 院等权 {:.6f} | AUROC {:.4f} | Slope {}".format(
                row["model_col"], row["brier_patient"], row["brier_hospital_equal"],
                row["auroc"],
                "{:.3f}".format(row["cal_slope"]) if pd.notna(row["cal_slope"]) else "NA"
            ), flush=True)

    c_df = pub_tables["paired_model_comparisons.csv"]
    print("\n【within_cv 核心配对检验（正数=目标模型更优）】", flush=True)
    for row in c_df.loc[c_df["protocol"].eq("within_cv")].to_dict("records"):
        if row["comparison_label"] in (
            "nested_vs_fixed_cr_fed_raw",
            "spline_vs_linear_fed_raw",
            "cr_vs_bin7d_fed_raw",
            "cr_vs_bin7d_central_raw",
            "recal_gain_cr_fedprox_nested",
            "central_minus_fed_cr_linear_nested_raw",
            "central_minus_fed_bin7d_nested_raw",
        ):
            print("  {:40s} | 患者差 {:+.6f} [{:+.6f}, {:+.6f}]".format(
                row["comparison_label"], row["diff_patient"], row["ci95_low_patient"], row["ci95_high_patient"]
            ), flush=True)

    print("\n服务器私密预测目录（未打进ZIP）：")
    print(" ", str(directory / "private_predictions"))
    print("请提供这个聚合结果ZIP：")
    print(" ", str(archive), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
