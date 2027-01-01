# -*- coding: utf-8 -*-
"""第29步：基于第28b步冻结的干净特征表，建立覆盖全部医院的四层参照阶梯。

兼容 Python 3.7；仅依赖原环境已有的 numpy / pandas / scipy。
核心设计：
1. 数学模型严格对齐 eicu_26_core.py（相同特征标准化、日区间展开、60参数多项logit损失与正则、FedAvg/FedProx聚合规则）。
2. 在 within_cv (6,150人)、hospital_cv (6,168人)、validation (1,327人) 三个固定外层方案上，
   系统评估四层信息共享阶梯：
   - Layer 0 (纯本地无特征): L0_local_raw, L0_local_jeffreys, L0_local_laplace
   - Layer 1 (纯本地日风险模型):
       L1a_local_strict (复现旧定义：仅3类齐全医院-折，C=0.1)
       L1b_local_C01_fb_raw (全覆盖：有死亡类则强收缩C=0.1，0死亡回退本院原始率0)
       L1c_local_C01_fb_jeffreys (全覆盖：有死亡类则强收缩C=0.1，0死亡回退本院Jeffreys平滑)
       L1d_local_tuned_fb_raw (全覆盖：本院内层CV选C in {0.01,0.05,0.1,0.5,1.0}，0死亡回退0)
   - Layer 2 (跨院仅共享聚合计数):
       L2a_pooled_global_rate (共享全网总体死亡率)
       L2b_shared_counts_eb_smooth (共享各院样本数与死亡数，训练折内精确LOO选择经验贝叶斯平滑强度m*)
       L2c_shared_counts_day_hazard (共享全网7天3类聚合计数，无患者特征)
   - Layer 3 (完整特征联邦模型):
       L3a_fedavg_age_only (仅年龄 FedAvg)
       L3b_fedavg_13feat (完整13特征 FedAvg)
       L3c_fedprox_13feat (完整13特征 FedProx, mu=0.5)
   - Layer 4 (集中式上界):
       L4_central_13feat (集中式 L-BFGS-B 同类模型)
3. 严守隐私与审计规范：
   - 逐人预测仅保存于服务器 private_predictions/，绝不打包进回传 ZIP。
   - 回传 ZIP 仅包含聚合统计表与 manifest.json；绝不修改原文件，绝不触碰原测试集结局。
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
from scipy.special import expit, logsumexp, softmax
from scipy.stats import rankdata


VERSION = "A29-reference-ladder-v1"
ID = "patientunitstayid"
VARIABLES = ("heartrate", "sao2")
SUFFIXES = ("n_hours", "mean", "min", "max", "last", "slope")
FEATURES = ["age"] + [var + "_" + name for var in VARIABLES for name in SUFFIXES]

EB_M_GRID = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0, 200.0, 500.0, float("inf")]
LOCAL_C_GRID = [0.01, 0.05, 0.1, 0.5, 1.0]
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261201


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


def design(x, day):
    time_columns = np.zeros((len(x), 6), dtype=float)
    if day > 1:
        time_columns[:, day - 2] = 1.0
    return np.column_stack((np.ones(len(x), dtype=float), x, time_columns))


def predict_7d_risk(v, w):
    risk = np.zeros(len(v), dtype=float)
    remaining = np.ones(len(v), dtype=float)
    for day in range(1, 8):
        p = softmax(design(v, day) @ w, axis=1)
        risk += remaining * p[:, 1]
        remaining *= p[:, 0]
    if not np.isfinite(risk).all() or ((risk < -1e-10) | (risk > 1.0 + 1e-10)).any():
        raise ValueError("预测风险超出 [0, 1] 或含非有限值")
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
    if not blocks:
        raise ValueError("展开后无有效患者日数据")
    x_exp = np.vstack(blocks)
    y_int = np.concatenate(labels)
    y_oh = np.eye(3, dtype=float)[y_int]
    return x_exp, y_oh, y_int, counts


def init_weights_from_counts(n_features, counts):
    start = np.zeros((n_features + 7, 3), dtype=float)
    logits = np.log(counts + 0.5)
    logits -= logits.mean(axis=1, keepdims=True)
    start[0] = logits[0]
    start[-6:] = logits[1:] - logits[0]
    return start


def solve_multinomial_lbfgs(x_exp, y_oh, start, penalty):
    def objective(flat):
        w = flat.reshape(start.shape)
        logits = x_exp @ w
        loss = np.mean(logsumexp(logits, axis=1) - (y_oh * logits).sum(axis=1))
        grad = (x_exp.T @ (softmax(logits, axis=1) - y_oh)) / len(x_exp)
        loss_reg = loss + 0.5 * penalty * np.sum(w[1:] ** 2)
        grad[1:] += penalty * w[1:]
        return float(loss_reg), grad.ravel()

    res = minimize(
        objective, start.ravel(), method="L-BFGS-B", jac=True,
        options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-7}
    )
    if not res.success and res.nit < 5:
        raise RuntimeError("L-BFGS-B 优化失败：" + str(res.message))
    w = res.x.reshape(start.shape)
    if not np.isfinite(w).all():
        raise ValueError("L-BFGS-B 参数含非有限值")
    loss_val, grad_val = objective(w.ravel())
    return w, loss_val, float(np.linalg.norm(grad_val))


def prepare_global_data(fit_df, held_df, feature_cols):
    """严格对齐 eicu_26_core.py 的联邦聚合标准化与客户端日展开。"""
    raw = fit_df[feature_cols].to_numpy(dtype=float)
    other = held_df[feature_cols].to_numpy(dtype=float)
    if np.isinf(raw).any() or np.isinf(other).any():
        raise ValueError("特征含无限值")

    groups = fit_df.groupby("hospitalid", sort=True).indices
    moments = np.zeros((3, raw.shape[1]), dtype=float)
    for pos in groups.values():
        a = raw[pos]
        moments[0] += np.isfinite(a).sum(axis=0)
        moments[1] += np.nansum(a, axis=0)
        moments[2] += np.nansum(a * a, axis=0)
    count, total, squared = moments
    center = total / np.maximum(count, 1.0)
    var = np.maximum(squared - total * center, 0.0) / float(len(fit_df))
    scale = np.where(var > 1e-12, np.sqrt(var), 1.0)

    x = np.where(np.isfinite(raw), (raw - center) / scale, 0.0)
    v = np.where(np.isfinite(other), (other - center) / scale, 0.0)
    days = fit_df["days_int"].to_numpy(dtype=int)
    event = fit_df["event"].to_numpy(dtype=int)

    clients = []
    counts = np.zeros((7, 3), dtype=float)
    for pos in groups.values():
        x_c, y_c, _, cnt_c = expand_person_days(x[pos], days[pos], event[pos])
        clients.append((x_c, y_c))
        counts += cnt_c

    if (counts.sum(axis=0) == 0).any():
        raise ValueError("全网训练患者缺少每日结局类别")
    start = init_weights_from_counts(raw.shape[1], counts)
    x_all = np.vstack([a for a, _ in clients])
    y_all = np.vstack([b for _, b in clients])
    return {"clients": clients, "x": x_all, "y": y_all, "start": start, "v": v, "counts": counts}


def fit_global_model(data, method):
    """严格对齐 eicu_26_core.py 的 central / fedavg / fedprox / count_hazard 实现。"""
    start = data["start"]
    x_all, y_all = data["x"], data["y"]
    penalty = 1.0 / float(len(x_all))

    def gradient(a, b, w):
        g = (a.T @ (softmax(a @ w, axis=1) - b)) / float(len(a))
        g[1:] += penalty * w[1:]
        return g

    began = perf_counter()
    if method == "central":
        w, loss_val, grad_norm = solve_multinomial_lbfgs(x_all, y_all, start, penalty)
    elif method in ("fedavg", "fedprox"):
        w = start.copy()
        mu = 0.5 if method == "fedprox" else 0.0
        n_total = float(len(x_all))
        for _ in range(150):
            update = np.zeros_like(w)
            for a, b in data["clients"]:
                local = w.copy()
                for _step in range(5):
                    local -= 0.20 * (gradient(a, b, local) + mu * (local - w))
                update += (float(len(a)) / n_total) * (local - w)
            w += update
            if not np.isfinite(w).all():
                raise ValueError("联邦优化产生非有限值：" + method)
        logits = x_all @ w
        loss_val = float(np.mean(logsumexp(logits, axis=1) - (y_all * logits).sum(axis=1))
                         + 0.5 * penalty * np.sum(w[1:] ** 2))
        grad_norm = float(np.linalg.norm(gradient(x_all, y_all, w)))
    elif method == "count_day_hazard":
        # 仅利用全网 7 天 3 类聚合计数（零患者特征），计算精确逐日竞争风险 7 天累积死亡率
        counts = data["counts"]
        row_sums = np.maximum(counts.sum(axis=1), 1.0)
        p_death = counts[:, 1] / row_sums
        p_stay = counts[:, 0] / row_sums
        risk_scalar = 0.0
        rem = 1.0
        for d in range(7):
            risk_scalar += rem * p_death[d]
            rem *= p_stay[d]
        seconds = perf_counter() - began
        return np.full(len(data["v"]), float(np.clip(risk_scalar, 0.0, 1.0)), dtype=float), seconds, 0.0, 0.0
    else:
        raise ValueError("未知全局方法：" + method)

    seconds = perf_counter() - began
    risk = predict_7d_risk(data["v"], w)
    return risk, seconds, loss_val, grad_norm


def fit_single_hospital_local_model(local_fit_df, local_held_df, feature_cols, C_val):
    """纯本地标准化与离散时间竞争风险模型拟合（绝不使用任何其他医院统计量）。"""
    raw = local_fit_df[feature_cols].to_numpy(dtype=float)
    other = local_held_df[feature_cols].to_numpy(dtype=float)
    finite = np.isfinite(raw)
    cnt = finite.sum(axis=0)
    total = np.nansum(raw, axis=0)
    squared = np.nansum(raw * raw, axis=0)
    center = np.where(cnt > 0, total / np.maximum(cnt, 1.0), 0.0)
    var = np.where(cnt > 0, np.maximum(squared - total * center, 0.0) / float(len(local_fit_df)), 0.0)
    scale = np.where(var > 1e-12, np.sqrt(var), 1.0)

    x_loc = np.where(np.isfinite(raw), (raw - center) / scale, 0.0)
    v_loc = np.where(np.isfinite(other), (other - center) / scale, 0.0)
    days_loc = local_fit_df["days_int"].to_numpy(dtype=int)
    event_loc = local_fit_df["event"].to_numpy(dtype=int)

    x_exp, y_oh, y_int, counts = expand_person_days(x_loc, days_loc, event_loc)
    start = init_weights_from_counts(raw.shape[1], counts)
    penalty = 1.0 / (float(C_val) * float(len(x_exp)))
    w, _, _ = solve_multinomial_lbfgs(x_exp, y_oh, start, penalty)
    return predict_7d_risk(v_loc, w)


def select_local_C_internal(local_fit_df, feature_cols):
    """在本院训练数据内部用确定性分层3折选择最佳正则强度 C（绝不触碰外部或验证患者）。"""
    y_bin = local_fit_df["event"].eq(1).to_numpy(dtype=int)
    n = len(local_fit_df)
    n_deaths = int(y_bin.sum())
    if n_deaths < 2 or n < 6:
        return 0.1, "default_small_sample"

    k_folds = 3 if (n_deaths >= 3 and n >= 9) else 2
    # 确定性分层分配（按 patientunitstayid 哈希排序）
    ids_arr = local_fit_df.index.to_numpy()
    fold_assign = np.zeros(n, dtype=int)
    for cls in (0, 1):
        pos = np.where(y_bin == cls)[0]
        keys = [hashlib.sha256(("a29-loc|" + str(ids_arr[p])).encode()).hexdigest() for p in pos]
        order = np.argsort(keys, kind="mergesort")
        fold_assign[pos[order]] = np.arange(len(pos)) % k_folds

    best_c = 0.1
    best_brier = float("inf")
    for c_cand in LOCAL_C_GRID:
        oof = np.full(n, np.nan, dtype=float)
        ok = True
        for f in range(k_folds):
            tr_mask = fold_assign != f
            va_mask = fold_assign == f
            tr_sub = local_fit_df.iloc[tr_mask]
            va_sub = local_fit_df.iloc[va_mask]
            if tr_sub["event"].eq(1).sum() == 0:
                oof[va_mask] = 0.0
            else:
                try:
                    oof[va_mask] = fit_single_hospital_local_model(tr_sub, va_sub, feature_cols, c_cand)
                except (ValueError, RuntimeError):
                    ok = False
                    break
        if ok and np.isfinite(oof).all():
            brier = float(np.mean((oof - y_bin) ** 2))
            if brier < best_brier - 1e-12:
                best_brier = brier
                best_c = c_cand
    return best_c, "tuned_internal_%dfold" % k_folds


def run_local_and_count_baselines(fit_df, held_df, feature_cols, protocol_name):
    """运行全部纯本地（L0/L1）与跨院计数共享（L2）参照，严格遵守信息边界。"""
    n_held = len(held_df)
    out = {
        "L0_local_raw": np.full(n_held, np.nan, dtype=float),
        "L0_local_jeffreys": np.full(n_held, np.nan, dtype=float),
        "L0_local_laplace": np.full(n_held, np.nan, dtype=float),
        "L1a_local_strict": np.full(n_held, np.nan, dtype=float),
        "L1b_local_C01_fb_raw": np.full(n_held, np.nan, dtype=float),
        "L1c_local_C01_fb_jeffreys": np.full(n_held, np.nan, dtype=float),
        "L1d_local_tuned_fb_raw": np.full(n_held, np.nan, dtype=float),
        "L2a_pooled_global_rate": np.full(n_held, np.nan, dtype=float),
        "L2b_shared_counts_eb_smooth": np.full(n_held, np.nan, dtype=float),
    }
    status_strict = np.full(n_held, "uninitialized", dtype=object)
    status_l1 = np.full(n_held, "uninitialized", dtype=object)
    selected_c_arr = np.full(n_held, np.nan, dtype=float)

    # 跨院计数统计（仅使用训练折的各院人数与死亡数）
    fit_deaths_bin = fit_df["event"].eq(1).to_numpy(dtype=float)
    total_n = float(len(fit_df))
    total_d = float(fit_deaths_bin.sum())
    global_rate = total_d / total_n

    # 在训练折内用精确 LOO 选择跨院计数共享平滑参数 m*
    hosp_fit_stats = fit_df.groupby("hospitalid")["event"].agg(
        n="size", deaths=lambda s: int((s == 1).sum())
    )
    fit_hids = fit_df["hospitalid"].to_numpy()
    fit_nh = pd.Series(fit_hids).map(hosp_fit_stats["n"]).to_numpy(dtype=float)
    fit_dh = pd.Series(fit_hids).map(hosp_fit_stats["deaths"]).to_numpy(dtype=float)

    best_m = float("inf")
    best_loo_brier = float("inf")
    loo_records = []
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
        loo_records.append({"m": "inf" if np.isinf(m) else float(m), "loo_brier": brier_loo})
        if brier_loo < best_loo_brier - 1e-12:
            best_loo_brier = brier_loo
            best_m = m

    # L2a: 共享总体死亡率（100%覆盖）
    out["L2a_pooled_global_rate"][:] = global_rate

    # 按医院逐一计算 L0, L1, L2b
    fit_groups = fit_df.groupby("hospitalid").indices
    held_groups = held_df.groupby("hospitalid").indices

    for hid, held_pos in held_groups.items():
        if hid not in fit_groups:
            # 整院留出或训练折无本院样本：纯本地方法均无本地数据可用；计数共享回退至全网总体率
            out["L2b_shared_counts_eb_smooth"][held_pos] = global_rate
            status_strict[held_pos] = "no_local_train"
            status_l1[held_pos] = "no_local_train"
            continue

        fit_pos = fit_groups[hid]
        local_fit = fit_df.iloc[fit_pos]
        local_held = held_df.iloc[held_pos]
        nh = float(len(local_fit))
        dh = float(local_fit["event"].eq(1).sum())

        # Layer 0: 纯本地无特征比率
        p_raw = dh / nh
        p_jeff = (dh + 0.5) / (nh + 1.0)
        p_lap = (dh + 1.0) / (nh + 2.0)
        out["L0_local_raw"][held_pos] = p_raw
        out["L0_local_jeffreys"][held_pos] = p_jeff
        out["L0_local_laplace"][held_pos] = p_lap

        # Layer 2b: 跨院计数共享经验贝叶斯平滑
        if np.isinf(best_m):
            out["L2b_shared_counts_eb_smooth"][held_pos] = global_rate
        else:
            out["L2b_shared_counts_eb_smooth"][held_pos] = (dh + best_m * global_rate) / (nh + best_m)

        # 检查展开后的每日结局类别覆盖情况
        days_loc = local_fit["days_int"].to_numpy(dtype=int)
        ev_loc = local_fit["event"].to_numpy(dtype=int)
        # 快速统计 3 类每日结局总数
        _, _, y_int_loc, _ = expand_person_days(np.zeros((len(local_fit), 1)), days_loc, ev_loc)
        class_counts = np.bincount(y_int_loc, minlength=3)
        has_all_3 = bool((class_counts > 0).all())
        has_death = bool(dh >= 1.0)

        # Layer 1a: 旧定义严格 3 类齐全强收缩本地 (C=0.1)
        if has_all_3:
            pred_c01 = fit_single_hospital_local_model(local_fit, local_held, feature_cols, C_val=0.1)
            out["L1a_local_strict"][held_pos] = pred_c01
            out["L1b_local_C01_fb_raw"][held_pos] = pred_c01
            out["L1c_local_C01_fb_jeffreys"][held_pos] = pred_c01
            status_strict[held_pos] = "fitted_3class"
            status_l1[held_pos] = "fitted_3class"
            c_star, tune_note = select_local_C_internal(local_fit, feature_cols)
            selected_c_arr[held_pos] = c_star
            if abs(c_star - 0.1) < 1e-12:
                out["L1d_local_tuned_fb_raw"][held_pos] = pred_c01
            else:
                out["L1d_local_tuned_fb_raw"][held_pos] = fit_single_hospital_local_model(
                    local_fit, local_held, feature_cols, C_val=c_star
                )
        elif has_death:
            # 有死亡事件，仅缺类 0 或类 2：旧严格版无法拟合，改进版可直接稳定拟合！
            status_strict[held_pos] = "missing_nondeath_class"
            pred_c01 = fit_single_hospital_local_model(local_fit, local_held, feature_cols, C_val=0.1)
            out["L1b_local_C01_fb_raw"][held_pos] = pred_c01
            out["L1c_local_C01_fb_jeffreys"][held_pos] = pred_c01
            status_l1[held_pos] = "fitted_partial_with_death"
            c_star, _ = select_local_C_internal(local_fit, feature_cols)
            selected_c_arr[held_pos] = c_star
            if abs(c_star - 0.1) < 1e-12:
                out["L1d_local_tuned_fb_raw"][held_pos] = pred_c01
            else:
                out["L1d_local_tuned_fb_raw"][held_pos] = fit_single_hospital_local_model(
                    local_fit, local_held, feature_cols, C_val=c_star
                )
        else:
            # 0 死亡事件医院-折：纯本地模型无法估计死亡斜率，触发预固定纯本地平滑回退
            status_strict[held_pos] = "missing_death_class"
            status_l1[held_pos] = "fallback_zero_death"
            out["L1b_local_C01_fb_raw"][held_pos] = p_raw
            out["L1c_local_C01_fb_jeffreys"][held_pos] = p_jeff
            out["L1d_local_tuned_fb_raw"][held_pos] = p_raw

    eb_meta = {
        "best_m": "inf" if np.isinf(best_m) else float(best_m),
        "best_loo_brier": best_loo_brier,
        "global_train_rate": global_rate,
        "loo_grid": loo_records,
    }
    return out, status_strict, status_l1, selected_c_arr, eb_meta


def compute_auroc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(y_score)
    sum_pos_ranks = float(np.sum(ranks[y_true == 1]))
    return (sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / float(n_pos * n_neg)


def compute_calibration(y_true, y_prob):
    """计算校准截距 CITL（固定斜率=1）与校准斜率（联合截距+斜率）。"""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    lp = np.log(p / (1.0 - p))
    if np.sum(y == 1) == 0 or np.sum(y == 0) == 0:
        return None, None

    # 1. CITL: logit(P) = a + lp
    def obj_citl(a):
        eta = a[0] + lp
        loss = np.mean(np.logaddexp(0.0, eta) - y * eta)
        grad = np.mean(expit(eta) - y)
        return float(loss), np.array([float(grad)])

    res_a = minimize(obj_citl, np.array([0.0]), method="L-BFGS-B", jac=True)
    citl = float(res_a.x[0]) if res_a.success and np.isfinite(res_a.x[0]) else None

    # 2. Calibration slope: logit(P) = a + b * lp（若预测为常数则斜率无定义）
    if np.std(lp) < 1e-10:
        return citl, None

    def obj_slope(params):
        a, b = params[0], params[1]
        eta = a + b * lp
        mu = expit(eta)
        loss = np.mean(np.logaddexp(0.0, eta) - y * eta)
        diff = mu - y
        grad = np.array([float(np.mean(diff)), float(np.mean(diff * lp))])
        return float(loss), grad

    res_ab = minimize(obj_slope, np.array([0.0, 1.0]), method="L-BFGS-B", jac=True)
    slope = float(res_ab.x[1]) if res_ab.success and np.isfinite(res_ab.x[1]) else None
    return citl, slope


def hospital_cluster_bootstrap_diff(y_true, p_ref, p_target, hids, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED):
    """按医院聚类有放回重抽样，精确计算配对 Brier 改善 (ref - target) 的 95% CI。"""
    y = np.asarray(y_true, dtype=float)
    sq_ref = (p_ref - y) ** 2
    sq_tgt = (p_target - y) ** 2
    diff = sq_ref - sq_tgt  # 正数表示 target Brier 更低（更优）

    # 按医院汇总
    df_tmp = pd.DataFrame({"hid": hids, "diff": diff, "sq_ref": sq_ref, "sq_tgt": sq_tgt})
    grp = df_tmp.groupby("hid", sort=True)
    n_h = grp["diff"].size().to_numpy(dtype=float)
    sum_diff_h = grp["diff"].sum().to_numpy(dtype=float)
    mean_diff_h = sum_diff_h / n_h
    ref_mean_h = grp["sq_ref"].mean().to_numpy(dtype=float)
    tgt_mean_h = grp["sq_tgt"].mean().to_numpy(dtype=float)

    H = len(n_h)
    pt_patient = float(np.sum(sum_diff_h) / np.sum(n_h))
    pt_hospital = float(np.mean(mean_diff_h))
    ref_patient = float(np.mean(sq_ref))
    tgt_patient = float(np.mean(sq_tgt))
    ref_hospital = float(np.mean(ref_mean_h))
    tgt_hospital = float(np.mean(tgt_mean_h))

    hospitals_improved = int(np.sum(mean_diff_h > 1e-12))
    hospitals_worsened = int(np.sum(mean_diff_h < -1e-12))
    hospitals_tied = H - hospitals_improved - hospitals_worsened

    rng = np.random.RandomState(seed)
    # 构造 (B, H) 权重矩阵（每次从 H 家医院中有放回抽 H 次）
    draws = rng.randint(0, H, size=(B, H))
    # 向量化计数每行各医院被抽到的次数
    weights = np.zeros((B, H), dtype=float)
    row_idx = np.repeat(np.arange(B), H)
    np.add.at(weights, (row_idx, draws.ravel()), 1.0)

    boot_patient = (weights @ sum_diff_h) / (weights @ n_h)
    boot_hospital = (weights @ mean_diff_h) / float(H)

    return {
        "patients": int(len(y)),
        "hospitals": int(H),
        "ref_brier_patient": ref_patient,
        "target_brier_patient": tgt_patient,
        "diff_patient": pt_patient,
        "ci95_low_patient": float(np.percentile(boot_patient, 2.5)),
        "ci95_high_patient": float(np.percentile(boot_patient, 97.5)),
        "ref_brier_hospital": ref_hospital,
        "target_brier_hospital": tgt_hospital,
        "diff_hospital": pt_hospital,
        "ci95_low_hospital": float(np.percentile(boot_hospital, 2.5)),
        "ci95_high_hospital": float(np.percentile(boot_hospital, 97.5)),
        "hospitals_improved": hospitals_improved,
        "hospitals_worsened": hospitals_worsened,
        "hospitals_tied": hospitals_tied,
    }


def evaluate_protocol(df_tv, protocol_name, feature_cols):
    """在单个评价协议（within_cv / hospital_cv / validation）上运行全部四层参照。"""
    print("\n--- 开始运行协议：{} ---".format(protocol_name), flush=True)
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
        folds = [
            (0, df_tv["original_split"].eq("train"), df_tv["original_split"].eq("validation"))
        ]
    else:
        raise ValueError("未知协议：" + protocol_name)

    eval_ids = df_tv.index[eval_mask]
    all_model_names = [
        "L0_local_raw", "L0_local_jeffreys", "L0_local_laplace",
        "L1a_local_strict", "L1b_local_C01_fb_raw", "L1c_local_C01_fb_jeffreys", "L1d_local_tuned_fb_raw",
        "L2a_pooled_global_rate", "L2b_shared_counts_eb_smooth", "L2c_shared_counts_day_hazard",
        "L3a_fedavg_age_only", "L3b_fedavg_13feat", "L3c_fedprox_13feat", "L4_central_13feat"
    ]
    preds = pd.DataFrame(index=eval_ids, columns=all_model_names, dtype=float)
    meta_eval = pd.DataFrame(index=eval_ids)
    meta_eval["hospitalid"] = df_tv.loc[eval_ids, "hospitalid"]
    meta_eval["y_death"] = df_tv.loc[eval_ids, "event"].eq(1).astype(int)
    meta_eval["fold"] = -1
    meta_eval["status_strict"] = ""
    meta_eval["status_l1"] = ""
    meta_eval["local_tuned_C"] = np.nan
    meta_eval["train_hosp_n"] = 0
    meta_eval["train_hosp_deaths"] = 0

    eb_rows = []
    fit_log_rows = []

    for f_id, tr_mask, va_mask in folds:
        fit_df = df_tv.loc[tr_mask]
        held_df = df_tv.loc[va_mask]
        h_idx = held_df.index
        meta_eval.loc[h_idx, "fold"] = f_id

        # 记录每家目标医院在当前训练折中的样本数与死亡数（用于后续分层展示）
        tr_stats = fit_df.groupby("hospitalid")["event"].agg(n="size", deaths=lambda s: int((s == 1).sum()))
        meta_eval.loc[h_idx, "train_hosp_n"] = held_df["hospitalid"].map(tr_stats["n"]).fillna(0).astype(int)
        meta_eval.loc[h_idx, "train_hosp_deaths"] = held_df["hospitalid"].map(tr_stats["deaths"]).fillna(0).astype(int)

        # 1. Layer 0, 1, 2a, 2b
        t0 = perf_counter()
        loc_preds, st_strict, st_l1, sel_c, eb_meta = run_local_and_count_baselines(
            fit_df, held_df, feature_cols, protocol_name
        )
        t_local = perf_counter() - t0
        for m_name, arr in loc_preds.items():
            preds.loc[h_idx, m_name] = arr
        meta_eval.loc[h_idx, "status_strict"] = st_strict
        meta_eval.loc[h_idx, "status_l1"] = st_l1
        meta_eval.loc[h_idx, "local_tuned_C"] = sel_c
        eb_rows.append({
            "protocol": protocol_name,
            "fold": f_id,
            "train_patients": int(len(fit_df)),
            "held_patients": int(len(held_df)),
            "global_train_death_rate": eb_meta["global_train_rate"],
            "selected_eb_m": eb_meta["best_m"],
            "selected_loo_brier": eb_meta["best_loo_brier"],
        })

        # 2. Layer 2c, 3b, 3c, 4 (全13特征)
        gdata_13 = prepare_global_data(fit_df, held_df, feature_cols)
        for m_key, col_name in (
            ("count_day_hazard", "L2c_shared_counts_day_hazard"),
            ("central", "L4_central_13feat"),
            ("fedavg", "L3b_fedavg_13feat"),
            ("fedprox", "L3c_fedprox_13feat"),
        ):
            r, sec, loss_v, gnorm = fit_global_model(gdata_13, m_key)
            preds.loc[h_idx, col_name] = r
            fit_log_rows.append({
                "protocol": protocol_name, "fold": f_id, "model": col_name,
                "fit_seconds": sec, "final_loss": loss_v, "grad_norm": gnorm,
            })

        # 3. Layer 3a (仅年龄 FedAvg)
        gdata_age = prepare_global_data(fit_df, held_df, ["age"])
        r_age, sec_age, loss_age, gnorm_age = fit_global_model(gdata_age, "fedavg")
        preds.loc[h_idx, "L3a_fedavg_age_only"] = r_age
        fit_log_rows.append({
            "protocol": protocol_name, "fold": f_id, "model": "L3a_fedavg_age_only",
            "fit_seconds": sec_age, "final_loss": loss_age, "grad_norm": gnorm_age,
        })

        print("  [{} fold {}] 评价 {} 人完成（本地阶梯 {:.1f}s；FedAvg Brier={:.6f}，Central={:.6f}）".format(
            protocol_name, f_id, len(held_df), t_local,
            float(np.mean((preds.loc[h_idx, "L3b_fedavg_13feat"] - meta_eval.loc[h_idx, "y_death"]) ** 2)),
            float(np.mean((preds.loc[h_idx, "L4_central_13feat"] - meta_eval.loc[h_idx, "y_death"]) ** 2)),
        ), flush=True)

    return preds, meta_eval, eb_rows, fit_log_rows


def summarize_protocol_results(protocol_name, preds, meta_eval):
    """计算全量人群、旧严格配对子集、旧本地未覆盖子集的完整指标与配对检验。"""
    y_all = meta_eval["y_death"].to_numpy(dtype=int)
    hids_all = meta_eval["hospitalid"].to_numpy(dtype=int)
    strict_mask = meta_eval["status_strict"].eq("fitted_3class").to_numpy()
    non_strict_mask = ~strict_mask

    subsets = [("all_patients", np.ones(len(meta_eval), dtype=bool))]
    if strict_mask.any() and non_strict_mask.any():
        subsets.append(("strict_local_paired", strict_mask))
        subsets.append(("excluded_by_old_local", non_strict_mask))

    tier_map = {
        "L0_local_raw": "L0_pure_local_no_feat",
        "L0_local_jeffreys": "L0_pure_local_no_feat",
        "L0_local_laplace": "L0_pure_local_no_feat",
        "L1a_local_strict": "L1_pure_local_model",
        "L1b_local_C01_fb_raw": "L1_pure_local_model",
        "L1c_local_C01_fb_jeffreys": "L1_pure_local_model",
        "L1d_local_tuned_fb_raw": "L1_pure_local_model",
        "L2a_pooled_global_rate": "L2_shared_counts_only",
        "L2b_shared_counts_eb_smooth": "L2_shared_counts_only",
        "L2c_shared_counts_day_hazard": "L2_shared_counts_only",
        "L3a_fedavg_age_only": "L3_federated_features",
        "L3b_fedavg_13feat": "L3_federated_features",
        "L3c_fedprox_13feat": "L3_federated_features",
        "L4_central_13feat": "L4_central_reference",
    }

    metric_rows = []
    for sub_name, mask in subsets:
        n_sub = int(mask.sum())
        h_sub_total = int(pd.Series(hids_all[mask]).nunique())
        for m_name in preds.columns:
            p_vec = preds[m_name].to_numpy(dtype=float)[mask]
            valid = np.isfinite(p_vec)
            n_cov = int(valid.sum())
            if n_cov == 0:
                metric_rows.append({
                    "protocol": protocol_name, "subset": sub_name, "sharing_tier": tier_map[m_name],
                    "model": m_name, "subset_patients": n_sub, "covered_patients": 0,
                    "patient_coverage_pct": 0.0, "subset_hospitals": h_sub_total,
                    "covered_hospitals": 0, "hospital_coverage_pct": 0.0,
                    "observed_death_rate": None, "mean_pred_risk": None,
                    "brier_patient": None, "brier_hospital_equal": None,
                    "auroc": None, "citl": None, "cal_slope": None,
                })
                continue
            y_v = y_all[mask][valid]
            p_v = p_vec[valid]
            h_v = hids_all[mask][valid]
            sq = (p_v - y_v) ** 2
            brier_pat = float(np.mean(sq))
            brier_hosp = float(pd.Series(sq).groupby(h_v).mean().mean())
            h_cov = int(pd.Series(h_v).nunique())
            auroc = compute_auroc(y_v, p_v)
            citl, slope = compute_calibration(y_v, p_v)
            metric_rows.append({
                "protocol": protocol_name, "subset": sub_name, "sharing_tier": tier_map[m_name],
                "model": m_name, "subset_patients": n_sub, "covered_patients": n_cov,
                "patient_coverage_pct": round(100.0 * n_cov / float(n_sub), 4),
                "subset_hospitals": h_sub_total, "covered_hospitals": h_cov,
                "hospital_coverage_pct": round(100.0 * h_cov / float(h_sub_total), 4),
                "observed_death_rate": float(np.mean(y_v)),
                "mean_pred_risk": float(np.mean(p_v)),
                "brier_patient": brier_pat,
                "brier_hospital_equal": brier_hosp,
                "auroc": auroc,
                "citl": citl,
                "cal_slope": slope,
            })

    # 核心配对阶梯比较（方向：ref_brier - target_brier；正数表示 target 更优，除特别标注外）
    pair_specs = [
        ("L0_local_raw", "L3b_fedavg_13feat", "gain_over_pure_local_raw"),
        ("L0_local_jeffreys", "L3b_fedavg_13feat", "gain_over_pure_local_jeffreys"),
        ("L1a_local_strict", "L3b_fedavg_13feat", "gain_over_old_strict_local"),
        ("L1b_local_C01_fb_raw", "L3b_fedavg_13feat", "gain_over_fullcov_local_C01_fb_raw"),
        ("L1c_local_C01_fb_jeffreys", "L3b_fedavg_13feat", "gain_over_fullcov_local_C01_fb_jeffreys"),
        ("L1d_local_tuned_fb_raw", "L3b_fedavg_13feat", "gain_over_fullcov_local_tuned_fb_raw"),
        ("L1b_local_C01_fb_raw", "L2b_shared_counts_eb_smooth", "step1_gain_local_to_shared_counts"),
        ("L2a_pooled_global_rate", "L3b_fedavg_13feat", "step2_gain_global_rate_to_fedavg"),
        ("L2b_shared_counts_eb_smooth", "L3b_fedavg_13feat", "step2_gain_shared_counts_to_fedavg"),
        ("L2c_shared_counts_day_hazard", "L3b_fedavg_13feat", "step2_gain_day_hazard_to_fedavg"),
        ("L3a_fedavg_age_only", "L3b_fedavg_13feat", "vital_signs_increment_in_fedavg"),
        ("L4_central_13feat", "L3b_fedavg_13feat", "central_minus_fedavg_positive_favors_fedavg"),
        ("L4_central_13feat", "L3c_fedprox_13feat", "central_minus_fedprox_positive_favors_fedprox"),
    ]

    comp_rows = []
    for sub_name, mask in subsets:
        for ref_m, tgt_m, label in pair_specs:
            p_r = preds[ref_m].to_numpy(dtype=float)[mask]
            p_t = preds[tgt_m].to_numpy(dtype=float)[mask]
            both = np.isfinite(p_r) & np.isfinite(p_t)
            if int(both.sum()) == 0:
                continue
            res = hospital_cluster_bootstrap_diff(
                y_all[mask][both], p_r[both], p_t[both], hids_all[mask][both]
            )
            res["protocol"] = protocol_name
            res["subset"] = sub_name
            res["comparison_label"] = label
            res["ref_model"] = ref_m
            res["target_model"] = tgt_m
            comp_rows.append(res)

    # 本地拟合状态细分
    status_rows = []
    for col in ("status_strict", "status_l1"):
        vc = meta_eval[col].value_counts()
        for st_val, cnt in vc.items():
            h_cnt = int(meta_eval.loc[meta_eval[col].eq(st_val), "hospitalid"].nunique())
            status_rows.append({
                "protocol": protocol_name, "status_type": col, "status": str(st_val),
                "patients": int(cnt), "patients_pct": round(100.0 * cnt / float(len(meta_eval)), 4),
                "hospitals_involved": h_cnt,
            })

    # 按医院在当前折训练集中的事件数分档，观察各层模型 Brier 表现
    def event_tier(d):
        if d == 0:
            return "0_train_deaths"
        if d <= 2:
            return "1_to_2_train_deaths"
        if d <= 5:
            return "3_to_5_train_deaths"
        if d <= 9:
            return "6_to_9_train_deaths"
        return "10_plus_train_deaths"

    tier_order = [
        "0_train_deaths", "1_to_2_train_deaths", "3_to_5_train_deaths",
        "6_to_9_train_deaths", "10_plus_train_deaths"
    ]
    tiers = meta_eval["train_hosp_deaths"].map(event_tier)
    tier_rows = []
    key_models = [
        "L0_local_raw", "L0_local_jeffreys", "L1b_local_C01_fb_raw", "L1c_local_C01_fb_jeffreys",
        "L1d_local_tuned_fb_raw", "L2a_pooled_global_rate", "L2b_shared_counts_eb_smooth",
        "L3b_fedavg_13feat", "L4_central_13feat"
    ]
    for t_lbl in tier_order:
        t_mask = tiers.eq(t_lbl).to_numpy()
        if not t_mask.any():
            continue
        row = {
            "protocol": protocol_name,
            "train_event_tier": t_lbl,
            "patients": int(t_mask.sum()),
            "deaths": int(y_all[t_mask].sum()),
            "observed_death_rate": float(np.mean(y_all[t_mask])),
            "hospitals_involved": int(pd.Series(hids_all[t_mask]).nunique()),
        }
        for m_name in key_models:
            pv = preds[m_name].to_numpy(dtype=float)[t_mask]
            if np.isfinite(pv).all():
                row["brier_" + m_name] = float(np.mean((pv - y_all[t_mask]) ** 2))
            else:
                row["brier_" + m_name] = None
        tier_rows.append(row)

    return metric_rows, comp_rows, status_rows, tier_rows


def compare_clean_vs_old_a26(audit_root, clean_preds_by_proto, meta_by_proto):
    """与 A26 旧特征预测进行直接对照，量化修正清理顺序对主模型及 hospitalid=267 的实际影响。"""
    old_pred_path = audit_root / "regression_predictions.csv"
    if not old_pred_path.is_file():
        return pd.DataFrame()
    old_df = pd.read_csv(old_pred_path)
    rows = []
    proto_candidates = {
        "within_cv": ("within", "within_cv", "within_hospital", "within_hospital_cv"),
        "hospital_cv": ("hospital", "hospital_cv", "leave_hospital_out", "hospital_holdout"),
        "validation": ("validation", "val", "original_validation"),
    }
    model_map = {
        "central": "L4_central_13feat",
        "fedavg": "L3b_fedavg_13feat",
        "fedprox": "L3c_fedprox_13feat",
    }
    if not {"protocol", ID}.issubset(old_df.columns):
        return pd.DataFrame()

    old_protos = set(old_df["protocol"].astype(str).unique())
    for proto_new, cands in proto_candidates.items():
        matched_proto = next((c for c in cands if c in old_protos), None)
        if matched_proto is None:
            continue
        sub_old = old_df.loc[old_df["protocol"].astype(str).eq(matched_proto)].set_index(ID)
        if sub_old.empty:
            continue
        preds_new = clean_preds_by_proto[proto_new]
        meta_new = meta_by_proto[proto_new]
        common_ids = preds_new.index.intersection(sub_old.index)
        if len(common_ids) == 0:
            continue
        y = meta_new.loc[common_ids, "y_death"].to_numpy(dtype=float)
        hids = meta_new.loc[common_ids, "hospitalid"].to_numpy(dtype=int)
        for old_col, new_col in model_map.items():
            if old_col not in sub_old.columns:
                continue
            p_old = sub_old.loc[common_ids, old_col].to_numpy(dtype=float)
            p_new = preds_new.loc[common_ids, new_col].to_numpy(dtype=float)
            b_old = float(np.mean((p_old - y) ** 2))
            b_new = float(np.mean((p_new - y) ** 2))
            mask_267 = hids == 267
            b_old_267 = float(np.mean((p_old[mask_267] - y[mask_267]) ** 2)) if mask_267.any() else None
            b_new_267 = float(np.mean((p_new[mask_267] - y[mask_267]) ** 2)) if mask_267.any() else None
            rows.append({
                "protocol": proto_new,
                "model": new_col,
                "matched_patients": int(len(common_ids)),
                "old_a26_brier": b_old,
                "clean_a29_brier": b_new,
                "brier_diff_clean_minus_old": b_new - b_old,
                "max_abs_pred_diff": float(np.max(np.abs(p_new - p_old))),
                "hosp267_patients": int(mask_267.sum()),
                "hosp267_old_brier": b_old_267,
                "hosp267_clean_brier": b_new_267,
            })
    return pd.DataFrame(rows)


def reserve_output(root, identity):
    parent = root / "eicu_A29_reference_ladder"
    if parent.is_symlink() or (parent.exists() and parent.resolve().parent != root):
        raise ValueError("新输出目录指向研究目录外，已停止")
    parent.mkdir(exist_ok=True)
    base = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + identity
    for i in range(1000):
        label = base if i == 0 else base + "_" + str(i + 1)
        directory = parent / label
        archive = root / ("eicu_A29_reference_ladder_" + label + ".zip")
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


def run(root, clean_dir, audit_root=None):
    root = Path(root).expanduser().resolve()
    clean_dir = Path(clean_dir).expanduser().resolve()
    audit_root = Path(audit_root).expanduser().resolve() if audit_root else None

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
        raise ValueError("train+validation 冻结特征人数非 7495：" + str(len(df_tv)))

    # 核验离散天数 days_int 与 patient.csv 的 hospitaldischargeoffset 100% 一致
    pat_off = pd.read_csv(patient_path, usecols=[ID, "hospitaldischargeoffset"])
    pat_off = pat_off.loc[pat_off[ID].isin(df_tv.index)].set_index(ID, verify_integrity=True).reindex(df_tv.index)
    days_from_pat = np.ceil((pat_off["hospitaldischargeoffset"].to_numpy(dtype=float) - 1440.0) / 1440.0).clip(1, 7).astype(int)
    days_from_tv = np.ceil(df_tv["time_days"].to_numpy(dtype=float)).clip(1, 7).astype(int)
    if not np.array_equal(days_from_pat, days_from_tv):
        n_diff = int(np.sum(days_from_pat != days_from_tv))
        raise ValueError("time_days 推导的离散天数与 patient.csv 不一致：%d 例" % n_diff)
    df_tv["days_int"] = days_from_pat

    source_hashes = {
        "clean_features_train_val_7495": file_hash(clean_tv_path),
        "features_txt": file_hash(feat_txt_path),
        "patient": file_hash(patient_path),
    }

    t_all = perf_counter()
    all_metrics, all_comps, all_status, all_tiers = [], [], [], []
    all_eb, all_fit_logs = [], []
    preds_by_proto, meta_by_proto = {}, {}

    for proto in ("within_cv", "hospital_cv", "validation"):
        preds, meta_eval, eb_rows, fit_logs = evaluate_protocol(df_tv, proto, FEATURES)
        preds_by_proto[proto] = preds
        meta_by_proto[proto] = meta_eval
        m_rows, c_rows, s_rows, t_rows = summarize_protocol_results(proto, preds, meta_eval)
        all_metrics.extend(m_rows)
        all_comps.extend(c_rows)
        all_status.extend(s_rows)
        all_tiers.extend(t_rows)
        all_eb.extend(eb_rows)
        all_fit_logs.extend(fit_logs)

    if audit_root is not None and (audit_root / "regression_predictions.csv").is_file():
        sens_df = compare_clean_vs_old_a26(audit_root, preds_by_proto, meta_by_proto)
    else:
        sens_df = pd.DataFrame(columns=["protocol", "note"])
    total_seconds = perf_counter() - t_all

    script_hash = file_hash(Path(__file__))
    identity = hashlib.sha256((json.dumps(source_hashes, sort_keys=True) + script_hash).encode()).hexdigest()[:12]
    directory, archive = reserve_output(root, identity)

    # 保存逐人预测至服务器 private_predictions/（绝不进 ZIP）
    priv_dir = directory / "private_predictions"
    private_manifest = {}
    for proto in ("within_cv", "hospital_cv", "validation"):
        merged = pd.concat([meta_by_proto[proto], preds_by_proto[proto]], axis=1).reset_index()
        out_p = priv_dir / ("predictions_" + proto + ".csv.gz")
        merged.to_csv(str(out_p), index=False, compression="gzip")
        private_manifest[out_p.name] = {
            "path": str(out_p), "sha256": file_hash(out_p), "rows": int(len(merged))
        }

    # 保存聚合统计表至 public_summary/ 并打包 ZIP
    pub_dir = directory / "public_summary"
    pub_tables = {
        "model_metrics_summary.csv": pd.DataFrame(all_metrics),
        "paired_ladder_comparisons.csv": pd.DataFrame(all_comps),
        "local_fit_status_breakdown.csv": pd.DataFrame(all_status),
        "hospital_tier_performance.csv": pd.DataFrame(all_tiers),
        "eb_smoothing_selection.csv": pd.DataFrame(all_eb),
        "fit_timing_and_convergence.csv": pd.DataFrame(all_fit_logs),
        "clean_vs_old_sensitivity.csv": sens_df,
    }
    for name, frame in pub_tables.items():
        frame.to_csv(str(pub_dir / name), index=False, encoding="utf-8-sig")

    manifest = {
        "version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Step 29 full-coverage four-tier reference ladder on frozen clean features (train+validation only; test untouched).",
        "protocols": ["within_cv (6150)", "hospital_cv (6168)", "validation (1327)"],
        "bootstrap": {"B": BOOTSTRAP_B, "unit": "hospitalid", "seed": BOOTSTRAP_SEED},
        "eb_m_grid": ["inf" if np.isinf(m) else m for m in EB_M_GRID],
        "local_c_grid": LOCAL_C_GRID,
        "source_sha256": source_hashes,
        "script_sha256": script_hash,
        "clean_dir": str(clean_dir),
        "audit_root": str(audit_root),
        "private_predictions_NOT_IN_ZIP": private_manifest,
        "total_runtime_seconds": total_seconds,
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "test_set_touched": False,
        "original_files_modified": False,
        "zip_privacy_guarantee": "ZIP contains only public_summary aggregate tables and manifest.json; NO patient IDs, NO per-patient features or predictions.",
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
    parser.add_argument("--audit-root", default=None, help="Optional legacy audit directory")
    args = parser.parse_args()

    root = Path(args.data_dir).expanduser().resolve()
    clean_dir = Path(args.clean_dir).expanduser()
    clean_dir = clean_dir.resolve() if (clean_dir.is_absolute() or clean_dir.exists()) else (root / clean_dir).resolve()
    audit = None
    if args.audit_root:
        audit = Path(args.audit_root).expanduser()
        audit = audit.resolve() if (audit.is_absolute() or audit.exists()) else (root / audit).resolve()

    print("脚本版本：", VERSION)
    print("实际脚本：", str(Path(__file__).resolve()), flush=True)
    try:
        pub_tables, manifest, directory, archive = run(root, clean_dir, audit)
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as error:
        print("本次未完成：", str(error), flush=True)
        return 1

    print("\n=== 第29步：全覆盖四层参照阶梯完成（总耗时 {:.1f} 秒） ===".format(
        manifest["total_runtime_seconds"]), flush=True)

    m_df = pub_tables["model_metrics_summary.csv"]
    print("\n【院内五折折外 all_patients (6,150人) 关键阶梯】", flush=True)
    sub = m_df.loc[m_df["protocol"].eq("within_cv") & m_df["subset"].eq("all_patients")]
    for row in sub.to_dict("records"):
        if pd.notna(row["brier_patient"]):
            print("  {:30s} | 覆盖 {:5.1f}% | 患者Brier {:.6f} | 院等权 {:.6f} | AUROC {}".format(
                row["model"], row["patient_coverage_pct"], row["brier_patient"],
                row["brier_hospital_equal"],
                "{:.4f}".format(row["auroc"]) if pd.notna(row["auroc"]) else "NA"
            ), flush=True)

    c_df = pub_tables["paired_ladder_comparisons.csv"]
    print("\n【院内五折 all_patients 核心阶梯配对改善（正数=目标更优）】", flush=True)
    c_sub = c_df.loc[c_df["protocol"].eq("within_cv") & c_df["subset"].eq("all_patients")]
    for row in c_sub.to_dict("records"):
        if row["comparison_label"] in (
            "gain_over_fullcov_local_C01_fb_raw",
            "gain_over_fullcov_local_C01_fb_jeffreys",
            "gain_over_fullcov_local_tuned_fb_raw",
            "step1_gain_local_to_shared_counts",
            "step2_gain_shared_counts_to_fedavg",
            "central_minus_fedavg_positive_favors_fedavg",
        ):
            print("  {:42s} | 患者差 {:+.6f} [{:+.6f}, {:+.6f}] | 院等权 {:+.6f} [{:+.6f}, {:+.6f}]".format(
                row["comparison_label"],
                row["diff_patient"], row["ci95_low_patient"], row["ci95_high_patient"],
                row["diff_hospital"], row["ci95_low_hospital"], row["ci95_high_hospital"],
            ), flush=True)

    print("\n服务器私密预测目录（供第30-32步复用，未打进ZIP）：")
    print(" ", str(directory / "private_predictions"))
    print("请提供这个聚合结果ZIP：")
    print(" ", str(archive), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
