# -*- coding: utf-8 -*-
"""第32步：医院受益异质性、连续规模/事件趋势与院级基线漂移方差分解。

兼容 Python 3.7；仅依赖原环境已有的 numpy / pandas / scipy。
核心分析（直接读取第28b步冻结特征表及第29/30a/30b步服务器已保存的 private_predictions/，绝不重训模型、绝不触碰测试集）：
1. 分层收益与差距 (stratified_gain_and_gap.csv)：
   - 严格区分两类问题：
     (a) 联邦协作净增益（Local -> EB共享计数 -> 联邦非线性样条，正数=联邦/共享更优）；
     (b) 去中心化及模型差距（FedAvg − Central 与 Fed_spline − RSF，正数=前者误差更高）。
   - 按总体 (overall)、训练集死亡事件数 4 档 (0 / 1-4 / 5-9 / >=10)、二分类低事件 (<10 vs >=10) 与患者量 4 档统计。
2. 连续医院趋势检验 (continuous_hospital_trends.csv)：
   - 所有医院层面协变量严格仅从训练集 (original_split == "train") 计算，防止评价集信息泄露：
     log1p(样本量)、log1p(死亡数)、死亡率、偏离全局死亡率绝对差、平均年龄、生命体征缺失率。
   - 给出 Spearman 相关系数 rho / p / 2000次医院整群自助 95% CI，以及 OLS / 样本量加权 WLS 斜率及 95% CI。
3. 医院级别分布分位数 (hospital_distribution_quantiles.csv)：
   - 展示各医院差值分布的 min / p05 / p10 / p25 / median / p75 / p90 / p95 / max 及改善/恶化占比。
4. 院级基线漂移与方差分解 (site_baseline_drift_audit.csv)：
   - 分解各医院观察均方残差 sum(n_h * r_h^2)/N 与二项抽样期望噪声 sum(V_h / n_h)/N，估计超额方差 tau^2_brier（即理想神谕院级截距微调的 Brier 下降理论上限），附加 Cochran Q / I^2 及 train->validation 跨划分院级残差可重复性检验，为是否需要第33步个性化提供客观判据。
"""
from __future__ import annotations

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
from scipy.stats import chi2, rankdata, spearmanr


VERSION = "A32-hospital-heterogeneity-v1"
ID = "patientunitstayid"
VARIABLES = ("heartrate", "sao2")
SUFFIXES = ("n_hours", "mean", "min", "max", "last", "slope")
FEATURES = ["age"] + [var + "_" + name for var in VARIABLES for name in SUFFIXES]
VITAL_FEATURES = [var + "_" + name for var in VARIABLES for name in SUFFIXES]

BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261205

CONTRAST_SPECS = [
    # 1. 联邦协作净增益（正数 = target 联邦/共享模型 Brier 更低）
    {
        "group": "collaboration_gain",
        "label": "collab_gain_local_to_fed_spline_cal",
        "ref": "L1b_local_C01_fb_raw",
        "target": "M3_cr_spline_fedavg_nested_cal",
        "protocols": ("within_cv", "validation"),
        "sign_meaning": "Brier(Local_C01_fb) - Brier(Fed_Spline_Cal); positive = federated spline better",
    },
    {
        "group": "collaboration_gain",
        "label": "collab_gain_local_to_fed_linear_raw",
        "ref": "L1b_local_C01_fb_raw",
        "target": "L3b_fedavg_13feat",
        "protocols": ("within_cv", "validation"),
        "sign_meaning": "Brier(Local_C01_fb) - Brier(FedAvg_13feat); positive = federated linear better",
    },
    {
        "group": "collaboration_gain",
        "label": "step1_gain_local_to_eb_counts",
        "ref": "L1b_local_C01_fb_raw",
        "target": "L2b_shared_counts_eb_smooth",
        "protocols": ("within_cv", "validation"),
        "sign_meaning": "Brier(Local_C01_fb) - Brier(EB_Shared_Counts); positive = count sharing better",
    },
    {
        "group": "collaboration_gain",
        "label": "step2_gain_eb_to_fed_spline_cal",
        "ref": "L2b_shared_counts_eb_smooth",
        "target": "M3_cr_spline_fedavg_nested_cal",
        "protocols": ("within_cv", "hospital_cv", "validation"),
        "sign_meaning": "Brier(EB_Shared_Counts) - Brier(Fed_Spline_Cal); positive = federated covariate features better",
    },
    {
        "group": "collaboration_gain",
        "label": "step2_gain_eb_to_fed_linear_raw",
        "ref": "L2b_shared_counts_eb_smooth",
        "target": "L3b_fedavg_13feat",
        "protocols": ("within_cv", "hospital_cv", "validation"),
        "sign_meaning": "Brier(EB_Shared_Counts) - Brier(FedAvg_13feat); positive = federated linear features better",
    },
    # 2. 去中心化差距与架构比较（正数 = ref 模型比 target 误差更高）
    {
        "group": "decentralization_gap",
        "label": "decent_gap_fed_minus_central_spline_cal",
        "ref": "M3_cr_spline_fedavg_nested_cal",
        "target": "M3_cr_spline_central_nested_cal",
        "protocols": ("within_cv", "hospital_cv", "validation"),
        "sign_meaning": "Brier(Fed_Spline_Cal) - Brier(Central_Spline_Cal); near 0 = lossless decentralization",
    },
    {
        "group": "decentralization_gap",
        "label": "decent_gap_fed_minus_central_spline_raw",
        "ref": "M3_cr_spline_fedavg_nested_raw",
        "target": "M3_cr_spline_central_nested_raw",
        "protocols": ("within_cv", "hospital_cv", "validation"),
        "sign_meaning": "Brier(Fed_Spline_Raw) - Brier(Central_Spline_Raw); near 0 = lossless decentralization",
    },
    {
        "group": "decentralization_gap",
        "label": "decent_gap_fed_minus_central_linear_raw",
        "ref": "L3b_fedavg_13feat",
        "target": "L4_central_13feat",
        "protocols": ("within_cv", "hospital_cv", "validation"),
        "sign_meaning": "Brier(FedAvg_13feat) - Brier(Central_13feat); near 0 = lossless decentralization",
    },
    {
        "group": "architecture_gap",
        "label": "gap_fed_spline_minus_rsf_nested_cal",
        "ref": "M3_cr_spline_fedavg_nested_cal",
        "target": "rsf_nested_cal",
        "protocols": ("within_cv", "hospital_cv", "validation"),
        "sign_meaning": "Brier(Fed_Spline_Cal) - Brier(RSF_Nested_Cal); negative = Fed_Spline lower error",
    },
]

TREND_COVARIATES = [
    "log1p_train_n",
    "log1p_train_deaths",
    "train_death_rate",
    "abs_rate_dev_from_global",
    "mean_age_train",
    "missing_vital_rate_train",
]

DRIFT_MODELS = [
    "M3_cr_spline_fedavg_nested_cal",
    "M3_cr_spline_fedavg_nested_raw",
    "M2_cr_linear_fedprox_nested_cal",
    "L3b_fedavg_13feat",
]

DEATH_TIER_4_ORDER = ["0_deaths", "1_to_4_deaths", "5_to_9_deaths", "ge_10_deaths"]
DEATH_TIER_BIN_ORDER = ["lt_10_deaths", "ge_10_deaths"]
SIZE_TIER_4_ORDER = ["lt_15_patients", "15_to_29_patients", "30_to_59_patients", "ge_60_patients"]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assign_hospital_strata(df_tv):
    """严格仅从训练集 (original_split == 'train') 提取医院基线协变量与分层标签。"""
    tr = df_tv.loc[df_tv["original_split"].eq("train")].copy()
    if len(tr) == 0:
        raise ValueError("训练集行数为 0，无法计算医院基线特征")

    global_rate = float(tr["event"].eq(1).mean())
    global_age = float(tr["age"].dropna().mean()) if tr["age"].notna().any() else 0.0
    vital_na_frac = tr[VITAL_FEATURES].isna().mean(axis=1)
    tr["_vital_na_frac"] = vital_na_frac
    global_vital_na = float(vital_na_frac.mean())

    rows = []
    all_hids = sorted(df_tv["hospitalid"].unique().tolist())
    grouped = tr.groupby("hospitalid", sort=True)
    for hid in all_hids:
        if hid in grouped.groups:
            sub = grouped.get_group(hid)
            n_tr = int(len(sub))
            d_tr = int(sub["event"].eq(1).sum())
            rate = float(d_tr) / float(n_tr)
            age_m = float(sub["age"].dropna().mean()) if sub["age"].notna().any() else global_age
            vit_na = float(sub["_vital_na_frac"].mean())
        else:
            n_tr = 0
            d_tr = 0
            rate = global_rate
            age_m = global_age
            vit_na = global_vital_na

        if d_tr == 0:
            d4 = "0_deaths"
        elif d_tr <= 4:
            d4 = "1_to_4_deaths"
        elif d_tr <= 9:
            d4 = "5_to_9_deaths"
        else:
            d4 = "ge_10_deaths"

        dbin = "lt_10_deaths" if d_tr < 10 else "ge_10_deaths"

        if n_tr < 15:
            s4 = "lt_15_patients"
        elif n_tr <= 29:
            s4 = "15_to_29_patients"
        elif n_tr <= 59:
            s4 = "30_to_59_patients"
        else:
            s4 = "ge_60_patients"

        rows.append({
            "hospitalid": int(hid),
            "train_n": n_tr,
            "train_deaths": d_tr,
            "train_death_rate": rate,
            "abs_rate_dev_from_global": abs(rate - global_rate),
            "log1p_train_n": float(np.log1p(n_tr)),
            "log1p_train_deaths": float(np.log1p(d_tr)),
            "mean_age_train": age_m,
            "missing_vital_rate_train": vit_na,
            "death_tier_4": d4,
            "death_tier_binary": dbin,
            "size_tier_4": s4,
        })
    return pd.DataFrame(rows).set_index("hospitalid", verify_integrity=True)


def hospital_cluster_bootstrap_diff(y_true, p_ref, p_target, hids, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED):
    """按医院整群自助法计算 Brier(ref) - Brier(target) 及其 95% CI。"""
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

    b_pat_point = float(np.sum(sum_diff_h) / np.sum(n_h))
    b_hosp_point = float(np.mean(mean_diff_h))

    if H <= 1:
        ci_p_low, ci_p_high = b_pat_point, b_pat_point
        ci_h_low, ci_h_high = b_hosp_point, b_hosp_point
    else:
        rng = np.random.RandomState(seed)
        draws = rng.randint(0, H, size=(B, H))
        weights = np.zeros((B, H), dtype=float)
        row_idx = np.repeat(np.arange(B), H)
        np.add.at(weights, (row_idx, draws.ravel()), 1.0)
        boot_pat = (weights @ sum_diff_h) / (weights @ n_h)
        boot_hosp = (weights @ mean_diff_h) / float(H)
        ci_p_low = float(np.percentile(boot_pat, 2.5))
        ci_p_high = float(np.percentile(boot_pat, 97.5))
        ci_h_low = float(np.percentile(boot_hosp, 2.5))
        ci_h_high = float(np.percentile(boot_hosp, 97.5))

    imp = int(np.sum(mean_diff_h > 1e-12))
    wors = int(np.sum(mean_diff_h < -1e-12))
    return {
        "n_hospitals": int(H),
        "n_patients": int(len(y)),
        "n_deaths": int(np.sum(y == 1)),
        "observed_death_rate": float(np.mean(y)),
        "ref_brier_patient": float(np.mean(sq_ref)),
        "target_brier_patient": float(np.mean(sq_tgt)),
        "diff_patient": b_pat_point,
        "ci95_low_patient": ci_p_low,
        "ci95_high_patient": ci_p_high,
        "ref_brier_hospital": float(grp["sq_ref"].mean().mean()),
        "target_brier_hospital": float(grp["sq_tgt"].mean().mean()),
        "diff_hospital": b_hosp_point,
        "ci95_low_hospital": ci_h_low,
        "ci95_high_hospital": ci_h_high,
        "hospitals_improved": imp,
        "hospitals_worsened": wors,
        "pct_hospitals_improved": float(100.0 * imp / float(H)),
    }


def _fast_pearson(u, v):
    u_c = u - np.mean(u)
    v_c = v - np.mean(v)
    denom = np.sqrt(np.sum(u_c * u_c) * np.sum(v_c * v_c))
    if denom <= 1e-15:
        return np.nan
    return float(np.sum(u_c * v_c) / denom)


def _weighted_slope(x, y, w):
    w_sum = np.sum(w)
    if w_sum <= 1e-15:
        return np.nan
    xb = np.sum(w * x) / w_sum
    yb = np.sum(w * y) / w_sum
    dx = x - xb
    denom = np.sum(w * dx * dx)
    if denom <= 1e-15:
        return np.nan
    return float(np.sum(w * dx * (y - yb)) / denom)


def compute_trend_stats(x_vals, y_vals, w_vals, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED):
    """计算医院层级 Spearman 相关与 OLS/WLS 斜率及其 2,000 次整院自助法 95% CI。"""
    x = np.asarray(x_vals, dtype=float)
    y = np.asarray(y_vals, dtype=float)
    w = np.asarray(w_vals, dtype=float)
    H = len(x)
    if H < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return {
            "n_hospitals": int(H),
            "spearman_rho": np.nan,
            "spearman_p": np.nan,
            "spearman_ci95_low": np.nan,
            "spearman_ci95_high": np.nan,
            "ols_slope": np.nan,
            "wls_slope": np.nan,
            "wls_slope_ci95_low": np.nan,
            "wls_slope_ci95_high": np.nan,
        }

    rho_res = spearmanr(x, y)
    rho = float(rho_res[0])
    pval = float(rho_res[1])
    ols_b = _weighted_slope(x, y, np.ones(H, dtype=float))
    wls_b = _weighted_slope(x, y, w)

    rng = np.random.RandomState(seed)
    draws = rng.randint(0, H, size=(B, H))

    # 向量化 WLS 自助法
    xb_mat = x[draws]
    yb_mat = y[draws]
    wb_mat = w[draws]
    w_tot = np.sum(wb_mat, axis=1, keepdims=True)
    x_bar = np.sum(wb_mat * xb_mat, axis=1, keepdims=True) / w_tot
    y_bar = np.sum(wb_mat * yb_mat, axis=1, keepdims=True) / w_tot
    dx = xb_mat - x_bar
    denom_w = np.sum(wb_mat * dx * dx, axis=1)
    num_w = np.sum(wb_mat * dx * (yb_mat - y_bar), axis=1)
    valid_w = denom_w > 1e-15
    boot_wls = num_w[valid_w] / denom_w[valid_w]

    # Spearman 自助法（使用 rankdata 保留结值精确秩）
    boot_rho = []
    for idx in draws:
        rx = rankdata(x[idx])
        ry = rankdata(y[idx])
        r_val = _fast_pearson(rx, ry)
        if np.isfinite(r_val):
            boot_rho.append(r_val)

    return {
        "n_hospitals": int(H),
        "spearman_rho": rho,
        "spearman_p": pval,
        "spearman_ci95_low": float(np.percentile(boot_rho, 2.5)) if len(boot_rho) >= 10 else np.nan,
        "spearman_ci95_high": float(np.percentile(boot_rho, 97.5)) if len(boot_rho) >= 10 else np.nan,
        "ols_slope": ols_b,
        "wls_slope": wls_b,
        "wls_slope_ci95_low": float(np.percentile(boot_wls, 2.5)) if len(boot_wls) >= 10 else np.nan,
        "wls_slope_ci95_high": float(np.percentile(boot_wls, 97.5)) if len(boot_wls) >= 10 else np.nan,
    }


def load_aligned_protocol_table(proto, step29_dir, step30a_dir, step30b_dir=None):
    """按 patientunitstayid 精确对齐读取第29/30a步（及可选第30b步 RSF）服务器预测文件。"""
    p29_path = step29_dir / ("predictions_" + proto + ".csv.gz")
    p30a_path = step30a_dir / ("predictions_" + proto + ".csv.gz")
    req_paths = [p29_path, p30a_path]
    p30b_path = (step30b_dir / ("rsf_predictions_" + proto + ".csv.gz")) if step30b_dir is not None else None
    if p30b_path is not None:
        req_paths.append(p30b_path)
    for p in req_paths:
        if not p.is_file():
            raise ValueError("缺少预测文件：" + str(p))

    df29 = pd.read_csv(p29_path).set_index(ID, verify_integrity=True).sort_index()
    df30a = pd.read_csv(p30a_path).set_index(ID, verify_integrity=True).sort_index()
    df30b = pd.read_csv(p30b_path).set_index(ID, verify_integrity=True).sort_index() if p30b_path is not None else None

    if not df29.index.equals(df30a.index) or (df30b is not None and not df29.index.equals(df30b.index)):
        raise ValueError("患者ID未对齐：" + proto)
    for col in ("hospitalid", "y_death"):
        a29 = df29[col].to_numpy(dtype=int)
        a30a = df30a[col].to_numpy(dtype=int)
        if not np.array_equal(a29, a30a) or (df30b is not None and not np.array_equal(a29, df30b[col].to_numpy(dtype=int))):
            raise ValueError("元数据列 {} 在各步预测间不一致：{}".format(col, proto))

    merged = df29[["hospitalid", "y_death", "L1b_local_C01_fb_raw",
                   "L2b_shared_counts_eb_smooth", "L3b_fedavg_13feat", "L4_central_13feat"]].copy()
    for col in (
        "M2_cr_linear_fedprox_nested_cal",
        "M3_cr_spline_fedavg_nested_raw",
        "M3_cr_spline_fedavg_nested_cal",
        "M3_cr_spline_central_nested_raw",
        "M3_cr_spline_central_nested_cal",
    ):
        if col not in df30a.columns:
            raise ValueError("第30a步缺少列 {}：{}".format(col, proto))
        merged[col] = df30a[col].to_numpy(dtype=float)

    hashes = {
        "step29_" + proto: file_hash(p29_path),
        "step30a_" + proto: file_hash(p30a_path),
    }
    if df30b is not None:
        rsf_col = "rsf_nested_cal" if "rsf_nested_cal" in df30b.columns else ("RSF_nested_cal" if "RSF_nested_cal" in df30b.columns else None)
        if rsf_col is None:
            raise ValueError("第30b步缺少 rsf_nested_cal：" + proto)
        merged["rsf_nested_cal"] = df30b[rsf_col].to_numpy(dtype=float)
        hashes["step30b_" + proto] = file_hash(p30b_path)
    return merged, hashes


def compute_site_drift_metrics(df_proto, model_col, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED):
    """Brier 尺度的医院级基线残差方差分解与 Cochran Q 检验。"""
    p = df_proto[model_col].to_numpy(dtype=float)
    y = df_proto["y_death"].to_numpy(dtype=float)
    hids = df_proto["hospitalid"].to_numpy(dtype=int)

    df_tmp = pd.DataFrame({
        "hid": hids,
        "y": y,
        "p": p,
        "v": p * (1.0 - p),
    })
    grp = df_tmp.groupby("hid", sort=True)
    n_h = grp["y"].size().to_numpy(dtype=float)
    O_h = grp["y"].sum().to_numpy(dtype=float)
    E_h = grp["p"].sum().to_numpy(dtype=float)
    V_h = grp["v"].sum().to_numpy(dtype=float)
    r_h = (O_h - E_h) / n_h
    H = len(n_h)
    N = float(np.sum(n_h))

    obs_ms = float(np.sum(n_h * (r_h ** 2)) / N)
    exp_noise = float(np.sum(V_h / n_h) / N)
    tau2_raw = obs_ms - exp_noise
    tau2_brier = max(0.0, tau2_raw)
    tau_prob_sd = float(np.sqrt(tau2_brier))
    sig_frac = float(tau2_brier / max(obs_ms, 1e-12))

    # 2000 次整院自助法估计 raw_diff = obs - exp 的 95% CI（不截断于0，以检验 H0: tau^2 = 0）
    if H <= 1:
        ci_low, ci_high = tau2_raw, tau2_raw
    else:
        rng = np.random.RandomState(seed)
        draws = rng.randint(0, H, size=(B, H))
        weights = np.zeros((B, H), dtype=float)
        row_idx = np.repeat(np.arange(B), H)
        np.add.at(weights, (row_idx, draws.ravel()), 1.0)
        N_b = weights @ n_h
        obs_b = (weights @ (n_h * (r_h ** 2))) / N_b
        exp_b = (weights @ (V_h / n_h)) / N_b
        diff_b = obs_b - exp_b
        ci_low = float(np.percentile(diff_b, 2.5))
        ci_high = float(np.percentile(diff_b, 97.5))

    mask_q = V_h >= 1.0
    n_h_q = int(np.sum(mask_q))
    if n_h_q >= 2:
        q_stat = float(np.sum(((O_h[mask_q] - E_h[mask_q]) ** 2) / V_h[mask_q]))
        q_df = n_h_q - 1
        q_p = float(chi2.sf(q_stat, df=q_df))
        i2_pct = float(max(0.0, (q_stat - float(q_df)) / q_stat * 100.0)) if q_stat > 0.0 else 0.0
    else:
        q_stat, q_df, q_p, i2_pct = np.nan, 0, np.nan, np.nan

    hosp_resid_df = pd.DataFrame({
        "n_eval": n_h,
        "O_h": O_h,
        "E_h": E_h,
        "V_h": V_h,
        "r_h": r_h,
    }, index=pd.Index(grp.size().index, name="hospitalid"))

    summary = {
        "n_hospitals": int(H),
        "n_patients": int(N),
        "observed_site_ms_residual": obs_ms,
        "expected_sampling_noise": exp_noise,
        "raw_tau2_diff": float(tau2_raw),
        "estimated_tau2_brier": float(tau2_brier),
        "estimated_tau_prob_sd": tau_prob_sd,
        "tau2_raw_diff_ci95_low": ci_low,
        "tau2_raw_diff_ci95_high": ci_high,
        "signal_fraction_of_observed": sig_frac,
        "n_hospitals_V_ge_1": n_h_q,
        "cochran_Q": q_stat,
        "cochran_df": int(q_df),
        "cochran_p": q_p,
        "i2_percent": i2_pct,
    }
    return summary, hosp_resid_df


def weighted_pearson_r(x, y, w):
    w_sum = np.sum(w)
    if len(x) < 3 or w_sum <= 1e-15:
        return np.nan
    xb = np.sum(w * x) / w_sum
    yb = np.sum(w * y) / w_sum
    dx = x - xb
    dy = y - yb
    denom = np.sqrt(np.sum(w * dx * dx) * np.sum(w * dy * dy))
    if denom <= 1e-15:
        return np.nan
    return float(np.sum(w * dx * dy) / denom)


def compute_cross_split_repeatability(resid_train_df, resid_val_df):
    """检验训练集 OOF 院级残差 r_h(within_cv) 能否预测验证集新患者上的院级残差 r_h(validation)。"""
    joined = resid_train_df.join(resid_val_df, lsuffix="_tr", rsuffix="_va", how="inner")
    n_ov = int(len(joined))
    if n_ov >= 3 and np.std(joined["r_h_tr"]) > 1e-12 and np.std(joined["r_h_va"]) > 1e-12:
        sp = spearmanr(joined["r_h_tr"], joined["r_h_va"])
        sp_rho, sp_p = float(sp[0]), float(sp[1])
        wp_r = weighted_pearson_r(
            joined["r_h_tr"].to_numpy(dtype=float),
            joined["r_h_va"].to_numpy(dtype=float),
            joined["n_eval_va"].to_numpy(dtype=float),
        )
    else:
        sp_rho, sp_p, wp_r = np.nan, np.nan, np.nan

    sub = joined.loc[(joined["n_eval_tr"] >= 10) & (joined["n_eval_va"] >= 5)]
    n_sub = int(len(sub))
    if n_sub >= 3 and np.std(sub["r_h_tr"]) > 1e-12 and np.std(sub["r_h_va"]) > 1e-12:
        sp2 = spearmanr(sub["r_h_tr"], sub["r_h_va"])
        sp2_rho, sp2_p = float(sp2[0]), float(sp2[1])
        wp2_r = weighted_pearson_r(
            sub["r_h_tr"].to_numpy(dtype=float),
            sub["r_h_va"].to_numpy(dtype=float),
            sub["n_eval_va"].to_numpy(dtype=float),
        )
    else:
        sp2_rho, sp2_p, wp2_r = np.nan, np.nan, np.nan

    return {
        "n_hospitals_overlap": n_ov,
        "train_to_val_resid_spearman_rho": sp_rho,
        "train_to_val_resid_spearman_p": sp_p,
        "train_to_val_resid_wpearson_r": wp_r,
        "n_hospitals_overlap_n10_v5": n_sub,
        "train_to_val_n10_v5_spearman_rho": sp2_rho,
        "train_to_val_n10_v5_spearman_p": sp2_p,
        "train_to_val_n10_v5_wpearson_r": wp2_r,
    }


def reserve_output(root, identity):
    parent = root / "eicu_A32_hospital_heterogeneity"
    if parent.is_symlink() or (parent.exists() and parent.resolve().parent != root):
        raise ValueError("新输出目录指向研究目录外，已停止")
    parent.mkdir(exist_ok=True)
    base = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + identity
    for i in range(1000):
        label = base if i == 0 else base + "_" + str(i + 1)
        directory = parent / label
        archive = root / ("eicu_A32_hospital_heterogeneity_" + label + ".zip")
        if directory.exists() or archive.exists():
            continue
        try:
            directory.mkdir()
            (directory / "public_summary").mkdir()
            return directory, archive
        except FileExistsError:
            pass
    raise ValueError("无法创建新的结果目录")


def run(root, clean_dir, step29_dir, step30a_dir, step30b_dir=None):
    root = Path(root).expanduser().resolve()
    clean_dir = Path(clean_dir).expanduser().resolve()
    step29_dir = Path(step29_dir).expanduser().resolve()
    step30a_dir = Path(step30a_dir).expanduser().resolve()
    step30b_dir = Path(step30b_dir).expanduser().resolve() if step30b_dir is not None else None

    clean_tv_path = clean_dir / "clean_features_train_val_7495.csv.gz"
    feat_txt_path = clean_dir / "features.txt"
    for p in (clean_tv_path, feat_txt_path):
        if not p.is_file():
            raise ValueError("缺少必要输入文件：" + str(p))

    listed = feat_txt_path.read_text(encoding="utf-8-sig").splitlines()
    if listed != FEATURES:
        raise ValueError("冻结特征列表与 13 特征定义不一致")

    df_tv = pd.read_csv(clean_tv_path).set_index(ID, verify_integrity=True).sort_index()
    if len(df_tv) != 7495:
        raise ValueError("冻结特征人数非 7495：" + str(len(df_tv)))

    source_hashes = {
        "clean_features_train_val_7495": file_hash(clean_tv_path),
        "features_txt": file_hash(feat_txt_path),
    }

    t_all = perf_counter()
    hosp_meta = assign_hospital_strata(df_tv)

    proto_tables = {}
    for proto in ("within_cv", "hospital_cv", "validation"):
        tbl, h_map = load_aligned_protocol_table(proto, step29_dir, step30a_dir, step30b_dir)
        tbl = tbl.join(hosp_meta, on="hospitalid", how="left")
        if tbl["train_n"].isna().any():
            raise ValueError("医院协变量连接出现缺失值：" + proto)
        proto_tables[proto] = tbl
        source_hashes.update(h_map)

    strat_rows = []
    trend_rows = []
    quantile_rows = []
    drift_rows = []

    stratum_schemes = [
        ("overall", ["overall"]),
        ("death_tier_4", DEATH_TIER_4_ORDER),
        ("death_tier_binary", DEATH_TIER_BIN_ORDER),
        ("size_tier_4", SIZE_TIER_4_ORDER),
    ]

    trend_outcomes = [
        ("collab_gain_local_to_fed_spline_cal", "contrast"),
        ("step1_gain_local_to_eb_counts", "contrast"),
        ("step2_gain_eb_to_fed_spline_cal", "contrast"),
        ("decent_gap_fed_minus_central_spline_cal", "contrast"),
        ("gap_fed_spline_minus_rsf_nested_cal", "contrast"),
        ("abs_mean_residual_fed_spline_cal", "abs_residual"),
    ]
    contrast_by_label = {c["label"]: c for c in CONTRAST_SPECS}

    for proto in ("within_cv", "hospital_cv", "validation"):
        df_p = proto_tables[proto]

        # 1. 分层配对分析 (stratified_gain_and_gap.csv) & 分位数分析 (hospital_distribution_quantiles.csv)
        for c_spec in CONTRAST_SPECS:
            if proto not in c_spec["protocols"]:
                continue
            ref_c = c_spec["ref"]
            tgt_c = c_spec["target"]
            if ref_c not in df_p.columns or tgt_c not in df_p.columns:
                continue
            p_ref_all = df_p[ref_c].to_numpy(dtype=float)
            p_tgt_all = df_p[tgt_c].to_numpy(dtype=float)
            fin_mask = np.isfinite(p_ref_all) & np.isfinite(p_tgt_all)
            sub_df = df_p.loc[fin_mask].copy()
            if len(sub_df) == 0:
                continue

            # 分层指标
            for scheme_name, labels in stratum_schemes:
                for lbl in labels:
                    if scheme_name == "overall":
                        st_df = sub_df
                    else:
                        st_df = sub_df.loc[sub_df[scheme_name].eq(lbl)]
                    if len(st_df) == 0:
                        continue
                    res = hospital_cluster_bootstrap_diff(
                        st_df["y_death"].to_numpy(dtype=int),
                        st_df[ref_c].to_numpy(dtype=float),
                        st_df[tgt_c].to_numpy(dtype=float),
                        st_df["hospitalid"].to_numpy(dtype=int),
                    )
                    res.update({
                        "protocol": proto,
                        "stratum_scheme": scheme_name,
                        "stratum_label": lbl,
                        "contrast_group": c_spec["group"],
                        "contrast_label": c_spec["label"],
                        "ref_model": ref_c,
                        "target_model": tgt_c,
                        "sign_meaning": c_spec["sign_meaning"],
                    })
                    strat_rows.append(res)

            # 医院级差值分布分位数
            sub_df["_diff"] = (sub_df[ref_c] - sub_df["y_death"]) ** 2 - (sub_df[tgt_c] - sub_df["y_death"]) ** 2
            h_diff = sub_df.groupby("hospitalid", sort=True)["_diff"].mean().to_numpy(dtype=float)
            n_h_tot = len(h_diff)
            quantile_rows.append({
                "protocol": proto,
                "contrast_group": c_spec["group"],
                "contrast_label": c_spec["label"],
                "ref_model": ref_c,
                "target_model": tgt_c,
                "n_hospitals": int(n_h_tot),
                "mean": float(np.mean(h_diff)),
                "sd": float(np.std(h_diff, ddof=1)) if n_h_tot > 1 else 0.0,
                "min": float(np.min(h_diff)),
                "p05": float(np.percentile(h_diff, 5.0)),
                "p10": float(np.percentile(h_diff, 10.0)),
                "p25": float(np.percentile(h_diff, 25.0)),
                "median": float(np.median(h_diff)),
                "p75": float(np.percentile(h_diff, 75.0)),
                "p90": float(np.percentile(h_diff, 90.0)),
                "p95": float(np.percentile(h_diff, 95.0)),
                "max": float(np.max(h_diff)),
                "pct_positive": float(100.0 * np.mean(h_diff > 1e-12)),
                "pct_negative": float(100.0 * np.mean(h_diff < -1e-12)),
                "pct_gt_0p001": float(100.0 * np.mean(h_diff > 0.001)),
                "pct_lt_neg0p001": float(100.0 * np.mean(h_diff < -0.001)),
                "pct_within_abs_0p0005": float(100.0 * np.mean(np.abs(h_diff) <= 0.0005)),
            })

        # 2. 连续医院趋势分析 (continuous_hospital_trends.csv)
        for outcome_name, kind in trend_outcomes:
            if kind == "contrast":
                c_spec = contrast_by_label[outcome_name]
                if proto not in c_spec["protocols"]:
                    continue
                ref_c, tgt_c = c_spec["ref"], c_spec["target"]
                if ref_c not in df_p.columns or tgt_c not in df_p.columns:
                    continue
                fin_mask = np.isfinite(df_p[ref_c]) & np.isfinite(df_p[tgt_c])
                sub_df = df_p.loc[fin_mask].copy()
                sub_df["_val"] = (sub_df[ref_c] - sub_df["y_death"]) ** 2 - (sub_df[tgt_c] - sub_df["y_death"]) ** 2
                hosp_agg = sub_df.groupby("hospitalid", sort=True).agg(
                    outcome_val=("_val", "mean"),
                    n_eval=("_val", "size"),
                )
            else:
                sub_df = df_p.copy()
                sub_df["_res"] = sub_df["y_death"] - sub_df["M3_cr_spline_fedavg_nested_cal"]
                hosp_agg = sub_df.groupby("hospitalid", sort=True).agg(
                    outcome_val=("_res", lambda s: float(np.abs(np.mean(s)))),
                    n_eval=("_res", "size"),
                )
            hosp_agg = hosp_agg.join(hosp_meta, how="left")
            y_h = hosp_agg["outcome_val"].to_numpy(dtype=float)
            w_h = hosp_agg["n_eval"].to_numpy(dtype=float)
            for cov in TREND_COVARIATES:
                x_h = hosp_agg[cov].to_numpy(dtype=float)
                tr_res = compute_trend_stats(x_h, y_h, w_h)
                tr_res.update({
                    "protocol": proto,
                    "outcome_name": outcome_name,
                    "covariate_name": cov,
                })
                trend_rows.append(tr_res)

    # 3. 院级基线漂移方差分解与跨划分可重复性 (site_baseline_drift_audit.csv)
    resid_cache = {}
    for proto in ("within_cv", "hospital_cv", "validation"):
        df_p = proto_tables[proto]
        for model_col in DRIFT_MODELS:
            summary, hosp_resid_df = compute_site_drift_metrics(df_p, model_col)
            resid_cache[(proto, model_col)] = hosp_resid_df

            if proto == "validation":
                rep_metrics = compute_cross_split_repeatability(
                    resid_cache[("within_cv", model_col)], hosp_resid_df
                )
            else:
                rep_metrics = {
                    "n_hospitals_overlap": np.nan,
                    "train_to_val_resid_spearman_rho": np.nan,
                    "train_to_val_resid_spearman_p": np.nan,
                    "train_to_val_resid_wpearson_r": np.nan,
                    "n_hospitals_overlap_n10_v5": np.nan,
                    "train_to_val_n10_v5_spearman_rho": np.nan,
                    "train_to_val_n10_v5_spearman_p": np.nan,
                    "train_to_val_n10_v5_wpearson_r": np.nan,
                }

            verdict = (
                "modest_consider_step33"
                if (summary["estimated_tau2_brier"] >= 0.0002 and summary["tau2_raw_diff_ci95_low"] > 0.0)
                else "negligible_skip_step33"
            )
            summary.update(rep_metrics)
            summary.update({
                "protocol": proto,
                "model_col": model_col,
                "step33_personalization_verdict": verdict,
            })
            drift_rows.append(summary)

    total_seconds = perf_counter() - t_all
    script_hash = file_hash(Path(__file__))
    identity = hashlib.sha256((json.dumps(source_hashes, sort_keys=True) + script_hash).encode()).hexdigest()[:12]
    directory, archive = reserve_output(root, identity)

    pub_dir = directory / "public_summary"
    pub_tables = {
        "stratified_gain_and_gap.csv": pd.DataFrame(strat_rows),
        "continuous_hospital_trends.csv": pd.DataFrame(trend_rows),
        "hospital_distribution_quantiles.csv": pd.DataFrame(quantile_rows),
        "site_baseline_drift_audit.csv": pd.DataFrame(drift_rows),
    }

    for name, frame in pub_tables.items():
        if ID in frame.columns or "hospitalid" in frame.columns:
            raise ValueError("隐私审计拦截：聚合表中不得出现患者或医院原始ID：" + name)
        frame.to_csv(str(pub_dir / name), index=False, encoding="utf-8-sig")

    manifest = {
        "version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Step 32 hospital-level collaboration gain vs decentralization gap heterogeneity, leak-free continuous trends, and site-level baseline drift variance decomposition.",
        "input_dirs": {
            "clean_dir": str(clean_dir),
            "step29_dir": str(step29_dir),
            "step30a_dir": str(step30a_dir),
            "step30b_dir": str(step30b_dir) if step30b_dir is not None else "skipped (--skip-rsf / no A30b)",
        },
        "contrast_sign_conventions": {c["label"]: c["sign_meaning"] for c in CONTRAST_SPECS},
        "site_drift_formula": "obs = sum(n_h * r_h^2)/N; exp_noise = sum(V_h / n_h)/N where V_h = sum(p_i*(1-p_i)); estimated_tau2_brier = max(0, obs - exp_noise) bounds theoretical Brier reduction from oracle site-level probability intercept.",
        "bootstrap": {"B": BOOTSTRAP_B, "unit": "hospitalid", "seed": BOOTSTRAP_SEED},
        "source_sha256": source_hashes,
        "script_sha256": script_hash,
        "total_runtime_seconds": float(total_seconds),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__},
        "test_set_touched": False,
        "original_files_modified": False,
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="./eICU")
    parser.add_argument("--clean-dir", default="eicu_A28_clean_freeze/20261201T022247Z_fd2bf8ccf6a3/private_data")
    parser.add_argument("--step29-dir", default=None, help="Optional Step 01b (A29) run or private_predictions directory")
    parser.add_argument("--step30a-dir", default=None, help="Optional Step 09a (A30a) run or private_predictions directory")
    parser.add_argument("--step30b-dir", default=None, help="Optional Step 30b RSF run or private_predictions directory")
    parser.add_argument("--skip-rsf", action="store_true", help="Skip optional RSF comparisons when R/A30b is not used")
    args = parser.parse_args()

    root = Path(args.data_dir).expanduser().resolve()

    def resolve_dir(val, base_name=None, marker=None, optional=False):
        if val:
            p = Path(val).expanduser()
            cand = p.resolve() if (p.is_absolute() or p.exists()) else (root / p).resolve()
            return (cand / "private_predictions") if (cand / "private_predictions").is_dir() else cand
        if base_name is None:
            return None
        try:
            return discover_latest_run(root / base_name, marker) / "private_predictions"
        except FileNotFoundError:
            if optional:
                print(f"[INFO] Optional {base_name} not found; proceeding without RSF contrasts.", flush=True)
                return None
            raise

    s30b = None if args.skip_rsf else resolve_dir(
        args.step30b_dir, "eicu_A30b_rsf_nested", "private_predictions/rsf_predictions_within_cv.csv.gz", optional=(args.step30b_dir is None)
    )

    print("脚本版本：", VERSION)
    print("实际脚本：", str(Path(__file__).resolve()), flush=True)
    try:
        pub_tables, manifest, directory, archive = run(
            root,
            resolve_dir(args.clean_dir),
            resolve_dir(args.step29_dir, "eicu_A29_reference_ladder", "private_predictions/predictions_within_cv.csv.gz"),
            resolve_dir(args.step30a_dir, "eicu_A30a_nested_models", "private_predictions/predictions_within_cv.csv.gz"),
            s30b,
        )
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as error:
        print("本次未完成：", str(error), flush=True)
        return 1

    print("\n=== 第32步：医院受益异质性与院级基线漂移审计完成（总耗时 {:.2f} 秒） ===".format(
        manifest["total_runtime_seconds"]), flush=True)

    st_df = pub_tables["stratified_gain_and_gap.csv"]
    for proto in ("within_cv", "hospital_cv"):
        print("\n【{} | 按死亡事件数4档：协作增益 vs 去中心化差距】".format(proto), flush=True)
        sub = st_df.loc[
            st_df["protocol"].eq(proto)
            & st_df["stratum_scheme"].eq("death_tier_4")
            & st_df["contrast_label"].isin([
                "collab_gain_local_to_fed_spline_cal",
                "step2_gain_eb_to_fed_spline_cal",
                "decent_gap_fed_minus_central_spline_cal",
            ])
        ]
        for row in sub.to_dict("records"):
            print("  {:14s} | {:38s} | {}院/{}人 | 患者差 {:+.6f} [{:+.6f}, {:+.6f}] | 院改善 {}/{}".format(
                row["stratum_label"], row["contrast_label"], row["n_hospitals"], row["n_patients"],
                row["diff_patient"], row["ci95_low_patient"], row["ci95_high_patient"],
                row["hospitals_improved"], row["n_hospitals"]
            ), flush=True)

    dr_df = pub_tables["site_baseline_drift_audit.csv"]
    print("\n【院级基线残差方差分解与跨划分可重复性（M3_cr_spline_fedavg_nested_cal）】", flush=True)
    for row in dr_df.loc[dr_df["model_col"].eq("M3_cr_spline_fedavg_nested_cal")].to_dict("records"):
        rho_txt = "{:.3f} (p={:.3f})".format(
            row["train_to_val_resid_spearman_rho"], row["train_to_val_resid_spearman_p"]
        ) if pd.notna(row["train_to_val_resid_spearman_rho"]) else "NA"
        print("  {:11s} | tau2_brier={:.6f} (95%CI [{:+.6f}, {:+.6f}]) | Q={:.1f}(p={:.3f}) | I2={:.1f}% | 跨集rho={} | 判定={}".format(
            row["protocol"], row["estimated_tau2_brier"],
            row["tau2_raw_diff_ci95_low"], row["tau2_raw_diff_ci95_high"],
            row["cochran_Q"], row["cochran_p"], row["i2_percent"], rho_txt,
            row["step33_personalization_verdict"]
        ), flush=True)

    print("\n请提供这个聚合结果ZIP：")
    print(" ", str(archive), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
