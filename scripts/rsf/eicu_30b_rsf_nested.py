# -*- coding: utf-8 -*-
"""第30b步：集中式竞争风险随机森林（RSF）的嵌套有限网格调参、内层折外重校准与第30a步联邦模型公平配对比较。

兼容 Python 3.7；自动调用服务器既有 R + randomForestSRC 3.9.0 执行 eicu_30b_rsf_fit.R，
并复用与第30a步 100% 一致的内层3折划分，随后在 Python 中完成无泄漏重校准、指标汇总、
2,000次医院聚类 Bootstrap 配对检验（对照第30a步线性/样条/二分类联邦模型）与安全打包。

核心规范：
1. 绝不覆盖原文件，绝不触碰原测试集。
2. 支持按折 .rds 断点续传缓存（位于 eicu_A30b_rsf_nested/cache_<hash>/）。
3. 逐人 RSF 预测仅留在服务器 private_predictions/，回传 ZIP 仅含聚合统计表与 manifest.json。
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
from scipy.special import expit
from scipy.stats import rankdata


VERSION = "A30b-rsf-nested-v1"
ID = "patientunitstayid"
VARIABLES = ("heartrate", "sao2")
SUFFIXES = ("n_hours", "mean", "min", "max", "last", "slope")
FEATURES = ["age"] + [var + "_" + name for var in VARIABLES for name in SUFFIXES]

BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261203


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_inner_folds(fit_df, protocol_name, k=3, salt="inner30a"):
    """与第30a步 100% 相同的确定性内层 k 折划分逻辑。"""
    n = len(fit_df)
    assign = np.full(n, -1, dtype=int)
    if protocol_name == "hospital_cv":
        h_sizes = fit_df.groupby("hospitalid").size().sort_values(ascending=False)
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
        loss = np.mean(np.logaddexp(0.0, eta) - y * eta)
        return float(loss), np.array([float(np.mean(diff)), float(np.mean(diff * lp))])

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
    """正数表示 target Brier 更低（更优）。"""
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


def resolve_rscript(root, rscript_arg):
    if rscript_arg:
        return rscript_arg
    hint = root / "eicu_A26_Rscript_path.txt"
    if hint.is_file():
        cand = hint.read_text(encoding="utf-8-sig").strip().splitlines()[0].strip()
        if cand and Path(cand).is_file():
            return cand
    return "Rscript"


def prepare_r_input_table(df_tv):
    """添加与第30a步 100% 一致的 11 列内层3折索引，供 R 脚本直接使用。"""
    out = df_tv.copy()
    protocol_specs = [
        ("within_cv", range(5)),
        ("hospital_cv", range(5)),
        ("validation", [0]),
    ]
    for proto, fold_ids in protocol_specs:
        for f_id in fold_ids:
            col = "inner_%s_f%d" % (proto, f_id)
            out[col] = -2
            if proto == "within_cv":
                tr_mask = out["original_split"].eq("train") & out["fold_within"].ne(f_id)
            elif proto == "hospital_cv":
                tr_mask = out["original_split"].eq("train") & out["fold_hospital"].ne(f_id)
            else:
                tr_mask = out["original_split"].eq("train")
            fit_df = out.loc[tr_mask]
            inner_assign = make_inner_folds(fit_df, proto, k=3, salt="a30a-%s-f%d" % (proto, f_id))
            out.loc[tr_mask, col] = inner_assign
    return out.reset_index()


def reserve_output(root, identity):
    parent = root / "eicu_A30b_rsf_nested"
    if parent.is_symlink() or (parent.exists() and parent.resolve().parent != root):
        raise ValueError("新输出目录指向研究目录外，已停止")
    parent.mkdir(exist_ok=True)
    base = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + identity
    for i in range(1000):
        label = base if i == 0 else base + "_" + str(i + 1)
        directory = parent / label
        archive = root / ("eicu_A30b_rsf_nested_" + label + ".zip")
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


def run(root, clean_dir, step30a_dir, r_script_path, rscript_bin, cores):
    root = Path(root).expanduser().resolve()
    clean_dir = Path(clean_dir).expanduser().resolve()
    step30a_dir = Path(step30a_dir).expanduser().resolve() if step30a_dir else None
    r_script_path = Path(r_script_path).expanduser().resolve()

    clean_tv_path = clean_dir / "clean_features_train_val_7495.csv.gz"
    feat_txt_path = clean_dir / "features.txt"
    for p in (clean_tv_path, feat_txt_path, r_script_path):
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
        "r_script": file_hash(r_script_path),
    }
    py_hash = file_hash(Path(__file__))
    identity = hashlib.sha256((json.dumps(source_hashes, sort_keys=True) + py_hash).encode()).hexdigest()[:12]

    parent = root / "eicu_A30b_rsf_nested"
    parent.mkdir(exist_ok=True)
    # 共享断点缓存目录（仅随数据与R脚本哈希变化，支持断线重跑秒跳过已完成折）
    cache_tag = hashlib.sha256((source_hashes["clean_features_train_val_7495"] + source_hashes["r_script"]).encode()).hexdigest()[:12]
    cache_dir = parent / ("cache_" + cache_tag)
    cache_dir.mkdir(exist_ok=True)
    tmp_work_dir = parent / ("tmp_work_" + cache_tag)
    tmp_work_dir.mkdir(exist_ok=True)

    r_input_csv = tmp_work_dir / "rsf_input_with_inner_folds.csv"
    r_df = prepare_r_input_table(df_tv)
    r_df.to_csv(str(r_input_csv), index=False)

    t_all = perf_counter()
    print("使用 Rscript：", rscript_bin, flush=True)
    print("断点缓存目录：", str(cache_dir), flush=True)
    print("开始调用 R 运行 11 个外层折的 RSF 有限网格嵌套调参...", flush=True)

    cmd = [
        str(rscript_bin), str(r_script_path),
        str(r_input_csv), str(feat_txt_path),
        str(tmp_work_dir), str(cache_dir), str(int(cores))
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            universal_newlines=True, bufsize=1)
    for line in proc.stdout:
        print("  " + line.rstrip(), flush=True)
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError("R 脚本运行失败，退出码：%d" % ret)

    # 读取 R 输出并执行无泄漏内层折外重校准
    outer_df = pd.read_csv(tmp_work_dir / "rsf_outer_raw.csv")
    inner_df = pd.read_csv(tmp_work_dir / "rsf_inner_oof.csv")
    grid_log_df = pd.read_csv(tmp_work_dir / "rsf_inner_grid_log.csv")
    timing_df = pd.read_csv(tmp_work_dir / "rsf_fold_timing.csv")

    outer_df["rsf_fixed_cal"] = np.nan
    outer_df["rsf_nested_cal"] = np.nan
    recal_rows = []

    for (proto, fold_id), idx_out in outer_df.groupby(["protocol", "fold"]).groups.items():
        sub_in = inner_df.loc[inner_df["protocol"].eq(proto) & inner_df["fold"].eq(fold_id)]
        y_in = sub_in["y_death"].to_numpy(dtype=float)

        a_fix, b_fix = fit_recalibration_params(y_in, sub_in["inner_oof_fixed"].to_numpy(dtype=float))
        a_nst, b_nst = fit_recalibration_params(y_in, sub_in["inner_oof_nested"].to_numpy(dtype=float))

        outer_df.loc[idx_out, "rsf_fixed_cal"] = apply_recalibration(
            outer_df.loc[idx_out, "rsf_fixed_raw"].to_numpy(dtype=float), a_fix, b_fix
        )
        outer_df.loc[idx_out, "rsf_nested_cal"] = apply_recalibration(
            outer_df.loc[idx_out, "rsf_nested_raw"].to_numpy(dtype=float), a_nst, b_nst
        )
        recal_rows.append({
            "protocol": proto, "fold": int(fold_id),
            "fixed_recal_intercept": a_fix, "fixed_recal_slope": b_fix,
            "nested_recal_intercept": a_nst, "nested_recal_slope": b_nst,
        })

    recal_df = pd.DataFrame(recal_rows)
    timing_merged = timing_df.merge(recal_df, on=["protocol", "fold"], how="left")

    # 汇总 RSF 指标 & 配对检验（含与第30a步联邦/样条模型的直接单挑）
    rsf_cols = [
        ("RSF_fixed_raw", "rsf_fixed_raw", "raw"),
        ("RSF_fixed_cal", "rsf_fixed_cal", "calibrated"),
        ("RSF_nested_raw", "rsf_nested_raw", "raw"),
        ("RSF_nested_cal", "rsf_nested_cal", "calibrated"),
    ]
    metric_rows = []
    comp_rows = []
    preds_by_proto = {}

    for proto in ("within_cv", "hospital_cv", "validation"):
        sub = outer_df.loc[outer_df["protocol"].eq(proto)].set_index(ID, verify_integrity=True).sort_index()
        preds_by_proto[proto] = sub
        y = sub["y_death"].to_numpy(dtype=int)
        hids = sub["hospitalid"].to_numpy(dtype=int)

        for label, col, stage in rsf_cols:
            p = sub[col].to_numpy(dtype=float)
            sq = (p - y) ** 2
            citl, slope = compute_calibration(y, p)
            metric_rows.append({
                "protocol": proto, "model": label, "calibration_stage": stage,
                "patients": int(len(y)), "hospitals": int(pd.Series(hids).nunique()),
                "observed_death_rate": float(np.mean(y)), "mean_pred_risk": float(np.mean(p)),
                "brier_patient": float(np.mean(sq)),
                "brier_hospital_equal": float(pd.Series(sq).groupby(hids).mean().mean()),
                "auroc": compute_auroc(y, p), "citl": citl, "cal_slope": slope,
            })

        # RSF 内部升级配对检验（正数表示目标更优）
        internal_pairs = [
            ("rsf_fixed_raw", "rsf_nested_raw", "rsf_tuning_gain_raw"),
            ("rsf_fixed_raw", "rsf_fixed_cal", "rsf_fixed_recal_gain"),
            ("rsf_nested_raw", "rsf_nested_cal", "rsf_nested_recal_gain"),
            ("rsf_fixed_raw", "rsf_nested_cal", "rsf_total_tuning_and_recal_gain"),
        ]
        for ref_c, tgt_c, lbl in internal_pairs:
            res = hospital_cluster_bootstrap_diff(
                y, sub[ref_c].to_numpy(dtype=float), sub[tgt_c].to_numpy(dtype=float), hids
            )
            res.update({"protocol": proto, "comparison_label": lbl, "ref_model": ref_c, "target_model": tgt_c})
            comp_rows.append(res)

        # 与第30a步联邦/集中式模型做最公平配对单挑（正数表示 target 联邦/参照更优，即 RSF 误差减联邦误差）
        if step30a_dir is not None:
            p30_path = step30a_dir / ("predictions_" + proto + ".csv.gz")
            if not p30_path.is_file() and (step30a_dir / "private_predictions" / ("predictions_" + proto + ".csv.gz")).is_file():
                p30_path = step30a_dir / "private_predictions" / ("predictions_" + proto + ".csv.gz")
            if not p30_path.is_file():
                raise FileNotFoundError("未找到第30a步预测文件：" + str(p30_path))
            if p30_path.is_file():
                p30 = pd.read_csv(p30_path).set_index(ID, verify_integrity=True).reindex(sub.index)
                if p30["y_death"].isna().any() or not np.array_equal(p30["y_death"].to_numpy(dtype=int), y):
                    raise ValueError("第30a步预测与 RSF 患者或结局未对齐：" + proto)
                cross_pairs = [
                    ("rsf_fixed_raw", "M1_cr_linear_fedavg_fixed_raw", "rsf_fixed_raw_minus_fedavg_fixed_raw"),
                    ("rsf_nested_raw", "M2_cr_linear_fedprox_nested_raw", "rsf_nested_raw_minus_fedprox_nested_raw"),
                    ("rsf_nested_cal", "M2_cr_linear_fedprox_nested_cal", "rsf_nested_cal_minus_fedprox_nested_cal"),
                    ("rsf_nested_raw", "M3_cr_spline_fedavg_nested_raw", "rsf_nested_raw_minus_spline_fedavg_raw"),
                    ("rsf_nested_cal", "M3_cr_spline_fedavg_nested_cal", "rsf_nested_cal_minus_spline_fedavg_cal"),
                    ("rsf_nested_cal", "M3_cr_spline_central_nested_cal", "rsf_nested_cal_minus_spline_central_cal"),
                    ("rsf_nested_cal", "M4_bin7d_linear_fedavg_nested_cal", "rsf_nested_cal_minus_bin7d_fedavg_cal"),
                ]
                for rsf_col, m30_col, lbl in cross_pairs:
                    if m30_col not in p30.columns:
                        continue
                    res = hospital_cluster_bootstrap_diff(
                        y, sub[rsf_col].to_numpy(dtype=float), p30[m30_col].to_numpy(dtype=float), hids
                    )
                    res.update({"protocol": proto, "comparison_label": lbl, "ref_model": rsf_col, "target_model": m30_col})
                    comp_rows.append(res)

    total_seconds = perf_counter() - t_all
    directory, archive = reserve_output(root, identity)

    # 保存逐人 RSF 预测至服务器 private_predictions/（绝不进 ZIP）
    priv_dir = directory / "private_predictions"
    private_manifest = {}
    for proto, sub in preds_by_proto.items():
        out_p = priv_dir / ("rsf_predictions_" + proto + ".csv.gz")
        sub.reset_index().to_csv(str(out_p), index=False, compression="gzip")
        private_manifest[out_p.name] = {"path": str(out_p), "sha256": file_hash(out_p), "rows": int(len(sub))}

    # 清理临时明文个体工作文件
    for tmp_f in (r_input_csv, tmp_work_dir / "rsf_outer_raw.csv", tmp_work_dir / "rsf_inner_oof.csv"):
        if tmp_f.is_file():
            tmp_f.unlink()

    pub_dir = directory / "public_summary"
    pub_tables = {
        "rsf_metrics_summary.csv": pd.DataFrame(metric_rows),
        "rsf_paired_comparisons.csv": pd.DataFrame(comp_rows),
        "rsf_inner_grid_log.csv": grid_log_df,
        "rsf_fold_timing_and_recal.csv": timing_merged,
    }
    for name, frame in pub_tables.items():
        frame.to_csv(str(pub_dir / name), index=False, encoding="utf-8-sig")

    manifest = {
        "version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Step 30b centralized competing-risk RSF nested small-grid tuning, inner-OOF recalibration, and paired comparison vs Step 30a federated models.",
        "grid_candidates": [
            {"id": "G1_base_ns15_m3_t300", "nodesize": 15, "mtry": 3, "ntree_inner": 200, "ntree_outer": 300},
            {"id": "G2_smooth_ns40_m3_t300", "nodesize": 40, "mtry": 3, "ntree_inner": 200, "ntree_outer": 300},
            {"id": "G3_smooth_ns80_m3_t300", "nodesize": 80, "mtry": 3, "ntree_inner": 200, "ntree_outer": 300},
            {"id": "G4_smooth_ns80_m2_t500", "nodesize": 80, "mtry": 2, "ntree_inner": 200, "ntree_outer": 500},
        ],
        "rscript_bin": str(rscript_bin),
        "requested_cores": int(cores),
        "bootstrap": {"B": BOOTSTRAP_B, "unit": "hospitalid", "seed": BOOTSTRAP_SEED},
        "source_sha256": source_hashes,
        "script_sha256": py_hash,
        "step30a_dir": str(step30a_dir) if step30a_dir else None,
        "cache_dir": str(cache_dir),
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
    parser.add_argument("--step30a-dir", default=None, help="Optional Step 09a private_predictions directory")
    parser.add_argument("--r-script", default=str(Path(__file__).resolve().parent / "eicu_30b_rsf_fit.R"), help="R script path")
    parser.add_argument("--rscript", default=None, help="Rscript 可执行文件路径（默认自动读取 eicu_A26_Rscript_path.txt）")
    parser.add_argument("--cores", type=int, default=4, help="RSF 使用 CPU 核数（默认4，单核请传1）")
    args = parser.parse_args()

    root = Path(args.data_dir).expanduser().resolve()

    def resolve_path(val):
        p = Path(val).expanduser()
        return p.resolve() if (p.is_absolute() or p.exists()) else (root / p).resolve()

    clean_dir = resolve_path(args.clean_dir)
    step30a_dir = None
    if args.step30a_dir:
        cand = resolve_path(args.step30a_dir)
        step30a_dir = (cand / "private_predictions") if (cand / "private_predictions").is_dir() else cand
    else:
        a30a_base = root / "eicu_A30a_nested_models"
        if a30a_base.is_dir():
            cands = sorted(
                [d for d in a30a_base.glob("*") if d.is_dir() and (d / "private_predictions" / "predictions_within_cv.csv.gz").is_file()],
                key=lambda d: d.name,
            )
            if cands:
                step30a_dir = cands[-1] / "private_predictions"
    r_script_path = resolve_path(args.r_script)
    rscript_bin = resolve_rscript(root, args.rscript)

    print("脚本版本：", VERSION)
    print("实际脚本：", str(Path(__file__).resolve()), flush=True)
    try:
        pub_tables, manifest, directory, archive = run(
            root, clean_dir, step30a_dir, r_script_path, rscript_bin, args.cores
        )
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as error:
        print("本次未完成：", str(error), flush=True)
        return 1

    print("\n=== 第30b步：RSF 嵌套调参、内层重校准与联邦模型公平对照完成（总耗时 {:.1f} 秒） ===".format(
        manifest["total_runtime_seconds"]), flush=True)

    m_df = pub_tables["rsf_metrics_summary.csv"]
    for proto in ("within_cv", "hospital_cv", "validation"):
        print("\n【{} RSF 指标汇总】".format(proto), flush=True)
        for row in m_df.loc[m_df["protocol"].eq(proto)].to_dict("records"):
            print("  {:18s} | Brier {:.6f} | 院等权 {:.6f} | AUROC {:.4f} | CITL {:+.3f} | Slope {}".format(
                row["model"], row["brier_patient"], row["brier_hospital_equal"],
                row["auroc"], row["citl"],
                "{:.3f}".format(row["cal_slope"]) if pd.notna(row["cal_slope"]) else "NA"
            ), flush=True)

    c_df = pub_tables["rsf_paired_comparisons.csv"]
    for proto in ("within_cv", "hospital_cv"):
        print("\n【{} 核心配对检验（正数=目标模型 Brier 更低）】".format(proto), flush=True)
        for row in c_df.loc[c_df["protocol"].eq(proto)].to_dict("records"):
            print("  {:42s} | 患者差 {:+.6f} [{:+.6f}, {:+.6f}]".format(
                row["comparison_label"], row["diff_patient"],
                row["ci95_low_patient"], row["ci95_high_patient"]
            ), flush=True)

    print("\n服务器私密预测目录（未打进ZIP）：")
    print(" ", str(directory / "private_predictions"))
    print("请提供这个聚合结果ZIP：")
    print(" ", str(archive), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
