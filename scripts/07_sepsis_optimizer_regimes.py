# -*- coding: utf-8 -*-
"""A44: Sepsis Zero-HF-Overlap Same-Architecture 4-Optimizer FL Ablation
(FedAvg vs FedProx vs FedAvgM vs SCAFFOLD-OptionI).

Directly mirrors A39 (HF optimizer ablation) on the independent zero-HF-overlap
eICU Sepsis cohort (N=12,272, 193 hospitals, 1,350 deaths [11.00%], moderate real
site drift I^2 ~ 34.4-34.9%):
1. Identical 78-param (52-DOF compact) 3-knot RCS Cause-Specific model (C = 0.1).
2. 4 federated optimizers: FedAvg, FedProx (nested inner-3-fold mu*), FedAvgM
   (nested inner-3-fold beta*), SCAFFOLD Option I (exact sample-weighted c_global,
   eta_g = 1.0) + Central L-BFGS-B + dev->test SCAFFOLD Option II sensitivity.
3. Scenarios:
   - Standard full participation E5_q100 (R in {1..150}; calibrated at R=150 + R=30,60,75)
   - Extreme iso-compute low-frequency E30_R25 & E75_R10 (lr guard [0.20..0.01])
   - Partial participation q=0.25 (m=48/193) x 5 CRN seeds [101..505]
4. Regression gate asserting FedAvg (E=5, R=150, lr=0.20) matches saved A41
   locked_test predictions (both raw & calibrated) within <1e-12.
5. Strict privacy: ONLY aggregate tables & manifest written to public_summary/.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Dict, List

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / 'common'))
from jbhi_common import (  # noqa: E402
    C_FIXED,
    ID,
    apply_platt,
    assert_json_privacy_clean,
    assert_privacy_clean,
    eval_metrics_row,
    eval_objective,
    fit_platt,
    make_inner_3folds,
    paired_hosp_bootstrap,
    predict_cr_risk,
    prepare_cr_bundle,
    solve_lbfgs,
    write_checksums,
)

LR_GRID = [0.20, 0.10, 0.05, 0.02, 0.01]
FEDPROX_MU_GRID = [0.01, 0.05, 0.10, 0.50, 1.00]
FEDAVGM_BETA_GRID = [0.70, 0.90]
Q100_CKPTS = [1, 2, 5, 10, 15, 25, 30, 40, 60, 75, 80, 100, 125, 150]
Q025_CKPTS = [10, 25, 50, 75, 100, 150]
PARTIAL_SEEDS = [101, 202, 303, 404, 505]

REF_CLIENTS_193 = 193
BYTES_PER_F64 = 8
BYTES_PER_MB = 1_000_000.0
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261244


def build_crn_schedules(n_clients: int, rounds: int, q: float, seed_tag: str):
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


def run_fl_optimizer(
    bundle: Dict,
    optimizer: str,
    local_steps: int,
    rounds: int,
    lr: float,
    mu: float = 0.0,
    beta: float = 0.0,
    scaffold_option: int = 1,
    crn_schedule=None,
    checkpoints=None,
):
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
                    c_new = c_loc_old - c_global[None, :, :] - dw_local / float(local_steps * lr)
                c_clients[cids_u] = c_new

        dw = update_num if chosen is None else (update_num / max(total_n_sel, 1.0))

        if optimizer == "fedavgm":
            v_mom = beta * v_mom + dw
            w = w + v_mom
        else:
            w = w + dw

        if optimizer == "scaffold":
            c_global = np.tensordot(alpha, c_clients, axes=(0, 0))

        if not np.isfinite(w).all() or np.max(np.abs(w)) > 500.0:
            diverged = True
            break

        if r in ckpt_set:
            saved[r] = w.copy()

    return saved, diverged


def run_with_lr_guard(
    bundle: Dict,
    optimizer: str,
    local_steps: int,
    rounds: int,
    mu: float = 0.0,
    beta: float = 0.0,
    scaffold_option: int = 1,
    crn_schedule=None,
    checkpoints=None,
):
    best_loss = float("inf")
    best_lr = None
    best_saved = None
    for lr in LR_GRID:
        saved, diverged = run_fl_optimizer(
            bundle,
            optimizer,
            local_steps,
            rounds,
            lr=lr,
            mu=mu,
            beta=beta,
            scaffold_option=scaffold_option,
            crn_schedule=crn_schedule,
            checkpoints=checkpoints,
        )
        if diverged or rounds not in saved:
            continue
        loss_val, gnorm = eval_objective(bundle, saved[rounds])
        if np.isfinite(loss_val) and loss_val < best_loss:
            best_loss = loss_val
            best_lr = lr
            best_saved = saved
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


def nested_select_and_fit_fold(task):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    proto, fold_id, fit_df, held_df, run_cal_all = task
    t0 = perf_counter()
    outer_b = prepare_cr_bundle(fit_df, held_df, C_val=C_FIXED, var_denom_mode="count")
    w_star = solve_lbfgs(outer_b)
    loss_star, _ = eval_objective(outer_b, w_star)

    inner_f = make_inner_3folds(fit_df, group_by_hospital=(proto == "hospital_cv"), salt="a41")
    inner_bundles = []
    inner_pos = []
    y_fit = fit_df["event"].eq(1).to_numpy(dtype=int)
    for k in range(3):
        tr_idx = np.where(inner_f != k)[0]
        va_idx = np.where(inner_f == k)[0]
        inner_bundles.append(prepare_cr_bundle(fit_df.iloc[tr_idx], fit_df.iloc[va_idx], C_val=C_FIXED, var_denom_mode="count"))
        inner_pos.append(va_idx)

    def inner_oof(optimizer, E, R, mu=0.0, beta=0.0, q=1.0, seed=None):
        oof = np.zeros(len(fit_df), dtype=float)
        for k in range(3):
            ib = inner_bundles[k]
            crn = None if q >= 1.0 else build_crn_schedules(ib["n_clients"], R, q, f"sep|{proto}|f{fold_id}|in{k}|s{seed}")
            saved, _ = run_with_lr_guard(ib, optimizer, E, R, mu=mu, beta=beta, crn_schedule=crn, checkpoints={R})
            oof[inner_pos[k]] = predict_cr_risk(ib["v"], saved[R])
        return oof, float(np.mean((oof - y_fit) ** 2))

    # Inner-OOF Central for cal
    oof_central = np.zeros(len(fit_df), dtype=float)
    for k in range(3):
        ib = inner_bundles[k]
        wc_in = solve_lbfgs(ib)
        oof_central[inner_pos[k]] = predict_cr_risk(ib["v"], wc_in)
    a_cent, b_cent = fit_platt(oof_central, y_fit)

    # Nested selection of mu* (FedProx) and beta* (FedAvgM) at E=5, R=150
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

    p_cent_raw = predict_cr_risk(outer_b["v"], w_star)
    preds_out["central_raw"] = p_cent_raw
    preds_out["central_cal"] = apply_platt(p_cent_raw, a_cent, b_cent)
    record_fidelity("E5_q100", "central", 150, w_star, 0.0)

    # Scenario A: E=5, q=1.00
    opt_specs = [
        ("fedavg", 0.0, 0.0),
        ("fedprox", best_mu, 0.0),
        ("fedavgm", 0.0, best_beta),
        ("scaffold", 0.0, 0.0),
    ]
    for opt_name, mu_v, beta_v in opt_specs:
        saved, lr_u = run_with_lr_guard(
            outer_b, opt_name, local_steps=5, rounds=150, mu=mu_v, beta=beta_v, checkpoints=Q100_CKPTS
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

    # Scenario B: Extreme Iso-Compute Low-Frequency E30_R25 & E75_R10
    for sc_name, E_v, R_v in [("E30_R25", 30, 25), ("E75_R10", 75, 10)]:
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
                outer_b, opt_name, local_steps=E_v, rounds=R_v, mu=mu_v, beta=beta_v, checkpoints={R_v}
            )
            p_raw = predict_cr_risk(outer_b["v"], saved[R_v])
            preds_out[f"{sc_name}_{opt_name}_raw"] = p_raw
            record_fidelity(sc_name, opt_name, R_v, saved[R_v], lr_u, extra_meta=f"mu_iso={b_mu_iso}" if opt_name == "fedprox" else "")
            if run_cal_all:
                oof_iso, _ = inner_oof(opt_name, E_v, R_v, mu=mu_v, beta=beta_v)
                a_i, b_i = fit_platt(oof_iso, y_fit)
                preds_out[f"{sc_name}_{opt_name}_cal"] = apply_platt(p_raw, a_i, b_i)

    # Scenario C: Partial Participation q=0.25 with CRN across 5 seeds [101..505]
    for seed in PARTIAL_SEEDS:
        crn = build_crn_schedules(outer_b["n_clients"], 150, 0.25, f"sep|{proto}|f{fold_id}|q25|s{seed}")
        for opt_name, mu_v, beta_v in opt_specs:
            saved, lr_u = run_with_lr_guard(
                outer_b, opt_name, local_steps=5, rounds=150, mu=mu_v, beta=beta_v, crn_schedule=crn, checkpoints=Q025_CKPTS
            )
            for r_ck in (50, 75, 100, 150):
                p_raw = predict_cr_risk(outer_b["v"], saved[r_ck])
                preds_out[f"q25_s{seed}_{opt_name}_R{r_ck}_raw"] = p_raw
                record_fidelity(f"q25_s{seed}", opt_name, r_ck, saved[r_ck], lr_u)
                if run_cal_all and r_ck in (50, 75, 100, 150) and seed == 101:
                    oof_q, _ = inner_oof(opt_name, 5, r_ck, mu=mu_v, beta=beta_v, q=0.25, seed=seed)
                    a_q, b_q = fit_platt(oof_q, y_fit)
                    preds_out[f"q25_s{seed}_{opt_name}_R{r_ck}_cal"] = apply_platt(p_raw, a_q, b_q)

    # Dev->test SCAFFOLD Option I vs Option II sensitivity
    if proto == "dev_to_locked_test":
        for sc_lbl, E_v, R_v in [("E5_R150", 5, 150), ("E75_R10", 75, 10)]:
            saved_o2, lr_o2 = run_with_lr_guard(
                outer_b, "scaffold", local_steps=E_v, rounds=R_v, scaffold_option=2, checkpoints={R_v}
            )
            preds_out[f"scaf_opt2_{sc_lbl}_raw"] = predict_cr_risk(outer_b["v"], saved_o2[R_v])
            record_fidelity(f"opt2_sens_{sc_lbl}", "scaffold_opt2", R_v, saved_o2[R_v], lr_o2)

    elapsed = perf_counter() - t0
    print(f"  [A44] {proto} fold={fold_id} done in {elapsed:.1f}s (mu*={best_mu}, beta*={best_beta})", flush=True)
    return proto, fold_id, held_ids, preds_out, fid_rows, {"best_mu": best_mu, "best_beta": best_beta}


def comm_mb(optimizer: str, q: float, R: int, n_params: int = 78) -> float:
    mult = 2.0 if optimizer == "scaffold" else 1.0
    k_ref = int(round(REF_CLIENTS_193 * q))
    return round(mult * 2.0 * k_ref * n_params * BYTES_PER_F64 * R / BYTES_PER_MB, 4)


def main() -> None:
    import os
    t0 = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=str, default=".")
    parser.add_argument("--out-dir", type=str, default="./jbhi_experiments/results/A44_sepsis_optimizers")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 4))
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_root = Path(args.out_dir)
    pub = out_root / "public_summary"
    priv = out_root / "private_predictions"
    pub.mkdir(parents=True, exist_ok=True)
    priv.mkdir(parents=True, exist_ok=True)

    sep_dir = data_root / "eICU" / "eicu_A41_sepsis_generalization"
    df_all = pd.read_csv(sep_dir / "private_data" / "sepsis_cohort_13feat.csv.gz")
    df = df_all.loc[df_all["is_zero_hf_overlap"].eq(1)].copy().reset_index(drop=True)

    train_df = df.loc[df["split_nohf"].eq("train")].copy().reset_index(drop=True)
    val_df = df.loc[df["split_nohf"].eq("validation")].copy().reset_index(drop=True)
    dev_df = df.loc[df["split_nohf"].isin(["train", "validation"])].copy().reset_index(drop=True)
    test_df = df.loc[df["split_nohf"].eq("test")].copy().reset_index(drop=True)

    # 0. Regression gate (<1e-12) against saved A41 locked_test FedAvg raw & cal
    b_reg = prepare_cr_bundle(dev_df, test_df, C_val=C_FIXED, var_denom_mode="count")
    saved_reg, div_reg = run_fl_optimizer(b_reg, "fedavg", local_steps=5, rounds=150, lr=0.20, checkpoints={150})
    p_reg_raw = predict_cr_risk(b_reg["v"], saved_reg[150])
    in_reg = make_inner_3folds(dev_df, group_by_hospital=False, salt="a41")
    oof_reg = np.zeros(len(dev_df), dtype=float)
    for k in range(3):
        tr_i, va_i = np.where(in_reg != k)[0], np.where(in_reg == k)[0]
        ib = prepare_cr_bundle(dev_df.iloc[tr_i], dev_df.iloc[va_i], C_val=C_FIXED, var_denom_mode="count")
        sk, _ = run_fl_optimizer(ib, "fedavg", local_steps=5, rounds=150, lr=0.20, checkpoints={150})
        oof_reg[va_i] = predict_cr_risk(ib["v"], sk[150])
    a_reg, b_reg_pl = fit_platt(oof_reg, dev_df["event"].eq(1).to_numpy(dtype=int))
    p_reg_cal = apply_platt(p_reg_raw, a_reg, b_reg_pl)

    a41_test = pd.read_csv(sep_dir / "private_predictions" / "preds_sepsis_zero_hf_primary_locked_test.csv.gz").set_index(ID).reindex(test_df[ID].to_numpy())
    diff_raw = float(np.max(np.abs(p_reg_raw - a41_test["M3_fedavg_R150_raw"].to_numpy(dtype=float))))
    diff_cal = float(np.max(np.abs(p_reg_cal - a41_test["M3_fedavg_R150_cal"].to_numpy(dtype=float))))
    print(f"[A44] Regression gate vs A41 locked_test: raw_diff={diff_raw:.3e}, cal_diff={diff_cal:.3e}", flush=True)
    if div_reg or diff_raw > 1e-12 or diff_cal > 1e-12:
        raise ValueError(f"A44 regression check FAILED: raw_diff={diff_raw}, cal_diff={diff_cal}")

    tasks = []
    for k in range(5):
        tasks.append(("within_cv", k, train_df.loc[train_df["within_fold_nohf"].ne(k)].reset_index(drop=True), train_df.loc[train_df["within_fold_nohf"].eq(k)].reset_index(drop=True), False))
    for k in range(5):
        tasks.append(("hospital_cv", k, train_df.loc[train_df["hospital_fold_nohf"].ne(k)].reset_index(drop=True), train_df.loc[train_df["hospital_fold_nohf"].eq(k)].reset_index(drop=True), False))
    tasks.append(("validation", 0, train_df, val_df, True))
    tasks.append(("dev_to_locked_test", 0, dev_df, test_df, True))

    print(f"[A44] Launching {len(tasks)} outer tasks across {args.workers} workers...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(nested_select_and_fit_fold, tasks):
            results.append(res)

    ref_tables = {
        "within_cv": train_df.loc[train_df["within_fold_nohf"].ge(0), [ID, "hospitalid", "event"]].set_index(ID),
        "hospital_cv": train_df[[ID, "hospitalid", "event"]].set_index(ID),
        "validation": val_df[[ID, "hospitalid", "event"]].set_index(ID),
        "dev_to_locked_test": test_df[[ID, "hospitalid", "event"]].set_index(ID),
    }
    proto_dfs: Dict[str, pd.DataFrame] = {}
    all_fid: List[Dict] = []
    selected_hparams: List[Dict] = []

    for proto, fold_id, held_ids, preds_out, fid_rows, hp in results:
        all_fid.extend(fid_rows)
        selected_hparams.append({"protocol": proto, "fold": fold_id, **hp})
        if proto not in proto_dfs:
            proto_dfs[proto] = ref_tables[proto].copy()
        for col, vals in preds_out.items():
            if col not in proto_dfs[proto].columns:
                proto_dfs[proto][col] = np.nan
            proto_dfs[proto].loc[held_ids, col] = vals

    for proto, dfp in proto_dfs.items():
        dfp.reset_index().to_csv(priv / f"preds_sepsis_a44_{proto}.csv.gz", index=False, compression="gzip")

    fid_df = pd.DataFrame(all_fid)
    assert_privacy_clean(fid_df, "sepsis_optimization_fidelity_by_fold.csv")
    fid_df.to_csv(pub / "sepsis_optimization_fidelity_by_fold.csv", index=False)

    fid_summary = (
        fid_df.groupby(["protocol", "scenario", "optimizer", "round"], as_index=False)
        .agg(
            mean_loss_gap=("loss_gap_vs_central", "mean"),
            mean_grad_norm=("grad_norm", "mean"),
            mean_param_l2=("param_l2_dist_vs_central", "mean"),
            mean_lr=("lr_used", "mean"),
        )
    )
    assert_privacy_clean(fid_summary, "sepsis_optimization_fidelity_summary.csv")
    fid_summary.to_csv(pub / "sepsis_optimization_fidelity_summary.csv", index=False)

    metric_rows: List[Dict] = []
    for proto, dfp in proto_dfs.items():
        y = dfp["event"].eq(1).to_numpy(dtype=int)
        hids = dfp["hospitalid"].to_numpy()
        pred_cols = [c for c in dfp.columns if c not in ("hospitalid", "event")]
        for col in sorted(pred_cols):
            if dfp[col].isna().any():
                continue
            m = eval_metrics_row(y, hids, dfp[col].to_numpy(dtype=float))
            mb78, mb52 = 0.0, 0.0
            if col.startswith("E5_q100_"):
                parts = col.split("_")
                opt_n, r_s = parts[2], int(parts[3][1:])
                mb78, mb52 = comm_mb(opt_n, 1.0, r_s, 78), comm_mb(opt_n, 1.0, r_s, 52)
            elif col.startswith("E30_R25_"):
                opt_n = col.split("_")[2]
                mb78, mb52 = comm_mb(opt_n, 1.0, 25, 78), comm_mb(opt_n, 1.0, 25, 52)
            elif col.startswith("E75_R10_"):
                opt_n = col.split("_")[2]
                mb78, mb52 = comm_mb(opt_n, 1.0, 10, 78), comm_mb(opt_n, 1.0, 10, 52)
            elif col.startswith("q25_s"):
                parts = col.split("_")
                opt_n, r_s = parts[2], int(parts[3][1:])
                mb78, mb52 = comm_mb(opt_n, 0.25, r_s, 78), comm_mb(opt_n, 0.25, r_s, 52)
            elif col.startswith("scaf_opt2_E5_R150"):
                mb78, mb52 = comm_mb("scaffold", 1.0, 150, 78), comm_mb("scaffold", 1.0, 150, 52)
            elif col.startswith("scaf_opt2_E75_R10"):
                mb78, mb52 = comm_mb("scaffold", 1.0, 10, 78), comm_mb("scaffold", 1.0, 10, 52)
            metric_rows.append({
                "protocol": proto,
                "model_spec": col,
                "comm_mb_78param_193ref": mb78,
                "comm_mb_52dof_193ref": mb52,
                **m,
            })

        # 5-seed summary rows for q=0.25
        for opt_n in ("fedavg", "fedprox", "fedavgm", "scaffold"):
            for r_s in (50, 75, 100, 150):
                cols_s = [f"q25_s{s}_{opt_n}_R{r_s}_raw" for s in PARTIAL_SEEDS if f"q25_s{s}_{opt_n}_R{r_s}_raw" in dfp.columns]
                if len(cols_s) == 5:
                    ms = [eval_metrics_row(y, hids, dfp[c].to_numpy(dtype=float)) for c in cols_s]
                    metric_rows.append({
                        "protocol": proto,
                        "model_spec": f"q25_5seed_mean_{opt_n}_R{r_s}_raw",
                        "comm_mb_78param_193ref": comm_mb(opt_n, 0.25, r_s, 78),
                        "comm_mb_52dof_193ref": comm_mb(opt_n, 0.25, r_s, 52),
                        "n_eval": ms[0]["n_eval"],
                        "n_hospitals": ms[0]["n_hospitals"],
                        "n_deaths": ms[0]["n_deaths"],
                        "brier_patient": float(np.mean([x["brier_patient"] for x in ms])),
                        "brier_hosp_equal": float(np.mean([x["brier_hosp_equal"] for x in ms])),
                        "auroc": float(np.mean([x["auroc"] for x in ms])),
                        "citl": float(np.mean([x["citl"] for x in ms])),
                        "cal_slope": float(np.mean([x["cal_slope"] for x in ms])),
                        "o_over_e": float(np.mean([x["o_over_e"] for x in ms])),
                        "brier_5seed_sd": float(np.std([x["brier_patient"] for x in ms], ddof=1)),
                        "auroc_5seed_sd": float(np.std([x["auroc"] for x in ms], ddof=1)),
                    })

    metrics_df = pd.DataFrame(metric_rows)
    assert_privacy_clean(metrics_df, "sepsis_optimizer_metrics_summary.csv")
    metrics_df.to_csv(pub / "sepsis_optimizer_metrics_summary.csv", index=False)

    pair_specs = [
        ("E5_q100_fedavg_R150_cal", "E5_q100_fedprox_R150_cal", "E5_R150_cal_fedprox_vs_fedavg"),
        ("E5_q100_fedavg_R150_cal", "E5_q100_fedavgm_R150_cal", "E5_R150_cal_fedavgm_vs_fedavg"),
        ("E5_q100_fedavg_R150_cal", "E5_q100_scaffold_R150_cal", "E5_R150_cal_scaffold_vs_fedavg"),
        ("central_cal", "E5_q100_fedavg_R150_cal", "E5_R150_cal_fedavg_vs_central"),
        ("central_cal", "E5_q100_fedprox_R150_cal", "E5_R150_cal_fedprox_vs_central"),
        ("central_cal", "E5_q100_fedavgm_R150_cal", "E5_R150_cal_fedavgm_vs_central"),
        ("central_cal", "E5_q100_scaffold_R150_cal", "E5_R150_cal_scaffold_vs_central"),
        ("E5_q100_fedavg_R60_raw", "E5_q100_scaffold_R30_raw", "eqByte_14p45MB_raw_scafR30_vs_fedavgR60"),
        ("E5_q100_fedavg_R60_raw", "E5_q100_fedavgm_R60_raw", "eqByte_14p45MB_raw_fedavgmR60_vs_fedavgR60"),
        ("E5_q100_fedavg_R150_raw", "E5_q100_scaffold_R75_raw", "eqByte_36p13MB_raw_scafR75_vs_fedavgR150"),
        ("E30_R25_fedavg_raw", "E30_R25_fedprox_raw", "E30_R25_raw_fedprox_vs_fedavg"),
        ("E30_R25_fedavg_raw", "E30_R25_fedavgm_raw", "E30_R25_raw_fedavgm_vs_fedavg"),
        ("E30_R25_fedavg_raw", "E30_R25_scaffold_raw", "E30_R25_raw_scaffold_vs_fedavg"),
        ("E75_R10_fedavg_raw", "E75_R10_fedprox_raw", "E75_R10_raw_fedprox_vs_fedavg"),
        ("E75_R10_fedavg_raw", "E75_R10_fedavgm_raw", "E75_R10_raw_fedavgm_vs_fedavg"),
        ("E75_R10_fedavg_raw", "E75_R10_scaffold_raw", "E75_R10_raw_scaffold_vs_fedavg"),
        ("central_raw", "E75_R10_fedavgm_raw", "E75_R10_raw_fedavgm_vs_central"),
        ("central_raw", "E75_R10_scaffold_raw", "E75_R10_raw_scaffold_vs_central"),
        ("q25_s101_fedavg_R100_raw", "q25_s101_scaffold_R50_raw", "q25_eqByte_5p99MB_s101_scafR50_vs_fedavgR100"),
        ("q25_s101_fedavg_R150_raw", "q25_s101_scaffold_R75_raw", "q25_eqByte_8p99MB_s101_scafR75_vs_fedavgR150"),
        ("q25_s101_fedavg_R150_raw", "q25_s101_fedprox_R150_raw", "q25_sameRd_R150_s101_fedprox_vs_fedavg"),
        ("q25_s101_fedavg_R150_raw", "q25_s101_fedavgm_R150_raw", "q25_sameRd_R150_s101_fedavgm_vs_fedavg"),
        ("q25_s101_fedavg_R150_raw", "q25_s101_scaffold_R150_raw", "q25_sameRd_R150_s101_scaffold_vs_fedavg"),
    ]
    pair_rows: List[Dict] = []
    for proto, dfp in proto_dfs.items():
        y = dfp["event"].eq(1).to_numpy(dtype=int)
        hids = dfp["hospitalid"].to_numpy()
        for ref_c, tgt_c, label in pair_specs:
            if ref_c in dfp.columns and tgt_c in dfp.columns and not dfp[ref_c].isna().any() and not dfp[tgt_c].isna().any():
                st_res = paired_hosp_bootstrap(y, hids, dfp[ref_c].to_numpy(dtype=float), dfp[tgt_c].to_numpy(dtype=float), seed=BOOTSTRAP_SEED, B=BOOTSTRAP_B)
                pair_rows.append({"protocol": proto, "comparison": label, "ref": ref_c, "target": tgt_c, **st_res})

    pair_df = pd.DataFrame(pair_rows)
    assert_privacy_clean(pair_df, "sepsis_paired_optimizer_comparisons.csv")
    pair_df.to_csv(pub / "sepsis_paired_optimizer_comparisons.csv", index=False)

    manifest = {
        "experiment": "A44_sepsis_optimizers",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(perf_counter() - t0, 2),
        "cohort": "sepsis_zero_hf_primary (N=12,272, 193 hosps, 1,350 deaths [11.00%])",
        "regression_gate_max_abs_diff_vs_A41": {"raw": diff_raw, "cal": diff_cal},
        "selected_hparams": selected_hparams,
        "bootstrap_B": BOOTSTRAP_B,
        "privacy_guarantee": "public_summary contains strictly aggregate metrics and optimization fidelity; zero patient or hospital IDs.",
    }
    assert_json_privacy_clean(manifest, "manifest.json")
    (pub / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_checksums(pub, out_root)

    print("\n=== A44 Sepsis Key Optimizer Results (hospital_cv & dev_to_locked_test) ===", flush=True)
    key_specs = [
        "central_cal",
        "E5_q100_fedavg_R150_cal",
        "E5_q100_fedprox_R150_cal",
        "E5_q100_fedavgm_R150_cal",
        "E5_q100_scaffold_R150_cal",
        "E75_R10_fedavg_raw",
        "E75_R10_fedavgm_raw",
        "E75_R10_scaffold_raw",
        "q25_5seed_mean_fedavg_R150_raw",
        "q25_5seed_mean_fedavgm_R150_raw",
        "q25_5seed_mean_scaffold_R150_raw",
    ]
    sub = metrics_df[(metrics_df["protocol"].isin(["hospital_cv", "dev_to_locked_test"])) & (metrics_df["model_spec"].isin(key_specs))]
    print(sub[["protocol", "model_spec", "comm_mb_52dof_193ref", "brier_patient", "auroc", "cal_slope"]].to_string(index=False), flush=True)
    print(f"\n[DONE A44] elapsed={perf_counter()-t0:.1f}s -> {pub}", flush=True)


if __name__ == "__main__":
    main()
