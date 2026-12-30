# -*- coding: utf-8 -*-
"""A42: Real-World Drift-Gated 1-Scalar CITL Repair vs. Blind Updates & Personalization.

Compares on BOTH:
  - Positive real-drift cohort: eICU Sepsis Zero-HF-Overlap (193 sites, N=12,272; I^2 ~ 34.4-34.9%)
  - Negative noise-dominated control: eICU Heart Failure (196 sites, N=8,826; I^2 ~ 0.0%)

Two strictly out-of-sample, zero-leakage protocols per disease:
  1) within_cv -> validation: audit residuals & fit 1-scalar CITL strictly on within_cv OOF,
     fit Local-FT / Ditto strictly on train split, evaluate on unseen validation.
  2) dev (within_cv + validation) -> locked_test: audit residuals & fit 1-scalar CITL strictly
     on pooled dev OOF/val predictions, fit Local-FT / Ditto on full dev, evaluate on unseen test.

Arms evaluated (all paired vs Frozen_Global with B=2,000 hospital-clustered bootstrap):
  - Frozen_Global (0 B extra)
  - Gated_1Scalar_MLE (fires iff Cochran Q_p < 0.05 & V_h >= V_min & |z_h| > z_thr; 10 B/flagged site)
  - Gated_1Scalar_EB  (DerSimonian-Laird EB-shrunk 1-scalar CITL on flagged sites; 10 B/flagged site)
  - AllElig_1Scalar_EB (EB-shrunk 1-scalar CITL on all V_h >= V_min sites iff Q_p < 0.05)
  - Blind_AllSite_1Scalar_MLE (ungated MLE intercept on every site)
  - Blind_Local_FT_E5 / E10 and Blind_Ditto_lam{0.1, 1.0, 10.0} (full 52-DOF local weight adaptation)

Strictly privacy-clean: ONLY aggregate metrics & counts exported to public_summary/.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / 'common'))
from jbhi_common import (  # noqa: E402
    C_FIXED,
    ID,
    apply_platt,
    assert_json_privacy_clean,
    assert_privacy_clean,
    eval_metrics_row,
    fast_softmax,
    fit_platt,
    make_inner_3folds,
    paired_hosp_bootstrap,
    predict_cr_risk,
    prepare_cr_bundle,
    write_checksums,
)


def fit_fedavg_for_personalization(bundle: Dict, rounds: int = 150, E: int = 5, lr: float = 0.20) -> np.ndarray:
    w = bundle["start"].copy()
    pen = bundle["penalty"]
    buckets = bundle["buckets"]
    p_dim = w.shape[0]
    for _ in range(rounds):
        upd = np.zeros_like(w)
        for x_b, x_b_t, y_b, mask_b, inv_n_b, agg_w_b, _, _, bh in buckets:
            w_exp = np.broadcast_to(w, (bh, p_dim, 3))
            loc = w_exp.copy()
            for _ in range(E):
                logits = np.matmul(x_b, loc)
                shifted = logits - np.max(logits, axis=2, keepdims=True)
                exps = np.exp(shifted)
                probs = exps / np.sum(exps, axis=2, keepdims=True)
                g = np.matmul(x_b_t, (probs - y_b) * mask_b) * inv_n_b
                g[:, 1:, :] += pen * loc[:, 1:, :]
                loc = loc - lr * g
            upd += np.sum(agg_w_b * (loc - w_exp), axis=0)
        w = w + upd
    return w


def local_adapt_client(xc: np.ndarray, yc: np.ndarray, w_global: np.ndarray, pen: float, steps: int, lr: float, ditto_lam: float) -> np.ndarray:
    loc = w_global.copy()
    n_c = float(len(xc))
    for _ in range(steps):
        p = fast_softmax(xc @ loc)
        g = (xc.T @ (p - yc)) / n_c
        g[1:] += pen * loc[1:]
        if ditto_lam > 0.0:
            g = g + ditto_lam * (loc - w_global)
        loc = loc - lr * g
    return loc


def run_local_pfl_arms(fit_df: pd.DataFrame, held_df: pd.DataFrame, p_global_ref: np.ndarray, var_denom_mode: str) -> Tuple[Dict[str, np.ndarray], float]:
    """Fit global M3 FedAvg on fit_df, verify parity against saved predictions, then run Local-FT & Ditto."""
    bundle = prepare_cr_bundle(fit_df, held_df, C_val=C_FIXED, var_denom_mode=var_denom_mode)
    w_glob = fit_fedavg_for_personalization(bundle, rounds=150, E=5, lr=0.20)
    p_glob_raw = predict_cr_risk(bundle["v"], w_glob)

    # Fit exact same inner 3-fold OOF Platt (a, b) on fit_df
    in_f = make_inner_3folds(fit_df, group_by_hospital=False)
    y_fit = fit_df["event"].eq(1).to_numpy(dtype=int)
    oof_raw = np.zeros(len(fit_df), dtype=float)
    for k in range(3):
        tr_i, va_i = np.where(in_f != k)[0], np.where(in_f == k)[0]
        ib = prepare_cr_bundle(fit_df.iloc[tr_i], fit_df.iloc[va_i], C_val=C_FIXED, var_denom_mode=var_denom_mode)
        wk = fit_fedavg_for_personalization(ib, rounds=150, E=5, lr=0.20)
        oof_raw[va_i] = predict_cr_risk(ib["v"], wk)
    a_cal, b_cal = fit_platt(oof_raw, y_fit)
    p_glob_cal = apply_platt(p_glob_raw, a_cal, b_cal)
    parity_diff = float(np.max(np.abs(p_glob_cal - p_global_ref)))

    # Map hospitalid -> (xc, yc)
    by_hid = {hid: rc for hid, rc in zip(bundle["client_hids"], bundle["raw_clients"])}
    hids_held = held_df["hospitalid"].to_numpy(dtype=int)
    x_held = bundle["v"]
    pen = bundle["penalty"]

    arms = [
        ("Blind_Local_FT_E5", 5, 0.10, 0.0),
        ("Blind_Local_FT_E10", 10, 0.10, 0.0),
        ("Blind_Ditto_lam0.1", 10, 0.10, 0.1),
        ("Blind_Ditto_lam1.0", 10, 0.10, 1.0),
        ("Blind_Ditto_lam10.0", 10, 0.10, 10.0),
    ]
    out: Dict[str, np.ndarray] = {}
    for tag, steps, lr_loc, dlam in arms:
        preds_raw = np.empty(len(held_df), dtype=float)
        for hid in np.unique(hids_held):
            m = hids_held == hid
            rc = by_hid.get(int(hid))
            if rc is None:
                w_loc = w_glob
            else:
                w_loc = local_adapt_client(rc[0], rc[1], w_glob, pen, steps, lr_loc, dlam)
            preds_raw[m] = predict_cr_risk(x_held[m], w_loc)
        out[tag] = apply_platt(preds_raw, a_cal, b_cal)
    return out, parity_diff


def fit_site_intercept(y_h: np.ndarray, p_h: np.ndarray, tau2: float = float("inf"), bound: float = 2.0) -> float:
    """Fit 1-scalar CITL intercept shift delta_alpha (MLE if tau2=inf, else EB-ridge shrunk)."""
    if tau2 <= 1e-12:
        return 0.0
    p_c = np.clip(np.asarray(p_h, dtype=float), 1e-6, 1.0 - 1e-6)
    lp = np.log(p_c / (1.0 - p_c))
    y_arr = np.asarray(y_h, dtype=float)
    inv_tau2 = 0.0 if not np.isfinite(tau2) else (1.0 / float(tau2))

    def obj(a_arr):
        a = a_arr[0]
        eta = lp + a
        nll = float(np.sum(np.logaddexp(0.0, eta) - y_arr * eta))
        pen = 0.5 * inv_tau2 * (a * a)
        grad = float(np.sum(expit(eta) - y_arr)) + inv_tau2 * a
        return nll + pen, np.array([grad])

    res = minimize(obj, np.array([0.0]), jac=True, method="L-BFGS-B", bounds=[(-bound, bound)])
    return float(res.x[0])


def audit_and_fit_citl(
    y_aud: np.ndarray,
    h_aud: np.ndarray,
    p_aud: np.ndarray,
    v_min: float = 1.0,
    z_thr: float = 2.0,
) -> Dict:
    """Outcome-blind eligibility V_h >= v_min, Cochran Q / I^2, DerSimonian-Laird tau2_alpha, and site offsets."""
    y_f = np.asarray(y_aud, dtype=float)
    p_f = np.clip(np.asarray(p_aud, dtype=float), 1e-6, 1.0 - 1e-6)
    h_arr = np.asarray(h_aud, dtype=int)

    site_stats = {}
    elig_hids = []
    elig_v = []
    elig_z = []
    elig_theta = []
    elig_w_res = []
    for hid in np.unique(h_arr):
        m = h_arr == hid
        yh, ph = y_f[m], p_f[m]
        nh = len(yh)
        oh = float(np.sum(yh))
        eh = float(np.sum(ph))
        vh = float(np.sum(ph * (1.0 - ph)))
        zh = (oh - eh) / np.sqrt(vh) if vh > 1e-12 else 0.0
        site_stats[int(hid)] = {"n": nh, "O": oh, "E": eh, "V": vh, "z": zh}
        if vh >= v_min:
            elig_hids.append(int(hid))
            elig_v.append(vh)
            elig_z.append(zh)
            # Fixed-effect centered residual check (matches A41 site_drift_audit)
            elig_theta.append(float(np.mean(yh - ph)))
            elig_w_res.append(float(nh * nh) / vh)

    K = len(elig_hids)
    df_q = max(K - 1, 1)
    # Zero-centered Cochran Q (matches ICDCS Algorithm 2 drift_gate.py)
    q_zero = float(np.sum(np.square(elig_z))) if K > 0 else 0.0
    p_zero = float(1.0 - chi2.cdf(q_zero, df_q)) if K >= 2 else 1.0
    i2_zero = max(0.0, (q_zero - df_q) / q_zero) * 100.0 if q_zero > 0 else 0.0

    # Fixed-effect centered Cochran Q (matches A41 site_drift_audit)
    if K >= 2:
        w_res = np.asarray(elig_w_res, dtype=float)
        th_arr = np.asarray(elig_theta, dtype=float)
        mu_fe = float(np.sum(w_res * th_arr) / np.sum(w_res))
        q_fe = float(np.sum(w_res * ((th_arr - mu_fe) ** 2)))
        p_fe = float(1.0 - chi2.cdf(q_fe, df_q))
        i2_fe = max(0.0, (q_fe - df_q) / q_fe) * 100.0 if q_fe > 0 else 0.0
    else:
        q_fe, p_fe, i2_fe = 0.0, 1.0, 0.0

    # DerSimonian-Laird between-site logit-intercept variance tau2_alpha
    v_arr = np.asarray(elig_v, dtype=float)
    denom_dl = float(np.sum(v_arr) - np.sum(v_arr ** 2) / max(float(np.sum(v_arr)), 1e-12)) if K >= 2 else 0.0
    tau2_alpha = max(0.0, (q_zero - float(df_q)) / denom_dl) if denom_dl > 1e-12 else 0.0

    gate_triggered = bool(p_zero < 0.05)
    flagged_hids = [hid for hid in elig_hids if abs(site_stats[hid]["z"]) > z_thr] if gate_triggered else []
    flagged_set = set(flagged_hids)
    elig_set = set(elig_hids)

    # Fit per-site 1-scalar offsets strictly on audit data
    off_mle_all = {}
    off_eb_elig = {}
    for hid in np.unique(h_arr):
        m = h_arr == hid
        off_mle_all[int(hid)] = fit_site_intercept(y_f[m], p_f[m], tau2=float("inf"))
        if int(hid) in elig_set and gate_triggered and tau2_alpha > 0.0:
            off_eb_elig[int(hid)] = fit_site_intercept(y_f[m], p_f[m], tau2=tau2_alpha)
        else:
            off_eb_elig[int(hid)] = 0.0

    return {
        "v_min": float(v_min),
        "z_thr": float(z_thr),
        "n_sites_total": int(len(site_stats)),
        "n_sites_elig": int(K),
        "q_zero": q_zero,
        "p_zero": p_zero,
        "i2_zero_pct": i2_zero,
        "q_fe": q_fe,
        "p_fe": p_fe,
        "i2_fe_pct": i2_fe,
        "tau2_alpha_dl": float(tau2_alpha),
        "gate_triggered": gate_triggered,
        "flagged_hids": flagged_hids,
        "elig_set": elig_set,
        "flagged_set": flagged_set,
        "off_mle_all": off_mle_all,
        "off_eb_elig": off_eb_elig,
    }


def apply_offsets(p_eval: np.ndarray, h_eval: np.ndarray, offsets: Dict[int, float], active_set=None) -> np.ndarray:
    p_c = np.clip(np.asarray(p_eval, dtype=float), 1e-6, 1.0 - 1e-6)
    lp = np.log(p_c / (1.0 - p_c))
    out = p_c.copy()
    h_arr = np.asarray(h_eval, dtype=int)
    for hid in np.unique(h_arr):
        if active_set is not None and int(hid) not in active_set:
            continue
        delta = float(offsets.get(int(hid), 0.0))
        if delta != 0.0:
            m = h_arr == hid
            out[m] = expit(lp[m] + delta)
    return out


def evaluate_cohort_protocol(
    cohort_name: str,
    protocol_name: str,
    y_aud: np.ndarray,
    h_aud: np.ndarray,
    p_aud: np.ndarray,
    y_eval: np.ndarray,
    h_eval: np.ndarray,
    p_eval: np.ndarray,
    fit_df: pd.DataFrame,
    held_df: pd.DataFrame,
    var_denom_mode: str,
    main_rows: List[Dict],
    paired_rows: List[Dict],
    sweep_rows: List[Dict],
    flagged_rows: List[Dict],
) -> float:
    # 1) Primary audit (V_min=1.0, z_thr=2.0)
    aud = audit_and_fit_citl(y_aud, h_aud, p_aud, v_min=1.0, z_thr=2.0)

    # 2) Build prediction arms on unseen eval split
    p_global = np.clip(np.asarray(p_eval, dtype=float), 1e-6, 1.0 - 1e-6)
    p_gated_mle = apply_offsets(p_global, h_eval, aud["off_mle_all"], active_set=aud["flagged_set"])
    p_gated_eb = apply_offsets(p_global, h_eval, aud["off_eb_elig"], active_set=aud["flagged_set"])
    p_all_elig_eb = apply_offsets(p_global, h_eval, aud["off_eb_elig"], active_set=aud["elig_set"])
    p_blind_mle = apply_offsets(p_global, h_eval, aud["off_mle_all"], active_set=None)

    pfl_preds, parity_diff = run_local_pfl_arms(fit_df, held_df, p_global, var_denom_mode=var_denom_mode)

    arm_map = [
        ("Frozen_Global", p_global, 0),
        ("Gated_1Scalar_MLE", p_gated_mle, 10 * len(aud["flagged_hids"])),
        ("Gated_1Scalar_EB", p_gated_eb, 10 * len(aud["flagged_hids"])),
        ("AllElig_1Scalar_EB", p_all_elig_eb, 10 * aud["n_sites_elig"] if aud["gate_triggered"] else 0),
        ("Blind_AllSite_1Scalar_MLE", p_blind_mle, 10 * aud["n_sites_total"]),
    ]
    for tag, arr in pfl_preds.items():
        # Local-FT / Ditto stay local (0 extra bytes after global training) but modify all 52 DOF
        arm_map.append((tag, arr, 0))

    # Flagged-site aggregate summary (NO hospital IDs!)
    flagged_mags_mle = [abs(aud["off_mle_all"][h]) for h in aud["flagged_hids"]]
    flagged_mags_eb = [abs(aud["off_eb_elig"][h]) for h in aud["flagged_hids"]]
    flag_mask_eval = np.isin(h_eval, list(aud["flagged_set"]))
    flagged_rows.append({
        "cohort": cohort_name,
        "protocol": protocol_name,
        "v_min": 1.0,
        "z_thr": 2.0,
        "n_sites_audit_total": aud["n_sites_total"],
        "n_sites_elig": aud["n_sites_elig"],
        "q_zero": aud["q_zero"],
        "p_zero": aud["p_zero"],
        "i2_zero_pct": aud["i2_zero_pct"],
        "q_fe": aud["q_fe"],
        "p_fe": aud["p_fe"],
        "i2_fe_pct": aud["i2_fe_pct"],
        "tau2_alpha_dl": aud["tau2_alpha_dl"],
        "gate_triggered": aud["gate_triggered"],
        "n_sites_flagged": len(aud["flagged_hids"]),
        "repair_bytes_gated": 10 * len(aud["flagged_hids"]),
        "mean_abs_delta_alpha_mle": float(np.mean(flagged_mags_mle)) if flagged_mags_mle else 0.0,
        "mean_abs_delta_alpha_eb": float(np.mean(flagged_mags_eb)) if flagged_mags_eb else 0.0,
        "n_eval_patients_in_flagged": int(np.sum(flag_mask_eval)),
        "n_eval_sites_in_flagged": int(len(np.unique(h_eval[flag_mask_eval]))) if np.any(flag_mask_eval) else 0,
        "parity_max_abs_diff_vs_saved": parity_diff,
    })

    # Evaluate all arms on full network AND flagged-sites-only subset
    scopes = [("all_sites", np.ones(len(y_eval), dtype=bool))]
    if int(np.sum(flag_mask_eval)) >= 20 and len(np.unique(h_eval[flag_mask_eval])) >= 2:
        scopes.append(("flagged_sites_only", flag_mask_eval))

    for scope_name, smask in scopes:
        ys, hs, pg = y_eval[smask], h_eval[smask], p_global[smask]
        for arm_name, parr, rbytes in arm_map:
            ps = parr[smask]
            m = eval_metrics_row(ys, hs, ps)
            main_rows.append({
                "cohort": cohort_name,
                "protocol": protocol_name,
                "scope": scope_name,
                "arm": arm_name,
                "repair_bytes": int(rbytes),
                **m,
            })
            if arm_name != "Frozen_Global":
                pc = paired_hosp_bootstrap(ys, hs, pg, ps, seed=20261242, B=2000)
                paired_rows.append({
                    "cohort": cohort_name,
                    "protocol": protocol_name,
                    "scope": scope_name,
                    "ref": "Frozen_Global",
                    "target": arm_name,
                    "repair_bytes": int(rbytes),
                    **pc,
                })

    # 3) Threshold sensitivity sweep: V_min in {1.0, 2.0, 3.0, 5.0} x z_thr in {1.5, 2.0}
    for v_min in (1.0, 2.0, 3.0, 5.0):
        for z_thr in (1.5, 2.0):
            sa = audit_and_fit_citl(y_aud, h_aud, p_aud, v_min=v_min, z_thr=z_thr)
            for method_tag, off_map, act_set in [
                ("Gated_1Scalar_MLE", sa["off_mle_all"], sa["flagged_set"]),
                ("Gated_1Scalar_EB", sa["off_eb_elig"], sa["flagged_set"]),
                ("AllElig_1Scalar_EB", sa["off_eb_elig"], sa["elig_set"]),
            ]:
                if method_tag == "AllElig_1Scalar_EB" and z_thr != 2.0:
                    continue
                ps_all = apply_offsets(p_global, h_eval, off_map, active_set=act_set)
                rbytes = 10 * (len(sa["flagged_hids"]) if "Gated" in method_tag else (sa["n_sites_elig"] if sa["gate_triggered"] else 0))
                pc_all = paired_hosp_bootstrap(y_eval, h_eval, p_global, ps_all, seed=20261243, B=2000)
                m_all = eval_metrics_row(y_eval, h_eval, ps_all)

                fmask = np.isin(h_eval, list(sa["flagged_set"]))
                if int(np.sum(fmask)) >= 20 and len(np.unique(h_eval[fmask])) >= 2:
                    f_db = float(np.mean((p_global[fmask] - y_eval[fmask]) ** 2 - (ps_all[fmask] - y_eval[fmask]) ** 2))
                    f_oe_before = float(np.sum(y_eval[fmask]) / max(float(np.sum(p_global[fmask])), 1e-12))
                    f_oe_after = float(np.sum(y_eval[fmask]) / max(float(np.sum(ps_all[fmask])), 1e-12))
                else:
                    f_db, f_oe_before, f_oe_after = 0.0, float("nan"), float("nan")

                sweep_rows.append({
                    "cohort": cohort_name,
                    "protocol": protocol_name,
                    "v_min": float(v_min),
                    "z_thr": float(z_thr),
                    "method": method_tag,
                    "n_sites_elig": sa["n_sites_elig"],
                    "i2_zero_pct": sa["i2_zero_pct"],
                    "p_zero": sa["p_zero"],
                    "tau2_alpha_dl": sa["tau2_alpha_dl"],
                    "gate_triggered": sa["gate_triggered"],
                    "n_sites_flagged": len(sa["flagged_hids"]),
                    "repair_bytes": int(rbytes),
                    "brier_patient": m_all["brier_patient"],
                    "brier_hosp_equal": m_all["brier_hosp_equal"],
                    "auroc": m_all["auroc"],
                    "delta_brier_patient": pc_all["delta_brier_patient"],
                    "db_pat_ci_lo": pc_all["db_pat_ci_lo"],
                    "db_pat_ci_hi": pc_all["db_pat_ci_hi"],
                    "db_pat_p": pc_all["db_pat_p"],
                    "delta_brier_hosp": pc_all["delta_brier_hosp"],
                    "db_hosp_p": pc_all["db_hosp_p"],
                    "flagged_subset_delta_brier": f_db,
                    "flagged_oe_before": f_oe_before,
                    "flagged_oe_after": f_oe_after,
                })
    return parity_diff


def main() -> None:
    t0 = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=str, default=".")
    parser.add_argument("--out-dir", type=str, default="./jbhi_experiments/results/A42_drift_gate_real_repair")
    parser.add_argument("--run-30a", type=str, default=None, help="Optional Step 09a (A30a) run dir")
    parser.add_argument("--run-34a", type=str, default=None, help="Optional Step 09b (A34a) run dir")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_root = Path(args.out_dir)
    pub = out_root / "public_summary"
    pub.mkdir(parents=True, exist_ok=True)

    # Import HF cohort loader from icdcs_systems so HF event/days_int match frozen pipeline bit-for-bit
    def _discover_latest(base: Path, rel: str, explicit: str | None) -> Path:
        if explicit:
            p = Path(explicit).expanduser().resolve()
            if (p / rel).is_file():
                return p
            raise FileNotFoundError(f"Explicit run dir missing {rel}: {p}")
        cands = sorted([d for d in base.glob("*") if d.is_dir() and (d / rel).is_file()], key=lambda d: d.name)
        if not cands:
            raise FileNotFoundError(f"No run dir containing {rel} under {base}")
        return cands[-1]

    def _load_hf_primary_standalone(root: Path) -> pd.DataFrame:
        eicu = root / "eICU"
        clean_dir = eicu / "eicu_A28_clean_freeze/20261201T022247Z_fd2bf8ccf6a3/private_data"
        df = pd.read_csv(clean_dir / "clean_features_primary_8826.csv.gz").set_index(ID, verify_integrity=True)
        tv = pd.read_csv(clean_dir / "clean_features_train_val_7495.csv.gz", usecols=[ID, "fold_within", "fold_hospital", "event"]).set_index(ID)
        pat_file = eicu / "patient.csv.gz" if (eicu / "patient.csv.gz").is_file() else (eicu / "patient.csv")
        pat = pd.read_csv(pat_file, usecols=[ID, "hospitaldischargeoffset", "hospitaldischargestatus"]).set_index(ID)
        df["fold_within"] = tv["fold_within"].reindex(df.index).fillna(-1).astype(int)
        df["fold_hospital"] = tv["fold_hospital"].reindex(df.index).fillna(-1).astype(int)
        df["event"] = tv["event"].reindex(df.index)
        all_pat = pat.reindex(df.index)
        all_exit = pd.to_numeric(all_pat["hospitaldischargeoffset"], errors="coerce").to_numpy(dtype=float)
        df["days_int"] = np.ceil((all_exit - 1440.0) / 1440.0).clip(1, 7).astype(int)
        t_mask = df["split"].eq("test")
        tp = pat.reindex(df.index[t_mask])
        exit_t = pd.to_numeric(tp["hospitaldischargeoffset"], errors="coerce").to_numpy(dtype=float)
        st = tp["hospitaldischargestatus"].astype(str).str.strip().str.lower().to_numpy()
        df.loc[t_mask, "event"] = np.where(exit_t > 11520.0, 0, np.where(st == "expired", 1, 2))
        df["event"] = df["event"].astype(int)
        return df.reset_index()

    main_rows: List[Dict] = []
    paired_rows: List[Dict] = []
    sweep_rows: List[Dict] = []
    flagged_rows: List[Dict] = []

    # ------------------------------------------------------------------
    # 1. POSITIVE REAL-DRIFT COHORT: eICU Sepsis Zero-HF-Overlap (N=12,272)
    # ------------------------------------------------------------------
    print("=== A42 Part 1: eICU Sepsis Zero-HF-Overlap (Real Moderate Drift) ===", flush=True)
    sep_dir = data_root / "eICU" / "eicu_A41_sepsis_generalization"
    df_sep_all = pd.read_csv(sep_dir / "private_data" / "sepsis_cohort_13feat.csv.gz")
    df_sep = df_sep_all.loc[df_sep_all["is_zero_hf_overlap"].eq(1)].copy().reset_index(drop=True)
    p_sep_wcv = pd.read_csv(sep_dir / "private_predictions" / "preds_sepsis_zero_hf_primary_within_cv.csv.gz")
    p_sep_val = pd.read_csv(sep_dir / "private_predictions" / "preds_sepsis_zero_hf_primary_validation.csv.gz")
    p_sep_tst = pd.read_csv(sep_dir / "private_predictions" / "preds_sepsis_zero_hf_primary_locked_test.csv.gz")

    sep_tr = df_sep.loc[df_sep["split_nohf"].eq("train")].copy().reset_index(drop=True)
    sep_va = df_sep.loc[df_sep["split_nohf"].eq("validation")].copy().reset_index(drop=True)
    sep_dv = df_sep.loc[df_sep["split_nohf"].isin(["train", "validation"])].copy().reset_index(drop=True)
    sep_te = df_sep.loc[df_sep["split_nohf"].eq("test")].copy().reset_index(drop=True)

    # Align order strictly with saved predictions
    p_sep_val = p_sep_val.set_index(ID).reindex(sep_va[ID]).reset_index()
    p_sep_tst = p_sep_tst.set_index(ID).reindex(sep_te[ID]).reset_index()

    diff_s1 = evaluate_cohort_protocol(
        cohort_name="sepsis_zero_hf_primary",
        protocol_name="within_cv_to_validation",
        y_aud=p_sep_wcv["event"].eq(1).to_numpy(int),
        h_aud=p_sep_wcv["hospitalid"].to_numpy(int),
        p_aud=p_sep_wcv["M3_fedavg_R150_cal"].to_numpy(float),
        y_eval=p_sep_val["event"].eq(1).to_numpy(int),
        h_eval=p_sep_val["hospitalid"].to_numpy(int),
        p_eval=p_sep_val["M3_fedavg_R150_cal"].to_numpy(float),
        fit_df=sep_tr,
        held_df=sep_va,
        var_denom_mode="count",
        main_rows=main_rows,
        paired_rows=paired_rows,
        sweep_rows=sweep_rows,
        flagged_rows=flagged_rows,
    )
    print(f"  [Sepsis within_cv->val] done | parity_diff={diff_s1:.2e}", flush=True)

    # Dev (within_cv + validation) -> untouched locked_test
    y_sep_dev_aud = np.concatenate([p_sep_wcv["event"].eq(1).to_numpy(int), p_sep_val["event"].eq(1).to_numpy(int)])
    h_sep_dev_aud = np.concatenate([p_sep_wcv["hospitalid"].to_numpy(int), p_sep_val["hospitalid"].to_numpy(int)])
    p_sep_dev_aud = np.concatenate([p_sep_wcv["M3_fedavg_R150_cal"].to_numpy(float), p_sep_val["M3_fedavg_R150_cal"].to_numpy(float)])

    diff_s2 = evaluate_cohort_protocol(
        cohort_name="sepsis_zero_hf_primary",
        protocol_name="dev_to_locked_test",
        y_aud=y_sep_dev_aud,
        h_aud=h_sep_dev_aud,
        p_aud=p_sep_dev_aud,
        y_eval=p_sep_tst["event"].eq(1).to_numpy(int),
        h_eval=p_sep_tst["hospitalid"].to_numpy(int),
        p_eval=p_sep_tst["M3_fedavg_R150_cal"].to_numpy(float),
        fit_df=sep_dv,
        held_df=sep_te,
        var_denom_mode="count",
        main_rows=main_rows,
        paired_rows=paired_rows,
        sweep_rows=sweep_rows,
        flagged_rows=flagged_rows,
    )
    print(f"  [Sepsis dev->test] done | parity_diff={diff_s2:.2e}", flush=True)

    # ------------------------------------------------------------------
    # 2. NEGATIVE CONTROL COHORT: eICU Heart Failure (N=8,826; I^2 ~ 0%)
    # ------------------------------------------------------------------
    print("=== A42 Part 2: eICU Heart Failure (Negative Noise-Dominated Control) ===", flush=True)
    df_hf_prim = _load_hf_primary_standalone(data_root)
    r30a = _discover_latest(data_root / "eICU/eicu_A30a_nested_models", "private_predictions/predictions_within_cv.csv.gz", args.run_30a)
    r34a = _discover_latest(data_root / "eICU/eicu_A34a_final_test_eval", "private_predictions/test_predictions_dev7495_to_test1331.csv.gz", args.run_34a)
    p_hf_wcv = pd.read_csv(r30a / "private_predictions/predictions_within_cv.csv.gz")
    p_hf_val = pd.read_csv(r30a / "private_predictions/predictions_validation.csv.gz")
    p_hf_tst = pd.read_csv(r34a / "private_predictions/test_predictions_dev7495_to_test1331.csv.gz")

    hf_tr = df_hf_prim.loc[df_hf_prim["split"].eq("train")].copy().reset_index(drop=True)
    hf_va = df_hf_prim.loc[df_hf_prim["split"].eq("validation")].copy().reset_index(drop=True)
    hf_dv = df_hf_prim.loc[df_hf_prim["split"].isin(["train", "validation"])].copy().reset_index(drop=True)
    hf_te = df_hf_prim.loc[df_hf_prim["split"].eq("test")].copy().reset_index(drop=True)

    p_hf_val = p_hf_val.set_index(ID).reindex(hf_va[ID]).reset_index()
    p_hf_tst = p_hf_tst.set_index(ID).reindex(hf_te[ID]).reset_index()

    diff_h1 = evaluate_cohort_protocol(
        cohort_name="hf_primary_control",
        protocol_name="within_cv_to_validation",
        y_aud=p_hf_wcv["y_death"].to_numpy(int),
        h_aud=p_hf_wcv["hospitalid"].to_numpy(int),
        p_aud=p_hf_wcv["M3_cr_spline_fedavg_nested_cal"].to_numpy(float),
        y_eval=p_hf_val["y_death"].to_numpy(int),
        h_eval=p_hf_val["hospitalid"].to_numpy(int),
        p_eval=p_hf_val["M3_cr_spline_fedavg_nested_cal"].to_numpy(float),
        fit_df=hf_tr,
        held_df=hf_va,
        var_denom_mode="total",
        main_rows=main_rows,
        paired_rows=paired_rows,
        sweep_rows=sweep_rows,
        flagged_rows=flagged_rows,
    )
    print(f"  [HF within_cv->val] done | parity_diff={diff_h1:.2e}", flush=True)

    y_hf_dev_aud = np.concatenate([p_hf_wcv["y_death"].to_numpy(int), p_hf_val["y_death"].to_numpy(int)])
    h_hf_dev_aud = np.concatenate([p_hf_wcv["hospitalid"].to_numpy(int), p_hf_val["hospitalid"].to_numpy(int)])
    p_hf_dev_aud = np.concatenate([p_hf_wcv["M3_cr_spline_fedavg_nested_cal"].to_numpy(float), p_hf_val["M3_cr_spline_fedavg_nested_cal"].to_numpy(float)])

    diff_h2 = evaluate_cohort_protocol(
        cohort_name="hf_primary_control",
        protocol_name="dev_to_heldout_test_preqc",
        y_aud=y_hf_dev_aud,
        h_aud=h_hf_dev_aud,
        p_aud=p_hf_dev_aud,
        y_eval=p_hf_tst["y_death"].to_numpy(int),
        h_eval=p_hf_tst["hospitalid"].to_numpy(int),
        p_eval=p_hf_tst["M3_cr_spline_fedavg_C01_cal"].to_numpy(float),
        fit_df=hf_dv,
        held_df=hf_te,
        var_denom_mode="total",
        main_rows=main_rows,
        paired_rows=paired_rows,
        sweep_rows=sweep_rows,
        flagged_rows=flagged_rows,
    )
    print(f"  [HF dev->heldout_test] done | parity_diff={diff_h2:.2e}", flush=True)

    # Save privacy-checked public CSVs
    outputs = {
        "a42_drift_repair_main.csv": pd.DataFrame(main_rows),
        "a42_drift_repair_paired_vs_global.csv": pd.DataFrame(paired_rows),
        "a42_drift_threshold_sweep.csv": pd.DataFrame(sweep_rows),
        "a42_flagged_site_summary.csv": pd.DataFrame(flagged_rows),
    }
    for fname, df_out in outputs.items():
        assert_privacy_clean(df_out, fname)
        df_out.to_csv(pub / fname, index=False)

    manifest = {
        "experiment": "A42_drift_gate_real_repair",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(perf_counter() - t0, 2),
        "bootstrap_B": 2000,
        "parity_max_abs_diff": {
            "sepsis_val": diff_s1,
            "sepsis_test": diff_s2,
            "hf_val": diff_h1,
            "hf_test": diff_h2,
        },
        "privacy_guarantee": "public_summary contains strictly aggregate metrics and counts; zero patient or hospital IDs.",
    }
    assert_json_privacy_clean(manifest, "manifest.json")
    (pub / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_checksums(pub, out_root)

    print("\n=== A42 Flagged Site Summary ===", flush=True)
    print(outputs["a42_flagged_site_summary.csv"].to_string(index=False), flush=True)
    print("\n=== A42 Paired vs Frozen_Global (all_sites & flagged_sites_only) ===", flush=True)
    cols = ["cohort", "protocol", "scope", "target", "repair_bytes", "delta_brier_patient", "db_pat_p", "delta_brier_hosp", "db_hosp_p", "delta_auroc", "dauc_p"]
    print(outputs["a42_drift_repair_paired_vs_global.csv"][cols].to_string(index=False), flush=True)
    print(f"\n[DONE A42] elapsed={perf_counter()-t0:.1f}s -> {pub}", flush=True)


if __name__ == "__main__":
    main()
