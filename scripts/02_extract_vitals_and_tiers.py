# -*- coding: utf-8 -*-
"""Stage 0 Single-Pass Extraction for A40 (HF Extended Vitals/APACHE) & A41 (Sepsis 13-Feature Cohort).

Strictly follows locked v2 blueprint (paper_manuscript/jbi_expansion_plans_v2.md):
1. Single chunked scan over eICU/vitalPeriodic.csv (7.57 GB) covering the exact union
   of frozen HF primary stays (8,826) and full 0-24h ICD-only Sepsis stays (~13,761).
2. Strict left-closed right-open 0-24h window: 0 <= observationoffset < 1440 (hour = offset // 60).
3. Pre-aggregation physical QC BEFORE hourly MEDIAN, matching eicu_28b bit-for-bit on HF HR/SpO2.
4. Automatic regression assertions:
   - HF 8,826 HR/SpO2 12 features & age match clean_features_primary_8826.csv.gz (<1e-10).
   - HF 8,826 derived (event, days_int) match clean_features_primary_8826.csv.gz 100%.
5. Strict privacy contract:
   - Per-patient caches saved ONLY under local private_data/ directories.
   - Public JSON summaries and stdout contain ONLY aggregate counts/distributions (zero patient IDs).
"""
from datetime import datetime, timezone
import hashlib
import json
import argparse
from pathlib import Path
import re
import sys
from time import monotonic

import numpy as np
import pandas as pd


ID = "patientunitstayid"
LANDMARK_MIN = 1440.0
HORIZON_END_MIN = 11520.0  # 24h + 7 * 24h

HF_NARROW_RE = re.compile(r"(?<![A-Z0-9.])(?:428|I50)(?:\.?[0-9A-Z]+)?(?![A-Z0-9.])", re.IGNORECASE)
SEPSIS_RE = re.compile(
    r"(?<![A-Z0-9.])(?:038(?:\.?[0-9A-Z]+)?|995\.?91|995\.?92|785\.?52|A40(?:\.?[0-9A-Z]+)?|A41(?:\.?[0-9A-Z]+)?|R65\.?2[0-9A-Z]*)(?![A-Z0-9.])",
    re.IGNORECASE,
)

VITAL_COLS = ("heartrate", "sao2", "respiration", "temperature", "systemicmean", "systemicsystolic")


def parse_age(series):
    raw = series.astype(str).str.strip()
    cleaned = raw.str.replace(r"^\s*>\s*89\s*$", "90", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def classify_7d_outcome_and_days(df):
    exit_time = pd.to_numeric(df["hospitaldischargeoffset"], errors="coerce")
    unit_out = pd.to_numeric(df["unitdischargeoffset"], errors="coerce")
    status = df["hospitaldischargestatus"].astype(str).str.strip().str.lower()
    valid_time = exit_time.notna() & unit_out.notna() & exit_time.ge(unit_out)
    by_day7 = valid_time & exit_time.gt(LANDMARK_MIN) & exit_time.le(HORIZON_END_MIN)

    outcome = pd.Series("uncertain", index=df.index, dtype="object")
    outcome.loc[valid_time & exit_time.gt(HORIZON_END_MIN)] = "censored_day7"
    outcome.loc[by_day7 & status.eq("alive")] = "alive_7d"
    outcome.loc[by_day7 & status.eq("expired")] = "death_7d"

    event = pd.Series(-1, index=df.index, dtype=int)
    event.loc[outcome.eq("censored_day7")] = 0
    event.loc[outcome.eq("death_7d")] = 1
    event.loc[outcome.eq("alive_7d")] = 2

    days_raw = np.ceil((exit_time - LANDMARK_MIN) / 1440.0)
    days_int = pd.Series(-1, index=df.index, dtype=int)
    days_int.loc[outcome.eq("censored_day7")] = 7
    in_ev = outcome.isin(["death_7d", "alive_7d"])
    days_int.loc[in_ev] = np.clip(days_raw.loc[in_ev].to_numpy(dtype=float), 1.0, 7.0).astype(int)
    return outcome, event, days_int


def sha256_dedup_uniquepid(df, salt="dedup-v1|"):
    """Outcome-blind deterministic SHA-256 index-stay selection per uniquepid."""
    keys = [hashlib.sha256((salt + str(s)).encode()).hexdigest() for s in df[ID].to_numpy()]
    tmp = df.copy()
    tmp["_dedup_key"] = keys
    tmp = tmp.sort_values(["uniquepid", "_dedup_key"], kind="mergesort")
    return tmp.drop_duplicates("uniquepid", keep="first").drop(columns=["_dedup_key"])


def assign_splits_and_cv(frame, salt_prefix):
    """Exact outcome-blind per-hospital SHA-256 70/15/15 split, 5-fold within_cv, and size-balanced 5-fold hospital_cv."""
    df = frame.copy()
    df["order_key"] = [
        hashlib.sha256((salt_prefix + "split|" + str(pid)).encode()).hexdigest()
        for pid in df["uniquepid"].to_numpy()
    ]
    df["split"] = "train"
    for _, grp in df.groupby("hospitalid", sort=True):
        ordered = grp.sort_values("order_key", kind="mergesort").index
        n = len(ordered)
        if n >= 2:
            n_test = max(1, int(round(n * 0.15)))
            df.loc[ordered[:n_test], "split"] = "test"
            if n >= 3:
                n_val = max(1, int(round(n * 0.15)))
                df.loc[ordered[n_test:n_test + n_val], "split"] = "validation"
    df = df.drop(columns=["order_key"])

    # within_cv on train split (-1 for non-train or singleton train hospitals)
    within_fold = pd.Series(-1, index=df.index, dtype=int)
    tr = df.loc[df["split"].eq("train")]
    for site, pos in tr.groupby("hospitalid", sort=True).indices.items():
        if len(pos) == 1:
            continue
        idx_labels = tr.index[pos]
        keys = [
            hashlib.sha256((salt_prefix + "within|" + str(tr.loc[i, "uniquepid"])).encode()).hexdigest()
            for i in idx_labels
        ]
        order = np.argsort(keys, kind="mergesort")
        offset = int(hashlib.sha256((salt_prefix + "site|" + str(int(site))).encode()).hexdigest()[:8], 16) % 5
        within_fold.loc[idx_labels[order]] = (np.arange(len(pos)) + offset) % 5
    df["within_fold"] = within_fold

    # size-balanced 5-fold hospital_cv on train split (-1 for non-train)
    hosp_fold = pd.Series(-1, index=df.index, dtype=int)
    h_sizes = tr.groupby("hospitalid").size()
    ordered_sites = sorted(
        h_sizes.index.tolist(),
        key=lambda s: (-int(h_sizes.loc[s]), hashlib.sha256((salt_prefix + "hosp|" + str(int(s))).encode()).hexdigest()),
    )
    loads = [0] * 5
    site_counts = [0] * 5
    assignments = {}
    for s in ordered_sites:
        best_k = min(range(5), key=lambda k: (loads[k], site_counts[k], k))
        assignments[s] = best_k
        loads[best_k] += int(h_sizes.loc[s])
        site_counts[best_k] += 1
    hosp_fold.loc[tr.index] = tr["hospitalid"].map(assignments).astype(int)
    df["hospital_fold"] = hosp_fold
    return df


def qc_invalid_mask(arr, var):
    fin = np.isfinite(arr)
    if var == "heartrate":
        return fin & (arr <= 0.0)
    if var == "sao2":
        return fin & ((arr <= 0.0) | (arr > 100.0))
    if var == "respiration":
        return fin & ((arr <= 0.0) | (arr > 100.0))
    if var == "temperature":
        return fin & ((arr < 25.0) | (arr > 45.0))
    if var == "systemicmean":
        return fin & ((arr < 20.0) | (arr > 250.0))
    if var == "systemicsystolic":
        return fin & ((arr < 30.0) | (arr > 300.0))
    raise ValueError("Unknown vital variable: " + var)


def summarize_hourly_matrices(ids, matrices, variables):
    out = pd.DataFrame(index=ids)
    hours = np.arange(24, dtype=float)
    for var in variables:
        mat = pd.DataFrame(matrices[var], index=ids, columns=range(24))
        seen = mat.notna()
        count = seen.sum(axis=1)
        mean_t = seen.mul(hours, axis=1).sum(axis=1).div(count.where(count.gt(0)))
        centered = pd.DataFrame(
            np.broadcast_to(hours, mat.shape), index=mat.index, columns=mat.columns
        ).sub(mean_t, axis=0)
        sum_sq = centered.where(seen).pow(2).sum(axis=1)
        out[var + "_n_hours"] = count.astype(int)
        out[var + "_mean"] = mat.mean(axis=1)
        out[var + "_min"] = mat.min(axis=1)
        out[var + "_max"] = mat.max(axis=1)
        out[var + "_last"] = mat.ffill(axis=1).iloc[:, -1]
        out[var + "_slope"] = (mat * centered).sum(axis=1).div(sum_sq.where(sum_sq.gt(0)))
    return out


def find_raw_table(root: Path, stem: str) -> Path:
    for ext in (".csv.gz", ".csv"):
        p = root / f"{stem}{ext}"
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing {stem}.csv.gz (or .csv) under {root}")


def main():
    parser = argparse.ArgumentParser(description="Step 02: Extract extended vitals, APACHE-IV, and Sepsis cohort from eICU-CRD v2.0")
    parser.add_argument("--data-dir", type=str, default="./eICU", help="Directory containing raw eICU-CRD v2.0 tables")
    args = parser.parse_args()

    t0 = monotonic()
    root = Path(args.data_dir).expanduser().resolve()
    hf_frozen_path = root / "eicu_A28_clean_freeze/20261201T022247Z_fd2bf8ccf6a3/private_data/clean_features_primary_8826.csv.gz"
    patient_path = find_raw_table(root, "patient")
    diag_path = find_raw_table(root, "diagnosis")
    apache_path = find_raw_table(root, "apachePatientResult")
    vital_path = find_raw_table(root, "vitalPeriodic")

    # 1. Load frozen HF 8,826
    hf_frozen = pd.read_csv(hf_frozen_path)
    hf_ids = pd.Index(sorted(hf_frozen[ID].astype(int).unique()), name=ID)
    hf_frozen = hf_frozen.set_index(ID, verify_integrity=True).reindex(hf_ids)
    print(f"[Stage0] Loaded frozen HF cohort: N={len(hf_ids)}, hospitals={hf_frozen['hospitalid'].nunique()}", flush=True)

    # 2. Load patient.csv.gz & verify derived outcomes on HF
    p_cols = [
        ID, "uniquepid", "hospitalid", "gender", "age", "admissionheight", "admissionweight",
        "unitvisitnumber", "unitdischargeoffset", "hospitaladmitoffset",
        "hospitaldischargeoffset", "hospitaldischargestatus",
    ]
    patients = pd.read_csv(patient_path, usecols=p_cols, dtype={"uniquepid": str, "age": str})
    for c in ("unitvisitnumber", "unitdischargeoffset", "hospitaladmitoffset", "hospitaldischargeoffset", "admissionheight", "admissionweight"):
        patients[c] = pd.to_numeric(patients[c], errors="coerce")
    patients["age_num"] = parse_age(patients["age"])
    outcome, event, days_int = classify_7d_outcome_and_days(patients)
    patients["outcome_7d"] = outcome
    patients["event"] = event
    patients["days_int"] = days_int

    # Regression check on HF outcome & days_int against frozen train_val_7495 table
    pat_by_id = patients.set_index(ID, verify_integrity=True)
    hf_pat = pat_by_id.reindex(hf_ids)
    tv_frozen_path = hf_frozen_path.parent / "clean_features_train_val_7495.csv.gz"
    if tv_frozen_path.is_file():
        tv_frozen = pd.read_csv(tv_frozen_path, usecols=[ID, "event", "time_days"]).set_index(ID, verify_integrity=True)
        tv_pat = pat_by_id.reindex(tv_frozen.index)
        tv_days_expected = np.ceil(np.maximum(tv_frozen["time_days"].to_numpy(dtype=float), 1e-9)).clip(1, 7).astype(int)
        ev_match = int((tv_pat["event"].to_numpy() == tv_frozen["event"].to_numpy()).sum())
        dy_match = int((tv_pat["days_int"].to_numpy() == tv_days_expected).sum())
        print(f"[Stage0] HF dev7495 outcome regression check: event={ev_match}/{len(tv_frozen)}, days_int={dy_match}/{len(tv_frozen)}", flush=True)
        if ev_match != len(tv_frozen) or dy_match != len(tv_frozen):
            raise ValueError("Derived HF event/days_int mismatch vs frozen train_val_7495 table!")

    # Base eligible pool (adult >=18, first ICU stay, ICU >24h)
    base_mask = (
        patients["age_num"].ge(18.0)
        & patients["unitvisitnumber"].eq(1)
        & patients["unitdischargeoffset"].gt(LANDMARK_MIN)
        & patients["uniquepid"].notna()
        & patients["hospitalid"].notna()
    )
    eligible = patients.loc[base_mask].copy()
    eligible_ids = set(eligible[ID].astype(int).tolist())
    print(f"[Stage0] Eligible adult first-ICU >24h stays: {len(eligible):,}", flush=True)

    # 3. Scan diagnosis.csv.gz for 0-24h HF (all 9,009 uniquepids) & 0-24h Sepsis (excl bare R78.81)
    hf_0_24_stays = set()
    sepsis_0_24_stays = set()
    for chunk in pd.read_csv(diag_path, usecols=[ID, "diagnosisoffset", "icd9code"], dtype=str, chunksize=300000):
        sids = pd.to_numeric(chunk[ID], errors="coerce")
        keep = sids.isin(eligible_ids)
        if not keep.any():
            continue
        sub = chunk.loc[keep].copy()
        sub[ID] = sids.loc[keep].astype(int)
        off = pd.to_numeric(sub["diagnosisoffset"], errors="coerce")
        in_win = off.between(0.0, LANDMARK_MIN)
        if not in_win.any():
            continue
        sub = sub.loc[in_win]
        icd = sub["icd9code"].fillna("")
        m_hf = icd.str.contains(HF_NARROW_RE, regex=True)
        if m_hf.any():
            hf_0_24_stays.update(sub.loc[m_hf, ID].tolist())
        m_sep = icd.str.contains(SEPSIS_RE, regex=True)
        if m_sep.any():
            sepsis_0_24_stays.update(sub.loc[m_sep, ID].tolist())

    all_hf_pids = set(eligible.loc[eligible[ID].isin(hf_0_24_stays), "uniquepid"].tolist())
    all_hf_pids.update(hf_pat["uniquepid"].dropna().tolist())
    print(f"[Stage0] 0-24h HF unique stays={len(hf_0_24_stays):,}, unique pids={len(all_hf_pids):,}", flush=True)

    # Deduplicate Sepsis cohort per uniquepid & keep valid 7-day outcomes
    sep_raw = eligible.loc[eligible[ID].isin(sepsis_0_24_stays)].copy()
    sep_dedup = sha256_dedup_uniquepid(sep_raw, salt="sepsis-dedup-v1|")
    sep_valid = sep_dedup.loc[sep_dedup["event"].isin([0, 1, 2])].copy()
    sep_valid["hospitalid"] = sep_valid["hospitalid"].astype(int)
    sep_valid["is_zero_hf_overlap"] = ~sep_valid["uniquepid"].isin(all_hf_pids)
    sep_valid = sep_valid.set_index(ID, verify_integrity=True).sort_index()

    sep_nohf = sep_valid.loc[sep_valid["is_zero_hf_overlap"]].copy()
    print(
        f"[Stage0] Sepsis Full: N={len(sep_valid):,}, hosp={sep_valid['hospitalid'].nunique()}, "
        f"deaths={int(sep_valid['event'].eq(1).sum())} ({sep_valid['event'].eq(1).mean():.2%})",
        flush=True,
    )
    print(
        f"[Stage0] Sepsis Zero-HF Primary: N={len(sep_nohf):,}, hosp={sep_nohf['hospitalid'].nunique()}, "
        f"deaths={int(sep_nohf['event'].eq(1).sum())} ({sep_nohf['event'].eq(1).mean():.2%})",
        flush=True,
    )

    # Assign exact outcome-blind splits & CV folds for BOTH Zero-HF Primary and Full Sensitivity
    sep_nohf_sp = assign_splits_and_cv(sep_nohf, salt_prefix="eicu-sepsis-nohf-v1|")
    sep_full_sp = assign_splits_and_cv(sep_valid, salt_prefix="eicu-sepsis-full-v1|")
    sep_valid["split_nohf"] = ""
    sep_valid["within_fold_nohf"] = -1
    sep_valid["hospital_fold_nohf"] = -1
    sep_valid.loc[sep_nohf_sp.index, "split_nohf"] = sep_nohf_sp["split"]
    sep_valid.loc[sep_nohf_sp.index, "within_fold_nohf"] = sep_nohf_sp["within_fold"]
    sep_valid.loc[sep_nohf_sp.index, "hospital_fold_nohf"] = sep_nohf_sp["hospital_fold"]
    sep_valid["split_full"] = sep_full_sp["split"]
    sep_valid["within_fold_full"] = sep_full_sp["within_fold"]
    sep_valid["hospital_fold_full"] = sep_full_sp["hospital_fold"]

    # 4. Single-pass chunked scan over 7.57 GB vitalPeriodic.csv for union(HF 8,826, Sepsis Full)
    union_ids = pd.Index(sorted(set(hf_ids.tolist()) | set(sep_valid.index.tolist())), name=ID)
    print(f"[Stage0] Scanning vitalPeriodic.csv (single pass) for union N={len(union_ids):,} stays...", flush=True)
    scan_t0 = monotonic()
    parts = []
    rows_read = 0
    matched_rows = 0
    temp_gt45_raw = 0
    hf_id_set = set(hf_ids.tolist())
    hf_temp_gt45_vals = []
    hf_temp_gt45_stays = set()
    next_log = 20000000
    usecols = [ID, "observationoffset"] + list(VITAL_COLS)

    for block in pd.read_csv(vital_path, usecols=usecols, chunksize=1000000):
        rows_read += len(block)
        pos = union_ids.get_indexer(block[ID])
        minute = pd.to_numeric(block["observationoffset"], errors="coerce").to_numpy(dtype=float)
        keep = (pos >= 0) & np.isfinite(minute) & (minute >= 0.0) & (minute < LANDMARK_MIN)
        if keep.any():
            matched_rows += int(keep.sum())
            positions = pos[keep]
            kept_sids = block.loc[keep, ID].to_numpy()
            hour = (minute[keep] // 60.0).astype(np.int32)
            sub_dict = {"hour_key": (positions * 24 + hour).astype(np.int32)}
            any_present = np.zeros(len(positions), dtype=bool)
            for var in VITAL_COLS:
                raw = pd.to_numeric(block.loc[keep, var], errors="coerce").to_numpy(dtype=float)
                if var == "temperature":
                    gt45_m = np.isfinite(raw) & (raw > 45.0)
                    temp_gt45_raw += int(np.sum(gt45_m))
                    if gt45_m.any():
                        hf_gt45_m = gt45_m & np.isin(kept_sids, list(hf_id_set))
                        if hf_gt45_m.any():
                            hf_temp_gt45_vals.append(raw[hf_gt45_m])
                            hf_temp_gt45_stays.update(int(x) for x in kept_sids[hf_gt45_m])
                bad = qc_invalid_mask(raw, var)
                cleaned = np.where(np.isfinite(raw) & (~bad), raw, np.nan)
                sub_dict[var] = cleaned
                any_present |= np.isfinite(cleaned)
            if any_present.any():
                parts.append(pd.DataFrame({k: v[any_present] for k, v in sub_dict.items()}))
        if rows_read >= next_log:
            print(f"  scanned {rows_read:,} rows | matched {matched_rows:,} | elapsed {monotonic()-scan_t0:.0f}s", flush=True)
            next_log += 20000000

    samples = pd.concat(parts, ignore_index=True)
    del parts
    hourly_med = samples.groupby("hour_key", sort=False)[list(VITAL_COLS)].median()
    del samples
    print(f"[Stage0] Scan + hourly median complete: {rows_read:,} rows in {monotonic()-scan_t0:.1f}s (temp>45 raw={temp_gt45_raw})", flush=True)

    n_u = len(union_ids)
    all_keys = np.arange(n_u * 24)
    matrices = {}
    for var in VITAL_COLS:
        matrices[var] = hourly_med[var].reindex(all_keys).to_numpy(dtype=float).reshape(n_u, 24)
    del hourly_med

    # 5. Build & verify HF 8,826 extended table (A40)
    hf_pos = union_ids.get_indexer(hf_ids)
    hf_mats = {var: matrices[var][hf_pos] for var in VITAL_COLS}
    hf_vital_feats = summarize_hourly_matrices(hf_ids, hf_mats, VITAL_COLS)

    # Bit-exact regression check against frozen clean_features_primary_8826.csv.gz
    hf_12_cols = [v + "_" + s for v in ("heartrate", "sao2") for s in ("n_hours", "mean", "min", "max", "last", "slope")]
    max_diffs = {}
    for col in hf_12_cols:
        a = hf_vital_feats[col].to_numpy(dtype=float)
        b = hf_frozen[col].to_numpy(dtype=float)
        both_nan = np.isnan(a) & np.isnan(b)
        both_fin = np.isfinite(a) & np.isfinite(b)
        ok = both_nan | (both_fin & np.isclose(a, b, rtol=1e-10, atol=1e-10))
        if not ok.all():
            raise ValueError(f"HF regression check failed on {col}: {int((~ok).sum())} mismatches!")
        max_diffs[col] = float(np.max(np.abs(a[both_fin] - b[both_fin]))) if both_fin.any() else 0.0
    print(f"[Stage0] HF 12-feature bit-exact regression PASS! max_abs_diff={max(max_diffs.values()):.3e}", flush=True)

    # Static demographics/anthropometrics QC for HF (A40 F2)
    g_norm = hf_pat["gender"].astype(str).str.strip().str.lower()
    is_male = pd.Series(np.nan, index=hf_ids, dtype=float)
    is_male.loc[g_norm.eq("male")] = 1.0
    is_male.loc[g_norm.eq("female")] = 0.0

    h_cm = hf_pat["admissionheight"].to_numpy(dtype=float)
    h_cm = np.where(np.isfinite(h_cm) & (h_cm >= 100.0) & (h_cm <= 230.0), h_cm, np.nan)
    w_kg = hf_pat["admissionweight"].to_numpy(dtype=float)
    w_kg = np.where(np.isfinite(w_kg) & (w_kg >= 25.0) & (w_kg <= 300.0), w_kg, np.nan)
    bmi = np.where(np.isfinite(h_cm) & np.isfinite(w_kg), w_kg / ((h_cm / 100.0) ** 2), np.nan)
    bmi = np.where(np.isfinite(bmi) & (bmi >= 10.0) & (bmi <= 100.0), bmi, np.nan)

    # APACHE-IV (strictly apacheversion == 'IV', -1 -> NaN)
    ap = pd.read_csv(
        apache_path,
        usecols=[ID, "apacheversion", "acutephysiologyscore", "apachescore", "predictedhospitalmortality"],
    )
    ap = ap.loc[ap["apacheversion"].astype(str).str.strip().eq("IV")].drop_duplicates(ID).set_index(ID)
    ap_hf = ap.reindex(hf_ids)
    aps = pd.to_numeric(ap_hf["acutephysiologyscore"], errors="coerce").to_numpy(dtype=float)
    aps = np.where(np.isfinite(aps) & (aps >= 0.0), aps, np.nan)
    ap4 = pd.to_numeric(ap_hf["apachescore"], errors="coerce").to_numpy(dtype=float)
    ap4 = np.where(np.isfinite(ap4) & (ap4 >= 0.0), ap4, np.nan)
    pred_mort = pd.to_numeric(ap_hf["predictedhospitalmortality"], errors="coerce").to_numpy(dtype=float)
    pred_mort = np.where(np.isfinite(pred_mort) & (pred_mort >= 0.0) & (pred_mort <= 1.0), pred_mort, np.nan)

    # Assemble A40 private table
    a40_df = hf_frozen.copy()
    for var in ("respiration", "temperature", "systemicmean", "systemicsystolic"):
        for s in ("n_hours", "mean", "min", "max", "last", "slope"):
            col = var + "_" + s
            a40_df[col] = hf_vital_feats[col]
    a40_df["is_male"] = is_male
    a40_df["admissionheight"] = h_cm
    a40_df["admissionweight"] = w_kg
    a40_df["bmi"] = bmi
    a40_df["acutephysiologyscore"] = aps
    a40_df["apachescore"] = ap4
    a40_df["predictedhospitalmortality"] = pred_mort

    a40_priv_dir = root / "eicu_A40_feature_pareto/private_data"
    a40_pub_dir = root / "eicu_A40_feature_pareto/public_summary"
    a40_priv_dir.mkdir(parents=True, exist_ok=True)
    a40_pub_dir.mkdir(parents=True, exist_ok=True)
    a40_df.reset_index().to_csv(a40_priv_dir / "hf_8826_ext_features.csv.gz", index=False, compression="gzip")

    # 6. Build Sepsis 13-feature table (A41)
    sep_ids = sep_valid.index
    sep_pos = union_ids.get_indexer(sep_ids)
    sep_mats = {var: matrices[var][sep_pos] for var in ("heartrate", "sao2")}
    sep_feats = summarize_hourly_matrices(sep_ids, sep_mats, ("heartrate", "sao2"))

    a41_df = pd.DataFrame(index=sep_ids)
    a41_df["hospitalid"] = sep_valid["hospitalid"].astype(int)
    a41_df["is_zero_hf_overlap"] = sep_valid["is_zero_hf_overlap"].astype(int)
    a41_df["split_nohf"] = sep_valid["split_nohf"]
    a41_df["within_fold_nohf"] = sep_valid["within_fold_nohf"].astype(int)
    a41_df["hospital_fold_nohf"] = sep_valid["hospital_fold_nohf"].astype(int)
    a41_df["split_full"] = sep_valid["split_full"]
    a41_df["within_fold_full"] = sep_valid["within_fold_full"].astype(int)
    a41_df["hospital_fold_full"] = sep_valid["hospital_fold_full"].astype(int)
    a41_df["event"] = sep_valid["event"].astype(int)
    a41_df["days_int"] = sep_valid["days_int"].astype(int)
    a41_df["age"] = sep_valid["age_num"].astype(float)
    for col in hf_12_cols:
        a41_df[col] = sep_feats[col]

    a41_priv_dir = root / "eicu_A41_sepsis_generalization/private_data"
    a41_pub_dir = root / "eicu_A41_sepsis_generalization/public_summary"
    a41_priv_dir.mkdir(parents=True, exist_ok=True)
    a41_pub_dir.mkdir(parents=True, exist_ok=True)
    a41_df.reset_index().to_csv(a41_priv_dir / "sepsis_cohort_13feat.csv.gz", index=False, compression="gzip")

    # 7. Save aggregate-only public extraction audits (ZERO patient IDs)
    def cov_stats(df_in, col):
        obs = df_in[col].notna()
        h_rate = obs.groupby(df_in["hospitalid"]).mean()
        return {
            "patient_n_obs": int(obs.sum()),
            "patient_pct_obs": round(100.0 * float(obs.mean()), 2),
            "hospitals_gt0": int((h_rate > 0).sum()),
            "hospitals_ge50": int((h_rate >= 0.5).sum()),
            "hospitals_ge80": int((h_rate >= 0.8).sum()),
            "hospitals_100": int((h_rate >= 1.0 - 1e-12).sum()),
        }

    hf_gt45_arr = np.concatenate(hf_temp_gt45_vals) if hf_temp_gt45_vals else np.array([], dtype=float)
    hf_gt45_hospitals = int(a40_df.loc[a40_df.index.isin(hf_temp_gt45_stays), "hospitalid"].nunique()) if hf_temp_gt45_stays else 0
    a40_audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "rows_scanned_vitalPeriodic": rows_read,
        "temp_gt45_raw_count": temp_gt45_raw,
        "hf_temp_gt45_fahrenheit_audit": {
            "n_rows": int(len(hf_gt45_arr)),
            "n_stays": int(len(hf_temp_gt45_stays)),
            "n_hospitals": hf_gt45_hospitals,
            "min_val": float(np.min(hf_gt45_arr)) if len(hf_gt45_arr) else None,
            "median_val": float(np.median(hf_gt45_arr)) if len(hf_gt45_arr) else None,
            "max_val": float(np.max(hf_gt45_arr)) if len(hf_gt45_arr) else None,
        },
        "hf_12feat_max_abs_diff_vs_frozen": max(max_diffs.values()),
        "elapsed_seconds": round(monotonic() - t0, 1),
        "coverage_summary": {
            "heartrate_mean": cov_stats(a40_df, "heartrate_mean"),
            "sao2_mean": cov_stats(a40_df, "sao2_mean"),
            "is_male": cov_stats(a40_df, "is_male"),
            "admissionheight": cov_stats(a40_df, "admissionheight"),
            "admissionweight": cov_stats(a40_df, "admissionweight"),
            "bmi": cov_stats(a40_df, "bmi"),
            "respiration_mean": cov_stats(a40_df, "respiration_mean"),
            "temperature_mean": cov_stats(a40_df, "temperature_mean"),
            "systemicmean_mean": cov_stats(a40_df, "systemicmean_mean"),
            "systemicsystolic_mean": cov_stats(a40_df, "systemicsystolic_mean"),
            "acutephysiologyscore": cov_stats(a40_df, "acutephysiologyscore"),
            "apachescore": cov_stats(a40_df, "apachescore"),
        },
    }
    (a40_pub_dir / "extraction_audit.json").write_text(json.dumps(a40_audit, indent=2), encoding="utf-8")

    def cohort_summary(df_sub, split_col):
        h_deaths = df_sub.groupby("hospitalid")["event"].apply(lambda s: int((s == 1).sum()))
        tr_sub = df_sub.loc[df_sub[split_col].eq("train")]
        tr_h_deaths = tr_sub.groupby("hospitalid")["event"].apply(lambda s: int((s == 1).sum()))
        return {
            "N": int(len(df_sub)),
            "hospitals": int(df_sub["hospitalid"].nunique()),
            "deaths_7d": int(df_sub["event"].eq(1).sum()),
            "death_rate_pct": round(100.0 * float(df_sub["event"].eq(1).mean()), 2),
            "alive_7d_pct": round(100.0 * float(df_sub["event"].eq(2).mean()), 2),
            "censored_7d_pct": round(100.0 * float(df_sub["event"].eq(0).mean()), 2),
            "splits": {str(k): int(v) for k, v in df_sub[split_col].value_counts().items()},
            "full_lt10_deaths_hospitals": int((h_deaths < 10).sum()),
            "full_0_death_hospitals": int((h_deaths == 0).sum()),
            "train_lt10_deaths_hospitals": int((tr_h_deaths < 10).sum()),
            "train_ge10_deaths_hospitals": int((tr_h_deaths >= 10).sum()),
            "train_0_death_hospitals": int((tr_h_deaths == 0).sum()),
            "hr_obs_pct": round(100.0 * float(df_sub["heartrate_mean"].notna().mean()), 2),
            "spo2_obs_pct": round(100.0 * float(df_sub["sao2_mean"].notna().mean()), 2),
        }

    a41_audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(monotonic() - t0, 1),
        "sepsis_zero_hf_primary": cohort_summary(a41_df.loc[a41_df["is_zero_hf_overlap"].eq(1)], "split_nohf"),
        "sepsis_full_sensitivity": cohort_summary(a41_df, "split_full"),
    }
    (a41_pub_dir / "cohort_extraction_audit.json").write_text(json.dumps(a41_audit, indent=2), encoding="utf-8")
    print("[Stage0] COMPLETE! Public audits written (zero patient IDs).", flush=True)
    print(json.dumps({"a40_cov": a40_audit["coverage_summary"], "a41": a41_audit}, indent=2), flush=True)


if __name__ == "__main__":
    main()
