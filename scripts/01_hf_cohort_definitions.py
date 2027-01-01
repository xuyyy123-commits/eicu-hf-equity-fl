# -*- coding: utf-8 -*-
"""Step 35b (Server Read-Only Audit & Sensitivity): Heart Failure Cohort Definition,
Hospital Coding Coverage, and Primary-HF vs Comorbid-HF Subgroup Evaluation.

Python 3.7+ compatible; depends only on numpy, pandas, scipy, and Python stdlib.
Strict privacy & read-only contract:
1. Never modifies raw eICU files or frozen Step 28b-34a outputs.
2. Never writes or prints any patientunitstayid / uniquepid / patient-level rows.
3. Emits only aggregate summary tables + manifest.json + clean public ZIP under
   <out_dir>/<run_id>/public_summary/.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import rankdata


VERSION = "A35b-hf-definition-sensitivity-v1"
ID = "patientunitstayid"
LANDMARK_MIN = 1440.0
HORIZON_END_MIN = 11520.0  # 24h + 7*24h
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261206

# Exact regex from eICU_01_心衰队列统计.ipynb
NARROW_HF_RE = re.compile(r"(?<![A-Z0-9.])(?:428|I50)(?:\.?[0-9A-Z]+)?(?![A-Z0-9.])", re.IGNORECASE)
# Broad ICD HF: 428 / I50 + rheumatic HF (398.91 / I09.81) + hypertensive heart/CKD with HF (402.*1, 404.*1, 404.*3, I11.0, I13.0, I13.2)
BROAD_HF_ICD_RE = re.compile(
    r"(?<![A-Z0-9.])(?:428|I50|398\.?91|I09\.?81|402\.?[019]1|404\.?[019][13]|I11\.?0|I13\.?0|I13\.?2)(?:\.?[0-9A-Z]+)?(?![A-Z0-9.])",
    re.IGNORECASE,
)
HF_TEXT_RE = re.compile(r"(?:heart\s*failure|\bchf\b|cardiomyopathy\s+with\s+failure|pulmonary\s+edema.*heart|decompensated\s+hf)", re.IGNORECASE)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_table(root, name, required=True):
    root = Path(root)
    for suffix in (".csv.gz", ".csv"):
        candidate = root / (name + suffix)
        if candidate.is_file():
            return candidate
    if required:
        raise FileNotFoundError("Cannot find {}.csv.gz or .csv in {}".format(name, root))
    return None


def discover_run_dir(root, stage_dir_name, expected_rel_file, override=None):
    if override:
        p = Path(override)
        if not (p / expected_rel_file).is_file():
            raise FileNotFoundError("Override run dir missing {}: {}".format(expected_rel_file, p))
        return p
    root = Path(root)
    candidates = []
    stage_dir = root / stage_dir_name
    if stage_dir.is_dir():
        for sub in sorted(stage_dir.iterdir()):
            if sub.is_dir() and (sub / expected_rel_file).is_file():
                candidates.append(sub)
    for sub in sorted(root.iterdir()):
        if sub.is_dir() and (sub / expected_rel_file).is_file():
            candidates.append(sub)
    if not candidates:
        raise FileNotFoundError("Cannot auto-discover run directory containing {} under {}".format(expected_rel_file, root))
    candidates.sort(key=lambda d: d.name)
    return candidates[-1]


def parse_age(series):
    raw = series.astype(str).str.strip()
    cleaned = raw.str.replace(r"^\s*>\s*89\s*$", "90", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def classify_7d_outcome(df):
    exit_time = pd.to_numeric(df["hospitaldischargeoffset"], errors="coerce")
    unit_out = pd.to_numeric(df["unitdischargeoffset"], errors="coerce")
    status = df["hospitaldischargestatus"].astype(str).str.strip().str.lower()
    valid_time = exit_time.notna() & unit_out.notna() & exit_time.ge(unit_out)
    by_day7 = valid_time & exit_time.gt(LANDMARK_MIN) & exit_time.le(HORIZON_END_MIN)
    out = pd.Series("uncertain", index=df.index, dtype="object")
    out.loc[valid_time & exit_time.gt(HORIZON_END_MIN)] = "censored_day7"
    out.loc[by_day7 & status.eq("alive")] = "alive_7d"
    out.loc[by_day7 & status.eq("expired")] = "death_7d"
    return out


def compute_auroc(y_true, y_score):
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(y_score)
    return float((np.sum(ranks[y_true == 1]) - n_pos * (n_pos + 1.0) / 2.0) / float(n_pos * n_neg))


def eval_subgroup_metrics(y, hids, p_prob):
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p_prob, dtype=float)
    sq = (p_arr - y_arr.astype(float)) ** 2
    b_pat = float(np.mean(sq))
    b_hosp = float(pd.Series(sq).groupby(hids).mean().mean())
    auc = compute_auroc(y_arr, p_arr)
    return b_pat, b_hosp, auc


def paired_cluster_bootstrap(y_true, p_a, p_b, hids, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED):
    y = np.asarray(y_true, dtype=int)
    pa = np.asarray(p_a, dtype=float)
    pb = np.asarray(p_b, dtype=float)
    hid_arr = np.asarray(hids)

    sq_a = (pa - y.astype(float)) ** 2
    sq_b = (pb - y.astype(float)) ** 2
    diff_brier_pt = float(np.mean(sq_a) - np.mean(sq_b))
    auc_a = compute_auroc(y, pa)
    auc_b = compute_auroc(y, pb)
    diff_auc_pt = float(auc_a - auc_b) if (auc_a is not None and auc_b is not None) else np.nan

    df_tmp = pd.DataFrame({"hid": hid_arr, "diff_sq": sq_a - sq_b})
    grp = df_tmp.groupby("hid", sort=True)
    h_indices = list(grp.indices.values())
    H = len(h_indices)
    n_h = grp["diff_sq"].size().to_numpy(dtype=float)
    sum_diff_h = grp["diff_sq"].sum().to_numpy(dtype=float)
    mean_diff_h = sum_diff_h / n_h
    diff_brier_hosp_pt = float(np.mean(mean_diff_h))

    if H <= 1:
        return {
            "diff_brier_patient": diff_brier_pt,
            "diff_brier_ci95_low": diff_brier_pt,
            "diff_brier_ci95_high": diff_brier_pt,
            "diff_brier_hosp": diff_brier_hosp_pt,
            "diff_auroc": diff_auc_pt,
            "diff_auroc_ci95_low": np.nan,
            "diff_auroc_ci95_high": np.nan,
        }

    rng = np.random.RandomState(seed)
    draws = rng.randint(0, H, size=(B, H))
    weights = np.zeros((B, H), dtype=float)
    row_idx = np.repeat(np.arange(B), H)
    np.add.at(weights, (row_idx, draws.ravel()), 1.0)
    boot_brier = (weights @ sum_diff_h) / (weights @ n_h)

    boot_auc = []
    for b_row in draws:
        sel = np.concatenate([h_indices[h] for h in b_row])
        aa = compute_auroc(y[sel], pa[sel])
        ab = compute_auroc(y[sel], pb[sel])
        if aa is not None and ab is not None:
            boot_auc.append(aa - ab)

    return {
        "diff_brier_patient": diff_brier_pt,
        "diff_brier_ci95_low": float(np.percentile(boot_brier, 2.5)),
        "diff_brier_ci95_high": float(np.percentile(boot_brier, 97.5)),
        "diff_brier_hosp": diff_brier_hosp_pt,
        "diff_auroc": diff_auc_pt,
        "diff_auroc_ci95_low": float(np.percentile(boot_auc, 2.5)) if len(boot_auc) >= 10 else np.nan,
        "diff_auroc_ci95_high": float(np.percentile(boot_auc, 97.5)) if len(boot_auc) >= 10 else np.nan,
    }


def main():
    parser = argparse.ArgumentParser(description="Step 35b: HF Cohort Definition & Subgroup Sensitivity Audit")
    parser.add_argument("--data-dir", default="./eICU", help="Root eICU directory containing raw tables and prior run dirs")
    parser.add_argument("--out-dir", default=None, help="Output base directory (default: <data-dir>/eicu_A35b_hf_definition_sensitivity)")
    parser.add_argument("--run-29", default=None, help="Optional Step 29 run dir")
    parser.add_argument("--run-30a", default=None, help="Optional Step 30a run dir")
    parser.add_argument("--run-30b", default=None, help="Optional Step 30b run dir")
    parser.add_argument("--run-34a", default=None, help="Optional Step 34a run dir")
    parser.add_argument("--cohort-only", action="store_true", help="Run cohort-definition sparsity audit only (skip downstream prediction subgroup merge)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_base = Path(args.out_dir) if args.out_dir else (data_dir / "eicu_A35b_hf_definition_sensitivity")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_summary = out_base / run_id / "public_summary"
    out_summary.mkdir(parents=True, exist_ok=True)

    patient_path = find_table(data_dir, "patient", required=True)
    diag_path = find_table(data_dir, "diagnosis", required=True)
    split_path = data_dir / "eicu_hf_baseline_split.csv"
    if not split_path.is_file():
        raise FileNotFoundError("Missing frozen split table: {}".format(split_path))

    run29 = run30a = run30b = run34a = None
    if not args.cohort_only:
        try:
            run29 = discover_run_dir(data_dir, "eicu_A29_reference_ladder", "private_predictions/predictions_validation.csv.gz", args.run_29)
            run30a = discover_run_dir(data_dir, "eicu_A30a_nested_models", "private_predictions/predictions_validation.csv.gz", args.run_30a)
            run34a = discover_run_dir(data_dir, "eicu_A34a_final_test_eval", "private_predictions/test_predictions_dev7495_to_test1331.csv.gz", args.run_34a)
            try:
                run30b = discover_run_dir(data_dir, "eicu_A30b_rsf_nested", "private_predictions/rsf_predictions_validation.csv.gz", args.run_30b)
            except FileNotFoundError:
                run30b = None
                print("[INFO] Optional Step 30b RSF run not found; running prediction subgroups without RSF.", flush=True)
        except FileNotFoundError as exc:
            print(f"[INFO] Downstream prediction runs not yet present ({exc}); completing cohort-definition sparsity audit only.", flush=True)

    # 1. Read patient.csv cleanly
    p_header = list(pd.read_csv(patient_path, nrows=0).columns)
    p_cols = [
        ID, "patienthealthsystemstayid", "uniquepid", "hospitalid",
        "age", "unitvisitnumber", "unitdischargeoffset", "hospitaldischargeoffset",
        "hospitaldischargestatus",
    ]
    has_admitdx = "apacheadmissiondx" in p_header
    if has_admitdx:
        p_cols.append("apacheadmissiondx")

    patients = pd.read_csv(
        patient_path,
        usecols=p_cols,
        dtype={"uniquepid": str, "age": str},
    )
    for col in ("unitvisitnumber", "unitdischargeoffset", "hospitaldischargeoffset"):
        patients[col] = pd.to_numeric(patients[col], errors="coerce")
    patients["age_num"] = parse_age(patients["age"])
    patients["outcome_7d"] = classify_7d_outcome(patients)

    base_mask = (
        patients["age_num"].ge(18)
        & patients["unitvisitnumber"].eq(1)
        & patients["unitdischargeoffset"].gt(LANDMARK_MIN)
        & patients["uniquepid"].notna()
        & patients["hospitalid"].notna()
    )
    eligible = patients.loc[base_mask].copy()
    eligible_ids = set(eligible[ID].tolist())
    all_hospitals = pd.Index(sorted(patients["hospitalid"].dropna().astype(int).unique()), name="hospitalid")

    split_df = pd.read_csv(split_path)
    primary_8826_ids = set(split_df[ID].tolist())
    if len(primary_8826_ids) != 8826:
        raise ValueError("Expected 8,826 primary patients in split table, got {}".format(len(primary_8826_ids)))

    # 2. Stream diagnosis.csv cleanly
    d_header = list(pd.read_csv(diag_path, nrows=0).columns)
    d_cols = [ID, "diagnosisoffset", "icd9code"]
    has_dstring = "diagnosisstring" in d_header
    has_priority = "diagnosispriority" in d_header
    if has_dstring:
        d_cols.append("diagnosisstring")
    if has_priority:
        d_cols.append("diagnosispriority")

    # Track sets of eligible stays & per-stay flags for frozen 8,826
    any_diag_0_24 = set()
    any_icd_0_24 = set()
    any_text_0_24 = set()
    narrow_0_24 = set()
    narrow_primary_0_24 = set()
    narrow_anytime = set()
    broad_icd_0_24 = set()
    broad_text_0_24 = set()

    # For frozen 8,826 audit
    p8826_priority = {}  # stay -> set of priorities on narrow 0-24h HF rows
    p8826_icd_type = {}  # stay -> set {'ICD9_428', 'ICD10_I50'}
    p8826_earliest_offset = {}
    top_dstring_counts = {}

    priority_rank = {"primary": 3, "major": 2, "other": 1}

    for chunk in pd.read_csv(diag_path, usecols=d_cols, dtype=str, chunksize=200000):
        chunk[ID] = pd.to_numeric(chunk[ID], errors="coerce")
        chunk = chunk.loc[chunk[ID].isin(eligible_ids)].copy()
        if chunk.empty:
            continue
        chunk[ID] = chunk[ID].astype(int)
        offset = pd.to_numeric(chunk["diagnosisoffset"], errors="coerce")
        in_win = offset.between(0.0, LANDMARK_MIN)

        icd_s = chunk["icd9code"].fillna("")
        dstr_s = chunk["diagnosisstring"].fillna("") if has_dstring else pd.Series("", index=chunk.index)
        prio_s = chunk["diagnosispriority"].fillna("Missing").str.strip() if has_priority else pd.Series("Unavailable", index=chunk.index)

        has_icd_val = icd_s.str.strip().ne("")
        has_txt_val = dstr_s.str.strip().ne("")
        m_narrow = icd_s.str.contains(NARROW_HF_RE, regex=True)
        m_broad_icd = icd_s.str.contains(BROAD_HF_ICD_RE, regex=True)
        m_text = dstr_s.str.contains(HF_TEXT_RE, regex=True) if has_dstring else pd.Series(False, index=chunk.index)

        win_stays = chunk.loc[in_win, ID]
        any_diag_0_24.update(win_stays.tolist())
        any_icd_0_24.update(chunk.loc[in_win & has_icd_val, ID].tolist())
        any_text_0_24.update(chunk.loc[in_win & has_txt_val, ID].tolist())

        narrow_0_24.update(chunk.loc[in_win & m_narrow, ID].tolist())
        if has_priority:
            is_prim = prio_s.str.lower().eq("primary")
            narrow_primary_0_24.update(chunk.loc[in_win & m_narrow & is_prim, ID].tolist())
        narrow_anytime.update(chunk.loc[m_narrow, ID].tolist())
        broad_icd_0_24.update(chunk.loc[in_win & m_broad_icd, ID].tolist())
        broad_text_0_24.update(chunk.loc[in_win & (m_broad_icd | m_text), ID].tolist())

        # Audit details specifically on frozen 8,826
        sub_8826 = chunk.loc[chunk[ID].isin(primary_8826_ids) & m_narrow].copy()
        if not sub_8826.empty:
            sub_8826["_off"] = offset.loc[sub_8826.index]
            sub_8826["_in_win"] = in_win.loc[sub_8826.index]
            sub_8826["_icd"] = icd_s.loc[sub_8826.index]
            sub_8826["_prio"] = prio_s.loc[sub_8826.index]
            if has_dstring:
                sub_8826["_dstr"] = dstr_s.loc[sub_8826.index]

            for _, r in sub_8826.iterrows():
                sid = int(r[ID])
                off_v = float(r["_off"]) if pd.notna(r["_off"]) else np.nan
                if np.isfinite(off_v):
                    if sid not in p8826_earliest_offset or off_v < p8826_earliest_offset[sid]:
                        p8826_earliest_offset[sid] = off_v
                if r["_in_win"]:
                    p8826_priority.setdefault(sid, set()).add(str(r["_prio"]))
                    code_u = str(r["_icd"]).upper()
                    iset = p8826_icd_type.setdefault(sid, set())
                    if re.search(r"(?<![A-Z0-9.])428", code_u):
                        iset.add("ICD9_428")
                    if re.search(r"(?<![A-Z0-9.])I50", code_u):
                        iset.add("ICD10_I50")
                    if has_dstring and r["_dstr"]:
                        ds = str(r["_dstr"]).strip()
                        top_dstring_counts[ds] = top_dstring_counts.get(ds, 0) + 1

    # Helper to apply Step 1 deterministic dedup + summary
    eligible["pick_order"] = eligible[ID].map(lambda s: hashlib.sha256(("eicu-hf-v1-" + str(int(s))).encode()).hexdigest())
    eligible_sorted = eligible.sort_values("pick_order")

    def summarize_cohort(def_key, def_label, stay_set):
        sub_stays = eligible_sorted.loc[eligible_sorted[ID].isin(stay_set)]
        n_stays = int(len(sub_stays))
        dedup = sub_stays.drop_duplicates("uniquepid")
        n_patients = int(len(dedup))
        prim = dedup.loc[dedup["outcome_7d"].ne("uncertain")]
        n_prim = int(len(prim))
        n_unc = int(n_patients - n_prim)
        deaths_7d = int(prim["outcome_7d"].eq("death_7d").sum())
        death_rate = float(deaths_7d / float(n_prim)) if n_prim > 0 else np.nan

        hosp_df = prim.groupby("hospitalid")["outcome_7d"].agg(
            n="size",
            deaths=lambda s: int((s == "death_7d").sum()),
        )
        n_hosp = int(len(hosp_df))
        pct_lt10 = float(hosp_df["deaths"].lt(10).mean() * 100.0) if n_hosp > 0 else np.nan
        pct_zero = float(hosp_df["deaths"].eq(0).mean() * 100.0) if n_hosp > 0 else np.nan
        overlap_8826 = int(len(set(prim[ID].tolist()).intersection(primary_8826_ids)))

        return {
            "definition_key": def_key,
            "definition_label": def_label,
            "eligible_stays_before_dedup": n_stays,
            "unique_patients_after_dedup": n_patients,
            "uncertain_7d_excluded": n_unc,
            "primary_evaluable_patients": n_prim,
            "hospitals_covered": n_hosp,
            "deaths_7d": deaths_7d,
            "death_rate_7d": death_rate,
            "hospitals_lt10_deaths_pct": pct_lt10,
            "hospitals_zero_death_pct": pct_zero,
            "overlap_with_frozen_8826": overlap_8826,
        }

    narrow_comorbid_0_24 = narrow_0_24.difference(narrow_primary_0_24)
    cohort_rows = [
        summarize_cohort("all_adult_first_icu_24h", "All adult first-ICU >24h stays (any/no HF code)", eligible_ids),
        summarize_cohort("broad_icd_or_text_0_24", "Broad HF: 0-24h (428/I50/398.91/402.*1/404.*1,3/I11.0/I13.0,2 OR HF text)", broad_text_0_24),
        summarize_cohort("broad_icd_only_0_24", "Broad HF ICD only: 0-24h (428/I50 + rheumatic/HTN HF ICD)", broad_icd_0_24),
        summarize_cohort("narrow_428_i50_anytime", "Narrow HF ICD (428/I50) at ANY ICU offset (includes >24h)", narrow_anytime),
        summarize_cohort("narrow_428_i50_0_24", "Current Primary Definition: 0-24h Narrow ICD (428/I50)", narrow_0_24),
        summarize_cohort("strict_primary_428_i50_0_24", "Strict Primary HF: 0-24h Narrow ICD + Priority=Primary", narrow_primary_0_24),
        summarize_cohort("comorbid_non_primary_428_i50_0_24", "Comorbid/Non-Primary HF: 0-24h Narrow ICD & Priority!=Primary", narrow_comorbid_0_24),
    ]
    df_cohort_cmp = pd.DataFrame(cohort_rows)
    df_cohort_cmp.to_csv(out_summary / "hf_definition_cohort_comparison.csv", index=False, encoding="utf-8")

    # Sanity check: exact reproduction of 9,009 / 8,826
    narrow_row = df_cohort_cmp[df_cohort_cmp["definition_key"] == "narrow_428_i50_0_24"].iloc[0]
    if int(narrow_row["unique_patients_after_dedup"]) != 9009 or int(narrow_row["overlap_with_frozen_8826"]) != 8826:
        raise ValueError(
            "Reproduction mismatch! Expected 9009 / 8826 overlap, got {} / {}".format(
                narrow_row["unique_patients_after_dedup"], narrow_row["overlap_with_frozen_8826"]
            )
        )

    # 3. Hospital-level coding coverage audit across all eICU hospitals
    eligible["has_diag_0_24"] = eligible[ID].isin(any_diag_0_24)
    eligible["has_icd_0_24"] = eligible[ID].isin(any_icd_0_24)
    eligible["has_text_0_24"] = eligible[ID].isin(any_text_0_24)
    eligible["in_narrow"] = eligible[ID].isin(narrow_0_24)
    eligible["in_primary_hf"] = eligible[ID].isin(narrow_primary_0_24)
    eligible["in_broad_icd"] = eligible[ID].isin(broad_icd_0_24)
    eligible["in_broad_text"] = eligible[ID].isin(broad_text_0_24)
    eligible["in_frozen_8826"] = eligible[ID].isin(primary_8826_ids)

    h_cov = eligible.groupby("hospitalid").agg(
        eligible_stays=("in_narrow", "size"),
        stays_with_diag_0_24=("has_diag_0_24", "sum"),
        stays_with_icd_0_24=("has_icd_0_24", "sum"),
        stays_with_text_0_24=("has_text_0_24", "sum"),
        narrow_hf_stays=("in_narrow", "sum"),
        primary_hf_stays=("in_primary_hf", "sum"),
        broad_icd_stays=("in_broad_icd", "sum"),
        broad_text_stays=("in_broad_text", "sum"),
        frozen_8826_patients=("in_frozen_8826", "sum"),
    ).reindex(all_hospitals, fill_value=0)

    n_total_eicu_hosp = int(len(h_cov))
    cov_summary = [
        ("total_hospitals_in_patient_table", n_total_eicu_hosp, "Total distinct hospitalid in raw patient.csv"),
        ("hospitals_with_eligible_adult_24h_stays", int((h_cov["eligible_stays"] > 0).sum()), "Hospitals with >=1 adult first-ICU >24h stay"),
        ("hospitals_with_any_0_24h_diagnosis_record", int((h_cov["stays_with_diag_0_24"] > 0).sum()), "Hospitals with >=1 diagnosis row in [0, 1440] min"),
        ("hospitals_with_any_0_24h_icd9code", int((h_cov["stays_with_icd_0_24"] > 0).sum()), "Hospitals with non-empty icd9code in [0, 1440] min"),
        ("hospitals_text_only_zero_icd9code_0_24h", int(((h_cov["stays_with_text_0_24"] > 0) & (h_cov["stays_with_icd_0_24"] == 0)).sum()), "Hospitals recording diagnosisstring text only (0 icd9code)"),
        ("hospitals_in_narrow_428_i50_stays", int((h_cov["narrow_hf_stays"] > 0).sum()), "Hospitals meeting 0-24h Narrow ICD (428/I50)"),
        ("hospitals_in_frozen_8826_primary", int((h_cov["frozen_8826_patients"] > 0).sum()), "Hospitals retained in frozen 8,826 primary cohort (expected 196)"),
        ("hospitals_excluded_from_8826_but_broad_text_gt0", int(((h_cov["frozen_8826_patients"] == 0) & (h_cov["broad_text_stays"] > 0)).sum()), "Hospitals missed by 8,826 but matched under Broad ICD+Text"),
        ("hospitals_with_strict_primary_hf_gt0", int((h_cov["primary_hf_stays"] > 0).sum()), "Hospitals with >=1 Primary-priority 428/I50 stay"),
    ]
    pd.DataFrame(cov_summary, columns=["metric", "count", "description"]).to_csv(
        out_summary / "hospital_coding_coverage_audit.csv", index=False, encoding="utf-8"
    )

    # 4. Detailed audit of frozen 8,826 diagnosis records
    p8826_df = eligible.loc[eligible[ID].isin(primary_8826_ids)].set_index(ID)
    n_8826 = len(p8826_df)

    def best_prio(sid):
        pset = p8826_priority.get(int(sid), set())
        best_r, best_name = -1, "Missing_or_No_0_24h_Row"
        for p in pset:
            rk = priority_rank.get(p.lower(), 0)
            if rk > best_r:
                best_r = rk
                best_name = p
        return best_name

    p8826_df["best_priority"] = [best_prio(sid) for sid in p8826_df.index]
    p8826_df["earliest_hf_offset"] = [p8826_earliest_offset.get(int(sid), np.nan) for sid in p8826_df.index]
    p8826_df["icd_family"] = [
        "+".join(sorted(p8826_icd_type.get(int(sid), set()))) or "None"
        for sid in p8826_df.index
    ]

    audit_rows = []
    for pname, cnt in p8826_df["best_priority"].value_counts().items():
        audit_rows.append(("priority_0_24h", str(pname), int(cnt), float(cnt / float(n_8826) * 100.0)))
    for iname, cnt in p8826_df["icd_family"].value_counts().items():
        audit_rows.append(("icd_family_0_24h", str(iname), int(cnt), float(cnt / float(n_8826) * 100.0)))
    n_in0_24 = int(sum(1 for sid in p8826_df.index if len(p8826_priority.get(int(sid), set())) > 0))
    n_pre0 = int((p8826_df["earliest_hf_offset"] < 0.0).sum())
    n_gt24_only = int((p8826_df["earliest_hf_offset"] > LANDMARK_MIN).sum())
    audit_rows.append(("leakage_check_0_24h", "has_0_to_24h_hf_code", n_in0_24, float(n_in0_24 / float(n_8826) * 100.0)))
    audit_rows.append(("leakage_check_0_24h", "also_has_pre_icu_lt0_hf_code", n_pre0, float(n_pre0 / float(n_8826) * 100.0)))
    audit_rows.append(("leakage_check_0_24h", "only_gt_24h_hf_code", n_gt24_only, float(n_gt24_only / float(n_8826) * 100.0)))
    if has_admitdx:
        adx = p8826_df["apacheadmissiondx"].fillna("")
        adx_hf = int(adx.str.contains(r"(?:CHF|heart\s*failure|congestive)", case=False, regex=True).sum())
        audit_rows.append(("apacheadmissiondx", "matches_chf_or_hf", adx_hf, float(adx_hf / float(n_8826) * 100.0)))
    for ds, cnt in sorted(top_dstring_counts.items(), key=lambda kv: -kv[1])[:12]:
        audit_rows.append(("top_diagnosisstring_rows", ds, int(cnt), np.nan))

    pd.DataFrame(audit_rows, columns=["section", "category", "count", "pct_of_8826"]).to_csv(
        out_summary / "primary_8826_diagnosis_audit.csv", index=False, encoding="utf-8"
    )

    if run29 is None or run30a is None or run34a is None:
        (out_summary / "manifest.json").write_text(
            json.dumps({"mode": "cohort_only", "created_utc": run_id, "n_primary_hf": int(n_8826)}, indent=2),
            encoding="utf-8",
        )
        print(f"[DONE] Cohort-definition audit saved to {out_summary} (run after 01b/09a/09b to add subgroup model tables).", flush=True)
        return

    # 5. Read-only subgroup performance sensitivity across frozen models
    is_primary_map = {int(sid): (best_prio(sid).lower() == "primary") for sid in p8826_df.index}
    if has_admitdx:
        adx_series = p8826_df["apacheadmissiondx"].fillna("").str.contains(r"(?:CHF|heart\s*failure|congestive)", case=False, regex=True)
        is_admit_map = {int(sid): bool(val) for sid, val in adx_series.items()}
    else:
        is_admit_map = {}

    def load_merged(proto):
        if proto == "dev7495_to_test1331":
            return pd.read_csv(run34a / "private_predictions" / "test_predictions_dev7495_to_test1331.csv.gz")
        tag = {"within_cv": "within_cv", "hospital_cv": "hospital_cv", "validation": "validation"}[proto]
        d29 = pd.read_csv(run29 / "private_predictions" / "predictions_{}.csv.gz".format(tag)).sort_values(ID).reset_index(drop=True)
        d30a = pd.read_csv(run30a / "private_predictions" / "predictions_{}.csv.gz".format(tag)).sort_values(ID).reset_index(drop=True)
        if not (d29[ID].to_numpy() == d30a[ID].to_numpy()).all():
            raise ValueError("Prediction ID alignment mismatch in protocol {}".format(proto))
        m = d29[[ID, "hospitalid", "y_death", "L1b_local_C01_fb_raw", "L2b_shared_counts_eb_smooth"]].copy()
        m["M3_cr_spline_fedavg_nested_cal"] = d30a["M3_cr_spline_fedavg_nested_cal"].to_numpy(dtype=float)
        m["M3_cr_spline_central_nested_cal"] = d30a["M3_cr_spline_central_nested_cal"].to_numpy(dtype=float)
        if run30b is not None:
            d30b = pd.read_csv(run30b / "private_predictions" / "rsf_predictions_{}.csv.gz".format(tag)).sort_values(ID).reset_index(drop=True)
            m["rsf_nested_cal"] = d30b["rsf_nested_cal"].to_numpy(dtype=float)
        return m

    metric_rows = []
    paired_rows = []

    for proto in ["dev7495_to_test1331", "validation", "within_cv", "hospital_cv"]:
        df_p = load_merged(proto)
        df_p["is_primary_hf"] = df_p[ID].map(lambda s: is_primary_map.get(int(s), False))
        subgroups = [
            ("all_8826_cohort", df_p),
            ("primary_hf_priority", df_p.loc[df_p["is_primary_hf"]].copy()),
            ("comorbid_non_primary_hf", df_p.loc[~df_p["is_primary_hf"]].copy()),
        ]
        if is_admit_map:
            df_p["is_admit_hf"] = df_p[ID].map(lambda s: is_admit_map.get(int(s), False))
            subgroups.append(("apache_admitdx_hf", df_p.loc[df_p["is_admit_hf"]].copy()))

        if proto == "dev7495_to_test1331":
            models = [
                ("L1b_local_C01_fb_raw", "L1b Local"),
                ("L2b_shared_counts_eb_smooth", "L2b EB Counts"),
                ("M3_cr_spline_fedavg_C01_cal", "M3 FedAvg Spline (Cal)"),
                ("M3b_cr_spline_fedavg_R60_budget_cal", "M3b R60 Budget (Cal)"),
                ("M3c_cr_spline_fedavg_q25_R150_cal", "M3c q25 Partial (Cal)"),
                ("M3_cr_spline_central_C01_cal", "M3 Central Spline (Cal)"),
                ("RSF_nested_ns80_cal", "RSF Nested (Cal)"),
            ]
            contrasts = [
                ("total_gain_local_to_fed_spline", "L1b_local_C01_fb_raw", "M3_cr_spline_fedavg_C01_cal"),
                ("step2_gain_eb_to_fed_spline", "L2b_shared_counts_eb_smooth", "M3_cr_spline_fedavg_C01_cal"),
                ("decent_gap_fed_minus_central", "M3_cr_spline_fedavg_C01_cal", "M3_cr_spline_central_C01_cal"),
                ("budget_R60_minus_central", "M3b_cr_spline_fedavg_R60_budget_cal", "M3_cr_spline_central_C01_cal"),
                ("rsf_nested_minus_fed_spline", "RSF_nested_ns80_cal", "M3_cr_spline_fedavg_C01_cal"),
            ]
        else:
            models = [
                ("L1b_local_C01_fb_raw", "L1b Local"),
                ("L2b_shared_counts_eb_smooth", "L2b EB Counts"),
                ("M3_cr_spline_fedavg_nested_cal", "M3 FedAvg Spline (Cal)"),
                ("M3_cr_spline_central_nested_cal", "M3 Central Spline (Cal)"),
                ("rsf_nested_cal", "RSF Nested (Cal)"),
            ]
            contrasts = [
                ("total_gain_local_to_fed_spline", "L1b_local_C01_fb_raw", "M3_cr_spline_fedavg_nested_cal"),
                ("step2_gain_eb_to_fed_spline", "L2b_shared_counts_eb_smooth", "M3_cr_spline_fedavg_nested_cal"),
                ("decent_gap_fed_minus_central", "M3_cr_spline_fedavg_nested_cal", "M3_cr_spline_central_nested_cal"),
                ("rsf_nested_minus_fed_spline", "rsf_nested_cal", "M3_cr_spline_fedavg_nested_cal"),
            ]

        for sg_key, sg_df in subgroups:
            if sg_df.empty:
                continue
            y_sg = sg_df["y_death"].to_numpy(dtype=int)
            h_sg = sg_df["hospitalid"].to_numpy()
            n_sg = int(len(sg_df))
            n_hosp_sg = int(pd.Series(h_sg).nunique())
            d_sg = int(np.sum(y_sg == 1))

            for mcol, mlabel in models:
                if mcol not in sg_df.columns or sg_df[mcol].isna().any():
                    continue
                bp, bh, auc = eval_subgroup_metrics(y_sg, h_sg, sg_df[mcol].to_numpy(dtype=float))
                metric_rows.append({
                    "protocol": proto,
                    "subgroup": sg_key,
                    "patients": n_sg,
                    "hospitals": n_hosp_sg,
                    "deaths": d_sg,
                    "death_rate": float(d_sg / float(n_sg)),
                    "model_col": mcol,
                    "model_label": mlabel,
                    "brier_patient": bp,
                    "brier_hospital_equal": bh,
                    "auroc": auc,
                })

            for ckey, col_a, col_b in contrasts:
                if col_a not in sg_df.columns or col_b not in sg_df.columns or sg_df[col_a].isna().any() or sg_df[col_b].isna().any():
                    continue
                ci_res = paired_cluster_bootstrap(
                    y_sg,
                    sg_df[col_a].to_numpy(dtype=float),
                    sg_df[col_b].to_numpy(dtype=float),
                    h_sg,
                )
                paired_rows.append({
                    "protocol": proto,
                    "subgroup": sg_key,
                    "patients": n_sg,
                    "hospitals": n_hosp_sg,
                    "deaths": d_sg,
                    "contrast": ckey,
                    "model_a": col_a,
                    "model_b": col_b,
                    **ci_res,
                })

    pd.DataFrame(metric_rows).to_csv(out_summary / "hf_priority_subgroup_metrics.csv", index=False, encoding="utf-8")
    pd.DataFrame(paired_rows).to_csv(out_summary / "hf_priority_subgroup_paired_ci.csv", index=False, encoding="utf-8")

    manifest = {
        "version": VERSION,
        "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "private_rows_written": False,
        "source_runs": {
            "run29": str(run29),
            "run30a": str(run30a),
            "run30b": str(run30b),
            "run34a": str(run34a),
        },
        "source_hashes": {
            "patient": file_hash(patient_path),
            "diagnosis": file_hash(diag_path),
            "split": file_hash(split_path),
        },
        "outputs": [p.name for p in sorted(out_summary.glob("*.csv"))],
    }
    manifest_path = out_summary / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    zip_path = out_base / ("eicu_A35b_hf_definition_sensitivity_{}.zip".format(run_id))
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_summary.iterdir()):
            if p.is_file():
                zf.write(p, arcname="public_summary/" + p.name)

    print("=== Step 35b HF Cohort Definition & Subgroup Sensitivity Completed ===")
    print("Public summary dir:", out_summary)
    print("Download ZIP (strictly aggregate, zero patient IDs):", zip_path)


if __name__ == "__main__":
    main()
