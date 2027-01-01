# -*- coding: utf-8 -*-
"""Step 00: Deterministic Primary HF Cohort Builder (N=8,826, K=196) from raw eICU-CRD v2.0.

Reproduces the exact frozen cohort, 0-24 h observation-level QC hourly-median 13 features,
hospital-stratified train/validation/test split, 5-fold within-hospital CV, and 5-fold
unseen-hospital CV directly from raw PhysioNet eICU-CRD v2.0 tables:
  - patient.csv.gz (or .csv)
  - diagnosis.csv.gz (or .csv)
  - vitalPeriodic.csv.gz (or .csv)

Outputs written under <eicu-dir>:
  - eicu_hf_baseline_split.csv
  - eicu_A28_clean_freeze/20261201T022247Z_fd2bf8ccf6a3/private_data/
      clean_features_primary_8826.csv.gz
      clean_features_train_val_7495.csv.gz
      features.txt
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

ID = "patientunitstayid"
LANDMARK = 24 * 60
END = LANDMARK + 7 * 24 * 60
HF_REGEX = r"(?i)(?<![A-Z0-9.])(?:428|I50)(?:\.?[0-9A-Z]+)?(?![A-Z0-9.])"
VARIABLES = ("heartrate", "sao2")
EVENTS = {"censored": 0, "death": 1, "alive_discharge": 2}


def find_table(root: Path, name: str) -> Path:
    for ext in (".csv.gz", ".csv"):
        p = root / f"{name}{ext}"
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing {name}.csv.gz (or .csv) under {root}")


def invalid_obs(values: np.ndarray, var: str) -> np.ndarray:
    bad = np.isfinite(values) & (values <= 0)
    if var == "sao2":
        bad |= np.isfinite(values) & (values > 100)
    return bad


def build_cohort_and_splits(eicu_dir: Path) -> pd.DataFrame:
    hf_stays = set()
    for chunk in pd.read_csv(
        find_table(eicu_dir, "diagnosis"),
        usecols=[ID, "diagnosisoffset", "icd9code"],
        dtype={"icd9code": "string"},
        chunksize=150_000,
    ):
        in_win = pd.to_numeric(chunk["diagnosisoffset"], errors="coerce").between(0, LANDMARK)
        match = chunk["icd9code"].str.contains(HF_REGEX, na=False)
        hf_stays.update(chunk.loc[in_win & match, ID])

    cols = [
        ID, "patienthealthsystemstayid", "uniquepid", "hospitalid",
        "gender", "age", "unitvisitnumber", "unitdischargeoffset",
        "hospitaldischargeoffset", "hospitaldischargestatus",
    ]
    pat = pd.read_csv(find_table(eicu_dir, "patient"), usecols=cols, dtype={"uniquepid": "string", "age": "string"})
    for col in ("unitvisitnumber", "unitdischargeoffset", "hospitaldischargeoffset"):
        pat[col] = pd.to_numeric(pat[col], errors="coerce")
    age = pd.to_numeric(pat["age"].str.strip().str.replace(r"^>\s*89$", "90", regex=True), errors="coerce")

    inc = age.ge(18) & pat["unitvisitnumber"].eq(1) & pat["unitdischargeoffset"].gt(LANDMARK) & pat[ID].isin(hf_stays)
    cohort = pat.loc[inc].dropna(subset=["uniquepid", "hospitalid"]).copy()
    cohort["age_num"] = age.loc[cohort.index]
    cohort["hospitalid"] = cohort["hospitalid"].astype(int)

    # Deterministic per-patient deduplication (outcome-blind)
    cohort["pick_order"] = cohort[ID].map(lambda s: hashlib.sha256(f"eicu-hf-v1-{s}".encode()).hexdigest())
    cohort = cohort.sort_values("pick_order").drop_duplicates("uniquepid").copy()

    # 7-day post-landmark competing-risk outcome
    exit_t = cohort["hospitaldischargeoffset"]
    status = cohort["hospitaldischargestatus"].astype("string").str.strip().str.lower()
    valid_t = exit_t.ge(cohort["unitdischargeoffset"])
    by_day7 = valid_t & exit_t.gt(LANDMARK) & exit_t.le(END)
    cohort["outcome_key"] = "unknown"
    cohort.loc[valid_t & exit_t.gt(END), "outcome_key"] = "censored"
    cohort.loc[by_day7 & status.eq("alive"), "outcome_key"] = "alive_discharge"
    cohort.loc[by_day7 & status.eq("expired"), "outcome_key"] = "death"

    subjects = cohort.loc[cohort["outcome_key"].isin(EVENTS.keys())].copy()
    subjects["event"] = subjects["outcome_key"].map(EVENTS).astype(int)
    subjects["time_days"] = np.where(
        subjects["event"].eq(0), 7.0, (subjects["hospitaldischargeoffset"] - LANDMARK) / 1440.0
    )

    # Deterministic within-hospital train / validation / test split (70/15/15; outcome-blind)
    subjects = subjects.set_index(ID, verify_integrity=True)
    subjects["order_key"] = [
        hashlib.sha256(("split-v1|" + str(pid)).encode()).hexdigest() for pid in subjects["uniquepid"]
    ]
    subjects["split"] = "train"
    for _, grp in subjects.groupby("hospitalid"):
        ordered = grp.sort_values("order_key").index
        n = len(ordered)
        if n >= 2:
            n_test = max(1, round(n * 0.15))
            subjects.loc[ordered[:n_test], "split"] = "test"
            if n >= 3:
                n_val = max(1, round(n * 0.15))
                subjects.loc[ordered[n_test:n_test + n_val], "split"] = "validation"

    # Deterministic 5-fold within-hospital CV & 5-fold unseen-hospital CV on train split
    subjects["fold_within"] = -2
    subjects["fold_hospital"] = -2
    tr = subjects.loc[subjects["split"].eq("train")]

    fw = np.full(len(tr), -1, dtype=int)
    for site, pos in tr.groupby("hospitalid").indices.items():
        if len(pos) == 1:
            continue
        keys = [hashlib.sha256(("cv18-v1|" + str(tr.iloc[p]["uniquepid"])).encode()).hexdigest() for p in pos]
        order = np.argsort(keys, kind="mergesort")
        offset = int(hashlib.sha256(("cv18-site|" + str(site)).encode()).hexdigest()[:8], 16) % 5
        fw[pos[order]] = (np.arange(len(pos)) + offset) % 5
    subjects.loc[tr.index, "fold_within"] = fw

    sizes = tr.groupby("hospitalid").size()
    ordered_sites = sorted(
        sizes.index,
        key=lambda s: (-int(sizes.loc[s]), hashlib.sha256(("hospital25-v1|" + str(s)).encode()).hexdigest()),
    )
    loads = np.zeros(5, dtype=int)
    site_counts = np.zeros(5, dtype=int)
    assign = {}
    for site in ordered_sites:
        k = min(range(5), key=lambda j: (loads[j], site_counts[j], j))
        assign[site] = k
        loads[k] += int(sizes.loc[site])
        site_counts[k] += 1
    subjects.loc[tr.index, "fold_hospital"] = tr["hospitalid"].map(assign).to_numpy(int)
    return subjects


def extract_clean_features(eicu_dir: Path, subjects: pd.DataFrame, chunksize: int = 400_000) -> pd.DataFrame:
    ids = subjects.index
    n = len(ids)
    parts = []
    t0 = monotonic()
    for block in pd.read_csv(
        find_table(eicu_dir, "vitalPeriodic"),
        usecols=[ID, "observationoffset", "heartrate", "sao2"],
        chunksize=chunksize,
    ):
        pos = ids.get_indexer(block[ID])
        minute = pd.to_numeric(block["observationoffset"], errors="coerce").to_numpy(dtype=float)
        keep = (pos >= 0) & np.isfinite(minute) & (minute >= 0) & (minute < LANDMARK)
        if not keep.any():
            continue
        positions = pos[keep]
        hour = (minute[keep] // 60).astype(np.int32)
        vals = {}
        for var in VARIABLES:
            arr = pd.to_numeric(block.loc[keep, var], errors="coerce").to_numpy(dtype=float)
            arr = np.where(np.isfinite(arr) & ~invalid_obs(arr, var), arr, np.nan)
            vals[var] = arr
        present = np.isfinite(vals["heartrate"]) | np.isfinite(vals["sao2"])
        if present.any():
            parts.append(pd.DataFrame({
                "hour_key": (positions[present] * 24 + hour[present]).astype(np.int32),
                "heartrate": vals["heartrate"][present],
                "sao2": vals["sao2"][present],
            }))

    samples = pd.concat(parts, ignore_index=True)
    hourly = samples.groupby("hour_key", sort=False)[list(VARIABLES)].median()
    keys = np.arange(n * 24)
    hours = np.arange(24, dtype=float)

    feats = pd.DataFrame(index=ids)
    feats["age"] = subjects["age_num"]
    for var in VARIABLES:
        mat = pd.DataFrame(hourly[var].reindex(keys).to_numpy(dtype=float).reshape(n, 24), index=ids, columns=range(24))
        seen = mat.notna()
        count = seen.sum(axis=1)
        mean_t = seen.mul(hours, axis=1).sum(axis=1).div(count.where(count.gt(0)))
        centered = pd.DataFrame(np.broadcast_to(hours, mat.shape), index=ids, columns=range(24)).sub(mean_t, axis=0)
        sum_sq = centered.where(seen).pow(2).sum(axis=1)
        feats[f"{var}_n_hours"] = count
        feats[f"{var}_mean"] = mat.mean(axis=1)
        feats[f"{var}_min"] = mat.min(axis=1)
        feats[f"{var}_max"] = mat.max(axis=1)
        feats[f"{var}_last"] = mat.ffill(axis=1).iloc[:, -1]
        feats[f"{var}_slope"] = (mat * centered).sum(axis=1).div(sum_sq.where(sum_sq.gt(0)))
    print(f"[INFO] Extracted 13 clean features for {n:,} stays in {monotonic() - t0:.1f}s")
    return feats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eicu-dir", type=str, default="./eICU", help="Directory containing raw eICU-CRD v2.0 tables")
    parser.add_argument("--chunksize", type=int, default=400_000)
    parser.add_argument("--skip-vitals", action="store_true", help="Only build and verify cohort/split/folds (fast)")
    args = parser.parse_args()

    eicu_dir = Path(args.eicu_dir).resolve()
    subjects = build_cohort_and_splits(eicu_dir)
    print(
        f"[COHORT] N={len(subjects):,}, K={subjects['hospitalid'].nunique()}, "
        f"deaths={int(subjects['event'].eq(1).sum())} ({subjects['event'].eq(1).mean():.4%}), "
        f"splits={subjects['split'].value_counts().to_dict()}"
    )
    # Write baseline split file required by 01_hf_cohort_definitions.py
    subjects[["hospitalid", "split"]].reset_index().to_csv(
        eicu_dir / "eicu_hf_baseline_split.csv", index=False
    )
    pub_dir = eicu_dir / "eicu_A28_clean_freeze/20261201T022247Z_fd2bf8ccf6a3/public_summary"
    pub_dir.mkdir(parents=True, exist_ok=True)
    age_raw = subjects["age"].astype("string").str.strip()
    icu_los_d = subjects["unitdischargeoffset"].to_numpy(dtype=float) / 1440.0
    gender_norm = subjects["gender"].astype("string").str.strip().str.lower()
    baseline_summary = {
        "N": int(len(subjects)),
        "K_hospitals": int(subjects["hospitalid"].nunique()),
        "age_mean": round(float(subjects["age_num"].mean()), 2),
        "age_sd": round(float(subjects["age_num"].std(ddof=1)), 2),
        "age_median": round(float(subjects["age_num"].median()), 1),
        "age_gt89_pct": round(100.0 * float(age_raw.str.match(r"^>\s*89$").fillna(False).mean()), 2),
        "female_pct": round(100.0 * float(gender_norm.eq("female").fillna(False).mean()), 2),
        "icu_los_days_mean": round(float(np.mean(icu_los_d)), 2),
        "icu_los_days_sd": round(float(np.std(icu_los_d, ddof=1)), 2),
        "deaths_7d": int(subjects["event"].eq(1).sum()),
        "deaths_7d_pct": round(100.0 * float(subjects["event"].eq(1).mean()), 2),
        "alive_hospital_discharges_7d": int(subjects["event"].eq(2).sum()),
        "alive_hospital_discharges_7d_pct": round(100.0 * float(subjects["event"].eq(2).mean()), 2),
        "right_censored_7d": int(subjects["event"].eq(0).sum()),
        "right_censored_7d_pct": round(100.0 * float(subjects["event"].eq(0).mean()), 2),
        "splits": {str(k): int(v) for k, v in subjects["split"].value_counts().items()},
    }
    (pub_dir / "cohort_baseline_summary.json").write_text(
        json.dumps(baseline_summary, indent=2), encoding="utf-8"
    )
    if args.skip_vitals:
        return

    feats = extract_clean_features(eicu_dir, subjects, chunksize=args.chunksize)
    out_dir = eicu_dir / "eicu_A28_clean_freeze/20261201T022247Z_fd2bf8ccf6a3/private_data"
    out_dir.mkdir(parents=True, exist_ok=True)

    prim = pd.concat([subjects[["hospitalid", "split"]], feats], axis=1).reset_index()
    prim.to_csv(out_dir / "clean_features_primary_8826.csv.gz", index=False, compression="gzip")

    tv_mask = subjects["split"].isin(["train", "validation"])
    tv = pd.concat(
        [
            subjects.loc[tv_mask, ["hospitalid", "split", "fold_within", "fold_hospital", "event", "time_days"]].rename(
                columns={"split": "original_split"}
            ),
            feats.loc[tv_mask],
        ],
        axis=1,
    ).reset_index()
    tv.to_csv(out_dir / "clean_features_train_val_7495.csv.gz", index=False, compression="gzip")
    (out_dir / "features.txt").write_text("\n".join(feats.columns) + "\n", encoding="utf-8")
    print(f"[DONE] Saved frozen cohort tables to {out_dir}")


if __name__ == "__main__":
    main()
