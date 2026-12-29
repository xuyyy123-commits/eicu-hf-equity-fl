# -*- coding: utf-8 -*-
"""Verify every headline metric in Tables I-V directly from results/**/*.csv (no eICU download required)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
checks = []


def assert_close(name: str, actual: float, expected: float, tol: float = 5e-4):
    ok = bool(np.isclose(actual, expected, atol=tol, rtol=0))
    checks.append((name, ok, actual, expected))
    if not ok:
        print(f"[FAIL] {name}: actual={actual}, expected={expected}")


# Table I: A35b + A46
a35 = pd.read_csv(RES / "A35b_hf_definition_sensitivity/hf_definition_cohort_comparison.csv").set_index("definition_key")
assert_close("Table I-A Primary HF N", a35.loc["narrow_428_i50_0_24", "primary_evaluable_patients"], 8826, tol=0.1)
assert_close("Table I-A Primary HF <10d%", a35.loc["narrow_428_i50_0_24", "hospitals_lt10_deaths_pct"], 92.86, tol=0.02)
assert_close("Table I-A Strict Primary <10d%", a35.loc["strict_primary_428_i50_0_24", "hospitals_lt10_deaths_pct"], 100.0, tol=0.02)

prof = pd.read_csv(RES / "A46_hf_regional_and_equity_audit/a46_hf_hospital_equity_profile.csv")
nt = prof[prof["stratum_value"] == "Non-Teaching"].iloc[0]
lt100 = prof[prof["stratum_value"] == "<100"].iloc[0]
ge500 = prof[prof["stratum_value"].str.replace(" ", "") == ">=500"].iloc[0]
zap = prof[prof["stratum_value"] == "Zero-APACHE Hospitals (14)"].iloc[0]
assert_close("Table I-B Non-Teaching share%", nt["hosp_share_pct"], 90.82, tol=0.02)
assert_close("Table I-B <100-bed mort%", lt100["mortality_pct"], 8.74, tol=0.02)
assert_close("Table I-B <100-bed F4b MAP%", lt100["f4b_complete_pct"], 2.34, tol=0.02)
assert_close("Table I-B >=500 / <100 F4b ratio", ge500["f4b_complete_pct"] / lt100["f4b_complete_pct"], 8.45, tol=0.02)
assert_close("Table I-B Zero-APACHE mort%", zap["mortality_pct"], 9.15, tol=0.02)

# Table II: A40 Feature-Contract Pareto
a40c = pd.read_csv(RES / "A40_feature_pareto/trackA_coverage_cliff.csv").set_index("tier")
a40m = pd.read_csv(RES / "A40_feature_pareto/pareto_metrics_summary.csv")
assert_close("Table II F1 complete%", a40c.loc["F1_min13_observed", "complete_patients_pct"], 98.02, tol=0.02)
assert_close("Table II F4b complete mort%", a40c.loc["F4b_map", "mortality_complete_pct"], 14.35, tol=0.02)
assert_close("Table II F4b excluded mort%", a40c.loc["F4b_map", "mortality_excluded_pct"], 6.90, tol=0.02)
f5a_cv = a40m[(a40m["track"] == "B1_full") & (a40m["protocol"] == "hospital_cv") & (a40m["tier_model"] == "F5a_aps_on_F1_pure_cal")].iloc[0]
f5a_b2 = a40m[(a40m["track"] == "B2_sub_APS") & (a40m["protocol"] == "hospital_cv") & (a40m["tier_model"] == "F5a_aps_on_F1_pure_cal")].iloc[0]
assert_close("Table II F5a B1_full CV AUROC", f5a_cv["auroc"], 0.7498, tol=2e-4)
assert_close("Table II F5a B2_sub_APS CV AUROC", f5a_b2["auroc"], 0.7583, tol=2e-4)
assert_close("Table II F5a B2_sub_APS CV n_eval", f5a_b2["n_eval"], 5395, tol=0.1)

# Table III: A46 LORO IECV, Teaching/Large Equity & Subgroup Fairness
loro = pd.read_csv(RES / "A46_hf_regional_and_equity_audit/a46_hf_loro_regional_iecv.csv")
eq = pd.read_csv(RES / "A46_hf_regional_and_equity_audit/a46_hf_teaching_to_community_equity.csv")
fair = pd.read_csv(RES / "A46_hf_regional_and_equity_audit/a46_hf_demographic_subgroup_fairness.csv")
pl = loro[(loro["heldout_region"] == "Pooled_4Regions") & (loro["model"] == "FedAvgM_F1_zeroshot")].iloc[0]
wl = loro[(loro["heldout_region"] == "West") & (loro["model"] == "FedAvgM_F1_zeroshot")].iloc[0]
assert_close("Table III-A Pooled LORO F1 AUROC", pl["auroc"], 0.6781, tol=2e-4)
assert_close("Table III-A West LORO F1 O/E", wl["o_over_e"], 1.168, tol=1e-3)
assert_close("Table III-B Zero-APACHE dAUROC", eq[eq["target_stratum"] == "Non-Teaching Zero-APACHE"].iloc[0]["delta_auroc"], 0.0532, tol=2e-4)
assert_close("Table III-B <100-bed dBrier_pat", eq[eq["target_stratum"] == "Community <100 beds (all)"].iloc[0]["delta_brier_patient"], 0.00101, tol=2e-5)
f5a_z = fair[(fair["model"] == "A40_F5a_aps_pure_cal") & (fair["subgroup_value"] == "Zero-APACHE Hospitals (14)")].iloc[0]
assert_close("Table III-C F5a Zero-APACHE AUROC", f5a_z["auroc"], 0.6281, tol=2e-4)
assert_close("Table III-C F5a Zero-APACHE O/E", f5a_z["o_over_e"], 1.252, tol=1e-3)

# Table IV: A39 HF + A44 Sepsis Optimizers
a39 = pd.read_csv(RES / "A39_hf_optimizers/optimizer_metrics_summary.csv")
a44 = pd.read_csv(RES / "A44_sepsis_optimizers/sepsis_optimizer_metrics_summary.csv")
hf_fm_cv = a39[(a39["protocol"] == "hospital_cv") & (a39["model_spec"] == "E5_q100_fedavgm_R150_cal")].iloc[0]
hf_fa_lt = a39[(a39["protocol"] == "dev7495_to_locked_test") & (a39["model_spec"] == "E5_q100_fedavg_R150_cal")].iloc[0]
sp_fm_cv = a44[(a44["protocol"] == "hospital_cv") & (a44["model_spec"] == "E5_q100_fedavgm_R150_cal")].iloc[0]
assert_close("Table IV HF FedAvgM CV AUROC", hf_fm_cv["auroc"], 0.6773, tol=2e-4)
assert_close("Table IV HF FedAvg LT AUROC", hf_fa_lt["auroc"], 0.6864, tol=2e-4)
assert_close("Table IV HF FedAvg LT Slope", hf_fa_lt["cal_slope"], 1.117, tol=1e-3)
assert_close("Table IV Sepsis FedAvgM CV AUROC", sp_fm_cv["auroc"], 0.7257, tol=2e-4)

# Table V: A30a, A34a, A38, A42
a30a = pd.read_csv(RES / "A30a_nested_models/model_metrics_summary.csv")
a34a = pd.read_csv(RES / "A34a_final_test_eval/test_metrics_summary.csv")
a38d = pd.read_csv(RES / "A38_hf_dca_rcs/dca_net_benefit_summary.csv")
a42m = pd.read_csv(RES / "A42_drift_gate_repair/a42_drift_repair_main.csv")
m3_cv = a30a[(a30a["protocol"] == "hospital_cv") & (a30a["model_col"] == "M3_cr_spline_fedavg_nested_cal")].iloc[0]
m3_lt = a34a[a34a["model_col"] == "M3_cr_spline_fedavg_C01_cal"].iloc[0]
assert_close("Table V-A M3 hospital_cv AUROC", m3_cv["auroc"], 0.6770, tol=2e-4)
assert_close("Table V-A M3 locked_test AUROC", m3_lt["auroc"], 0.6864, tol=2e-4)
dca8 = a38d[(a38d["cohort"] == "eicu_hospital_cv") & (a38d["model"] == "M3_cr_spline_fedavg_nested_cal") & (np.isclose(a38d["threshold"], 0.08))].iloc[0]
assert_close("Table V-A DCA avoided/100 @8%", dca8["interventions_avoided_per_100"], 25.1, tol=0.2)
hf_val_eb = a42m[(a42m["cohort"] == "hf_primary_control") & (a42m["protocol"] == "within_cv_to_validation") & (a42m["scope"] == "all_sites") & (a42m["arm"] == "Gated_1Scalar_EB")].iloc[0]
hf_val_mle = a42m[(a42m["cohort"] == "hf_primary_control") & (a42m["protocol"] == "within_cv_to_validation") & (a42m["scope"] == "all_sites") & (a42m["arm"] == "Blind_AllSite_1Scalar_MLE")].iloc[0]
assert_close("Table V-B HF val EB brier_hosp", hf_val_eb["brier_hosp_equal"], 0.081086, tol=2e-5)
assert_close("Table V-B HF val MLE brier_hosp", hf_val_mle["brier_hosp_equal"], 0.089787, tol=2e-5)

passed = sum(1 for _, ok, _, _ in checks if ok)
print(f"=== PAPER TABLE VERIFICATION: {passed}/{len(checks)} EXACT PASS ===")
sys.exit(0 if passed == len(checks) else 1)
