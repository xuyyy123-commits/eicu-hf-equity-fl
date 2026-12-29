# Feature-Contract Bias, Hospital Equity, and Federated Optimization Regimes in Multi-Center Critical Care Heart Failure Prognostication

Official code and privacy-clean aggregate audit results accompanying our manuscript submitted to the *IEEE Journal of Biomedical and Health Informatics (IEEE JBHI)*.

## Overview

Multi-center ICU heart failure (HF) prognostication across heterogeneous hospital networks faces extreme site-level event sparsity (`92.86%` of 196 U.S. hospitals have `<10` 7-day HF deaths; `18.37%` have `0` deaths; `90.82%` are non-teaching centers). This repository provides:

1. **Instant Paper Table & Figure Verification (No eICU Download Required)**: Re-verify all headline metrics in Tables I–V and re-plot data Figs. 2–6 directly from the 61 strictly aggregate `results/` CSVs.
2. **Complete End-to-End Pipeline from Raw PhysioNet eICU-CRD v2.0**: Deterministic primary HF cohort construction (`scripts/00_build_primary_hf_cohort.py`, exact SHA-256 deduplication/splitting/5-fold CV hashes), 6-definition sparsity audit (`01`), 7-tier feature-contract extraction & anti-confounding audit (`02`–`03`), 4-region LORO IECV & hospital equity audit (`04`), federated optimizer regimes on HF and zero-HF-overlap Sepsis (`05`–`07`), bidirectional Cochran $Q/I^2$ + DL-EB drift-gated recalibration (`08`), and nested models / DCA / 3-knot RCS / RSF scripts (`09a`–`09c`, `rsf/`).

## Data Access & Privacy Compliance (PhysioNet DUA)

- **No patient-level or hospital-identifier data are included in this repository.**
- Primary experiments use **eICU Collaborative Research Database (eICU-CRD v2.0)** via [PhysioNet](https://physionet.org/content/eicu-crd/2.0/) under credentialed Data Use Agreement.
- The `results/` directory contains **strictly aggregate public summary CSVs** verified by `scripts/verify_release_privacy_and_integrity.py` (`0` patient/hospital ID columns, `0` raw data files).

## Quick Verification (No eICU Download Required, ~15 Seconds)

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Verify privacy compliance, zero raw-data leaks, and script syntax
python scripts/verify_release_privacy_and_integrity.py

# 2. Verify headline numbers across Tables I-V directly from results/ CSVs
python scripts/verify_paper_tables_from_results.py

# 3. Reproduce publication data figures (Figs. 2-6) into figures_repro/
python scripts/10_generate_paper_figures.py
```

## Full End-to-End Reproduction (Requires Credentialed eICU-CRD v2.0)

Place your credentialed eICU-CRD v2.0 tables (`patient.csv.gz`, `hospital.csv.gz`, `diagnosis.csv.gz`, `vitalPeriodic.csv.gz`, `lab.csv.gz`, `apachePatientResult.csv.gz`, `apacheApsVar.csv.gz`) under `./eICU/` (ignored by `.gitignore`), then run:

```bash
python scripts/00_build_primary_hf_cohort.py --eicu-dir ./eICU
python scripts/01_hf_cohort_definitions.py --data-dir ./eICU
python scripts/02_extract_vitals_and_tiers.py --data-dir ./eICU
python scripts/03_feature_contract_pareto.py --data-dir ./eICU
python scripts/04_hf_regional_and_equity_audit.py --data-root . --out-dir ./jbhi_experiments/results/A46_repro
python scripts/05_hf_optimizer_regimes.py --data-dir ./eICU
python scripts/06_sepsis_cross_syndrome_cohort.py --data-dir ./eICU
python scripts/07_sepsis_optimizer_regimes.py --data-root . --out-dir ./jbhi_experiments/results/A44_repro
python scripts/08_drift_gate_dl_eb_repair.py --data-root . --out-dir ./jbhi_experiments/results/A42_repro
python scripts/09a_nested_models_baselines.py --data-dir ./eICU
python scripts/09b_heldout_test_eval.py --data-dir ./eICU
python scripts/09c_hf_dca_and_rcs.py
```

> **Note on RSF Benchmark (`scripts/rsf/`)**: The centralized Random Survival Forest nonlinear benchmark (`Table V-A`) additionally requires R with `randomForestSRC` (`scripts/rsf/eicu_30b_rsf_nested.py` + `.R` scripts).

## Citation

```bibtex
@article{xu2026hf_equity_fl,
  title   = {Feature-Contract Bias, Hospital Equity, and Federated Optimization Regimes in Multi-Center Critical Care Heart Failure Prognostication},
  author  = {Xu, Jianyang and others},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  year    = {2026},
  note    = {Under review; code available at https://github.com/xuyyy123-commits/eicu-hf-equity-fl}
}
```

## License

Released under the [MIT License](LICENSE).
