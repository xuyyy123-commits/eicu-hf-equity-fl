# Feature-Contract Bias, Hospital Equity, and Federated Optimization Regimes in Multi-Center Critical Care Heart Failure Prognostication

Official code and privacy-clean aggregate audit results accompanying our manuscript submitted to the *IEEE Journal of Biomedical and Health Informatics (IEEE JBHI)*.

## Overview

Multi-center ICU heart failure (HF) prognostication across heterogeneous hospital networks faces extreme site-level event sparsity (`92.86%` of 196 U.S. hospitals have `<10` 7-day HF deaths; `18.37%` have `0` deaths; `90.82%` are non-teaching centers). This repository provides the complete, reproducible pipeline for:

1. **Cohort Sparsity Stability & Institutional Equity Profiling**: Six HF ICD definition sensitivity cohorts (`N=2,627–9,847`) and hospital-level monitoring equity across teaching status, bed capacity (`<100` to `≥500` beds), U.S. Census regions, and APACHE reporting status.
2. **Seven-Tier Feature-Contract Audit (`F0–F5b`)**: Three-track anti-confounding evaluation (`Track A` coverage cliff, `Track B1` pure vs. missing-indicator contrast, `Track B2` common-subset refit), telemetry Fahrenheit unit audit (`5,106` rows across `11` hospitals), and invasive arterial pressure (`F4b`) confounding-by-indication quantification.
3. **Geographic Internal–External Cross-Validation (LORO IECV) & Community Fairness**: Four-region leave-one-region-out validation (`N=8,205, K=174`), `Teaching-Only` / `Large-Only` vs. zero-exclusion federated paired hospital-clustered bootstrap tests (`B=2,000`), and demographic/zero-APACHE subgroup fairness.
4. **Federated Optimizer Regimes & Bidirectional Drift-Gated Recalibration**: Controlled comparison of `FedAvg`, `FedProx`, stateless `FedAvgM`, and `SCAFFOLD` under normal sync (`E=5, R=150`), equal-byte budgets, `q=0.25` five-seed CRN subsampling, and extreme low-frequency sync (`E=75, R=10`), verified on a zero-HF-overlap eICU Sepsis cohort (`N=12,272, K=193`), plus Cochran $Q/I^2$-gated DerSimonian–Laird empirical Bayes (DL-EB) single-scalar recalibration and sum-to-zero `2(d+7)` lossless encoding.

## Data Access & Privacy Compliance (PhysioNet DUA)

- **No patient-level or hospital-identifier data are included in this repository.**
- All primary experiments use the **eICU Collaborative Research Database (eICU-CRD v2.0)**, available to credentialed researchers via [PhysioNet](https://physionet.org/content/eicu-crd/2.0/) upon completion of CITI training and signing the PhysioNet Data Use Agreement.
- The `results/` directory contains **strictly aggregate public summary CSVs** (zero `patientunitstayid`, `uniquepid`, `patienthealthsystemstayid`, or `hospitalid` columns), verified automatically by `scripts/verify_release_privacy_and_integrity.py`.

## Repository Structure

```text
eicu-hf-equity-fl/
├── scripts/
│   ├── common/jbhi_common.py                   # Core discrete-time CR-RCS, sum-to-zero gauge, FL optimizers, cluster bootstrap
│   ├── 01_hf_cohort_definitions.py             # Six HF ICD definition sparsity sensitivity audit
│   ├── 02_extract_vitals_and_tiers.py          # 0-24 h vital extraction, telemetry unit QC & F0-F5b tier assembly
│   ├── 03_feature_contract_pareto.py           # Three-track feature-contract Pareto & confounding audit
│   ├── 04_hf_regional_and_equity_audit.py      # 4-region LORO IECV, teaching/large-only vs. zero-exclusion equity & subgroup fairness
│   ├── 05_hf_optimizer_regimes.py              # HF federated optimizer regimes (normal, equal-byte, q=0.25 CRN, E=75)
│   ├── 06_sepsis_cross_syndrome_cohort.py      # Zero-HF-overlap eICU Sepsis cohort construction & zero-death paradox
│   ├── 07_sepsis_optimizer_regimes.py          # Cross-syndrome Sepsis optimizer regime verification
│   ├── 08_drift_gate_dl_eb_repair.py           # Bidirectional Cochran Q/I² + DL-EB drift-gated single-scalar recalibration
│   ├── 09a_nested_models_baselines.py          # Nested CV discrete-time CR-Spline models & calibration
│   ├── 09b_heldout_test_eval.py                # Held-out test evaluation & zero-death strata
│   ├── 10_generate_paper_figures.py            # Publication figure plotting script
│   └── verify_release_privacy_and_integrity.py # Automated privacy, DUA, syntax & integrity gate
├── results/                                    # Strictly aggregate public summary CSVs for all Tables I-V
├── figures/                                    # Final publication figures (Graphical Abstract + Figs. 1-6)
├── requirements.txt
└── LICENSE                                     # MIT License
```

## Quick Start

### 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Verify Repository Privacy & Integrity (No eICU Download Needed)

```bash
python scripts/verify_release_privacy_and_integrity.py
```

### 3. Full End-to-End Reproduction (Requires Credentialed eICU-CRD v2.0)

Place your credentialed eICU-CRD v2.0 tables (`patient.csv.gz`, `hospital.csv.gz`, `diagnosis.csv.gz`, `vitalPeriodic.csv.gz`, `lab.csv.gz`, `apachePatientResult.csv.gz`, `apacheApsVar.csv.gz`) under `./data/eICU/` (ignored by `.gitignore`), then execute scripts `01` through `08` sequentially:

```bash
python scripts/01_hf_cohort_definitions.py --data-dir ./data/eICU
python scripts/02_extract_vitals_and_tiers.py --data-dir ./data/eICU
python scripts/03_feature_contract_pareto.py --data-dir ./data/eICU
python scripts/04_hf_regional_and_equity_audit.py --data-root . --out-dir ./results/A46_repro
python scripts/05_hf_optimizer_regimes.py --data-dir ./data/eICU
python scripts/06_sepsis_cross_syndrome_cohort.py --data-dir ./data/eICU
python scripts/07_sepsis_optimizer_regimes.py --data-root . --out-dir ./results/A44_repro
python scripts/08_drift_gate_dl_eb_repair.py --data-root . --out-dir ./results/A42_repro
```

## Citation

If you find this work or code useful, please cite our manuscript (BibTeX will be updated with DOI upon publication):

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

This project is released under the [MIT License](LICENSE).
