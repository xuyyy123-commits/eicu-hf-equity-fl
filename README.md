# Feature-Contract Bias, Hospital Equity, and Federated Optimization Regimes in Multi-Center Critical Care Heart Failure Prognostication

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![Data: PhysioNet eICU-CRD v2.0](https://img.shields.io/badge/Data-PhysioNet%20eICU--CRD%20v2.0-2E7D32.svg)](https://physionet.org/content/eicu-crd/2.0/)

Official code, reproducibility verification suite, and privacy-clean aggregate audit tables accompanying our manuscript submitted to the ***IEEE Journal of Biomedical and Health Informatics (IEEE JBHI)***:

> **Feature-Contract Bias, Hospital Equity, and Federated Optimization Regimes in Multi-Center Critical Care Heart Failure Prognostication**  
> Jianyang Xu and Chunjie Zhou *(Corresponding Author)*

---

## Table of Contents

1. [Overview](#1-overview)
2. [Repository Structure](#2-repository-structure)
3. [Paper-to-Code & Results Mapping](#3-paper-to-code--results-mapping)
4. [Quick Verification (No eICU Download Required, ~15 s)](#4-quick-verification-no-eicu-download-required-15-s)
5. [Full End-to-End Reproduction (Requires PhysioNet eICU-CRD v2.0)](#5-full-end-to-end-reproduction-requires-physionet-eicu-crd-v20)
6. [Data Governance & Privacy Compliance (PhysioNet DUA)](#6-data-governance--privacy-compliance-physionet-dua)
7. [Troubleshooting & FAQ](#7-troubleshooting--faq)
8. [Citation](#8-citation)
9. [License](#9-license)

---

## 1. Overview

Multi-center intensive care unit (ICU) heart failure (HF) prognostication across heterogeneous hospital networks faces extreme site-level event sparsity: in **eICU-CRD v2.0** (`N = 8,826` stays across `K = 196` U.S. hospitals after a 24 h landmark), **92.86%** of hospitals recorded `<10` 7-day deaths, **18.37%** recorded zero deaths, and **90.82%** are non-teaching facilities.

This repository supports two reproducible workflows:

- **Track A — Instant Verification (No Raw Data Needed, ~15 seconds):** Directly audit repository privacy compliance, verify **29/29** headline numbers across **Tables I–V** from the included strictly aggregate CSV summaries, verify **Proposition 1** (`2(d+7)` sum-to-zero lossless `float64` equivalence), and regenerate publication data figures (**Figs. 2–6**).
- **Track B — Complete End-to-End Reproduction (Credentialed eICU-CRD v2.0):** Rebuild all cohorts, 5-fold hospital-clustered and within-hospital splits, seven feature tiers (`F0`–`F5b`), four-region leave-one-region-out geographic IECV (`LORO`), federated optimizer regimes (`FedAvg`, `FedProx`, `FedAvgM`, `SCAFFOLD`), zero-HF-overlap sepsis cross-syndrome verification, Cochran's $Q/I^2$ + DL-EB drift-gated recalibration, 3-knot restricted cubic spline (RCS) curves, and decision curve analysis (DCA) directly from raw PhysioNet tables.

---

## 2. Repository Structure

```text
eicu-hf-equity-fl/
├── README.md                                  # Usage guide (this file)
├── LICENSE                                    # MIT License
├── requirements.txt                           # Python dependencies (>=3.9)
├── .gitignore                                 # Blocks raw eICU/ and private data directories
├── figures/                                   # Publication figures & SHA-256 checksums
│   ├── graphical_abstract.png
│   ├── fig1_hf_study_design_and_definitions.png
│   ├── fig2_hf_feature_pareto_and_confounding.png
│   ├── fig3_hf_hospital_equity_and_loro.png
│   ├── fig4_hf_optimizer_regimes.png
│   ├── fig5_hf_rcs_physiology_and_dca.png
│   ├── fig6_cross_syndrome_drift_and_paradox.png
│   └── checksums.sha256
├── results/                                   # Strictly aggregate public summary CSVs (0 IDs)
│   ├── A29_reference_ladder/                  # Reference ladder (Local-Only / EB / Global)
│   ├── A30a_nested_models/                    # Nested 5-fold CV baselines & FedAvg CR-Spline
│   ├── A30b_rsf_nested/                       # Nonlinear Random Survival Forest (RSF) benchmark
│   ├── A32_hospital_heterogeneity/            # Zero-death paradox & site-level heterogeneity
│   ├── A34a_final_test_eval/                  # Secondary held-out HF test evaluation
│   ├── A34b_hf_tables/                        # Consolidated HF headline tables
│   ├── A35b_hf_definition_sensitivity/        # 6-definition HF ICD sparsity audit
│   ├── A38_hf_dca_rcs/                        # 3-knot RCS partial dependence & DCA utility
│   ├── A39_hf_optimizers/                     # HF optimizer regimes (E=5, equal-byte, q=0.25, E=75)
│   ├── A40_feature_pareto/                    # 7-tier F0-F5b coverage cliff & B1/B2 confounding
│   ├── A41_sepsis_cohort/                     # Zero-HF-overlap eICU sepsis cohort (N=12,272)
│   ├── A42_drift_gate_repair/                 # Cochran Q/I^2 + DL-EB bidirectional recalibration
│   ├── A44_sepsis_optimizers/                 # Cross-syndrome sepsis optimizer verification
│   └── A46_hf_regional_and_equity_audit/      # 4-region LORO IECV & hospital/demographic equity
└── scripts/                                   # Modular reproducible analysis & audit scripts
    ├── common/jbhi_common.py                  # Shared discrete-time competing-risks & metrics core
    ├── rsf/                                   # Optional R randomForestSRC wrapper scripts
    ├── 00_build_primary_hf_cohort.py          # Deterministic HF cohort & split construction
    ├── 01_hf_cohort_definitions.py            # 6 HF ICD definitions & sparsity audit
    ├── 01b_reference_ladder_A29.py            # Local / EB / Global reference ladder
    ├── 02_extract_vitals_and_tiers.py         # F0-F5b extraction, QC filtering, Fahrenheit audit & 0-HF sepsis build
    ├── 03_feature_contract_pareto.py          # Three-track anti-confounding evaluation (B1/B2)
    ├── 04_hf_regional_and_equity_audit.py     # 4-region LORO IECV & institutional/sex/age equity
    ├── 05_hf_optimizer_regimes.py             # HF federated optimizer comparisons
    ├── 05b_verify_sum_to_zero_lossless.py     # Proposition 1 exact float64 lossless check
    ├── 06_sepsis_cross_syndrome_cohort.py     # Zero-HF-overlap sepsis ladder, sparsity & drift evaluation
    ├── 07_sepsis_optimizer_regimes.py         # Sepsis optimizer verification (locked test)
    ├── 08_drift_gate_dl_eb_repair.py          # Bidirectional Cochran Q/I^2 + DL-EB gating
    ├── 09a_nested_models_baselines.py         # Nested 5-fold CV baselines
    ├── 09b_heldout_test_eval.py               # Secondary HF held-out test evaluation
    ├── 09c_hf_dca_and_rcs.py                  # HF 3-knot RCS & DCA curves
    ├── 09d_hospital_heterogeneity_A32.py      # Site-stratum heterogeneity & zero-death paradox
    ├── 10_generate_paper_figures.py           # Publication figure generator (Figs. 2-6)
    ├── verify_paper_tables_from_results.py    # Automated 29-check Tables I-V audit
    └── verify_release_privacy_and_integrity.py# Privacy, DUA, syntax & cleanliness gate
```

---

## 3. Paper-to-Code & Results Mapping

| Manuscript Item | Description | Primary Script(s) | Aggregate Results Folder(s) |
| :--- | :--- | :--- | :--- |
| **Table I** | 6 HF ICD definitions & institutional equity profile (`N=8,826, K=196`) | `00_build_primary_hf_cohort.py`, `01_hf_cohort_definitions.py`, `04_hf_regional_and_equity_audit.py` | `results/A35b_hf_definition_sensitivity/`, `results/A46_hf_regional_and_equity_audit/` |
| **Table II & Fig. 2** | 7-tier feature-contract cliff (`F0`–`F5b`), Fahrenheit audit, `B1`/`B2` confounding | `02_extract_vitals_and_tiers.py`, `03_feature_contract_pareto.py` | `results/A40_feature_pareto/` |
| **Table III & Fig. 3** | 4-region LORO IECV (`K=174`), academic/large-only equity deficits, demographic fairness | `04_hf_regional_and_equity_audit.py` | `results/A46_hf_regional_and_equity_audit/` |
| **Table IV & Fig. 4** | Federated optimizer regimes (`E=5`, equal-byte, `q=0.25` CRN, `E=75`) on HF & Sepsis | `05_hf_optimizer_regimes.py`, `06_sepsis_cross_syndrome_cohort.py`, `07_sepsis_optimizer_regimes.py` | `results/A39_hf_optimizers/`, `results/A44_sepsis_optimizers/` |
| **Table V, Figs. 5–6** | 3-knot RCS, DCA utility, RSF benchmark, zero-death paradox, bidirectional drift gating | `08_drift_gate_dl_eb_repair.py`, `09a`–`09d`, `rsf/` | `results/A30a_*`, `A30b_*`, `A32_*`, `A34a_*`, `A38_*`, `A42_*` |
| **Proposition 1** | Lossless `2(d+7)` sum-to-zero softmax compression (`-33.3%` parameters, max diff `<= 3.34e-16`) | `05b_verify_sum_to_zero_lossless.py` | Runs standalone (no external data needed) |
| **Figs. 2–6 (PNG)** | Publication data plots reproduced from `results/` CSVs | `10_generate_paper_figures.py` | Outputs to `./figures_repro/` |

---

## 4. Quick Verification (No eICU Download Required, ~15 s)

Use this track to verify all privacy guarantees, manuscript headline metrics, Proposition 1, and publication figures immediately after cloning—**no PhysioNet download is required**.

### Step 1: Clone & Install Python Environment (Python 3.9+ recommended)

```bash
git clone https://github.com/xuyyy123-commits/eicu-hf-equity-fl.git
cd eicu-hf-equity-fl

python -m venv .venv
```

Activate the virtual environment and install dependencies:

- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  pip install -r requirements.txt
  ```
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```

### Step 2: Run the 4 Verification Commands

```bash
# 1. Privacy, PhysioNet DUA, zero-raw-data, and Python syntax audit
python scripts/verify_release_privacy_and_integrity.py

# 2. Automated cross-check of 29 headline numbers across Tables I-V
python scripts/verify_paper_tables_from_results.py

# 3. Verify Proposition 1 (2(d+7) sum-to-zero exact float64 lossless equivalence)
python scripts/05b_verify_sum_to_zero_lossless.py

# 4. Regenerate publication data figures (Figs. 2-6) into ./figures_repro/
python scripts/10_generate_paper_figures.py --results-dir ./results --out-dir ./figures_repro
```

### Expected Verification Outputs

- `verify_release_privacy_and_integrity.py` prints:  
  `PASS: 0 privacy columns, 0 raw data files, 0 conference overlap tokens, 0 personal paths/IPs, 0 syntax errors.`
- `verify_paper_tables_from_results.py` prints:  
  `29/29 checks PASSED` across Tables I–V.
- `05b_verify_sum_to_zero_lossless.py` confirms `-33.33%` parameter compression (`78 -> 52` DOF on `F1`) with maximum `float64` probability discrepancy `<= 3.34e-16`.
- `10_generate_paper_figures.py` writes regenerated PNGs into `./figures_repro/` matching `figures/fig2_*.png`–`figures/fig6_*.png`.

> **Note on Schematic Figures:** `figures/fig2_*.png` through `figures/fig6_*.png` are 100% reproduced by `scripts/10_generate_paper_figures.py`. `figures/graphical_abstract.png` and `figures/fig1_hf_study_design_and_definitions.png` are the vector-refined Figma schematics used in the final manuscript (programmatic drafts are also produced by `10_generate_paper_figures.py`).

---

## 5. Full End-to-End Reproduction (Requires PhysioNet eICU-CRD v2.0)

### Step 1: Obtain Credentialed eICU-CRD v2.0 Data

1. Request credentialed access to **eICU Collaborative Research Database v2.0** on [PhysioNet](https://physionet.org/content/eicu-crd/2.0/) and sign the Data Use Agreement (DUA).
2. Create a local directory `./eICU/` in the repository root (automatically ignored by `.gitignore`) and place the following eICU-CRD v2.0 tables inside it:
   - `patient.csv.gz`
   - `hospital.csv.gz`
   - `diagnosis.csv.gz`
   - `vitalPeriodic.csv.gz` *(or uncompressed `vitalPeriodic.csv`)*
   - `apachePatientResult.csv.gz`
   - `lab.csv.gz` *(optional; used only by `03_feature_contract_pareto.py` to audit raw local laboratory table coverage)*

### Step 2: Run the 3-Stage Pipeline in Dependency Order

> **Hardware / Runtime Note:** Standard multi-core CPU workstation (16–32 GB RAM recommended for `vitalPeriodic` streaming and 5-fold federated optimization sweeps). GPU is not required.

```bash
# -------------------------------------------------------------------------
# Stage 1: Primary HF Cohort (N=8,826, K=196), Reference Ladder & Baselines
# -------------------------------------------------------------------------
python scripts/00_build_primary_hf_cohort.py --eicu-dir ./eICU
python scripts/01b_reference_ladder_A29.py --data-dir ./eICU
python scripts/09a_nested_models_baselines.py --data-dir ./eICU

# Fast path without R / Random Survival Forest:
python scripts/09b_heldout_test_eval.py --data-dir ./eICU --skip-rsf

# Optional nonlinear RSF benchmark (requires R >= 4.2 + R packages 'randomForestSRC' and 'survival'):
# Rscript -e "install.packages(c('randomForestSRC', 'survival'), repos='https://cloud.r-project.org')"
# Automatically discovers the latest Step 09a (A30a) run for paired RSF-vs-FedAvg comparisons:
# python scripts/rsf/eicu_30b_rsf_nested.py --data-dir ./eICU
# python scripts/09b_heldout_test_eval.py --data-dir ./eICU

# -------------------------------------------------------------------------
# Stage 2: Sparsity Sensitivity, Feature-Contract Cliff, Optimizers & Equity
# -------------------------------------------------------------------------
python scripts/01_hf_cohort_definitions.py --data-dir ./eICU
python scripts/02_extract_vitals_and_tiers.py --data-dir ./eICU
python scripts/03_feature_contract_pareto.py --data-dir ./eICU
python scripts/05_hf_optimizer_regimes.py --data-dir ./eICU
python scripts/04_hf_regional_and_equity_audit.py --data-root . --out-dir ./jbhi_experiments/results/A46_repro

# -------------------------------------------------------------------------
# Stage 3: Cross-Syndrome Sepsis (0-HF), Drift Gate, DCA/RCS & Heterogeneity
# -------------------------------------------------------------------------
python scripts/06_sepsis_cross_syndrome_cohort.py --data-dir ./eICU
python scripts/07_sepsis_optimizer_regimes.py --data-root . --out-dir ./jbhi_experiments/results/A44_repro
python scripts/08_drift_gate_dl_eb_repair.py --data-root . --out-dir ./jbhi_experiments/results/A42_repro
python scripts/09c_hf_dca_and_rcs.py --data-root . --out-dir ./results/A38_repro

# Site-heterogeneity & zero-death paradox audit (Table V-A & Fig. 6a; works without R via --skip-rsf, or omit --skip-rsf if Stage 1 RSF ran):
python scripts/09d_hospital_heterogeneity_A32.py --data-dir ./eICU --skip-rsf
```

You can inspect CLI flags for any script at any time with:

```bash
python scripts/<script_name>.py --help
```

> **Note on Re-Plotting Fresh Stage 1–3 Outputs:** Each Stage 1–3 script writes strictly aggregate CSVs into its own `public_summary/` folder (under `./eICU/eicu_A*/` or `--out-dir`). To regenerate figures from freshly reproduced runs rather than the pre-shipped `./results/` summaries, copy each run's `public_summary/*.csv` into the matching `A*` subfolder layout shown in Section 2 and pass that directory to `scripts/10_generate_paper_figures.py --results-dir <dir>`.

---

## 6. Data Governance & Privacy Compliance (PhysioNet DUA)

- **Zero Patient- or Hospital-Level Data Published:** No raw EHR files, patient IDs (`patientunitstayid`, `uniquepid`, `patienthealthsystemstayid`), or hospital IDs (`hospitalid`) exist anywhere in this repository or its git history.
- **Strict Aggregate Releases Only:** All files under `results/` contain strictly aggregated cohort-level, stratum-level, or cross-validation summary statistics.
- **Automated Privacy Gate:** `.gitignore` blocks `./eICU/`, `private_data/`, `private_predictions/`, and binary/compressed patient tables (`.gz`, `.parquet`, `.feather`, `.h5`, `.pkl`). Before pushing any local edits, always re-run:
  ```bash
  python scripts/verify_release_privacy_and_integrity.py
  ```

---

## 7. Troubleshooting & FAQ

- **PowerShell blocks `.venv\Scripts\Activate.ps1` on Windows:** Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the current terminal before activating `.venv`, or invoke `.venv\Scripts\python.exe` directly.
- **Do I need R installed to reproduce the core results?** No. All core Python analyses (Tables I–IV, feature-contract audit, LORO IECV, hospital equity, optimizer regimes, drift-gated recalibration, RCS, and DCA) run purely in Python (`requirements.txt`). Pass `--skip-rsf` to `09b_heldout_test_eval.py` if R + `randomForestSRC` is not installed.
- **`vitalPeriodic.csv.gz` vs. `vitalPeriodic.csv`:** Scripts automatically detect either `.csv.gz` or uncompressed `.csv` files inside `--eicu-dir` / `--data-dir`.
- **Reproducibility of Splits:** `00_build_primary_hf_cohort.py` uses fixed deterministic seeds and logs SHA-256 hashes of patient deduplication, train/val/test partitions, and 5-fold hospital-clustered CV assignments.

---

## 8. Citation

If you find this code or audit framework useful in your research, please cite:

```bibtex
@article{xu2026hf_equity_fl,
  title   = {Feature-Contract Bias, Hospital Equity, and Federated Optimization Regimes in Multi-Center Critical Care Heart Failure Prognostication},
  author  = {Xu, Jianyang and Zhou, Chunjie},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  year    = {2026},
  note    = {Under review; code available at https://github.com/xuyyy123-commits/eicu-hf-equity-fl}
}
```

---

## 9. License

This repository is released under the [MIT License](LICENSE). Use of eICU-CRD v2.0 remains governed by the [PhysioNet Credentialed Health Data License 1.5.0](https://physionet.org/content/eicu-crd/view-license/2.0/).
