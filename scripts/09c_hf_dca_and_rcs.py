# -*- coding: utf-8 -*-
"""Step 09c: eICU Heart Failure Decision Curve Analysis (DCA) & 3-Knot RCS Partial Effects."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "common"))
from jbhi_common import (  # noqa: E402
    FEATURES_13,
    ID,
    build_feature_pipeline,
    fit_fedavg_family,
    predict_cif,
)


def dca_metrics(y: np.ndarray, p: np.ndarray, pt: float) -> tuple[float, float, float]:
    n = float(len(y))
    pred = p >= pt
    tp = float(np.sum(pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0)))
    odds = pt / (1.0 - pt)
    nb = tp / n - (fp / n) * odds
    prev = float(np.mean(y))
    nb_all = prev - (1.0 - prev) * odds
    avoided_per_100 = (nb - nb_all) / odds * 100.0
    return nb, nb_all, avoided_per_100


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=str, default=".")
    parser.add_argument("--out-dir", type=str, default="./results/A38_repro")
    args = parser.parse_args()

    root = Path(args.data_root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    p_hcv = pd.read_csv(root / "eICU/eicu_A30a_nested_models/20261201T041129Z_81748a37e76e/private_predictions/predictions_hospital_cv.csv.gz")
    p_tst = pd.read_csv(root / "eICU/eicu_A34a_final_test_eval/20261202T022611Z_ad7f7ca8b528/private_predictions/test_predictions_dev7495_to_test1331.csv.gz")

    rows = []
    for cohort, df, col in [
        ("eicu_hospital_cv", p_hcv, "M3_cr_spline_fedavg_nested_cal"),
        ("eicu_locked_test", p_tst, "M3_cr_spline_fedavg_C01_cal"),
    ]:
        y = df["y_death"].to_numpy(int)
        p = df[col].to_numpy(float)
        for pt in [0.05, 0.08, 0.10, 0.15, 0.20]:
            nb, nb_all, avoided = dca_metrics(y, p, pt)
            rows.append({
                "cohort": cohort,
                "model": col,
                "threshold": pt,
                "net_benefit": nb,
                "treat_all_nb": nb_all,
                "interventions_avoided_per_100": avoided,
            })
    pd.DataFrame(rows).to_csv(out / "dca_eicu_hf_summary.csv", index=False)
    print(f"[DONE] Saved eICU HF DCA summary -> {out / 'dca_eicu_hf_summary.csv'}")


if __name__ == "__main__":
    main()
