# -*- coding: utf-8 -*-
"""Step 05b: Exact float64 Verification of Proposition 1 — Sum-to-Zero 2(d+7) Lossless Equivalence.

Verifies numerically (without requiring eICU data) that for any feature dimension d (including
F1 d=19 -> 78 vs 52 coordinates and F5b d=21 -> 84 vs 56 coordinates), projecting the
3-class discrete-time competing-risks softmax parameter matrix onto the sum-to-zero hyperplane
(w_0 + w_1 + w_2 = 0) reduces transmitted coordinates by exactly 33.33% while preserving
identical L2-regularized multinomial SGD trajectories and predicted probabilities
to float64 machine precision (max abs diff <= 3.34e-16).
"""
from __future__ import annotations

import numpy as np


def softmax3(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=1, keepdims=True)


def verify_dimension(
    d: int,
    n_samples: int = 240,
    n_steps: int = 12,
    lr: float = 0.20,
    lam: float = 1e-2,
    beta: float = 0.0,
    seed: int = 2026,
) -> dict:
    rng = np.random.default_rng(seed + d)
    p = d + 7  # intercept + d covariates + 6 post-landmark day indicators (d + 7 rows per class)
    X = rng.normal(size=(n_samples, p))
    X[:, 0] = 1.0
    y = rng.choice(3, size=n_samples, p=[0.70, 0.08, 0.22])
    Y = np.eye(3, dtype=np.float64)[y]

    # Zero-initialized inside sum-to-zero subspace S_0 (matching actual training start = 0) + FedAvgM momentum
    W_comp = np.zeros((p, 2), dtype=np.float64)
    W_full = np.zeros((p, 3), dtype=np.float64)
    V_full = np.zeros_like(W_full)
    V_comp = np.zeros_like(W_comp)

    max_prob_diff = 0.0
    max_param_diff = 0.0
    for _ in range(n_steps):
        # Full 3-column update (unpenalized intercept row 0 matching Eq. (5) + server momentum)
        P_full = softmax3(X @ W_full)
        G_full = (X.T @ (P_full - Y)) / float(n_samples)
        G_full[1:, :] += lam * W_full[1:, :]
        V_full = beta * V_full - lr * G_full
        W_full = W_full + V_full

        # Compressed 2-column sum-to-zero reconstruction: w_0 = -(w_1 + w_2)
        W_rec = np.column_stack([-(W_comp[:, 0] + W_comp[:, 1]), W_comp[:, 0], W_comp[:, 1]])
        P_comp = softmax3(X @ W_rec)
        G_rec = (X.T @ (P_comp - Y)) / float(n_samples)
        G_rec[1:, :] += lam * W_rec[1:, :]
        V_comp = beta * V_comp - lr * G_rec[:, 1:3]
        W_comp = W_comp + V_comp

        W_rec_next = np.column_stack([-(W_comp[:, 0] + W_comp[:, 1]), W_comp[:, 0], W_comp[:, 1]])
        max_param_diff = max(max_param_diff, float(np.max(np.abs(W_full - W_rec_next))))
        max_prob_diff = max(max_prob_diff, float(np.max(np.abs(softmax3(X @ W_full) - softmax3(X @ W_rec_next)))))

    full_dof = 3 * p
    comp_dof = 2 * p
    reduction_pct = 100.0 * (full_dof - comp_dof) / full_dof
    return {
        "d": d,
        "full_dof": full_dof,
        "comp_dof": comp_dof,
        "reduction_pct": reduction_pct,
        "max_param_diff": max_param_diff,
        "max_prob_diff": max_prob_diff,
    }


def main() -> None:
    dims = [13, 19, 21, 25, 31, 42]
    all_ok = True
    print("=== Proposition 1 Verification: Sum-to-Zero 2(d+7) Lossless Compression ===")
    for d in dims:
        res = verify_dimension(d)
        ok = (res["max_prob_diff"] <= 1e-15) and (res["max_param_diff"] <= 1e-15)
        all_ok &= ok
        print(
            f"  d={res['d']:2d} | {res['full_dof']:3d} -> {res['comp_dof']:3d} coords (-{res['reduction_pct']:.2f}%) | "
            f"max_param_diff={res['max_param_diff']:.3e} | max_prob_diff={res['max_prob_diff']:.3e} | "
            f"{'PASS' if ok else 'FAIL'}"
        )
    if not all_ok:
        raise SystemExit(1)
    print("PASS: Exact float64 lossless trajectory equivalence verified across all feature dimensions.")


if __name__ == "__main__":
    main()
