# -*- coding: utf-8 -*-
"""Generate 7 fresh, publication-grade IEEE JBHI figures for the Heart Failure Equity standalone paper.

Strictly reads verified public_summary CSV files (A32, A34a, A35b, A38, A39, A40, A41, A42, A44, A46).
Zero patient/hospital IDs. Zero conference-paper figure reuse.
Exports timestamp-free vector PDF + 300 DPI PNG cleanly spaced for IEEE JBHI double-column layout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "figures_repro"
DOUBLE_W = 7.16

PAL = {
    "navy": "#1B4F72",
    "teal": "#117A65",
    "vermilion": "#C0392B",
    "amber": "#D68910",
    "purple": "#6C3483",
    "slate": "#5D6D7E",
    "sky": "#2E86C1",
    "dark": "#1C2833",
    "grid": "#D5D8DC",
    "soft_navy": "#EBF5FB",
    "soft_teal": "#E8F8F5",
    "soft_red": "#FDEDEC",
    "soft_amber": "#FEF9E7",
    "soft_purple": "#F5EEF8",
}

PDF_META = {
    "CreationDate": None,
    "ModDate": None,
    "Producer": "Matplotlib",
    "Creator": "IEEE JBHI HF Equity Figure Suite",
}


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 7.3,
            "axes.titlesize": 7.9,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.2,
            "axes.labelcolor": PAL["dark"],
            "axes.edgecolor": "#34495E",
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "legend.fontsize": 6.0,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D5D8DC",
            "legend.framealpha": 0.95,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def save_fig(fig: plt.Figure, stem: str, tight: bool = True) -> Tuple[Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = OUT_DIR / f"{stem}.pdf"
    png_p = OUT_DIR / f"{stem}.png"
    kw = {"bbox_inches": "tight", "pad_inches": 0.08} if tight else {}
    fig.savefig(pdf_p, format="pdf", metadata=PDF_META, dpi=300, **kw)
    fig.savefig(png_p, format="png", dpi=300, **kw)
    plt.close(fig)
    return pdf_p, png_p


def card(ax, x, y, w, h, fc, ec, lw=0.95, radius=0.018, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        transform=ax.transAxes, zorder=z,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color="#34495E", lw=1.15, ms=9.5):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
            color=color, transform=ax.transAxes, zorder=4, shrinkA=0, shrinkB=0,
        )
    )


# ---------------------------------------------------------------------------
# 0. Graphical Abstract
# ---------------------------------------------------------------------------
def plot_graphical_abstract():
    setup_style()
    fig = plt.figure(figsize=(DOUBLE_W, 2.95))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    card(ax, 0.012, 0.855, 0.976, 0.120, PAL["navy"], PAL["navy"], lw=0.6, radius=0.014)
    ax.text(0.50, 0.930, "Feature-Contract Bias, Hospital Equity, and Federated Optimization in Critical Care Heart Failure",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color="white")
    ax.text(0.50, 0.880, "eICU Multi-Center HF Network (N=8,826; K=196 Hospitals; 90.8% Non-Teaching; 92.9% <10 Deaths) + Zero-HF Sepsis Verification",
            ha="center", va="center", fontsize=6.0, color="#D6EAF8")

    cols = [
        (0.012, 0.224, PAL["soft_red"], PAL["vermilion"], "1. Feature-Contract Bias",
         ["• F0–F5b coverage cliff", "• 5,106 °F temp rows (11 sites)", "• MAP confounding: 14.4% vs 6.9%",
          "• missind inflates ΔBrier +47%", "• F5a excludes 14/14 non-teach", "  zero-APACHE sites (9.15% mort)"]),
        (0.262, 0.224, PAL["soft_navy"], PAL["navy"], "2. Hospital & LORO Equity",
         ["• <100-bed mort highest (8.74%)", "  yet F4b MAP 2.3% vs 19.8%", "• 4-Region LORO F1: AUC 0.678",
          "  West O/E 1.168 → 1.000 (CITL)", "• Zero-Excl vs Teaching-Only:", "  Zero-APACHE ΔAUC +0.053*"]),
        (0.512, 0.224, PAL["soft_teal"], PAL["teal"], "3. Optimizer Regimes",
         ["• Stateless FedAvgM (1× bytes):", "  4.4× (HF) / 4.1× (Sepsis) gap", "  matches Central (p=0.41/0.98)",
          "• Equal-byte SCAFFOLD (2×):", "  HF −0.0088*; Sepsis −0.0104*", "• E=75, R=10 overshoot boundary"]),
        (0.762, 0.226, PAL["soft_amber"], PAL["amber"], "4. Clinical Utility & Gating",
         ["• 3-knot RCS: HR_max spike &", "  SpO₂ <92% hypoxemia cliff", "• HF DCA (pt=8–10%): 25.1–32.4",
          "  avoided escalations / 100 pts", "• Bidirectional Drift Gate:", "  HF 0 B skip vs Sepsis 140–170 B"]),
    ]

    for x, w, fc, ec, title, bullets in cols:
        card(ax, x, 0.165, w, 0.650, fc, ec, lw=1.0, radius=0.016)
        card(ax, x + 0.006, 0.725, w - 0.012, 0.078, ec, ec, lw=0.4, radius=0.010, z=3)
        ax.text(x + w / 2, 0.764, title, ha="center", va="center", fontsize=6.2, fontweight="bold", color="white", zorder=4)
        y_cur = 0.672
        for line in bullets:
            is_sub = line.startswith("  ")
            ax.text(x + 0.012, y_cur, line, ha="left", va="top",
                    fontsize=5.75, color=PAL["dark"], fontweight="normal" if is_sub else "medium", zorder=4)
            y_cur -= 0.082

    for x_arr in (0.240, 0.490, 0.740):
        arrow(ax, x_arr, 0.49, x_arr + 0.018, 0.49, color=PAL["navy"], lw=1.3, ms=9.5)

    card(ax, 0.012, 0.022, 0.976, 0.112, "#F8FAFC", PAL["slate"], lw=0.8, radius=0.012)
    ax.text(0.50, 0.078,
            "Clinical Governance Takeaway: Anchor universal deployment on zero-lab F1 (98.0% coverage) + zero-exclusion FedAvgM (E≤10);\n"
            "reserve lab-based F5a strictly for verified lab-complete sub-consortia and apply Cochran Q/I²-gated DL-EB recalibration.",
            ha="center", va="center", fontsize=6.1, fontweight="bold", color=PAL["navy"])
    return save_fig(fig, "graphical_abstract", tight=False)


# ---------------------------------------------------------------------------
# 1. Fig. 1: HF Study Design & Six-Definition Sparsity Stability (A35b)
# ---------------------------------------------------------------------------
def plot_fig1():
    setup_style()
    a35 = pd.read_csv(RES_DIR / "A35b_hf_definition_sensitivity/hf_definition_cohort_comparison.csv")
    fig = plt.figure(figsize=(DOUBLE_W, 3.60))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.05], wspace=0.44, left=0.02, right=0.98, top=0.88, bottom=0.14)

    # Panel (a): Study Design & Audit Architecture (well-wrapped inside box borders)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.axis("off")
    ax0.set_title("(a) HF Study Design & Three-Track Audit", fontsize=7.8, fontweight="bold", loc="left", pad=8)

    boxes = [
        (0.02, 0.79, 0.96, 0.19, PAL["soft_navy"], PAL["navy"],
         "eICU-CRD v2.0 Adult First-ICU >24 h\n(94,121 stays / 207 hospitals)\n→ Primary HF: N=8,826, K=196 (Zero Exclusion)"),
        (0.02, 0.54, 0.96, 0.19, "#F8F9F9", PAL["slate"],
         "24 h Landmark → Day 1–7 Competing Risks\n(3-Knot RCS Discrete-Time Cause-Specific)\nDeath 7.98% | Alive Disch 56.23% | Censored 35.79%"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        card(ax0, x, y, w, h, fc, ec, lw=0.85, radius=0.02)
        ax0.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=5.45, color=PAL["dark"], linespacing=1.28)
    arrow(ax0, 0.50, 0.785, 0.50, 0.738, color=PAL["navy"])

    tracks = [
        (0.02, 0.24, 0.30, 0.24, PAL["soft_red"], PAL["vermilion"], "Track 1\nFeature Bias\nF0–F5b Cliff\nPure/Missind"),
        (0.35, 0.24, 0.30, 0.24, PAL["soft_navy"], PAL["sky"], "Track 2\nHospital Equity\n4-Region LORO\nTeach→Comm"),
        (0.68, 0.24, 0.30, 0.24, PAL["soft_teal"], PAL["teal"], "Track 3\nFL Regimes\n4 Opts + Sepsis\n& Drift Gate"),
    ]
    for x, y, w, h, fc, ec, txt in tracks:
        card(ax0, x, y, w, h, fc, ec, lw=0.85, radius=0.02)
        ax0.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=5.35, color=PAL["dark"], fontweight="medium", linespacing=1.25)
        arrow(ax0, x + w / 2, 0.535, x + w / 2, 0.488, color=ec, lw=0.95, ms=8.0)

    card(ax0, 0.02, 0.02, 0.96, 0.16, PAL["soft_amber"], PAL["amber"], lw=0.85, radius=0.02)
    ax0.text(0.50, 0.10, "Hospital-Clustered Bootstrap (B=2,000) & Unseen HospCV\n→ RCS Physiology, DCA Net Benefit & 4 Governance Rules",
             ha="center", va="center", fontsize=5.45, color=PAL["dark"], fontweight="medium", linespacing=1.30)
    for cx in (0.17, 0.50, 0.83):
        arrow(ax0, cx, 0.235, cx, 0.188, color=PAL["amber"], lw=0.95, ms=7.8)

    # Panel (b): 6 HF Definitions + All-Adult Reference Sparsity Stability
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_title("(b) Cross-Definition Event Sparsity", fontsize=7.8, fontweight="bold", loc="left", pad=8)
    label_map = {
        "all_adult_first_icu_24h": "All Adult ICU\n(94,121 / 207h)",
        "narrow_428_i50_anytime": "Narrow Anytime\n(9,847 / 197h)",
        "broad_icd_or_text_0_24": "Broad ICD/Text\n(9,602 / 196h)",
        "broad_icd_only_0_24": "Broad ICD Only\n(8,922 / 196h)",
        "narrow_428_i50_0_24": "Primary HF*\n(8,826 / 196h)",
        "comorbid_non_primary_428_i50_0_24": "Comorbid HF\n(6,499 / 194h)",
        "strict_primary_428_i50_0_24": "Strict Primary\n(2,627 / 175h)",
    }
    order = list(label_map.keys())
    sub = a35.set_index("definition_key").loc[order].reset_index()
    y = np.arange(len(sub))
    h = 0.35
    ax1.barh(y - h / 2, sub["hospitals_lt10_deaths_pct"], height=h, color=PAL["navy"], alpha=0.90, label="<10 Deaths (%)")
    ax1.barh(y + h / 2, sub["hospitals_zero_death_pct"], height=h, color=PAL["vermilion"], alpha=0.85, label="0-Death (%)")

    prim_idx = order.index("narrow_428_i50_0_24")
    ax1.axhspan(prim_idx - 0.48, prim_idx + 0.48, color=PAL["soft_navy"], zorder=0)
    for idx, row in sub.iterrows():
        ax1.text(row["hospitals_lt10_deaths_pct"] + 1.3, idx - h / 2, f"{row['hospitals_lt10_deaths_pct']:.1f}%", va="center", fontsize=5.7, color=PAL["navy"], fontweight="bold" if idx == prim_idx else "normal")
        ax1.text(row["hospitals_zero_death_pct"] + 1.3, idx + h / 2, f"{row['hospitals_zero_death_pct']:.1f}%", va="center", fontsize=5.7, color=PAL["vermilion"])

    ax1.set_yticks(y)
    ax1.set_yticklabels([label_map[k] for k in order], fontsize=5.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 120)
    ax1.set_xlabel("Share of Participating Hospitals (%)")
    ax1.grid(axis="x", linestyle="--", alpha=0.45, color=PAL["grid"])
    ax1.legend(loc="upper right", fontsize=5.8)
    return save_fig(fig, "fig1_hf_study_design_and_definitions")


# ---------------------------------------------------------------------------
# 2. Fig. 2: Feature-Contract Pareto Frontier & Pure vs Missind Confounding (A40)
# ---------------------------------------------------------------------------
def plot_fig2():
    setup_style()
    cov = pd.read_csv(RES_DIR / "A40_feature_pareto/trackA_coverage_cliff.csv").set_index("tier")
    met = pd.read_csv(RES_DIR / "A40_feature_pareto/pareto_metrics_summary.csv")
    paired = pd.read_csv(RES_DIR / "A40_feature_pareto/pareto_paired_vs_F1.csv")
    hcv = met[(met["track"] == "B1_full") & (met["protocol"] == "hospital_cv")].set_index("tier_model")

    fig = plt.figure(figsize=(DOUBLE_W, 3.55))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.58, left=0.08, right=0.98, top=0.87, bottom=0.15)

    # Panel (a): Coverage-Performance-Equity Pareto Frontier
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_title("(a) Coverage–AUROC–Equity Pareto Frontier", fontsize=7.6, fontweight="bold", loc="left", pad=8)

    pts = [
        ("F0_age", "F0_age_cal", "F0 Age (100%)", PAL["slate"], (-46, 8)),
        ("F1_min13_observed", "F1_min13_cal", "F1 Zero-Lab (98.0%)\nPareto Anchor", PAL["teal"], (-74, -22)),
        ("F2_demo_anthro", "F2_demo_anthro_cal", "F2 Demo", PAL["sky"], (-44, -2)),
        ("F3_resp", "F3_resp_pure_cal", "F3 +Resp (86.9%)", PAL["navy"], (-66, 12)),
        ("F4a_temp", "F4a_temp_pure_cal", "F4a +Temp\n(10.4%; 107 excl)", PAL["amber"], (14, -18)),
        ("F4b_map", "F4b_map_pure_cal", "F4b +MAP\n(14.5%; 80 excl)", PAL["purple"], (14, 10)),
        ("F5a_aps_on_F1", "F5a_aps_on_F1_pure_cal", "F5a +APS (85.9%)\n15 excl. (14 0-APACHE)", PAL["vermilion"], (-92, -4)),
    ]
    for ck, mk, lbl, col, (dx, dy) in pts:
        x_v = float(cov.loc[ck, "complete_patients_pct"])
        y_v = float(hcv.loc[mk, "auroc"])
        h_ge50 = int(cov.loc[ck, "hospitals_ge50"])
        size = 30 + 0.55 * h_ge50
        edge = PAL["dark"] if ck in ("F1_min13_observed", "F5a_aps_on_F1") else "white"
        lw = 1.3 if ck in ("F1_min13_observed", "F5a_aps_on_F1") else 0.7
        ax0.scatter(x_v, y_v, s=size, color=col, edgecolor=edge, linewidth=lw, zorder=5)
        ax0.annotate(lbl, (x_v, y_v), xytext=(dx, dy), textcoords="offset points",
                     fontsize=5.55, color=col if col != PAL["amber"] else "#9A6000",
                     fontweight="bold" if ck in ("F1_min13_observed", "F5a_aps_on_F1") else "normal",
                     arrowprops=dict(arrowstyle="-", color="#7F8C8D", lw=0.55))

    pf_x = [float(cov.loc[k, "complete_patients_pct"]) for k in ("F5a_aps_on_F1", "F1_min13_observed", "F0_age")]
    pf_y = [float(hcv.loc[k, "auroc"]) for k in ("F5a_aps_on_F1_pure_cal", "F1_min13_cal", "F0_age_cal")]
    ax0.plot(pf_x, pf_y, linestyle="--", color=PAL["slate"], linewidth=0.85, alpha=0.65, zorder=2)
    ax0.axvspan(0, 22, color=PAL["soft_red"], alpha=0.50, zorder=0)
    ax0.text(11, 0.610, "Severe Exclusion\n(>85% missing)", ha="center", fontsize=5.4, color=PAL["vermilion"], fontweight="bold")

    ax0.set_xlim(0, 108)
    ax0.set_ylim(0.585, 0.772)
    ax0.set_xlabel("Patient Retention (%)  [Size ∝ Hosps ≥50%]")
    ax0.set_ylabel("5-Fold Unseen Hospital-CV AUROC")
    ax0.grid(True, linestyle="--", alpha=0.4, color=PAL["grid"])

    # Panel (b): Pure vs Missind Confounding & B2 Common-Subset Paired Delta-Brier
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_title("(b) Pure vs. Missind & B2 Paired ΔBrier", fontsize=7.6, fontweight="bold", loc="left", pad=8)

    p_hcv = paired[(paired["track"] == "B1_full") & (paired["protocol"] == "hospital_cv") & (paired["ref"] == "F1_min13_cal")].set_index("target")
    p_tst = paired[(paired["track"] == "B1_full") & (paired["protocol"] == "locked_test") & (paired["ref"] == "F1_min13_cal")].set_index("target")
    p_b2 = paired[(paired["track"] == "B2_sub_APS") & (paired["protocol"] == "hospital_cv") & (paired["ref"] == "F1_min13_cal")].set_index("target")

    items = [
        ("F3 +Resp\n(Pure)", p_hcv.loc["F3_resp_pure_cal"], PAL["sky"]),
        ("F4a +Temp\n(Pure)", p_hcv.loc["F4a_temp_pure_cal"], PAL["amber"]),
        ("F4a +Temp\n(Missind Test)", p_tst.loc["F4a_temp_missind_cal"], PAL["vermilion"]),
        ("F4b +MAP\n(Pure)", p_hcv.loc["F4b_map_pure_cal"], PAL["purple"]),
        ("F4b +MAP\n(Missind +47%)", p_hcv.loc["F4b_map_missind_cal"], "#A93226"),
        ("F5a +APS\n(B1 Full)", p_hcv.loc["F5a_aps_on_F1_pure_cal"], PAL["teal"]),
        ("F5a +APS\n(B2 Common)", p_b2.loc["F5a_aps_on_F1_pure_cal"], PAL["navy"]),
    ]
    y_pos = np.arange(len(items))
    for i, (lbl, row, col) in enumerate(items):
        pt = float(row["delta_brier_patient"]) * 1000.0
        lo = float(row["db_pat_ci_lo"]) * 1000.0
        hi = float(row["db_pat_ci_hi"]) * 1000.0
        ax1.errorbar(pt, i, xerr=[[pt - lo], [hi - pt]], fmt="o", color=col, markersize=4.5, capsize=2.3, lw=1.15, zorder=4)
        ax1.text(hi + 0.18, i, f"{pt:+.2f}", va="center", fontsize=5.6, color=col, fontweight="bold")

    ax1.axvline(0.0, color=PAL["dark"], linestyle="--", lw=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x[0] for x in items], fontsize=5.6)
    ax1.invert_yaxis()
    ax1.set_xlim(-1.4, 6.8)
    ax1.set_xlabel("Paired ΔBrier vs. F1 (×10⁻³, Positive = Better)")
    ax1.grid(axis="x", linestyle="--", alpha=0.4, color=PAL["grid"])
    ax1.text(2.85, 2.05, "F4a missind test:\nAUROC −0.0027 vs F1", fontsize=5.2, color=PAL["vermilion"],
             bbox=dict(boxstyle="round,pad=0.2", fc=PAL["soft_red"], ec=PAL["vermilion"], lw=0.5))
    return save_fig(fig, "fig2_hf_feature_pareto_and_confounding")


# ---------------------------------------------------------------------------
# 3. Fig. 3: Flagship A46 Hospital Equity, 4-Region LORO & Fairness
# ---------------------------------------------------------------------------
def plot_fig3():
    setup_style()
    prof = pd.read_csv(RES_DIR / "A46_hf_regional_and_equity_audit/a46_hf_hospital_equity_profile.csv")
    loro = pd.read_csv(RES_DIR / "A46_hf_regional_and_equity_audit/a46_hf_loro_regional_iecv.csv")
    eq = pd.read_csv(RES_DIR / "A46_hf_regional_and_equity_audit/a46_hf_teaching_to_community_equity.csv")
    fair = pd.read_csv(RES_DIR / "A46_hf_regional_and_equity_audit/a46_hf_demographic_subgroup_fairness.csv")

    fig = plt.figure(figsize=(DOUBLE_W, 4.85))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.0, 1.05],
                          wspace=0.62, hspace=0.46, left=0.08, right=0.97, top=0.92, bottom=0.11)

    # Panel (a): Monitoring Disparity vs Mortality by Bed Capacity
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_title("(a) Monitoring Disparity vs. Mortality", fontsize=7.6, fontweight="bold", loc="left", pad=8)
    beds = ["<100", "100 - 249", "250 - 499", ">= 500"]
    bsub = prof[(prof["stratum_group"] == "BedCapacity") & (prof["stratum_value"].isin(beds))].set_index("stratum_value").loc[beds]
    x = np.arange(len(beds))
    w = 0.24
    ax0.bar(x - w, bsub["f1_complete_pct"], width=w, color=PAL["teal"], label="F1 Zero-Lab")
    ax0.bar(x, bsub["f5a_complete_pct"], width=w, color=PAL["sky"], label="F5a +APS")
    ax0.bar(x + w, bsub["f4b_complete_pct"], width=w, color=PAL["vermilion"], label="F4b Inv. MAP")
    ax0.set_xticks(x)
    ax0.set_xticklabels(["<100\n(41h)", "100–249\n(61h)", "250–499\n(35h)", "≥500\n(23h)"], fontsize=5.8)
    ax0.set_ylabel("Feature Completeness (%)")
    ax0.set_ylim(0, 134)
    ax0.grid(axis="y", linestyle="--", alpha=0.4, color=PAL["grid"])
    ax0.annotate("2.34% vs 19.77%\n(8.45× gap)", xy=(0 + w, 3.0), xytext=(0.48, 34),
                 fontsize=5.2, color=PAL["vermilion"], fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["vermilion"], lw=0.45, alpha=0.94),
                 arrowprops=dict(arrowstyle="->", color=PAL["vermilion"], lw=0.75))

    ax0b = ax0.twinx()
    ax0b.spines["top"].set_visible(False)
    ax0b.plot(x, bsub["mortality_pct"], color=PAL["dark"], marker="D", markersize=4.0, lw=1.2, label="7d Mortality")
    for xi, mv in enumerate(bsub["mortality_pct"]):
        ax0b.text(xi, mv + 0.35, f"{mv:.2f}%", ha="center", fontsize=5.3, color=PAL["dark"], fontweight="bold")
    ax0b.set_ylabel("7-Day Mortality (%)", color=PAL["dark"])
    ax0b.set_ylim(5.5, 11.4)
    h1, l1 = ax0.get_legend_handles_labels()
    h2, l2 = ax0b.get_legend_handles_labels()
    ax0.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=5.1, handlelength=1.1, columnspacing=0.6, borderpad=0.25)

    # Panel (b): Zero-Exclusion Federated Gain vs Academic/Large-Only Training
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_title("(b) Zero-Exclusion Equity Gain (ΔAUROC)", fontsize=7.6, fontweight="bold", loc="left", pad=8)
    sel_eq = [
        ("Non-Teaching\nvs Teach-Only", eq[(eq["comparison_regime"] == "ZeroExclusion_FedAvgM_vs_TeachingOnly") & (eq["target_stratum"] == "All Non-Teaching")].iloc[0], PAL["navy"]),
        ("Non-Teach ≥250b\nvs Teach-Only", eq[(eq["comparison_regime"] == "ZeroExclusion_FedAvgM_vs_TeachingOnly") & (eq["target_stratum"] == "Non-Teaching >=250 beds")].iloc[0], PAL["sky"]),
        ("Zero-APACHE\nvs Teach-Only", eq[(eq["comparison_regime"] == "ZeroExclusion_FedAvgM_vs_TeachingOnly") & (eq["target_stratum"] == "Non-Teaching Zero-APACHE")].iloc[0], PAL["vermilion"]),
        ("Comm. <100b†\nvs Large-Only", eq[(eq["comparison_regime"] == "ZeroExclusion_FedAvgM_vs_Large250PlusOnly") & (eq["target_stratum"] == "Community <100 beds (all)")].iloc[0], PAL["teal"]),
        ("Comm. <250b\nvs Large-Only", eq[(eq["comparison_regime"] == "ZeroExclusion_FedAvgM_vs_Large250PlusOnly") & (eq["target_stratum"] == "Community <250 beds (all)")].iloc[0], PAL["purple"]),
    ]
    y1 = np.arange(len(sel_eq))
    for i, (lbl, row, col) in enumerate(sel_eq):
        da = float(row["delta_auroc"])
        lo = float(row["dauc_ci_lo"])
        hi = float(row["dauc_ci_hi"])
        p_a = float(row["dauc_p"])
        ax1.errorbar(da, i, xerr=[[da - lo], [hi - da]], fmt="s", color=col, markersize=4.3, capsize=2.2, lw=1.1)
        star = "*" if p_a < 0.05 else ""
        ax1.text(hi + 0.004, i, f"{da:+.3f} (p={p_a:.3f}){star}", va="center", fontsize=5.2, color=col, fontweight="bold" if p_a < 0.05 else "normal")
    ax1.axvline(0.0, color=PAL["dark"], linestyle="--", lw=0.8)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([x[0] for x in sel_eq], fontsize=5.5)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.015, 0.175)
    ax1.set_ylim(4.65, -0.55)
    ax1.set_xlabel("Paired ΔAUROC  (†<100b ΔBrier +0.00101, p=0.001)")
    ax1.grid(axis="x", linestyle="--", alpha=0.4, color=PAL["grid"])

    # Panel (c): Four-Region LORO IECV Calibration (O/E Ratio)
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_title("(c) Four-Region LORO Calibration (O/E)", fontsize=7.6, fontweight="bold", loc="left", pad=8)
    regs = ["Midwest", "South", "West", "Northeast", "Pooled_4Regions"]
    rlbls = ["Midwest\n(68h)", "South\n(53h)", "West\n(40h)", "NE\n(13h)", "Pooled\n(174h)"]
    xr = np.arange(len(regs))
    for offset, mname, col, mk, lbl in [
        (-0.18, "FedAvgM_F1_zeroshot", PAL["navy"], "o", "F1 Zero-Shot"),
        (0.0, "FedAvgM_F1_citl_oof", PAL["teal"], "s", "F1 + OOF CITL"),
        (0.18, "FedAvgM_F5a_obs_only", PAL["vermilion"], "^", "F5a (Obs Only)"),
    ]:
        sub = loro[loro["model"] == mname].set_index("heldout_region").loc[regs]
        pts_oe = sub["o_over_e"].to_numpy()
        lo_oe = pts_oe - sub["oe_ci_lo"].to_numpy()
        hi_oe = sub["oe_ci_hi"].to_numpy() - pts_oe
        ax2.errorbar(xr + offset, pts_oe, yerr=[lo_oe, hi_oe], fmt=mk, color=col, markersize=4.2, capsize=1.9, lw=1.0, label=lbl)
    ax2.axhline(1.0, color=PAL["dark"], linestyle="--", lw=0.85)
    ax2.axhspan(0.95, 1.05, color=PAL["soft_teal"], alpha=0.45, zorder=0)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(rlbls, fontsize=5.8)
    ax2.set_ylim(0.62, 1.46)
    ax2.set_ylabel("Observed / Expected (O/E) Ratio")
    ax2.grid(axis="y", linestyle="--", alpha=0.4, color=PAL["grid"])
    ax2.legend(loc="lower left", fontsize=5.3)
    ax2.annotate("West: 1.168 → 1.000", xy=(2.0, 1.00), xytext=(0.55, 1.36),
                 fontsize=5.3, color=PAL["teal"], fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=0.75))

    # Panel (d): Demographic & Zero-APACHE Subgroup Fairness (F1 vs F5a_pure)
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_title("(d) Demographic & Zero-APACHE Fairness", fontsize=7.6, fontweight="bold", loc="left", pad=8)
    fhcv = fair[fair["cohort_scope"] == "A39_A40_HCV_6168"]
    sgs = [
        ("Sex", "Female", "Female"),
        ("Sex", "Male", "Male"),
        ("Age", "<65", "<65 y"),
        ("Age", "65-79", "65–79 y"),
        ("Age", ">=80", "≥80 y"),
        ("APACHEStatus", "APACHE-Reporting Hospitals (182)", "APACHE\n(182h)"),
        ("APACHEStatus", "Zero-APACHE Hospitals (14)", "0-APACHE\n(14h)"),
    ]
    xs3 = np.arange(len(sgs))
    w3 = 0.34
    f1_vals, f5_vals = [], []
    for axis_k, val_k, _ in sgs:
        f1_vals.append(float(fhcv[(fhcv["model"] == "A39_FedAvgM_F1_cal") & (fhcv["subgroup_axis"] == axis_k) & (fhcv["subgroup_value"] == val_k)]["auroc"].iloc[0]))
        f5_vals.append(float(fhcv[(fhcv["model"] == "A40_F5a_aps_pure_cal") & (fhcv["subgroup_axis"] == axis_k) & (fhcv["subgroup_value"] == val_k)]["auroc"].iloc[0]))
    ax3.bar(xs3 - w3 / 2, f1_vals, width=w3, color=PAL["navy"], label="F1 FedAvgM (Zero-Lab)")
    ax3.bar(xs3 + w3 / 2, f5_vals, width=w3, color=PAL["amber"], label="F5a +APS (Imputed)")
    ax3.set_xticks(xs3)
    ax3.set_xticklabels([x[2] for x in sgs], fontsize=5.3)
    ax3.set_ylim(0.55, 0.855)
    ax3.set_ylabel("Unseen Hospital-CV AUROC")
    ax3.grid(axis="y", linestyle="--", alpha=0.4, color=PAL["grid"])
    ax3.legend(loc="upper left", fontsize=5.2)
    ax3.annotate("F5a collapse:\nAUC 0.628, O/E 1.252", xy=(6 + w3 / 2, 0.630), xytext=(4.35, 0.785),
                 fontsize=5.2, color=PAL["vermilion"], fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.18", fc=PAL["soft_red"], ec=PAL["vermilion"], lw=0.45),
                 arrowprops=dict(arrowstyle="->", color=PAL["vermilion"], lw=0.8))
    return save_fig(fig, "fig3_hf_hospital_equity_and_loro")


# ---------------------------------------------------------------------------
# 4. Fig. 4: HF & Cross-Syndrome Sepsis Optimizer Regimes (A39 + A44)
# ---------------------------------------------------------------------------
def plot_fig4():
    setup_style()
    hf_m = pd.read_csv(RES_DIR / "A39_hf_optimizers/optimizer_metrics_summary.csv")
    sp_m = pd.read_csv(RES_DIR / "A44_sepsis_optimizers/sepsis_optimizer_metrics_summary.csv")

    fig = plt.figure(figsize=(DOUBLE_W, 3.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.30, left=0.08, right=0.98, top=0.87, bottom=0.22)

    # Panel (a)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_title("(a) Standard Regime (E=5, R=150)", fontsize=7.6, fontweight="bold", loc="left", pad=8)
    opts = [
        ("FedAvg\n(1×)", "E5_q100_fedavg_R150_cal"),
        ("FedProx\n(1×)", "E5_q100_fedprox_R150_cal"),
        ("FedAvgM\n(1×)", "E5_q100_fedavgm_R150_cal"),
        ("SCAFFOLD\n(2×)", "E5_q100_scaffold_R150_cal"),
        ("Central\nRef", "central_cal"),
    ]
    hf_h = hf_m[hf_m["protocol"] == "hospital_cv"].set_index("model_spec")
    sp_h = sp_m[sp_m["protocol"] == "hospital_cv"].set_index("model_spec")
    x = np.arange(len(opts))
    w = 0.34
    hf_a = [float(hf_h.loc[k, "auroc"]) for _, k in opts]
    sp_a = [float(sp_h.loc[k, "auroc"]) for _, k in opts]
    ax0.bar(x - w / 2, hf_a, width=w, color=PAL["navy"], alpha=0.9, label="Primary HF (I²=0%)")
    ax0.bar(x + w / 2, sp_a, width=w, color=PAL["teal"], alpha=0.88, label="Sepsis Verif. (I²=34.9%)")
    for i, (va, vb) in enumerate(zip(hf_a, sp_a)):
        ax0.text(i - w / 2, va + 0.0018, f"{va:.4f}", ha="center", va="bottom", fontsize=5.0, rotation=90, color=PAL["navy"])
        ax0.text(i + w / 2, vb + 0.0018, f"{vb:.4f}", ha="center", va="bottom", fontsize=5.0, rotation=90, color=PAL["teal"])
    ax0.set_xticks(x)
    ax0.set_xticklabels([o[0] for o in opts], fontsize=5.7)
    ax0.set_ylim(0.655, 0.750)
    ax0.set_ylabel("5-Fold Unseen Hospital-CV AUROC")
    ax0.grid(axis="y", linestyle="--", alpha=0.4, color=PAL["grid"])
    ax0.legend(loc="upper left", fontsize=5.5)

    # Panel (b)
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_title("(b) Equal-Byte Gap & Low-Freq Overshoot", fontsize=7.6, fontweight="bold", loc="left", pad=8)

    regimes = [
        ("HF Eq-B\nFedAvg", float(hf_h.loc["E5_q100_fedavg_R60_raw", "auroc"]), float(hf_h.loc["E5_q100_fedavg_R60_raw", "cal_slope"]), PAL["navy"]),
        ("HF Eq-B\nSCAFFOLD", float(hf_h.loc["E5_q100_scaffold_R30_raw", "auroc"]), float(hf_h.loc["E5_q100_scaffold_R30_raw", "cal_slope"]), PAL["amber"]),
        ("HF E=75\nFedAvg", float(hf_h.loc["E75_R10_fedavg_raw", "auroc"]), float(hf_h.loc["E75_R10_fedavg_raw", "cal_slope"]), PAL["sky"]),
        ("HF E=75\nFedAvgM*", float(hf_h.loc["E75_R10_fedavgm_raw", "auroc"]), float(hf_h.loc["E75_R10_fedavgm_raw", "cal_slope"]), PAL["vermilion"]),
        ("Sep E=75\nFedAvg", float(sp_h.loc["E75_R10_fedavg_raw", "auroc"]), float(sp_h.loc["E75_R10_fedavg_raw", "cal_slope"]), PAL["teal"]),
        ("Sep E=75\nFedAvgM*", float(sp_h.loc["E75_R10_fedavgm_raw", "auroc"]), float(sp_h.loc["E75_R10_fedavgm_raw", "cal_slope"]), "#922B21"),
    ]
    xr = np.arange(len(regimes))
    ax1.bar(xr, [r[2] for r in regimes], width=0.54, color=[r[3] for r in regimes], alpha=0.88)
    ax1.axhline(1.0, color=PAL["dark"], linestyle="--", lw=0.85, label="Ideal Slope = 1.0")
    ax1.axhspan(0.90, 1.10, color=PAL["soft_teal"], alpha=0.4, zorder=0)
    for i, (lbl, auc_v, sl_v, col) in enumerate(regimes):
        ax1.text(i, sl_v + 0.025, f"{sl_v:.3f}\n({auc_v:.3f})", ha="center", va="bottom", fontsize=5.0, color=col, fontweight="bold" if "*" in lbl else "normal")
    ax1.set_xticks(xr)
    ax1.set_xticklabels([r[0] for r in regimes], fontsize=5.3)
    ax1.set_ylim(0.55, 1.38)
    ax1.set_ylabel("Calibration Slope [Parentheses: AUROC]")
    ax1.grid(axis="y", linestyle="--", alpha=0.4, color=PAL["grid"])
    ax1.legend(loc="upper right", fontsize=5.5)
    return save_fig(fig, "fig4_hf_optimizer_regimes")


# ---------------------------------------------------------------------------
# 5. Fig. 5: HF 3-Knot RCS Physiology & Clinical DCA Utility (A38)
# ---------------------------------------------------------------------------
def plot_fig5():
    setup_style()
    rcs = pd.read_csv(RES_DIR / "A38_hf_dca_rcs/spline_partial_effects.csv")
    dca = pd.read_csv(RES_DIR / "A38_hf_dca_rcs/dca_curves_grid.csv")
    haz = pd.read_csv(RES_DIR / "A38_hf_dca_rcs/time_baseline_hazard_summary.csv")

    fig = plt.figure(figsize=(DOUBLE_W, 4.45))
    gs_top = fig.add_gridspec(1, 3, left=0.09, right=0.92, top=0.92, bottom=0.56, wspace=0.28)
    gs_bot = fig.add_gridspec(1, 2, left=0.09, right=0.90, top=0.42, bottom=0.11, wspace=0.34)

    rcs_specs = [
        ("age", "(a) Age (years)", PAL["navy"]),
        ("heartrate_max", "(b) Max Heart Rate (bpm)", PAL["vermilion"]),
        ("sao2_min", "(c) Minimum SpO₂ (%)", PAL["teal"]),
    ]
    for idx, (var, title, col) in enumerate(rcs_specs):
        ax = fig.add_subplot(gs_top[0, idx])
        sub = rcs[rcs["variable"] == var].sort_values("value")
        ax.plot(sub["value"], sub["pd_cif_mean"] * 100.0, color=col, lw=1.6, label="Marginal 7d CIF")
        ax.fill_between(sub["value"], sub["pd_cif_p25"] * 100.0, sub["pd_cif_p75"] * 100.0, color=col, alpha=0.18, label="IQR (P25–P75)")
        for knot_col in ("knot_t1_p10", "knot_t2_p50", "knot_t3_p90"):
            kv = float(sub[knot_col].iloc[0])
            ax.axvline(kv, color=PAL["slate"], linestyle=":", lw=0.7, alpha=0.7)
        ax.set_title(title, fontsize=7.4, fontweight="bold", pad=5)
        ax.set_ylabel("7-Day Mortality CIF (%)" if idx == 0 else "")
        ax.grid(True, linestyle="--", alpha=0.35, color=PAL["grid"])
        if idx == 0:
            ax.legend(loc="upper left", fontsize=5.3)

    # Bottom-left (d): HF DCA Net Benefit
    ax_dca = fig.add_subplot(gs_bot[0, 0])
    ax_dca.set_title("(d) HF Decision Curve Analysis", fontsize=7.5, fontweight="bold", loc="left", pad=6)
    sub_hcv = dca[(dca["cohort"] == "eicu_hospital_cv") & (dca["threshold"] >= 0.02) & (dca["threshold"] <= 0.22)]
    sub_tst = dca[(dca["cohort"] == "eicu_locked_test") & (dca["threshold"] >= 0.02) & (dca["threshold"] <= 0.22)]

    for mcode, lbl, col, ls, lw, df_src in [
        ("Treat_All", "Treat All", PAL["slate"], "--", 1.0, sub_hcv),
        ("M3_cr_spline_fedavg_nested_cal", "Fed F1 (HospCV)", PAL["navy"], "-", 1.6, sub_hcv),
        ("RSF_nested_cal", "Central RSF (HospCV)", PAL["purple"], ":", 1.3, sub_hcv),
        ("M3_cr_spline_fedavg_C01_cal", "Fed F1 (Test)", PAL["teal"], "-", 1.35, sub_tst),
        ("L1b_local_C01_fb_raw", "Local-Only (Test)", PAL["vermilion"], "-.", 1.15, sub_tst),
    ]:
        s = df_src[df_src["model"] == mcode].sort_values("threshold")
        if len(s) > 0:
            ax_dca.plot(s["threshold"] * 100.0, s["net_benefit"], color=col, linestyle=ls, lw=lw, label=lbl)
    ax_dca.axhline(0.0, color=PAL["dark"], lw=0.7, linestyle=":")
    ax_dca.axvspan(8.0, 10.0, color=PAL["soft_teal"], alpha=0.55, zorder=0)
    ax_dca.text(9.0, 0.044, "pt=8–10%\n25.1–32.4\navoided/100", ha="center", fontsize=5.3, color=PAL["teal"], fontweight="bold")
    ax_dca.set_xlim(2, 22)
    ax_dca.set_ylim(-0.025, 0.062)
    ax_dca.set_xlabel("Clinical Risk Threshold pt (%)")
    ax_dca.set_ylabel("Clinical Net Benefit")
    ax_dca.grid(True, linestyle="--", alpha=0.35, color=PAL["grid"])
    ax_dca.legend(loc="upper right", fontsize=5.2)

    # Bottom-right (e): Day 1-7 Competing-Risks Dynamics
    ax_haz = fig.add_subplot(gs_bot[0, 1])
    ax_haz.set_title("(e) Day 1–7 Competing-Risks Dynamics", fontsize=7.5, fontweight="bold", loc="left", pad=6)
    days = haz["icu_post_landmark_day"].to_numpy()
    ax_haz.plot(days, haz["raw_cum_cif_death"] * 100.0, color=PAL["vermilion"], marker="o", markersize=4.0, lw=1.5, label="Cum. Death CIF (%)")
    ax_haz.set_xlabel("Post-Landmark Day (Day 1 = 24–48 h)")
    ax_haz.set_ylabel("Cum. Death CIF (%)", color=PAL["vermilion"])
    ax_haz.set_xticks(days)
    ax_haz.set_ylim(0, 9.5)
    ax_haz.grid(True, linestyle="--", alpha=0.35, color=PAL["grid"])

    ax_haz2 = ax_haz.twinx()
    ax_haz2.spines["top"].set_visible(False)
    ax_haz2.bar(days, haz["raw_cum_cif_alive_discharge"] * 100.0, width=0.45, color=PAL["sky"], alpha=0.28, label="Cum. Alive Discharge (%)")
    ax_haz2.set_ylabel("Cum. Alive Discharge (%)", color=PAL["sky"])
    ax_haz2.set_ylim(0, 70)
    h1, l1 = ax_haz.get_legend_handles_labels()
    h2, l2 = ax_haz2.get_legend_handles_labels()
    ax_haz.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=5.3)
    return save_fig(fig, "fig5_hf_rcs_physiology_and_dca")


# ---------------------------------------------------------------------------
# 6. Fig. 6: Cross-Syndrome Zero-Death Paradox & Bidirectional Drift Gate (A42)
# ---------------------------------------------------------------------------
def plot_fig6():
    setup_style()
    a42 = pd.read_csv(RES_DIR / "A42_drift_gate_repair/a42_drift_repair_paired_vs_global.csv")

    fig = plt.figure(figsize=(DOUBLE_W, 3.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.95, 1.20], wspace=0.52, left=0.14, right=0.98, top=0.87, bottom=0.16)

    # Panel (a): Load zero-death paradox rows dynamically from results/ CSVs
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_title("(a) Zero-Death Paradox: CV vs. Test", fontsize=7.5, fontweight="bold", loc="left", pad=8)
    a32 = pd.read_csv(RES_DIR / "A32_hospital_heterogeneity/stratified_gain_and_gap.csv")
    a34a = pd.read_csv(RES_DIR / "A34a_final_test_eval/test_stratified_subgroups.csv")
    a41 = pd.read_csv(RES_DIR / "A41_sepsis_cohort/sepsis_sparsity_stratification.csv")

    r_hf_w0 = a32[(a32["protocol"] == "within_cv") & (a32["stratum_label"] == "0_deaths") & (a32["contrast_label"] == "collab_gain_local_to_fed_spline_cal")].iloc[0]
    r_hf_t0 = a34a[(a34a["protocol"] == "dev7495_to_test1331") & (a34a["stratum_label"] == "0_deaths") & (a34a["contrast_label"] == "collab_gain_local_to_fed_spline_cal")].iloc[0]
    r_hf_t10 = a34a[(a34a["protocol"] == "dev7495_to_test1331") & (a34a["stratum_label"] == "lt_10_deaths") & (a34a["contrast_label"] == "collab_gain_local_to_fed_spline_cal")].iloc[0]
    r_sp_w0 = a41[(a41["cohort"] == "sepsis_zero_hf_primary") & (a41["protocol"] == "within_cv") & (a41["stratum"] == "0_deaths")].iloc[0]
    r_sp_t0 = a41[(a41["cohort"] == "sepsis_zero_hf_primary") & (a41["protocol"] == "locked_test") & (a41["stratum"] == "0_deaths")].iloc[0]
    r_sp_t10 = a41[(a41["cohort"] == "sepsis_zero_hf_primary") & (a41["protocol"] == "locked_test") & (a41["stratum"] == "lt10_deaths_all")].iloc[0]

    cats = [
        ("HF 0-Death\nWithin-CV", float(r_hf_w0["diff_patient"]), float(r_hf_w0["ci95_low_patient"]), float(r_hf_w0["ci95_high_patient"]), PAL["vermilion"]),
        ("HF 0-Death\nHeld-Out Test", float(r_hf_t0["diff_patient"]), float(r_hf_t0["ci95_low_patient"]), float(r_hf_t0["ci95_high_patient"]), PAL["navy"]),
        ("HF <10-Death\nHeld-Out Test", float(r_hf_t10["diff_patient"]), float(r_hf_t10["ci95_low_patient"]), float(r_hf_t10["ci95_high_patient"]), PAL["sky"]),
        ("Sepsis 0-Death\nWithin-CV", float(r_sp_w0["total_gain_db_pat"]), float(r_sp_w0["total_gain_ci_lo"]), float(r_sp_w0["total_gain_ci_hi"]), "#922B21"),
        ("Sepsis 0-Death\nLocked Test", float(r_sp_t0["total_gain_db_pat"]), float(r_sp_t0["total_gain_ci_lo"]), float(r_sp_t0["total_gain_ci_hi"]), PAL["teal"]),
        ("Sepsis <10-Death\nLocked Test", float(r_sp_t10["total_gain_db_pat"]), float(r_sp_t10["total_gain_ci_lo"]), float(r_sp_t10["total_gain_ci_hi"]), "#145A32"),
    ]
    y0 = np.arange(len(cats))
    for i, (_, pt, lo, hi, col) in enumerate(cats):
        ax0.errorbar(pt * 1000, i, xerr=[[(pt - lo) * 1000], [(hi - pt) * 1000]], fmt="o", color=col, markersize=4.2, capsize=2.2, lw=1.15)
        if pt < 0:
            ax0.text(3.0, i, f"{pt * 1000:+.1f}", va="center", ha="left", fontsize=5.4, color=col, fontweight="bold")
        else:
            ax0.text(hi * 1000 + 2.0, i, f"{pt * 1000:+.1f}", va="center", ha="left", fontsize=5.4, color=col, fontweight="bold")
    ax0.axvline(0.0, color=PAL["dark"], linestyle="--", lw=0.85)
    ax0.axvspan(-24, 0, color=PAL["soft_red"], alpha=0.38, zorder=0)
    ax0.set_yticks(y0)
    ax0.set_yticklabels([c[0] for c in cats], fontsize=5.6)
    ax0.invert_yaxis()
    ax0.set_xlim(-24, 96)
    ax0.set_xlabel("ΔBrier = Local − FL (×10⁻³, + = FL Gain)")
    ax0.grid(axis="x", linestyle="--", alpha=0.4, color=PAL["grid"])

    # Panel (b)
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_title("(b) Bidirectional Drift Gate vs. Blind Updates", fontsize=7.5, fontweight="bold", loc="left", pad=8)

    def get_row(cohort, proto, scope, tgt):
        m = (a42["cohort"] == cohort) & (a42["protocol"] == proto) & (a42["scope"] == scope) & (a42["target"] == tgt)
        return a42[m].iloc[0]

    a42_flag = pd.read_csv(RES_DIR / "A42_drift_gate_repair/a42_flagged_site_summary.csv")
    hf_val_gate = a42_flag[
        (a42_flag["cohort"] == "hf_primary_control") & (a42_flag["protocol"] == "within_cv_to_validation")
    ].iloc[0]
    hf_val_eb_m = (
        (a42["cohort"] == "hf_primary_control")
        & (a42["protocol"] == "within_cv_to_validation")
        & (a42["scope"] == "all_sites")
        & (a42["target"] == "Gated_1Scalar_EB")
    )
    if hf_val_eb_m.any():
        hf_val_eb_vals = a42[hf_val_eb_m].iloc[0][["delta_brier_patient", "db_pat_ci_lo", "db_pat_ci_hi"]].to_list()
    else:
        assert int(hf_val_gate["n_flagged_sites"]) == 0, "Expected 0 flagged sites on HF val when Gated_1Scalar_EB equals Frozen_Global"
        hf_val_eb_vals = [0.0, 0.0, 0.0]

    rows = [
        ("HF Val (Neg)\nGated EB (0 B)", *hf_val_eb_vals, PAL["teal"], "0 B (0 harm)"),
        ("HF Val (Neg)\nBlind MLE", *get_row("hf_primary_control", "within_cv_to_validation", "all_sites", "Blind_AllSite_1Scalar_MLE")[["delta_brier_patient", "db_pat_ci_lo", "db_pat_ci_hi"]].to_list(), PAL["vermilion"], "AUC −0.086*"),
        ("HF Test (Neg)\nBlind MLE", *get_row("hf_primary_control", "dev_to_heldout_test_preqc", "all_sites", "Blind_AllSite_1Scalar_MLE")[["delta_brier_patient", "db_pat_ci_lo", "db_pat_ci_hi"]].to_list(), "#922B21", "AUC −0.067*"),
        ("Sepsis Val\nGated EB (140 B)", *get_row("sepsis_zero_hf_primary", "within_cv_to_validation", "all_sites", "Gated_1Scalar_EB")[["delta_brier_patient", "db_pat_ci_lo", "db_pat_ci_hi"]].to_list(), PAL["teal"], "p=0.005*"),
        ("Sepsis Test\nGated EB (170 B)", *get_row("sepsis_zero_hf_primary", "dev_to_locked_test", "all_sites", "Gated_1Scalar_EB")[["delta_brier_patient", "db_pat_ci_lo", "db_pat_ci_hi"]].to_list(), PAL["navy"], "p=0.082 (V5: .047*)"),
        ("Sepsis Test\nBlind MLE", *get_row("sepsis_zero_hf_primary", "dev_to_locked_test", "all_sites", "Blind_AllSite_1Scalar_MLE")[["delta_brier_patient", "db_pat_ci_lo", "db_pat_ci_hi"]].to_list(), PAL["vermilion"], "p=0.020* harm"),
        ("Sepsis Test\nBlind Ditto", *get_row("sepsis_zero_hf_primary", "dev_to_locked_test", "all_sites", "Blind_Ditto_lam1.0")[["delta_brier_patient", "db_pat_ci_lo", "db_pat_ci_hi"]].to_list(), PAL["purple"], "overfit"),
    ]
    y1 = np.arange(len(rows))
    for i, (_, pt, lo, hi, col, tag) in enumerate(rows):
        ax1.errorbar(pt * 1000, i, xerr=[[(pt - lo) * 1000], [(hi - pt) * 1000]], fmt="s", color=col, markersize=4.3, capsize=2.2, lw=1.15)
        x_txt = max(hi * 1000 + 0.22, 0.22)
        ax1.text(x_txt, i, tag, va="center", fontsize=5.3, color=col, fontweight="bold" if "*" in tag or "0 harm" in tag else "normal")
    ax1.axvline(0.0, color=PAL["dark"], linestyle="--", lw=0.85)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=5.5)
    ax1.invert_yaxis()
    ax1.set_xlim(-5.0, 4.9)
    ax1.set_xlabel("Paired ΔBrier vs. Frozen Global (×10⁻³, + = Gain)")
    ax1.grid(axis="x", linestyle="--", alpha=0.4, color=PAL["grid"])
    return save_fig(fig, "fig6_cross_syndrome_drift_and_paradox")


def main():
    global RES_DIR, OUT_DIR
    parser = argparse.ArgumentParser(description="Reproduce IEEE JBHI publication figures from aggregate results/ CSVs")
    parser.add_argument("--results-dir", type=str, default=str(ROOT / "results"), help="Directory containing aggregate results CSV subfolders")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "figures_repro"), help="Output directory for reproduced PDF/PNG figures")
    args = parser.parse_args()
    RES_DIR = Path(args.results_dir).expanduser().resolve()
    OUT_DIR = Path(args.out_dir).expanduser().resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    builders = [
        ("graphical_abstract", plot_graphical_abstract),
        ("fig1_hf_study_design_and_definitions", plot_fig1),
        ("fig2_hf_feature_pareto_and_confounding", plot_fig2),
        ("fig3_hf_hospital_equity_and_loro", plot_fig3),
        ("fig4_hf_optimizer_regimes", plot_fig4),
        ("fig5_hf_rcs_physiology_and_dca", plot_fig5),
        ("fig6_cross_syndrome_drift_and_paradox", plot_fig6),
    ]
    manifest = {}
    sha_lines = []
    for name, fn in builders:
        pdf_p, png_p = fn()
        for fp in (pdf_p, png_p):
            h = hashlib.sha256(fp.read_bytes()).hexdigest()
            manifest[fp.name] = {"bytes": fp.stat().st_size, "sha256": h}
            sha_lines.append(f"{h}  {fp.name}")
        print(f"[OK] {name} -> PDF ({pdf_p.stat().st_size:,} B) + PNG ({png_p.stat().st_size:,} B)")
    (OUT_DIR / "checksums.sha256").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    (OUT_DIR / "figures_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
