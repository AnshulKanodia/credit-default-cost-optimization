"""Phase 6: Generate all 7 publication-ready IEEE figures (vector .pdf + 300-DPI .png).

Outputs written to `plots/`:
  - fig1_data_audit_diagnostics.(pdf|png)
  - fig2_cost_vs_threshold.(pdf|png)
  - fig3_precision_recall_curves.(pdf|png)
  - fig4_calibration_reliability.(pdf|png)
  - fig5_sensitivity_curve.(pdf|png)
  - fig6_cost_savings_bars.(pdf|png)
  - fig7_cross_regime_comparison.(pdf|png)

Usage:
  python -m src.plotting
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    CLEANED_CSV_PATH,
    CONTINUOUS_MONETARY_COLS,
    PLOTS_DIR,
    RAW_XLS_PATH,
    RESULTS_DIR,
)
from src.cost_optimization import FIXED_C_FN, FIXED_C_FP, cost_sweep_curve, total_cost
from src.metrics import expected_calibration_error

# Consistent colorblind-safe IEEE palette
PALETTE = {
    "navy": "#1B365D",
    "blue": "#2E86AB",
    "teal": "#117A65",
    "orange": "#D97706",
    "red": "#C0392B",
    "purple": "#6D28D9",
    "gray": "#64748B",
    "lightgray": "#CBD5E1",
}


def setup_ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def _save(fig: plt.Figure, stem: str) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS_DIR / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(PLOTS_DIR / f"{stem}.png", format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved {stem}.pdf & {stem}.png")


def plot_fig1_cleaning_diagnostics() -> None:
    df_raw = pd.read_excel(RAW_XLS_PATH, header=1)
    df_clean = pd.read_csv(CLEANED_CSV_PATH)
    df_log = pd.read_csv(CLEANED_CSV_PATH.parent / "credit_card_default_log_transformed.csv")

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))

    cols = CONTINUOUS_MONETARY_COLS
    raw_sk = [abs(float(df_clean[c].skew())) for c in cols]
    log_sk = [abs(float(df_log[c].skew())) for c in cols]
    y_pos = np.arange(len(cols))
    h = 0.38
    axes[0].barh(y_pos + h / 2, raw_sk, height=h, color=PALETTE["red"], alpha=0.88, label="Raw |Skew|")
    axes[0].barh(y_pos - h / 2, log_sk, height=h, color=PALETTE["blue"], alpha=0.88, label="log1p |Skew|")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(cols, fontsize=6.6)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("|Sample Skewness|")
    axes[0].set_title("(a) Monetary Skewness")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower right", frameon=True)

    p2 = df_clean["PAY_AMT2"]
    axes[1].hist(np.log1p(p2), bins=38, color=PALETTE["blue"], edgecolor="white", linewidth=0.25, alpha=0.9)
    med_pos = p2[p2 > 0].median()
    axes[1].axvline(np.log1p(med_pos), color=PALETTE["red"], linestyle="--", linewidth=1.2,
                    label=f"Non-zero median ({med_pos:,.0f})")
    axes[1].set_title(f"(b) PAY_AMT2 Post-log1p (30.44→{df_log['PAY_AMT2'].skew():.2f})")
    axes[1].set_xlabel(r"$\ln(1 + \mathrm{PAY\_AMT2})$ [TWD]")
    axes[1].set_ylabel("Client Count")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper right", frameon=True, fontsize=6.6)

    edu_raw = df_raw["EDUCATION"].value_counts().sort_index()
    edu_cln = df_clean["EDUCATION"].value_counts().sort_index()
    codes = sorted(set(edu_raw.index) | set(edu_cln.index))
    x = np.arange(len(codes))
    w = 0.38
    axes[2].bar(x - w / 2, [edu_raw.get(c, 0) for c in codes], width=w, color=PALETTE["gray"], label="Raw")
    axes[2].bar(x + w / 2, [edu_cln.get(c, 0) for c in codes], width=w, color=PALETTE["teal"], label="Cleaned")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([str(c) for c in codes])
    axes[2].set_xlabel("EDUCATION Code ({0,5,6}→4: Others)")
    axes[2].set_ylabel("Client Count")
    axes[2].set_title("(c) Undocumented Code Consolidation")
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].legend(loc="upper right", frameon=True)

    fig.tight_layout(w_pad=1.6)
    _save(fig, "fig1_data_audit_diagnostics")


def plot_fig2_cost_vs_threshold(p4: dict, summary: dict) -> None:
    y_te = p4["y_test"]
    c_fn_e, c_fp_e = p4["c_fn_exp_te"], p4["c_fp_exp_te"]
    tau_b = FIXED_C_FP / (FIXED_C_FP + FIXED_C_FN)
    tau_oof = summary["thresholds"]["tau_oof_lgb_fixed"]

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.45))

    # Panel (a): Fixed 5:1 cost curves
    for key, label, col, ls in [
        ("test_lgb_base", "LightGBM (Unweighted)", PALETTE["navy"], "-"),
        ("test_lr_col", "LogReg (Collapsed PAY_*)", PALETTE["blue"], "--"),
        ("test_lgb_smote", "LightGBM (SMOTE raw)", PALETTE["orange"], "-."),
    ]:
        taus, costs, _ = cost_sweep_curve(y_te, p4[key], FIXED_C_FN, FIXED_C_FP, n_grid=160)
        axes[0].plot(taus, costs, label=label, color=col, linestyle=ls, linewidth=1.6)

    # Mark CS-Weight double-counting trap point
    cost_dc = total_cost(y_te, (p4["test_lgb_cw5"] >= tau_b).astype(np.int64), FIXED_C_FN, FIXED_C_FP)
    axes[0].scatter([tau_b], [cost_dc], color=PALETTE["red"], marker="X", s=65, zorder=5,
                    label=f"CS-Wt Double-Count ({cost_dc:,.0f})")
    axes[0].axvline(tau_b, color=PALETTE["teal"], linestyle=":", linewidth=1.3,
                    label=f"Bayes $\\tau^*$ = {tau_b:.3f}")
    axes[0].axvline(0.5, color=PALETTE["gray"], linestyle="--", linewidth=1.1, label="Default $\\tau$ = 0.50")
    axes[0].scatter([tau_oof], [total_cost(y_te, (p4["test_lgb_base"] >= tau_oof).astype(np.int64), FIXED_C_FN, FIXED_C_FP)],
                    color=PALETTE["teal"], marker="o", s=42, zorder=5)
    axes[0].set_xlabel(r"Classification Threshold $\tau$")
    axes[0].set_ylabel("Total Cost (units, $C_{FN}=5, C_{FP}=1$)")
    axes[0].set_title("(a) Fixed Asymmetric Cost Curve (Holdout)")
    axes[0].set_xlim(0.0, 0.90)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower right", frameon=True, fontsize=6.4)

    # Panel (b): Exposure-dependent cost curve vs instance-dependent optimum
    taus_e, costs_e, _ = cost_sweep_curve(y_te, p4["test_lgb_base"], c_fn_e, c_fp_e, n_grid=160)
    axes[1].plot(taus_e, costs_e / 1e6, color=PALETTE["navy"], linewidth=1.6, label="LightGBM (Fixed $\\tau$)")
    inst_cost = total_cost(y_te, (p4["test_lgb_base"] >= p4["tau_i_te"]).astype(np.int64), c_fn_e, c_fp_e) / 1e6
    rej_cost = summary["naive_baselines"]["exposure_reject_all_twd"] / 1e6
    axes[1].axhline(rej_cost, color=PALETTE["red"], linestyle="--", linewidth=1.2,
                    label=f"Reject All ({rej_cost:.2f}M TWD)")
    axes[1].axhline(inst_cost, color=PALETTE["teal"], linestyle="-.", linewidth=1.4,
                    label=f"Instance-Dep. $\\tau_i^*$ ({inst_cost:.2f}M TWD)")
    axes[1].axvline(0.5, color=PALETTE["gray"], linestyle=":", linewidth=1.1, label="Default $\\tau$ = 0.50")
    axes[1].set_xlabel(r"Fixed Classification Threshold $\tau$")
    axes[1].set_ylabel("Total Exposure Cost (Million TWD)")
    axes[1].set_title(r"(b) Exposure Cost ($\mathrm{LGD}=0.45, C_{FP}=1.5\mathrm{k}$)")
    axes[1].set_xlim(0.0, 0.90)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper left", frameon=True, fontsize=6.5)

    fig.tight_layout(w_pad=1.8)
    _save(fig, "fig2_cost_vs_threshold")


def plot_fig3_precision_recall(base: dict, p4: dict) -> None:
    y_te = p4["y_test"]
    fig, ax = plt.subplots(figsize=(5.3, 4.1))

    # Subtle iso-F1 contours
    f1_vals = [0.2, 0.3, 0.4, 0.5, 0.6]
    rec_g = np.linspace(0.02, 1.0, 200)
    for f1_v in f1_vals:
        prec_g = (f1_v * rec_g) / (2.0 * rec_g - f1_v)
        valid = (prec_g > 0) & (prec_g <= 1.0)
        ax.plot(rec_g[valid], prec_g[valid], color="#CBD5E1", linewidth=0.7, linestyle="-")
        # Label near right edge cleanly away from PR curves
        idx_lbl = np.flatnonzero(valid)
        if len(idx_lbl) > 10:
            j = idx_lbl[-1]
            if 0.16 < prec_g[j] < 0.92:
                ax.text(0.99, prec_g[j] + 0.010, f"F1={f1_v:.1f}", ha="right", fontsize=5.9, color="#64748B")

    curves = [
        ("LightGBM (Unweighted)", p4["test_lgb_base"], PALETTE["navy"], "-"),
        ("LightGBM (Focal + Platt)", p4["test_lgb_focal_platt"], PALETTE["teal"], "--"),
        ("HistGradientBoosting", base["test_hgb"], PALETTE["purple"], "-."),
        ("Balanced RF", base["test_balanced_rf"], PALETTE["blue"], ":"),
        ("LogReg (Collapsed PAY_*)", p4["test_lr_col"], "#0F766E", "-"),
        ("LightGBM (SMOTE)", p4["test_lgb_smote"], PALETTE["red"], "--"),
    ]
    for label, probs, col, ls in curves:
        ap = average_precision_score(y_te, probs)
        prec, rec, _ = precision_recall_curve(y_te, probs)
        ax.plot(rec, prec, color=col, linestyle=ls, linewidth=1.45, label=f"{label} (AP={ap:.3f})")

    # Mark LightGBM @0.50 vs @Bayes 0.167
    for thr, mk, mc, lbl in [
        (0.5, "s", PALETTE["red"], "LGB @ $\\tau=0.50$"),
        (FIXED_C_FP / (FIXED_C_FP + FIXED_C_FN), "*", PALETTE["teal"], "LGB @ $\\tau^*=0.167$"),
    ]:
        yp = (p4["test_lgb_base"] >= thr).astype(np.int64)
        tp = int(((y_te == 1) & (yp == 1)).sum())
        fp = int(((y_te == 0) & (yp == 1)).sum())
        fn = int(((y_te == 1) & (yp == 0)).sum())
        pr_pt, rc_pt = tp / (tp + fp), tp / (tp + fn)
        ax.scatter([rc_pt], [pr_pt], marker=mk, s=95 if mk == "*" else 55, color=mc,
                   edgecolor="white", linewidth=0.5, zorder=6, label=lbl)

    prev = float(y_te.mean())
    ax.axhline(prev, color=PALETTE["gray"], linestyle=":", linewidth=0.9, label=f"No-Skill ({prev:.3f})")
    ax.set_xlabel("Recall (Default Detection Rate)")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall Curves on Holdout Set ($n=5{,}993$)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.15, 1.0)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, fontsize=6.4)
    fig.tight_layout()
    _save(fig, "fig3_precision_recall_curves")


def plot_fig4_calibration_reliability(p4: dict) -> None:
    y_te = p4["y_test"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.65), sharey=True)

    panels = [
        (
            "(a) Before Recalibration (Severe Prior Distortion)",
            [
                ("LightGBM (Unweighted)", p4["test_lgb_base"], PALETTE["navy"], "-"),
                ("CS-Weight 5:1 (raw)", p4["test_lgb_cw5"], PALETTE["red"], "--"),
                ("Focal Loss (raw)", p4["test_lgb_focal"], PALETTE["purple"], "-."),
                ("Balanced RF (raw)", p4["test_brf"], PALETTE["orange"], ":"),
                ("SMOTE (raw)", p4["test_lgb_smote"], PALETTE["blue"], "-"),
            ],
        ),
        (
            "(b) After Analytic Prior-Shift Fix / Platt Scaling",
            [
                ("LightGBM (+ Platt)", p4["test_lgb_platt"], PALETTE["navy"], "-"),
                ("CS-Wt (+ Prior Fix)", p4["test_lgb_cw5_pf"], PALETTE["red"], "--"),
                ("Focal (+ Platt)", p4["test_lgb_focal_platt"], PALETTE["purple"], "-."),
                ("Balanced RF (+ Prior Fix)", p4["test_brf_pf"], PALETTE["orange"], ":"),
                ("SMOTE (+ Platt)", p4["test_lgb_smote_platt"], PALETTE["blue"], "-"),
            ],
        ),
    ]

    for ax, (title, items) in zip(axes, panels):
        ax.plot([0, 1], [0, 1], linestyle="--", color=PALETTE["gray"], linewidth=1.0, label="Perfect calibration")
        for label, probs, col, ls in items:
            frac_pos, mean_pred = calibration_curve(y_te, np.clip(probs, 0, 1), n_bins=10, strategy="quantile")
            ece = expected_calibration_error(y_te, probs, n_bins=10)
            ax.plot(mean_pred, frac_pos, marker="o", markersize=3.2, color=col, linestyle=ls,
                    linewidth=1.3, label=f"{label} (ECE={ece:.3f})")
        ax.set_title(title)
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", frameon=True, fontsize=6.4)

    axes[0].set_ylabel("Empirical Default Frequency")
    fig.tight_layout(w_pad=1.5)
    _save(fig, "fig4_calibration_reliability")


def plot_fig5_sensitivity(df_sens: pd.DataFrame) -> None:
    r = df_sens["ratio"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.45))

    axes[0].plot(r, df_sens["cost_default"], marker="s", color=PALETTE["red"], linewidth=1.5,
                 label="Default $\\tau = 0.50$")
    axes[0].plot(r, df_sens["cost_bayes"], marker="o", color=PALETTE["navy"], linewidth=1.6,
                 label="Bayes Fixed $\\tau^* = 1/(1+r)$")
    axes[0].plot(r, df_sens["cost_platt_bayes"], marker="^", color=PALETTE["teal"], linestyle="--",
                 linewidth=1.3, label="Platt + Bayes $\\tau^*$")
    axes[0].set_xlabel(r"Asymmetric Cost Ratio $r = C_{FN} / C_{FP}$")
    axes[0].set_ylabel("Total Holdout Cost (units)")
    axes[0].set_title("(a) Total Cost Across Cost Ratios")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper left", frameon=True, fontsize=6.8)

    axes[1].plot(r, df_sens["savings_bayes_pct"], marker="o", color=PALETTE["navy"], linewidth=1.6,
                 label="Bayes $\\tau^*$ Saved %")
    axes[1].plot(r, df_sens["savings_oof_pct"], marker="d", color=PALETTE["orange"], linestyle="--",
                 linewidth=1.3, label="Empirical OOF $\\hat{\\tau}^*$ Saved %")
    ax_t = axes[1].twinx()
    ax_t.plot(r, df_sens["tau_bayes"], color=PALETTE["teal"], linestyle=":", linewidth=1.3,
              label=r"Optimal $\tau^*$")
    ax_t.set_ylabel(r"Threshold $\tau^*$", color=PALETTE["teal"])
    ax_t.tick_params(axis="y", labelcolor=PALETTE["teal"])
    ax_t.spines["top"].set_visible(False)

    axes[1].set_xlabel(r"Asymmetric Cost Ratio $r = C_{FN} / C_{FP}$")
    axes[1].set_ylabel("Cost Savings vs. Default 0.50 (%)")
    axes[1].set_title("(b) Relative Savings & Optimal Threshold")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    # Combine legends cleanly
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax_t.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="center right", frameon=True, fontsize=6.6)

    fig.tight_layout(w_pad=1.8)
    _save(fig, "fig5_sensitivity_curve")


def plot_fig6_cost_savings_bars(df_ci: pd.DataFrame, summary: dict) -> None:
    df_p = df_ci.copy()
    labels = [
        s.replace(" (tau=0.50)", "\n@0.50")
         .replace(" (tau*=0.167)", "\n@τ*=0.167")
         .replace(" (tau_i*)", "\n@τ_i*")
        for s in df_p["strategy"]
    ]
    # Drop pure default baseline (0% bar) from savings bars so visual scale is crisp
    mask = ~df_p["strategy"].str.contains("Default")
    df_p = df_p[mask].reset_index(drop=True)
    labels = [l for m, l in zip(mask, labels) if m]
    y_pos = np.arange(len(df_p))

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.85), sharey=True)

    # Panel (a): Fixed 5:1 savings % with 95% CI error bars
    f_vals = df_p["fix_sav_pct"].to_numpy()
    f_err_lo = f_vals - df_p["fix_sav_lo"].to_numpy()
    f_err_hi = df_p["fix_sav_hi"].to_numpy() - f_vals
    cols_f = [PALETTE["orange"] if "SMOTE raw" in s else PALETTE["teal"] if "Focal" in s or "CS-Wt" in s
              else PALETTE["blue"] for s in df_p["strategy"]]
    axes[0].barh(y_pos, f_vals, xerr=[f_err_lo, f_err_hi], color=cols_f, alpha=0.9,
                 capsize=2.5, error_kw={"elinewidth": 1.0, "ecolor": "#1E293B"})
    for yi, v, hi in zip(y_pos, f_vals, f_err_hi):
        axes[0].text(v + hi + 0.4, yi, f"{v:.1f}%", va="center", fontsize=6.6)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=7.0)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 32)
    axes[0].set_xlabel("Cost Savings vs. Default 0.50 (%) [95% CI]")
    axes[0].set_title("(a) Fixed Cost Matrix ($C_{FN}=5, C_{FP}=1$)")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    # Panel (b): Exposure cost savings % with 95% CI + Reject All reference
    e_vals = df_p["exp_sav_pct"].to_numpy()
    e_err_lo = e_vals - df_p["exp_sav_lo"].to_numpy()
    e_err_hi = df_p["exp_sav_hi"].to_numpy() - e_vals
    ref_e = summary["naive_baselines"]["exposure_lgb_default_05_twd"]
    rej_e = summary["naive_baselines"]["exposure_reject_all_twd"]
    rej_sav_pct = 100.0 * (ref_e - rej_e) / ref_e
    cols_e = [PALETTE["orange"] if "SMOTE raw" in s else PALETTE["navy"] if "Instance" in s or "Balanced RF" in s
              else PALETTE["teal"] for s in df_p["strategy"]]
    axes[1].barh(y_pos, e_vals, xerr=[e_err_lo, e_err_hi], color=cols_e, alpha=0.9,
                 capsize=2.5, error_kw={"elinewidth": 1.0, "ecolor": "#1E293B"})
    axes[1].axvline(rej_sav_pct, color=PALETTE["red"], linestyle="--", linewidth=1.2,
                    label=f"Reject All ({rej_sav_pct:.1f}%)")
    for yi, v, hi in zip(y_pos, e_vals, e_err_hi):
        axes[1].text(v + hi + 0.8, yi, f"{v:.1f}%", va="center", fontsize=6.6)
    axes[1].set_xlim(0, 86)
    axes[1].set_xlabel("Exposure Cost Savings vs. Default 0.50 (%) [95% CI]")
    axes[1].set_title(r"(b) Exposure Cost ($\mathrm{LGD}=0.45$, TWD)")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper right", frameon=True, fontsize=6.8)

    fig.tight_layout(w_pad=1.6)
    _save(fig, "fig6_cost_savings_bars")


def plot_fig7_cross_regime(df_tw_fix: pd.DataFrame, df_ulb: pd.DataFrame, df_cal: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.45))

    def get_tw_sav(strat_sub: str) -> float:
        m = df_tw_fix[(df_tw_fix["family"] == "LightGBM") & (df_tw_fix["strategy"].str.contains(strat_sub, regex=False))]
        return float(m.iloc[0]["savings_fixed_vs_default_pct"])

    def get_ulb_sav(strat_sub: str) -> float:
        m = df_ulb[df_ulb["strategy"].str.contains(strat_sub, regex=False)]
        return float(m.iloc[0]["savings_fixed_pct"])

    cats = ["Bayes\nFixed τ*", "CS-Weight\nraw @0.5", "CS-Weight +\nPrior Fix", "SMOTE\nraw @0.5", "SMOTE +\nPrior Fix"]
    tw_s = [
        get_tw_sav("Bayes Fixed"),
        get_tw_sav("CS-Weight (5:1) raw"),
        get_tw_sav("CS-Weight + Prior Fix"),
        get_tw_sav("SMOTE raw"),
        get_tw_sav("SMOTE + Prior Fix"),
    ]
    ulb_s = [
        get_ulb_sav("Bayes Fixed"),
        get_ulb_sav("CS-Weight(50) raw"),
        get_ulb_sav("CS-Weight + Prior Fix"),
        get_ulb_sav("SMOTE(0.10) raw"),
        get_ulb_sav("SMOTE(0.10) + Prior Fix"),
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, tw_s, width=w, color=PALETTE["navy"], label="Taiwan Default (22.1%)")
    b2 = axes[0].bar(x + w / 2, ulb_s, width=w, color=PALETTE["teal"], label="ULB Fraud (0.17%)")
    for bars in (b1, b2):
        for bar in bars:
            hv = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, hv + 0.7, f"{hv:.1f}",
                         ha="center", va="bottom", fontsize=6.2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats, fontsize=6.8)
    axes[0].set_ylim(0, 42)
    axes[0].set_ylabel("Fixed-Cost Savings vs. Default 0.50 (%)")
    axes[0].set_title("(a) Cost Savings Across Imbalance Regimes")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper left", frameon=True, fontsize=6.8)

    # Panel (b): PR-AUC shift (why SMOTE diverges sharply by regime!)
    m_cats = ["Unweighted", "CS-Weight", "SMOTE"]
    tw_pr = [
        float(df_cal[df_cal["label"] == "LightGBM (Unweighted)"]["pr_auc"].iloc[0]),
        float(df_cal[df_cal["label"] == "LightGBM (CS-Weight 5:1)"]["pr_auc"].iloc[0]),
        float(df_cal[df_cal["label"] == "LightGBM (SMOTE raw)"]["pr_auc"].iloc[0]),
    ]
    ulb_pr = [
        float(df_ulb[df_ulb["strategy"] == "Unweighted Default"]["pr_auc"].iloc[0]),
        float(df_ulb[df_ulb["strategy"] == "CS-Weight(50) raw"]["pr_auc"].iloc[0]),
        float(df_ulb[df_ulb["strategy"] == "SMOTE(0.10) raw"]["pr_auc"].iloc[0]),
    ]
    x2 = np.arange(len(m_cats))
    b3 = axes[1].bar(x2 - w / 2, tw_pr, width=w, color=PALETTE["navy"], label="Taiwan Default (22.1%)")
    b4 = axes[1].bar(x2 + w / 2, ulb_pr, width=w, color=PALETTE["teal"], label="ULB Fraud (0.17%)")
    for bars in (b3, b4):
        for bar in bars:
            hv = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, hv + 0.015, f"{hv:.3f}",
                         ha="center", va="bottom", fontsize=6.5)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(m_cats, fontsize=7.8)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("PR-AUC (Average Precision)")
    axes[1].set_title("(b) Ranking Effect of Weighting & SMOTE")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper left", frameon=True, fontsize=6.8)

    fig.tight_layout(w_pad=1.8)
    _save(fig, "fig7_cross_regime_comparison")


def generate_all_figures() -> None:
    setup_ieee_style()
    base = np.load(RESULTS_DIR / "oof_and_test_baselines.npz")
    p4 = np.load(RESULTS_DIR / "oof_and_test_phase4.npz")
    summary = json.loads((RESULTS_DIR / "phase4_summary.json").read_text(encoding="utf-8"))
    df_sens = pd.read_csv(RESULTS_DIR / "sensitivity_sweep.csv")
    df_ci = pd.read_csv(RESULTS_DIR / "stats_bootstrap_ci.csv")
    df_tw_fix = pd.read_csv(RESULTS_DIR / "cost_fixed_results.csv")
    df_ulb = pd.read_csv(RESULTS_DIR / "ulb_results.csv")
    df_cal = pd.read_csv(RESULTS_DIR / "calibration_summary.csv")

    plot_fig1_cleaning_diagnostics()
    plot_fig2_cost_vs_threshold(p4, summary)
    plot_fig3_precision_recall(base, p4)
    plot_fig4_calibration_reliability(p4)
    plot_fig5_sensitivity(df_sens)
    plot_fig6_cost_savings_bars(df_ci, summary)
    plot_fig7_cross_regime(df_tw_fix, df_ulb, df_cal)
    print("\n[INFO] All 7 publication figures (PDF + 300-DPI PNG) generated in plots/")


if __name__ == "__main__":
    generate_all_figures()
