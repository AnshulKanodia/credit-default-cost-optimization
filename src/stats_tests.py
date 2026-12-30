"""Phase 5: Statistical significance testing (stratified bootstrap CIs, paired bootstrap, McNemar, Wilcoxon).

Evaluates uncertainty and statistical significance across key Phase 4 strategies on the
untouched holdout test set (n = 5,993) and across the 5 locked CV folds.

Outputs:
  - results/stats_significance.json
  - results/stats_bootstrap_ci.csv
  - results/stats_paired_tests.csv
  - paper/tables/stats_significance.tex

Usage:
  python -m src.stats_tests
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import average_precision_score, brier_score_loss

from src.config import PAPER_TABLES_DIR, RANDOM_SEED, RESULTS_DIR
from src.cost_optimization import FIXED_C_FN, FIXED_C_FP, total_cost
from src.splits import load_splits

N_BOOT = 1000
ALPHA = 0.05


def _stratified_bootstrap_indices(y: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Pre-generate stratified bootstrap resample index matrix of shape (n_boot, len(y))."""
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    idx_mat = np.empty((n_boot, len(y)), dtype=np.int64)
    n_pos = len(pos_idx)
    for b in range(n_boot):
        bp = rng.choice(pos_idx, size=n_pos, replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx_mat[b, :n_pos] = bp
        idx_mat[b, n_pos:] = bn
    return idx_mat


def _per_sample_cost(y: np.ndarray, pred: np.ndarray, c_fn: float | np.ndarray, c_fp: float | np.ndarray) -> np.ndarray:
    c_fn_arr = np.broadcast_to(np.asarray(c_fn, dtype=np.float64), y.shape)
    c_fp_arr = np.broadcast_to(np.asarray(c_fp, dtype=np.float64), y.shape)
    return np.where((y == 1) & (pred == 0), c_fn_arr, np.where((y == 0) & (pred == 1), c_fp_arr, 0.0))


def _mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, Any]:
    """Paired McNemar test on correctness discordance between two classifiers."""
    corr_a = (pred_a == y_true)
    corr_b = (pred_b == y_true)
    b = int(np.sum(corr_a & ~corr_b))  # A right, B wrong
    c = int(np.sum(~corr_a & corr_b))  # A wrong, B right
    n_disc = b + c
    if n_disc == 0:
        return {"b": 0, "c": 0, "chi2_cc": 0.0, "p_value": 1.0}
    chi2_cc = ((abs(b - c) - 1.0) ** 2) / n_disc if abs(b - c) > 0 else 0.0
    p_val = float(binomtest(min(b, c), n_disc, 0.5, alternative="two-sided").pvalue)
    return {"b": b, "c": c, "chi2_cc": float(chi2_cc), "p_value": p_val}


def _wilcoxon_folds(
    oof_a: np.ndarray,
    oof_b: np.ndarray,
    y_train: np.ndarray,
    cv_folds: np.ndarray,
    thr_a: float | np.ndarray,
    thr_b: float | np.ndarray,
    c_fn: float | np.ndarray,
    c_fp: float | np.ndarray,
) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test on fold-level costs (n=5 folds; min exact 2-sided p=0.0625)."""
    diffs = []
    for k in range(5):
        m = cv_folds == k
        cf_k = c_fn[m] if isinstance(c_fn, np.ndarray) else c_fn
        cp_k = c_fp[m] if isinstance(c_fp, np.ndarray) else c_fp
        ta_k = thr_a[m] if isinstance(thr_a, np.ndarray) else thr_a
        tb_k = thr_b[m] if isinstance(thr_b, np.ndarray) else thr_b
        ca = total_cost(y_train[m], (oof_a[m] >= ta_k).astype(np.int64), cf_k, cp_k)
        cb = total_cost(y_train[m], (oof_b[m] >= tb_k).astype(np.int64), cf_k, cp_k)
        diffs.append(cb - ca)  # positive means A has lower cost than B
    diffs_arr = np.array(diffs, dtype=np.float64)
    if np.allclose(diffs_arr, 0.0):
        return {"mean_diff": 0.0, "std_diff": 0.0, "n_wins_a": 0, "p_value": 1.0}
    res = wilcoxon(diffs_arr, alternative="two-sided")
    return {
        "mean_diff": float(diffs_arr.mean()),
        "std_diff": float(diffs_arr.std(ddof=1)),
        "n_wins_a": int(np.sum(diffs_arr > 0)),
        "p_value": float(res.pvalue),
    }


def _export_stats_latex(df_ci: pd.DataFrame, df_pair: pd.DataFrame) -> None:
    def fmt_p(p: float) -> str:
        if p < 1e-4:
            return "$<0.0001$"
        return f"{p:.4f}"

    def esc(s: str) -> str:
        return s.replace("_", r"\_").replace("*", r"$^*$").replace("%", r"\%")

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Stratified Bootstrap 95\% Confidence Intervals ($B=1{,}000$) and Paired Significance Tests on Holdout ($n=5{,}993$)}",
        r"\label{tab:stats_significance}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l c c c c c}",
        r"\toprule",
        r"\textbf{Strategy} & \textbf{Fixed Cost (95\% CI)} & \textbf{Fixed Saved \% (95\% CI)} & \textbf{Exp. Cost M TWD (95\% CI)} & \textbf{Exp. Saved vs. 0.5 \% (95\% CI)} & \textbf{PR-AUC (95\% CI)} \\",
        r"\midrule",
    ]
    for _, r in df_ci.iterrows():
        lines.append(
            f"{esc(r['strategy'])} & "
            f"{r['fix_cost']:,.0f} [{r['fix_cost_lo']:,.0f}, {r['fix_cost_hi']:,.0f}] & "
            f"{r['fix_sav_pct']:+.1f}\\% [{r['fix_sav_lo']:+.1f}, {r['fix_sav_hi']:+.1f}] & "
            f"{r['exp_cost_m']:.2f} [{r['exp_cost_m_lo']:.2f}, {r['exp_cost_m_hi']:.2f}] & "
            f"{r['exp_sav_pct']:+.1f}\\% [{r['exp_sav_lo']:+.1f}, {r['exp_sav_hi']:+.1f}] & "
            f"{r['pr_auc']:.4f} [{r['pr_auc_lo']:.4f}, {r['pr_auc_hi']:.4f}] \\\\"
        )
    lines.extend([
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{Paired Hypothesis Tests (Two-Sided Bootstrap $p$-val, McNemar $p$-val, 5-Fold Wilcoxon Wins)}} \\",
        r"\textbf{Comparison (A vs. B)} & \textbf{Metric / Matrix} & \textbf{$\Delta$ Cost (B $-$ A)} & \textbf{Boot. $p$-val} & \textbf{McNemar $p$-val} & \textbf{Wilcoxon (5F)} \\",
        r"\midrule",
    ])
    for _, r in df_pair.iterrows():
        wilc_str = f"{int(r['wilc_wins_a'])}/5 ($p$={r['wilc_p']:.4f})" if pd.notna(r["wilc_p"]) else "---"
        lines.append(
            f"{esc(r['comparison'])} & {esc(r['matrix'])} & "
            f"{r['delta_cost']:+,.0f} & {fmt_p(r['boot_p'])} & {fmt_p(r['mcnemar_p'])} & {wilc_str} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (PAPER_TABLES_DIR / "stats_significance.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_stats_tests() -> dict[str, Any]:
    d = np.load(RESULTS_DIR / "oof_and_test_phase4.npz")
    splits = load_splits()

    y_tr, y_te = d["y_train"], d["y_test"]
    c_fn_exp_te, c_fp_exp_te = d["c_fn_exp_te"], d["c_fp_exp_te"]
    c_fn_exp_tr, c_fp_exp_tr = d["c_fn_exp_tr"], d["c_fp_exp_tr"]
    tau_i_te = d["tau_i_te"]
    tau_i_tr = c_fp_exp_tr / (c_fp_exp_tr + c_fn_exp_tr)
    tau_b = FIXED_C_FP / (FIXED_C_FP + FIXED_C_FN)

    boot_idx = _stratified_bootstrap_indices(y_te, N_BOOT, RANDOM_SEED)

    # Reference default LightGBM @ 0.50
    ref_fix_vec = _per_sample_cost(y_te, (d["test_lgb_base"] >= 0.5).astype(np.int64), FIXED_C_FN, FIXED_C_FP)
    ref_exp_vec = _per_sample_cost(y_te, (d["test_lgb_base"] >= 0.5).astype(np.int64), c_fn_exp_te, c_fp_exp_te)
    ref_fix_boot = ref_fix_vec[boot_idx].sum(axis=1)
    ref_exp_boot = ref_exp_vec[boot_idx].sum(axis=1)

    # Strategies to compute 95% CIs
    ci_specs = [
        ("LGB Default (tau=0.50)", d["test_lgb_base"], 0.5, 0.5),
        ("LGB Bayes Fixed (tau*=0.167)", d["test_lgb_base"], tau_b, tau_b),
        ("LGB Instance-Dep (tau_i*)", d["test_lgb_base"], tau_b, tau_i_te),
        ("LGB CS-Wt + Prior Fix", d["test_lgb_cw5_pf"], tau_b, tau_i_te),
        ("LGB Focal + Platt", d["test_lgb_focal_platt"], tau_b, tau_i_te),
        ("LGB SMOTE raw (tau=0.50)", d["test_lgb_smote"], 0.5, 0.5),
        ("LGB SMOTE + Platt", d["test_lgb_smote_platt"], tau_b, tau_i_te),
        ("Balanced RF + Prior Fix", d["test_brf_pf"], tau_b, tau_i_te),
        ("LogReg Col. Bayes", d["test_lr_col"], tau_b, tau_i_te),
    ]

    ci_rows = []
    lo_q, hi_q = 100.0 * (ALPHA / 2), 100.0 * (1.0 - ALPHA / 2)
    for name, p_te, thr_fix, thr_exp in ci_specs:
        pred_fix = (p_te >= thr_fix).astype(np.int64)
        pred_exp = (p_te >= thr_exp).astype(np.int64)
        cf_vec = _per_sample_cost(y_te, pred_fix, FIXED_C_FN, FIXED_C_FP)
        ce_vec = _per_sample_cost(y_te, pred_exp, c_fn_exp_te, c_fp_exp_te)

        cf_boot = cf_vec[boot_idx].sum(axis=1)
        ce_boot = ce_vec[boot_idx].sum(axis=1)
        sav_f_boot = 100.0 * (ref_fix_boot - cf_boot) / ref_fix_boot
        sav_e_boot = 100.0 * (ref_exp_boot - ce_boot) / ref_exp_boot

        pr_boot = np.array([average_precision_score(y_te[idx], p_te[idx]) for idx in boot_idx])
        br_boot = np.array([brier_score_loss(y_te[idx], p_te[idx]) for idx in boot_idx])

        ci_rows.append({
            "strategy": name,
            "fix_cost": float(cf_vec.sum()),
            "fix_cost_lo": float(np.percentile(cf_boot, lo_q)),
            "fix_cost_hi": float(np.percentile(cf_boot, hi_q)),
            "fix_sav_pct": float(100.0 * (ref_fix_vec.sum() - cf_vec.sum()) / ref_fix_vec.sum()),
            "fix_sav_lo": float(np.percentile(sav_f_boot, lo_q)),
            "fix_sav_hi": float(np.percentile(sav_f_boot, hi_q)),
            "exp_cost_m": float(ce_vec.sum() / 1e6),
            "exp_cost_m_lo": float(np.percentile(ce_boot, lo_q) / 1e6),
            "exp_cost_m_hi": float(np.percentile(ce_boot, hi_q) / 1e6),
            "exp_sav_pct": float(100.0 * (ref_exp_vec.sum() - ce_vec.sum()) / ref_exp_vec.sum()),
            "exp_sav_lo": float(np.percentile(sav_e_boot, lo_q)),
            "exp_sav_hi": float(np.percentile(sav_e_boot, hi_q)),
            "pr_auc": float(average_precision_score(y_te, p_te)),
            "pr_auc_lo": float(np.percentile(pr_boot, lo_q)),
            "pr_auc_hi": float(np.percentile(pr_boot, hi_q)),
            "brier": float(brier_score_loss(y_te, p_te)),
            "brier_lo": float(np.percentile(br_boot, lo_q)),
            "brier_hi": float(np.percentile(br_boot, hi_q)),
        })

    # Key paired hypothesis tests (positive delta_cost means A beats B)
    pair_specs = [
        ("Bayes Fixed vs. Default 0.50", "Fixed 5:1",
         d["test_lgb_base"], tau_b, d["test_lgb_base"], 0.5,
         FIXED_C_FN, FIXED_C_FP, d["oof_lgb_base"], tau_b, d["oof_lgb_base"], 0.5),
        ("Focal+Platt vs. Default 0.50", "Fixed 5:1",
         d["test_lgb_focal_platt"], tau_b, d["test_lgb_base"], 0.5,
         FIXED_C_FN, FIXED_C_FP, None, tau_b, None, 0.5),
        ("CS-Wt+PriorFix vs. Double-Count", "Fixed 5:1",
         d["test_lgb_cw5_pf"], tau_b, d["test_lgb_cw5"], tau_b,
         FIXED_C_FN, FIXED_C_FP, d["oof_lgb_cw5_pf"], tau_b, d["oof_lgb_cw5"], tau_b),
        ("Focal+Platt vs. Bayes Fixed", "Fixed 5:1",
         d["test_lgb_focal_platt"], tau_b, d["test_lgb_base"], tau_b,
         FIXED_C_FN, FIXED_C_FP, None, tau_b, None, tau_b),
        ("Bayes Fixed vs. SMOTE raw", "Fixed 5:1",
         d["test_lgb_base"], tau_b, d["test_lgb_smote"], 0.5,
         FIXED_C_FN, FIXED_C_FP, d["oof_lgb_base"], tau_b, d["oof_lgb_smote"], 0.5),
        ("Instance-Dep vs. Default 0.50", "Exp. (TWD)",
         d["test_lgb_base"], tau_i_te, d["test_lgb_base"], 0.5,
         c_fn_exp_te, c_fp_exp_te, d["oof_lgb_base"], tau_i_tr, d["oof_lgb_base"], 0.5),
        ("Instance-Dep vs. Reject All", "Exp. (TWD)",
         d["test_lgb_base"], tau_i_te, np.ones_like(d["test_lgb_base"]), 0.5,
         c_fn_exp_te, c_fp_exp_te, d["oof_lgb_base"], tau_i_tr, np.ones_like(d["oof_lgb_base"]), 0.5),
        ("Instance-Dep vs. Bayes Fixed", "Exp. (TWD)",
         d["test_lgb_base"], tau_i_te, d["test_lgb_base"], tau_b,
         c_fn_exp_te, c_fp_exp_te, d["oof_lgb_base"], tau_i_tr, d["oof_lgb_base"], tau_b),
    ]

    pair_rows = []
    for label, matrix, pa, ta, pb, tb, cfn, cfp, oa, ota, ob, otb in pair_specs:
        pred_a = (pa >= ta).astype(np.int64)
        pred_b = (pb >= tb).astype(np.int64)
        ca_vec = _per_sample_cost(y_te, pred_a, cfn, cfp)
        cb_vec = _per_sample_cost(y_te, pred_b, cfn, cfp)
        diff_vec = cb_vec - ca_vec
        delta_boot = diff_vec[boot_idx].sum(axis=1)
        # Centered bootstrap two-sided p-value (Hall & Wilson style)
        p_boot = float(2.0 * min(np.mean(delta_boot <= 0.0), np.mean(delta_boot >= 0.0)))
        p_boot = min(p_boot, 1.0)
        mc = _mcnemar_test(y_te, pred_a, pred_b)

        wilc_wins, wilc_p = np.nan, np.nan
        if oa is not None and ob is not None:
            cfn_tr = c_fn_exp_tr if isinstance(cfn, np.ndarray) else cfn
            cfp_tr = c_fp_exp_tr if isinstance(cfp, np.ndarray) else cfp
            w = _wilcoxon_folds(oa, ob, y_tr, splits.cv_fold_of_train_pos, ota, otb, cfn_tr, cfp_tr)
            wilc_wins, wilc_p = w["n_wins_a"], w["p_value"]

        pair_rows.append({
            "comparison": label,
            "matrix": matrix,
            "delta_cost": float(diff_vec.sum()),
            "boot_lo": float(np.percentile(delta_boot, lo_q)),
            "boot_hi": float(np.percentile(delta_boot, hi_q)),
            "boot_p": p_boot,
            "mcnemar_b": mc["b"],
            "mcnemar_c": mc["c"],
            "mcnemar_p": mc["p_value"],
            "wilc_wins_a": wilc_wins,
            "wilc_p": wilc_p,
        })

    df_ci = pd.DataFrame(ci_rows)
    df_pair = pd.DataFrame(pair_rows)
    df_ci.to_csv(RESULTS_DIR / "stats_bootstrap_ci.csv", index=False)
    df_pair.to_csv(RESULTS_DIR / "stats_paired_tests.csv", index=False)
    payload = {
        "n_bootstrap": N_BOOT,
        "alpha": ALPHA,
        "bootstrap_ci": ci_rows,
        "paired_tests": pair_rows,
    }
    (RESULTS_DIR / "stats_significance.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _export_stats_latex(df_ci, df_pair)

    print("=== STRATIFIED BOOTSTRAP 95% CIs (Holdout n=5,993, B=1,000) ===")
    print(df_ci[["strategy", "fix_cost", "fix_sav_pct", "exp_cost_m", "exp_sav_pct", "pr_auc"]].to_string(index=False))
    print("\n=== PAIRED SIGNIFICANCE TESTS ===")
    print(df_pair[["comparison", "matrix", "delta_cost", "boot_p", "mcnemar_p", "wilc_wins_a", "wilc_p"]].to_string(index=False))
    print(f"\n[INFO] Saved stats outputs to {RESULTS_DIR} and {PAPER_TABLES_DIR / 'stats_significance.tex'}")
    return payload


if __name__ == "__main__":
    run_stats_tests()
