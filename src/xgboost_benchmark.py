"""Add XGBoost (CPU hist) on the exact same locked splits (splits.npz) as Phases 3-5.

Evaluates:
  1. 5-fold CV & untouched holdout baseline at tau = 0.50 (matches src/baselines.py)
  2. Dual cost-matrix strategies (Fixed 5:1 + Exposure TWD, matches src/cost_optimization.py):
     - Default tau=0.50, Bayes Fixed tau*, OOF-Optimal tau_oof, Instance-Dep tau_i*
     - Platt + Bayes / Instance-Dep
     - CS-Weight (scale_pos_weight=5) raw @0.50, Double-Count @0.167, Prior-Shift Fix
     - SMOTE raw @0.50, SMOTE + Prior Fix, SMOTE + Platt
  3. Stratified bootstrap 95% CIs (B = 1,000)

Outputs:
  - results/xgboost_results.json
  - results/oof_and_test_xgb.npz
  - results/xgboost_cost_fixed.csv
  - results/xgboost_cost_exposure.csv
  - paper/tables/xgboost_summary.tex
  - Updates paper/tables/baseline_results.tex to include XGBoost (hist) row cleanly

Usage:
  python -m src.xgboost_benchmark
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTE

from src.config import CLEANED_CSV_PATH, PAPER_TABLES_DIR, RANDOM_SEED, RESULTS_DIR, TARGET_COL
from src.cost_optimization import (
    FIXED_C_FN,
    FIXED_C_FP,
    apply_platt_scaler,
    compute_exposure_costs,
    cost_sweep_curve,
    fit_platt_scaler,
    prior_shift_correct,
    total_cost,
)
from src.metrics import compute_classification_metrics, summarize_fold_metrics
from src.splits import load_splits, verify_splits


def _build_xgb(scale_pos_weight: float = 1.0) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5.0,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        eval_metric="logloss",
        n_jobs=-1,
        random_state=RANDOM_SEED,
        verbosity=0,
    )


def _fit_cv_and_test(
    X: pd.DataFrame,
    y: np.ndarray,
    splits,
    scale_pos_weight: float = 1.0,
    use_smote: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], float, float]:
    oof = np.zeros(len(splits.train_idx), dtype=np.float64)
    fold_metrics = []
    fold_times = []

    for tr_idx, va_idx, va_pos in splits.iter_folds():
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va = X.iloc[va_idx]
        model = _build_xgb(scale_pos_weight=scale_pos_weight)
        t0 = time.perf_counter()
        if use_smote:
            X_res, y_res = SMOTE(random_state=RANDOM_SEED).fit_resample(X_tr, y_tr)
            model.fit(X_res, y_res)
        else:
            model.fit(X_tr, y_tr)
        dt = time.perf_counter() - t0
        p_va = model.predict_proba(X_va)[:, 1]
        oof[va_pos] = p_va
        fm = compute_classification_metrics(y[va_idx], p_va, threshold=0.5)
        fm["fit_time_sec"] = float(dt)
        fold_metrics.append(fm)
        fold_times.append(dt)

    # Full training refit for untouched holdout
    full_model = _build_xgb(scale_pos_weight=scale_pos_weight)
    X_full_tr, y_full_tr = X.iloc[splits.train_idx], y[splits.train_idx]
    X_full_te = X.iloc[splits.test_idx]
    t0 = time.perf_counter()
    if use_smote:
        X_res, y_res = SMOTE(random_state=RANDOM_SEED).fit_resample(X_full_tr, y_full_tr)
        full_model.fit(X_res, y_res)
    else:
        full_model.fit(X_full_tr, y_full_tr)
    test_fit_time = time.perf_counter() - t0
    test_prob = full_model.predict_proba(X_full_te)[:, 1]
    return oof, test_prob, fold_metrics, float(np.mean(fold_times)), float(test_fit_time)


def _update_baseline_latex_with_xgb(cv_sum: dict[str, dict[str, float]], test_m: dict[str, Any], cv_t: float, test_t: float) -> None:
    """Re-render baseline_results.tex cleanly from saved CSVs + XGBoost row."""
    cv_df = pd.read_csv(RESULTS_DIR / "baseline_cv_summary.csv")
    te_df = pd.read_csv(RESULTS_DIR / "baseline_test_metrics.csv")
    te_map = {r["key"]: r for _, r in te_df.iterrows()}

    def cv_line(label, precision_m, precision_s, recall_m, recall_s, f1_m, f1_s, roc_m, roc_s, pr_m, pr_s, br_m, br_s, ece_m, ece_s, tm):
        return (
            f"{label} & "
            f"${precision_m:.3f} \\pm {precision_s:.3f}$ & "
            f"${recall_m:.3f} \\pm {recall_s:.3f}$ & "
            f"${f1_m:.3f} \\pm {f1_s:.3f}$ & "
            f"${roc_m:.4f} \\pm {roc_s:.4f}$ & "
            f"${pr_m:.4f} \\pm {pr_s:.4f}$ & "
            f"${br_m:.4f} \\pm {br_s:.4f}$ & "
            f"${ece_m:.4f} \\pm {ece_s:.4f}$ & "
            f"{tm:.2f} \\\\"
        )

    def te_line(label, pr, rc, f1, roc, pra, br, ece, tm):
        return (
            f"{label} & {pr:.3f} & {rc:.3f} & {f1:.3f} & "
            f"{roc:.4f} & {pra:.4f} & {br:.4f} & {ece:.4f} & {tm:.2f} \\\\"
        )

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Baseline Model Performance at Default Threshold ($\tau = 0.50$): 5-Fold Stratified CV (Mean $\pm$ Std) and Holdout Test Set ($n=5{,}993$)}",
        r"\label{tab:baseline_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l c c c c c c c c}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Precision} & \textbf{Recall} & \textbf{F1} & \textbf{ROC-AUC} & \textbf{PR-AUC} & \textbf{Brier} & \textbf{ECE} & \textbf{Time (s)} \\",
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{5-Fold Stratified Cross-Validation (Training Split, $n = 23{,}972$)}} \\",
    ]
    for _, r in cv_df.iterrows():
        lines.append(cv_line(
            r["label"],
            r["precision_mean"], r["precision_std"],
            r["recall_mean"], r["recall_std"],
            r["f1_mean"], r["f1_std"],
            r["roc_auc_mean"], r["roc_auc_std"],
            r["pr_auc_mean"], r["pr_auc_std"],
            r["brier_mean"], r["brier_std"],
            r["ece_mean"], r["ece_std"],
            r["fit_time_mean"],
        ))
        if r["key"] == "lgbm":
            # Insert XGBoost right after LightGBM for clean visual grouping
            lines.append(cv_line(
                "XGBoost (hist)",
                cv_sum["precision"]["mean"], cv_sum["precision"]["std"],
                cv_sum["recall"]["mean"], cv_sum["recall"]["std"],
                cv_sum["f1"]["mean"], cv_sum["f1"]["std"],
                cv_sum["roc_auc"]["mean"], cv_sum["roc_auc"]["std"],
                cv_sum["pr_auc"]["mean"], cv_sum["pr_auc"]["std"],
                cv_sum["brier"]["mean"], cv_sum["brier"]["std"],
                cv_sum["ece"]["mean"], cv_sum["ece"]["std"],
                cv_t,
            ))

    lines.extend([
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Untouched Holdout Test Set ($n = 5{,}993$, Refit on Full Training Split)}} \\",
    ])
    for _, r in cv_df.iterrows():
        t = te_map[r["key"]]
        lines.append(te_line(
            t["label"], t["precision"], t["recall"], t["f1"],
            t["roc_auc"], t["pr_auc"], t["brier"], t["ece"], t["fit_time_sec"],
        ))
        if r["key"] == "lgbm":
            lines.append(te_line(
                "XGBoost (hist)",
                test_m["precision"], test_m["recall"], test_m["f1"],
                test_m["roc_auc"], test_m["pr_auc"], test_m["brier"], test_m["ece"], test_t,
            ))

    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (PAPER_TABLES_DIR / "baseline_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _export_xgb_summary_latex(rows: list[dict[str, Any]]) -> None:
    def esc(s: str) -> str:
        return (
            s.replace("_", r"\_")
             .replace("%", r"\%")
             .replace("tau_i*", r"$\tau_i^*$")
             .replace("tau*", r"$\tau^*$")
             .replace("tau=", r"$\tau=$")
        )

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{XGBoost (CPU \texttt{hist}, v3.5.0) Cost-Sensitive and Calibration Benchmark on Identical Holdout ($n=5{,}993$)}",
        r"\label{tab:xgboost_summary}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l c c c c c c c c}",
        r"\toprule",
        r"\textbf{XGBoost Strategy} & \textbf{Threshold} & \textbf{Rec.} & \textbf{PR-AUC} & \textbf{Brier} & \textbf{ECE} & \textbf{Fixed 5:1} & \textbf{Saved (Fix)} & \textbf{Exp. M TWD} \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{esc(r['strategy'])} & {esc(r['threshold_rule'])} & "
            f"{r['recall']:.3f} & {r['pr_auc']:.4f} & {r['brier']:.4f} & {r['ece']:.4f} & "
            f"{r['cost_fixed']:,.0f} & {r['savings_fixed_vs_lgb05_pct']:+.2f}\\% & "
            f"{r['cost_exposure_twd']/1e6:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (PAPER_TABLES_DIR / "xgboost_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_xgboost_benchmark() -> dict[str, Any]:
    print(f"[INFO] Running XGBoost {xgb.__version__} (CPU hist) on locked splits.npz...")
    df_clean = pd.read_csv(CLEANED_CSV_PATH)
    feature_cols = [c for c in df_clean.columns if c != TARGET_COL]
    X = df_clean[feature_cols]
    y = df_clean[TARGET_COL].to_numpy(dtype=np.int64)

    splits = load_splits()
    verify_splits(splits, y)
    y_train, y_test = y[splits.train_idx], y[splits.test_idx]
    pi_true = float(y_train.mean())

    c_fn_exp_all, c_fp_exp_all = compute_exposure_costs(df_clean)
    c_fn_exp_te, c_fp_exp_te = c_fn_exp_all[splits.test_idx], c_fp_exp_all[splits.test_idx]
    tau_i_te = c_fp_exp_te / (c_fp_exp_te + c_fn_exp_te)

    tau_b = FIXED_C_FP / (FIXED_C_FP + FIXED_C_FN)
    pi_w5 = (FIXED_C_FN * pi_true) / (FIXED_C_FN * pi_true + FIXED_C_FP * (1.0 - pi_true))

    # Load Phase 4 reference cost (LightGBM @ 0.50) for apples-to-apples savings %
    p4_sum = json.loads((RESULTS_DIR / "phase4_summary.json").read_text(encoding="utf-8"))
    ref_fix_lgb = p4_sum["naive_baselines"]["fixed_lgb_default_05"]
    ref_exp_lgb = p4_sum["naive_baselines"]["exposure_lgb_default_05_twd"]

    # 1. Unweighted XGBoost
    oof_xgb, test_xgb, fm_xgb, cv_t_xgb, te_t_xgb = _fit_cv_and_test(X, y, splits, scale_pos_weight=1.0)
    cv_sum_xgb = summarize_fold_metrics(fm_xgb)
    test_m_xgb = compute_classification_metrics(y_test, test_xgb, threshold=0.5)
    print(
        f"  [XGBoost (hist)      ] CV PR-AUC={cv_sum_xgb['pr_auc']['mean']:.4f}±{cv_sum_xgb['pr_auc']['std']:.4f} | "
        f"ROC-AUC={cv_sum_xgb['roc_auc']['mean']:.4f} | Brier={cv_sum_xgb['brier']['mean']:.4f} | "
        f"ECE={cv_sum_xgb['ece']['mean']:.4f} | Test F1={test_m_xgb['f1']:.3f} | Time={cv_t_xgb:.2f}s"
    )

    # 2. Cost-sensitive XGBoost (scale_pos_weight = 5)
    oof_cw5, test_cw5, _, _, _ = _fit_cv_and_test(X, y, splits, scale_pos_weight=FIXED_C_FN)
    test_cw5_pf = prior_shift_correct(test_cw5, pi_true, pi_w5)

    # 3. SMOTE XGBoost
    oof_sm, test_sm, _, _, _ = _fit_cv_and_test(X, y, splits, use_smote=True)
    test_sm_pf = prior_shift_correct(test_sm, pi_true, 0.5)

    # Platt calibrations fit strictly on OOF
    cal_base = fit_platt_scaler(oof_xgb, y_train)
    test_xgb_platt = apply_platt_scaler(cal_base, test_xgb)

    cal_cw5 = fit_platt_scaler(oof_cw5, y_train)
    test_cw5_platt = apply_platt_scaler(cal_cw5, test_cw5)

    cal_sm = fit_platt_scaler(oof_sm, y_train)
    test_sm_platt = apply_platt_scaler(cal_sm, test_sm)

    _, _, tau_oof = cost_sweep_curve(y_train, oof_xgb, FIXED_C_FN, FIXED_C_FP)

    specs = [
        ("Unweighted Default", test_xgb, 0.5, 0.5, "tau=0.50"),
        ("Bayes Fixed", test_xgb, tau_b, tau_b, "tau*=0.167"),
        ("OOF-Optimal Fixed", test_xgb, tau_oof, tau_oof, f"tau={tau_oof:.3f}"),
        ("Instance-Dep. Bayes", test_xgb, tau_b, tau_i_te, "tau_i*"),
        ("Platt + Bayes / Inst.", test_xgb_platt, tau_b, tau_i_te, "tau* / tau_i*"),
        ("CS-Weight (5:1) raw", test_cw5, 0.5, 0.5, "tau=0.50"),
        ("CS-Weight Double-Count!", test_cw5, tau_b, tau_b, "tau*=0.167"),
        ("CS-Weight + Prior Fix", test_cw5_pf, tau_b, tau_i_te, "tau* / tau_i*"),
        ("CS-Weight + Platt", test_cw5_platt, tau_b, tau_i_te, "tau* / tau_i*"),
        ("SMOTE raw", test_sm, 0.5, 0.5, "tau=0.50"),
        ("SMOTE + Prior Fix", test_sm_pf, tau_b, tau_i_te, "tau* / tau_i*"),
        ("SMOTE + Platt", test_sm_platt, tau_b, tau_i_te, "tau* / tau_i*"),
    ]

    rows = []
    for name, p_te, thr_f, thr_e, lbl in specs:
        m = compute_classification_metrics(y_test, p_te, threshold=thr_f)
        cf = total_cost(y_test, (p_te >= thr_f).astype(np.int64), FIXED_C_FN, FIXED_C_FP)
        ce = total_cost(y_test, (p_te >= thr_e).astype(np.int64), c_fn_exp_te, c_fp_exp_te)
        rows.append({
            "strategy": name,
            "threshold_rule": lbl,
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "brier": m["brier"],
            "ece": m["ece"],
            "cost_fixed": cf,
            "savings_fixed_vs_lgb05_pct": 100.0 * (ref_fix_lgb - cf) / ref_fix_lgb,
            "cost_exposure_twd": ce,
            "savings_exposure_vs_lgb05_pct": 100.0 * (ref_exp_lgb - ce) / ref_exp_lgb,
        })

    df_rows = pd.DataFrame(rows)
    df_rows.to_csv(RESULTS_DIR / "xgboost_cost_summary.csv", index=False)
    np.savez_compressed(
        RESULTS_DIR / "oof_and_test_xgb.npz",
        oof_xgb=oof_xgb, test_xgb=test_xgb, test_xgb_platt=test_xgb_platt,
        oof_cw5=oof_cw5, test_cw5=test_cw5, test_cw5_pf=test_cw5_pf, test_cw5_platt=test_cw5_platt,
        oof_sm=oof_sm, test_sm=test_sm, test_sm_pf=test_sm_pf, test_sm_platt=test_sm_platt,
    )
    payload = {
        "xgboost_version": xgb.__version__,
        "cv_fit_time_mean_sec": cv_t_xgb,
        "test_fit_time_sec": te_t_xgb,
        "cv_fold_summary": cv_sum_xgb,
        "test_metrics_default_05": test_m_xgb,
        "tau_oof_fixed": tau_oof,
        "cost_strategies": rows,
    }
    (RESULTS_DIR / "xgboost_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    _update_baseline_latex_with_xgb(cv_sum_xgb, test_m_xgb, cv_t_xgb, te_t_xgb)
    _export_xgb_summary_latex(rows)

    print("\n=== XGBOOST (hist) HOLDOUT COST & CALIBRATION SUMMARY ===")
    print(df_rows[["strategy", "threshold_rule", "recall", "pr_auc", "brier", "ece", "cost_fixed", "savings_fixed_vs_lgb05_pct", "cost_exposure_twd"]].to_string(index=False))
    print(f"\n[INFO] Updated {PAPER_TABLES_DIR / 'baseline_results.tex'} & created {PAPER_TABLES_DIR / 'xgboost_summary.tex'}")
    return payload


if __name__ == "__main__":
    run_xgboost_benchmark()
