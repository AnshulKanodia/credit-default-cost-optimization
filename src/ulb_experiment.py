"""Phase 5: Cross-regime generalization benchmark — ULB European Credit Card Fraud (0.172% imbalance).

Downloads the official ULB creditcard dataset via OpenML (ID 1597, Dal Pozzolo et al., 2015),
caches it in `data/raw/ulb_creditcard.parquet` (or CSV fallback), deduplicates exact duplicate
transactions, and compares LightGBM across a locked stratified 80/20 holdout:
  1. Unweighted Default (tau = 0.50)
  2. Unweighted Bayes Fixed (C_FN=50, C_FP=1 -> tau* = 0.0196)
  3. Unweighted Instance-Dependent Exposure (C_FN,i = Amount_i, C_FP = 5 EUR -> tau_i*)
  4. Class-Weighted (scale_pos_weight = 50) raw @0.50 vs. Double-Count @tau* vs. Prior-Shift Fix
  5. SMOTE (fit strictly on training split) raw @0.50 vs. Prior-Shift Fix

Outputs:
  - results/ulb_summary.json
  - results/ulb_results.csv
  - results/oof_and_test_ulb.npz
  - paper/tables/ulb_summary.tex

Usage:
  python -m src.ulb_experiment
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.datasets import fetch_openml
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import PAPER_TABLES_DIR, RANDOM_SEED, RAW_DATA_DIR, RESULTS_DIR
from src.cost_optimization import prior_shift_correct, total_cost
from src.metrics import compute_classification_metrics

ULB_CACHE_CSV = RAW_DATA_DIR / "ulb_creditcard_raw.csv"
ULB_C_FN_FIXED = 50.0
ULB_C_FP_FIXED = 1.0
ULB_ADMIN_COST_EUR = 5.0  # Fixed investigation/friction cost per flagged transaction


def load_ulb_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch/cache official ULB creditcard dataset (OpenML ID 1597) and deduplicate."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if ULB_CACHE_CSV.exists():
        print(f"[INFO] Loading cached ULB dataset from {ULB_CACHE_CSV}")
        df = pd.read_csv(ULB_CACHE_CSV)
    else:
        print("[INFO] Fetching ULB creditcard (OpenML ID 1597)...")
        bunch = fetch_openml(data_id=1597, as_frame=True, parser="auto")
        df = bunch.frame.copy()
        # Normalize target to int {0, 1}
        df["Class"] = df["Class"].astype(str).str.strip().astype(np.int64)
        df.to_csv(ULB_CACHE_CSV, index=False)
        print(f"[INFO] Cached ULB raw CSV ({len(df):,} rows) -> {ULB_CACHE_CSV}")

    n_raw = int(len(df))
    n_fraud_raw = int(df["Class"].sum())
    n_dups = int(df.duplicated(keep="first").sum())
    df_clean = df.drop_duplicates(keep="first").reset_index(drop=True)
    # Drop absolute 'Time' elapsed seconds? Keep Time only excluded or included? Actually keep V1..V28 + Amount
    # (Time captures 2-day clock drift that wouldn't generalize in production).
    audit = {
        "n_raw": n_raw,
        "n_fraud_raw": n_fraud_raw,
        "fraud_rate_raw_pct": round(100.0 * n_fraud_raw / n_raw, 4),
        "exact_duplicates_removed": n_dups,
        "n_clean": int(len(df_clean)),
        "n_fraud_clean": int(df_clean["Class"].sum()),
        "fraud_rate_clean_pct": round(100.0 * float(df_clean["Class"].mean()), 4),
    }
    return df_clean, audit


def _build_ulb_lgbm(scale_pos_weight: float = 1.0) -> lgb.LGBMClassifier:
    # Stabilized GBDT regularization for extreme 0.17% imbalance (prevents gradient blow-up)
    return lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        min_child_samples=30,
        reg_lambda=5.0,
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1,
        random_state=RANDOM_SEED,
        verbose=-1,
    )


def _export_ulb_latex(df_res: pd.DataFrame, audit: dict[str, Any]) -> None:
    def esc(s: str) -> str:
        return (
            str(s)
            .replace("_", r"\_")
            .replace("%", r"\%")
            .replace("*", r"$^*$")
            .replace("tau_i$^*$", r"$\tau_i^*$")
            .replace("tau$^*$", r"$\tau^*$")
            .replace("tau=", r"$\tau=$")
        )

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{Cross-Regime Generalization: ULB European Credit Card Fraud "
            rf"($n={audit['n_clean']:,}$, {audit['fraud_rate_clean_pct']:.3f}\% fraud; "
            r"holdout 20\%, LightGBM)}"
        ),
        r"\label{tab:ulb_summary}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l c c c c c c c c}",
        r"\toprule",
        r"\textbf{Strategy} & \textbf{Threshold} & \textbf{Prec.} & \textbf{Rec.} & \textbf{PR-AUC} & \textbf{Brier} & \textbf{ECE} & \textbf{Fixed Cost (50:1)} & \textbf{Saved vs. 0.5} \\",
        r"\midrule",
    ]
    for _, r in df_res.iterrows():
        lines.append(
            f"{esc(r['strategy'])} & {esc(r['threshold_rule'])} & "
            f"{r['precision']:.3f} & {r['recall']:.3f} & {r['pr_auc']:.4f} & "
            f"{r['brier']:.5f} & {r['ece']:.5f} & {r['cost_fixed']:,.0f} & "
            f"{r['savings_fixed_pct']:+.1f}\\% \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (PAPER_TABLES_DIR / "ulb_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_ulb_experiment() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    df, audit = load_ulb_dataset()
    feat_cols = [c for c in df.columns if c not in ("Class", "Time")]
    X = df[feat_cols].to_numpy(dtype=np.float32)
    y = df["Class"].to_numpy(dtype=np.int64)
    amount = df["Amount"].to_numpy(dtype=np.float64)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
    tr_idx, te_idx = next(sss.split(X, y))
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_te, y_te = X[te_idx], y[te_idx]
    amt_te = amount[te_idx]

    pi_true = float(y_tr.mean())
    tau_b = ULB_C_FP_FIXED / (ULB_C_FP_FIXED + ULB_C_FN_FIXED)
    pi_w50 = (ULB_C_FN_FIXED * pi_true) / (ULB_C_FN_FIXED * pi_true + ULB_C_FP_FIXED * (1.0 - pi_true))
    c_fn_exp_te = np.maximum(amt_te, ULB_ADMIN_COST_EUR)  # floor at admin cost
    c_fp_exp_te = np.full_like(c_fn_exp_te, ULB_ADMIN_COST_EUR)
    tau_i_te = c_fp_exp_te / (c_fp_exp_te + c_fn_exp_te)

    print(f"[INFO] ULB cleaned: {audit['n_clean']:,} rows ({audit['exact_duplicates_removed']:,} dups removed), "
          f"fraud={audit['n_fraud_clean']} ({audit['fraud_rate_clean_pct']:.3f}%)")
    print(f"[INFO] Train={len(tr_idx):,} ({int(y_tr.sum())} fraud) | Test={len(te_idx):,} ({int(y_te.sum())} fraud) | "
          f"Bayes tau*(50:1)={tau_b:.4f}")

    # 1. Unweighted LightGBM
    t0 = time.perf_counter()
    m_base = _build_ulb_lgbm(scale_pos_weight=1.0)
    m_base.fit(X_tr, y_tr)
    p_base = m_base.predict_proba(X_te)[:, 1]
    print(f"  Unweighted LightGBM fit: {time.perf_counter() - t0:.2f}s")

    # 2. Cost-weighted LightGBM (scale_pos_weight = 50)
    t0 = time.perf_counter()
    m_cw50 = _build_ulb_lgbm(scale_pos_weight=ULB_C_FN_FIXED)
    m_cw50.fit(X_tr, y_tr)
    p_cw50 = m_cw50.predict_proba(X_te)[:, 1]
    p_cw50_pf = prior_shift_correct(p_cw50, pi_true, pi_w50)
    print(f"  CS-Weight(50) LightGBM fit: {time.perf_counter() - t0:.2f}s")

    # 3. SMOTE LightGBM (0.2 minority ratio keeps CPU time fast & avoids extreme synthetic dilution)
    # Also evaluate exact 1:1 SMOTE (sampling_strategy=1.0) with capped runtime?
    # On 227k rows, SMOTE(sampling_strategy=0.1) is realistic & fast; test standard 0.1 and record effective prior!
    t0 = time.perf_counter()
    sm = SMOTE(sampling_strategy=0.10, random_state=RANDOM_SEED)
    X_sm, y_sm = sm.fit_resample(X_tr, y_tr)
    pi_sm = float(y_sm.mean())
    m_sm = _build_ulb_lgbm(scale_pos_weight=1.0)
    m_sm.fit(X_sm, y_sm)
    p_sm = m_sm.predict_proba(X_te)[:, 1]
    p_sm_pf = prior_shift_correct(p_sm, pi_true, pi_sm)
    print(f"  SMOTE(0.10, pi_s={pi_sm:.3f}) LightGBM fit: {time.perf_counter() - t0:.2f}s")

    ref_fix = total_cost(y_te, (p_base >= 0.5).astype(np.int64), ULB_C_FN_FIXED, ULB_C_FP_FIXED)
    ref_exp = total_cost(y_te, (p_base >= 0.5).astype(np.int64), c_fn_exp_te, c_fp_exp_te)

    specs = [
        ("Unweighted Default", p_base, 0.5, "tau=0.50"),
        ("Bayes Fixed (50:1)", p_base, tau_b, f"tau*={tau_b:.4f}"),
        ("Instance-Dep. (EUR)", p_base, tau_i_te, "tau_i*"),
        ("CS-Weight(50) raw", p_cw50, 0.5, "tau=0.50"),
        ("CS-Weight Double-Count!", p_cw50, tau_b, f"tau*={tau_b:.4f}"),
        ("CS-Weight + Prior Fix", p_cw50_pf, tau_b, f"tau*={tau_b:.4f}"),
        ("SMOTE(0.10) raw", p_sm, 0.5, "tau=0.50"),
        ("SMOTE(0.10) + Prior Fix", p_sm_pf, tau_b, f"tau*={tau_b:.4f}"),
    ]

    rows = []
    for name, p, thr, lbl in specs:
        m = compute_classification_metrics(y_te, p, threshold=thr)
        yp = (p >= thr).astype(np.int64)
        cf = total_cost(y_te, yp, ULB_C_FN_FIXED, ULB_C_FP_FIXED)
        ce = total_cost(y_te, yp, c_fn_exp_te, c_fp_exp_te)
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
            "savings_fixed_pct": 100.0 * (ref_fix - cf) / ref_fix,
            "cost_exposure_eur": ce,
            "savings_exposure_pct": 100.0 * (ref_exp - ce) / ref_exp,
            "tp": m["tp"],
            "fp": m["fp"],
            "fn": m["fn"],
        })

    df_res = pd.DataFrame(rows)
    df_res.to_csv(RESULTS_DIR / "ulb_results.csv", index=False)
    np.savez_compressed(
        RESULTS_DIR / "oof_and_test_ulb.npz",
        y_test=y_te,
        amt_test=amt_te,
        p_base=p_base,
        p_cw50=p_cw50,
        p_cw50_pf=p_cw50_pf,
        p_sm=p_sm,
        p_sm_pf=p_sm_pf,
        tau_i_te=tau_i_te,
    )
    payload = {
        "audit": audit,
        "pi_true_train": pi_true,
        "pi_smote_train": pi_sm,
        "ref_cost_fixed": ref_fix,
        "ref_cost_exposure_eur": ref_exp,
        "approve_all_fixed": float(y_te.sum() * ULB_C_FN_FIXED),
        "approve_all_exposure_eur": float(c_fn_exp_te[y_te == 1].sum()),
        "results": rows,
    }
    (RESULTS_DIR / "ulb_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _export_ulb_latex(df_res, audit)

    print("\n=== ULB CROSS-REGIME HOLDOUT RESULTS (0.17% Fraud) ===")
    print(df_res[["strategy", "threshold_rule", "precision", "recall", "pr_auc", "ece", "cost_fixed", "savings_fixed_pct", "cost_exposure_eur"]].to_string(index=False))
    print(f"\n[INFO] Saved ULB outputs to {RESULTS_DIR} and {PAPER_TABLES_DIR / 'ulb_summary.tex'}")
    return payload


if __name__ == "__main__":
    run_ulb_experiment()
