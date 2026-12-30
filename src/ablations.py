"""Phase 3: Data cleaning, scaling, and PAY_* encoding ablation study (5-fold CV only).

Evaluates three controlled ablation axes strictly on the training set CV folds (test set untouched):
  1. Preprocessing / Skewness ablation (locked 5-fold CV):
     - Unscaled raw monetary amounts
     - Fold-local RobustScaler only
     - Stateless log1p/signed_log1p + fold-local RobustScaler
  2. Repayment-code encoding ablation (locked 5-fold CV):
     - Preserving PAY_* {-2, -1, 0, 1..8} (inactive & revolving signal)
     - Collapsing PAY_* {-2, -1, 0} -> 0 (common simplification)
  3. Raw uncleaned vs. Cleaned UCI dataset (separate 5-fold CV comparing raw 30,000 rows
     with duplicates + undocumented EDUCATION/MARRIAGE codes vs. cleaned 29,965 rows).

Outputs:
  - results/cleaning_ablation.json
  - results/cleaning_ablation.csv
  - paper/tables/cleaning_ablation.tex

Usage:
  python -m src.ablations
"""

from __future__ import annotations

import json
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.baselines import CLEAN_PAY_STATUS_COLS, LOG_TRANSFORM_CSV_PATH, NOMINAL_COLS
from src.config import (
    CLEANED_CSV_PATH,
    N_FOLDS,
    PAPER_TABLES_DIR,
    RANDOM_SEED,
    RAW_TARGET_COL,
    RAW_XLS_PATH,
    RESULTS_DIR,
    TARGET_COL,
)
from src.metrics import compute_classification_metrics, summarize_fold_metrics
from src.splits import load_splits, verify_splits


def _build_lr(feature_cols: list[str], scale: bool, ohe_cols: list[str] = NOMINAL_COLS) -> Pipeline:
    num_cols = [c for c in feature_cols if c not in ohe_cols]
    num_step = RobustScaler() if scale else "passthrough"
    preproc = ColumnTransformer(
        transformers=[
            ("num", num_step, num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), ohe_cols),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("preproc", preproc),
        ("clf", LogisticRegression(C=1.0, max_iter=1500, solver="lbfgs", random_state=RANDOM_SEED)),
    ])


def _build_lgbm() -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        min_child_samples=30,
        n_jobs=-1,
        random_state=RANDOM_SEED,
        verbose=-1,
    )


def _eval_locked_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    builder,
) -> dict[str, dict[str, float]]:
    fold_metrics = []
    for tr_idx, va_idx, _ in folds:
        model = builder()
        model.fit(X.iloc[tr_idx], y[tr_idx])
        p_va = model.predict_proba(X.iloc[va_idx])[:, 1]
        fold_metrics.append(compute_classification_metrics(y[va_idx], p_va, threshold=0.5))
    return summarize_fold_metrics(fold_metrics)


def _eval_standalone_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    builder,
) -> dict[str, dict[str, float]]:
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    fold_metrics = []
    for tr_idx, va_idx in skf.split(X, y):
        model = builder()
        model.fit(X.iloc[tr_idx], y[tr_idx])
        p_va = model.predict_proba(X.iloc[va_idx])[:, 1]
        fold_metrics.append(compute_classification_metrics(y[va_idx], p_va, threshold=0.5))
    return summarize_fold_metrics(fold_metrics)


def _record(group: str, model_name: str, variant: str, summary: dict[str, dict[str, float]]) -> dict[str, Any]:
    return {
        "group": group,
        "model": model_name,
        "variant": variant,
        "f1_mean": summary["f1"]["mean"],
        "f1_std": summary["f1"]["std"],
        "roc_auc_mean": summary["roc_auc"]["mean"],
        "roc_auc_std": summary["roc_auc"]["std"],
        "pr_auc_mean": summary["pr_auc"]["mean"],
        "pr_auc_std": summary["pr_auc"]["std"],
        "brier_mean": summary["brier"]["mean"],
        "brier_std": summary["brier"]["std"],
        "ece_mean": summary["ece"]["mean"],
        "ece_std": summary["ece"]["std"],
    }


def export_ablation_latex(rows: list[dict[str, Any]], out_path) -> None:
    """Export IEEE 2-column LaTeX table for preprocessing, PAY_*, and raw-vs-cleaned ablations."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Controlled 5-Fold CV Ablation Study: Preprocessing, Repayment-Code Encoding, and Cleaning Impact ($\tau = 0.50$)}",
        r"\label{tab:cleaning_ablation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l l l c c c c c}",
        r"\toprule",
        r"\textbf{Ablation Axis} & \textbf{Model} & \textbf{Variant} & \textbf{F1} & \textbf{ROC-AUC} & \textbf{PR-AUC} & \textbf{Brier} & \textbf{ECE} \\",
        r"\midrule",
    ]
    prev_group = None
    for r in rows:
        if prev_group is not None and r["group"] != prev_group:
            lines.append(r"\midrule")
        prev_group = r["group"]
        variant_tex = r["variant"].replace("_", r"\_").replace("{", r"\{").replace("}", r"\}").replace("->", r"$\rightarrow$")
        grp_tex = r["group"].replace("_", r"\_")
        lines.append(
            f"{grp_tex} & {r['model']} & {variant_tex} & "
            f"${r['f1_mean']:.3f}\\pm{r['f1_std']:.3f}$ & "
            f"${r['roc_auc_mean']:.4f}\\pm{r['roc_auc_std']:.4f}$ & "
            f"${r['pr_auc_mean']:.4f}\\pm{r['pr_auc_std']:.4f}$ & "
            f"${r['brier_mean']:.4f}\\pm{r['brier_std']:.4f}$ & "
            f"${r['ece_mean']:.4f}\\pm{r['ece_std']:.4f}$ \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_ablations() -> list[dict[str, Any]]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    df_clean = pd.read_csv(CLEANED_CSV_PATH)
    df_log = pd.read_csv(LOG_TRANSFORM_CSV_PATH)
    feature_cols = [c for c in df_clean.columns if c != TARGET_COL]
    X_clean = df_clean[feature_cols]
    X_log = df_log[feature_cols]
    y = df_clean[TARGET_COL].to_numpy(dtype=np.int64)

    splits = load_splits()
    verify_splits(splits, y)
    folds = splits.iter_folds()

    rows: list[dict[str, Any]] = []

    print("[INFO] 1/3 Preprocessing & skewness ablation (locked 5-fold CV)...")
    for variant, X_use, scale in [
        ("Unscaled", X_clean, False),
        ("RobustScaler only", X_clean, True),
        ("log1p + RobustScaler", X_log, True),
    ]:
        s_lr = _eval_locked_cv(X_use, y, folds, lambda sc=scale: _build_lr(feature_cols, scale=sc))
        rows.append(_record("Scaling / Skewness", "LogReg", variant, s_lr))
        print(f"  [LogReg | {variant:22s}] PR-AUC={s_lr['pr_auc']['mean']:.4f} | ROC-AUC={s_lr['roc_auc']['mean']:.4f} | ECE={s_lr['ece']['mean']:.4f}")

        if variant != "RobustScaler only":
            # Trees are invariant to monotonic feature scaling; compare raw vs. log1p
            lgb_var = "Raw monetary" if variant == "Unscaled" else "log1p monetary"
            s_lgb = _eval_locked_cv(X_use, y, folds, _build_lgbm)
            rows.append(_record("Scaling / Skewness", "LightGBM", lgb_var, s_lgb))
            print(f"  [LightGBM | {lgb_var:20s}] PR-AUC={s_lgb['pr_auc']['mean']:.4f} | ROC-AUC={s_lgb['roc_auc']['mean']:.4f} | ECE={s_lgb['ece']['mean']:.4f}")

    print("[INFO] 2/3 PAY_* code ablation (locked 5-fold CV)...")
    X_log_collapsed = X_log.copy()
    X_clean_collapsed = X_clean.copy()
    for col in CLEAN_PAY_STATUS_COLS:
        X_log_collapsed[col] = X_log_collapsed[col].replace({-2: 0, -1: 0})
        X_clean_collapsed[col] = X_clean_collapsed[col].replace({-2: 0, -1: 0})

    for variant, X_lr, X_lgb in [
        ("Preserve {-2,-1,0}", X_log, X_clean),
        ("Collapse {-2,-1,0}->0", X_log_collapsed, X_clean_collapsed),
    ]:
        s_lr = _eval_locked_cv(X_lr, y, folds, lambda: _build_lr(feature_cols, scale=True))
        s_lgb = _eval_locked_cv(X_lgb, y, folds, _build_lgbm)
        rows.append(_record("PAY_* Codes", "LogReg", variant, s_lr))
        rows.append(_record("PAY_* Codes", "LightGBM", variant, s_lgb))
        print(f"  [LogReg   | {variant:22s}] PR-AUC={s_lr['pr_auc']['mean']:.4f} | ROC-AUC={s_lr['roc_auc']['mean']:.4f}")
        print(f"  [LightGBM | {variant:22s}] PR-AUC={s_lgb['pr_auc']['mean']:.4f} | ROC-AUC={s_lgb['roc_auc']['mean']:.4f}")

    print("[INFO] 3/3 Raw uncleaned (30,000 rows) vs. Cleaned (29,965 rows) 5-fold CV...")
    df_raw = pd.read_excel(RAW_XLS_PATH, header=1).drop(columns=["ID"])
    raw_feat_cols = [c for c in df_raw.columns if c != RAW_TARGET_COL]
    X_raw_full = df_raw[raw_feat_cols]
    y_raw_full = df_raw[RAW_TARGET_COL].to_numpy(dtype=np.int64)

    for variant, X_lr_f, X_lgb_f, y_f, fcols in [
        ("Raw UCI (30,000, uncleaned)", X_raw_full, X_raw_full, y_raw_full, raw_feat_cols),
        ("Cleaned UCI (29,965, log1p LR)", X_log, X_clean, y, feature_cols),
    ]:
        s_lr = _eval_standalone_cv(X_lr_f, y_f, lambda fc=fcols: _build_lr(fc, scale=True))
        s_lgb = _eval_standalone_cv(X_lgb_f, y_f, _build_lgbm)
        rows.append(_record("Raw vs. Cleaned", "LogReg", variant, s_lr))
        rows.append(_record("Raw vs. Cleaned", "LightGBM", variant, s_lgb))
        print(f"  [LogReg   | {variant:30s}] PR-AUC={s_lr['pr_auc']['mean']:.4f} | Brier={s_lr['brier']['mean']:.4f} | ECE={s_lr['ece']['mean']:.4f}")
        print(f"  [LightGBM | {variant:30s}] PR-AUC={s_lgb['pr_auc']['mean']:.4f} | Brier={s_lgb['brier']['mean']:.4f} | ECE={s_lgb['ece']['mean']:.4f}")

    (RESULTS_DIR / "cleaning_ablation.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "cleaning_ablation.csv", index=False)
    export_ablation_latex(rows, PAPER_TABLES_DIR / "cleaning_ablation.tex")
    print(f"\n[INFO] Saved ablation outputs to {RESULTS_DIR} and {PAPER_TABLES_DIR / 'cleaning_ablation.tex'}")
    return rows


if __name__ == "__main__":
    run_ablations()
