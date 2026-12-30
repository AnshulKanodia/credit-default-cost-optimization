"""Phase 3: Baseline & benchmark models under the locked zero-leakage 5-fold CV protocol.

Trains five CPU-friendly model families at the default probability threshold (tau = 0.5):
  1. Logistic Regression (L2-regularized convex baseline; log1p/signed_log1p + RobustScaler + OHE)
  2. Random Forest (bagged decision trees)
  3. LightGBM (gradient-boosted leaf-wise trees)
  4. HistGradientBoosting (scikit-learn histogram GBDT; local counterpart to XGBoost)
  5. Balanced Random Forest (imbalanced-learn undersampled ensemble benchmark)

Note on XGBoost: Local Windows Application Control policy blocks `xgboost.dll` (WinError 4551).
A Colab-compatible export option is provided via the saved `splits.npz` indices so XGBoost
can be evaluated on identical folds without bypassing local security policies.

Outputs:
  - results/baseline_metrics.json
  - results/baseline_cv_summary.csv
  - results/baseline_test_metrics.csv
  - results/oof_and_test_baselines.npz   (saved for Phase 4-5 optimization & stats tests)
  - paper/tables/baseline_results.tex

Usage:
  python -m src.baselines
"""

from __future__ import annotations

import json
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.config import (
    BILL_AMT_COLS,
    CLEANED_CSV_PATH,
    PAPER_TABLES_DIR,
    PAY_AMT_COLS,
    RANDOM_SEED,
    RESULTS_DIR,
    TARGET_COL,
)
from src.metrics import compute_classification_metrics, summarize_fold_metrics
from src.splits import load_splits, verify_splits

NOMINAL_COLS = ["SEX", "EDUCATION", "MARRIAGE"]
CLEAN_PAY_STATUS_COLS = ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
LOG_TRANSFORM_CSV_PATH = CLEANED_CSV_PATH.parent / "credit_card_default_log_transformed.csv"


def load_modeling_data() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, list[str]]:
    """Load cleaned raw-scale and stateless log-transformed feature matrices."""
    df_clean = pd.read_csv(CLEANED_CSV_PATH)
    df_log = pd.read_csv(LOG_TRANSFORM_CSV_PATH)
    assert len(df_clean) == len(df_log), "Cleaned and log-transformed row counts differ!"
    feature_cols = [c for c in df_clean.columns if c != TARGET_COL]
    y = df_clean[TARGET_COL].to_numpy(dtype=np.int64)
    return df_clean[feature_cols], df_log[feature_cols], y, feature_cols


def build_logistic_pipeline(feature_cols: list[str], seed: int = RANDOM_SEED) -> Pipeline:
    """Build leak-free L2 Logistic Regression pipeline (fold-local scaling + OHE)."""
    num_cols = [c for c in feature_cols if c not in NOMINAL_COLS]
    preproc = ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                NOMINAL_COLS,
            ),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("preproc", preproc),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=seed)),
    ])


def get_model_specs(feature_cols: list[str], seed: int = RANDOM_SEED) -> list[dict[str, Any]]:
    """Define baseline model configurations, data views, and builders."""
    return [
        {
            "key": "logreg",
            "label": "Logistic Regression (L2)",
            "use_log_data": True,
            "builder": lambda: build_logistic_pipeline(feature_cols, seed=seed),
        },
        {
            "key": "rf",
            "label": "Random Forest",
            "use_log_data": False,
            "builder": lambda: RandomForestClassifier(
                n_estimators=300,
                max_depth=14,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=seed,
            ),
        },
        {
            "key": "lgbm",
            "label": "LightGBM",
            "use_log_data": False,
            "builder": lambda: lgb.LGBMClassifier(
                n_estimators=300,
                learning_rate=0.03,
                num_leaves=31,
                subsample_for_bin=50000,
                colsample_bytree=0.8,
                subsample=0.8,
                subsample_freq=1,
                min_child_samples=30,
                n_jobs=-1,
                random_state=seed,
                verbose=-1,
            ),
        },
        {
            "key": "hgb",
            "label": "HistGradientBoosting",
            "use_log_data": False,
            "builder": lambda: HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.03,
                max_leaf_nodes=31,
                min_samples_leaf=30,
                l2_regularization=1.0,
                random_state=seed,
            ),
        },
        {
            "key": "balanced_rf",
            "label": "Balanced Random Forest",
            "use_log_data": False,
            "builder": lambda: BalancedRandomForestClassifier(
                n_estimators=300,
                max_depth=14,
                min_samples_leaf=5,
                sampling_strategy="all",
                replacement=True,
                bootstrap=False,
                n_jobs=-1,
                random_state=seed,
            ),
        },
    ]


def export_baseline_latex(
    cv_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    out_path,
) -> None:
    """Export IEEE 2-column LaTeX table combining 5-fold CV (mean ± std) & untouched holdout."""
    test_map = {r["key"]: r for r in test_rows}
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
    for r in cv_rows:
        lines.append(
            f"{r['label']} & "
            f"${r['precision_mean']:.3f} \\pm {r['precision_std']:.3f}$ & "
            f"${r['recall_mean']:.3f} \\pm {r['recall_std']:.3f}$ & "
            f"${r['f1_mean']:.3f} \\pm {r['f1_std']:.3f}$ & "
            f"${r['roc_auc_mean']:.4f} \\pm {r['roc_auc_std']:.4f}$ & "
            f"${r['pr_auc_mean']:.4f} \\pm {r['pr_auc_std']:.4f}$ & "
            f"${r['brier_mean']:.4f} \\pm {r['brier_std']:.4f}$ & "
            f"${r['ece_mean']:.4f} \\pm {r['ece_std']:.4f}$ & "
            f"{r['fit_time_mean']:.2f} \\\\"
        )
    lines.extend([
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Untouched Holdout Test Set ($n = 5{,}993$, Refit on Full Training Split)}} \\",
    ])
    for r in cv_rows:
        t = test_map[r["key"]]
        lines.append(
            f"{t['label']} & "
            f"{t['precision']:.3f} & "
            f"{t['recall']:.3f} & "
            f"{t['f1']:.3f} & "
            f"{t['roc_auc']:.4f} & "
            f"{t['pr_auc']:.4f} & "
            f"{t['brier']:.4f} & "
            f"{t['ece']:.4f} & "
            f"{t['fit_time_sec']:.2f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_baselines() -> dict[str, Any]:
    """Run all baseline models across the locked 5-fold CV and holdout test set."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    X_raw, X_log, y, feature_cols = load_modeling_data()
    splits = load_splits()
    verify_splits(splits, y)

    y_train = y[splits.train_idx]
    y_test = y[splits.test_idx]
    folds = splits.iter_folds()

    specs = get_model_specs(feature_cols, seed=RANDOM_SEED)
    all_results: dict[str, Any] = {"threshold": 0.5, "models": {}}
    saved_arrays: dict[str, np.ndarray] = {
        "train_idx": splits.train_idx,
        "test_idx": splits.test_idx,
        "y_train": y_train,
        "y_test": y_test,
    }
    cv_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    print("[INFO] Running Phase 3 baselines (5-fold CV + locked holdout test)...")
    for spec in specs:
        key = spec["key"]
        label = spec["label"]
        X_use = X_log if spec["use_log_data"] else X_raw

        oof_prob = np.zeros(len(splits.train_idx), dtype=np.float64)
        fold_metrics: list[dict[str, Any]] = []
        fold_times: list[float] = []

        for fold_id, (tr_idx, va_idx, va_pos) in enumerate(folds):
            model = spec["builder"]()
            t0 = time.perf_counter()
            model.fit(X_use.iloc[tr_idx], y[tr_idx])
            dt = time.perf_counter() - t0
            p_va = model.predict_proba(X_use.iloc[va_idx])[:, 1]
            oof_prob[va_pos] = p_va
            fm = compute_classification_metrics(y[va_idx], p_va, threshold=0.5)
            fm["fit_time_sec"] = float(dt)
            fold_metrics.append(fm)
            fold_times.append(dt)

        cv_summary = summarize_fold_metrics(fold_metrics)
        oof_overall = compute_classification_metrics(y_train, oof_prob, threshold=0.5)

        # Refit once on full training split to score untouched holdout test set
        full_model = spec["builder"]()
        t0 = time.perf_counter()
        full_model.fit(X_use.iloc[splits.train_idx], y_train)
        test_fit_time = time.perf_counter() - t0
        test_prob = full_model.predict_proba(X_use.iloc[splits.test_idx])[:, 1]
        test_metrics = compute_classification_metrics(y_test, test_prob, threshold=0.5)
        test_metrics["fit_time_sec"] = float(test_fit_time)

        saved_arrays[f"oof_{key}"] = oof_prob
        saved_arrays[f"test_{key}"] = test_prob

        all_results["models"][key] = {
            "label": label,
            "use_log_data": spec["use_log_data"],
            "cv_fold_summary": cv_summary,
            "cv_folds": fold_metrics,
            "oof_metrics": oof_overall,
            "test_metrics": test_metrics,
        }

        cv_row = {
            "key": key,
            "label": label,
            "data_view": "log1p+RobustScaler+OHE" if spec["use_log_data"] else "cleaned_raw",
            "fit_time_mean": float(np.mean(fold_times)),
        }
        for m in ("precision", "recall", "f1", "roc_auc", "pr_auc", "brier", "ece", "ece_quantile", "log_loss"):
            cv_row[f"{m}_mean"] = cv_summary[m]["mean"]
            cv_row[f"{m}_std"] = cv_summary[m]["std"]
        cv_rows.append(cv_row)

        test_row = {"key": key, "label": label, **test_metrics}
        test_rows.append(test_row)

        print(
            f"  [{label:24s}] CV PR-AUC={cv_summary['pr_auc']['mean']:.4f}±{cv_summary['pr_auc']['std']:.4f} | "
            f"ROC-AUC={cv_summary['roc_auc']['mean']:.4f} | "
            f"Brier={cv_summary['brier']['mean']:.4f} | ECE={cv_summary['ece']['mean']:.4f} | "
            f"Test F1={test_metrics['f1']:.3f} | Time={np.mean(fold_times):.2f}s"
        )

    # Save artifacts
    np.savez_compressed(RESULTS_DIR / "oof_and_test_baselines.npz", **saved_arrays)
    (RESULTS_DIR / "baseline_metrics.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    pd.DataFrame(cv_rows).to_csv(RESULTS_DIR / "baseline_cv_summary.csv", index=False)
    pd.DataFrame(test_rows).to_csv(RESULTS_DIR / "baseline_test_metrics.csv", index=False)
    export_baseline_latex(cv_rows, test_rows, PAPER_TABLES_DIR / "baseline_results.tex")

    print(f"\n[INFO] Saved baseline outputs to {RESULTS_DIR} and {PAPER_TABLES_DIR / 'baseline_results.tex'}")
    return all_results


if __name__ == "__main__":
    run_baselines()
