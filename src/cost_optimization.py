"""Phase 4: Dual asymmetric cost matrices, convex/focal/exposure losses, prior-shift fix & calibration.

Strictly zero-leakage protocol:
  - Uses locked 5-fold CV splits inside the training set (`data/processed/splits.npz`).
  - All scalers, SMOTE resamplers, Platt/Isotonic calibrators, and empirical OOF thresholds
    are fit STRICTLY on training folds / OOF predictions — NEVER on the untouched holdout test set.
  - Saves ALL OOF and Test probability arrays to `results/oof_and_test_phase4.npz` for Phase 5
    statistical testing and Phase 6 vector PDF publication figures.

Dual Cost Matrices:
  (A) Fixed Asymmetric Cost: C_FN = 5.0, C_FP = 1.0 (plus sensitivity sweep C_FN/C_FP in {2..20}).
  (B) Example-Dependent Exposure Cost (Bahnsen et al., 2015 style, TWD):
      E_i = max(BILL_AMT1_i, 0.10 * LIMIT_BAL_i, 5000.0)
      C_FN,i = LGD * E_i  (LGD = 0.45)
      C_FP,i = 1500.0 TWD (manual review + customer friction cost)

Usage:
  python -m src.cost_optimization
"""

from __future__ import annotations

import json
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.baselines import CLEAN_PAY_STATUS_COLS, LOG_TRANSFORM_CSV_PATH, NOMINAL_COLS
from src.config import CLEANED_CSV_PATH, PAPER_TABLES_DIR, RANDOM_SEED, RESULTS_DIR, TARGET_COL
from src.metrics import compute_classification_metrics
from src.splits import load_splits, verify_splits

EPS = 1e-7

# Cost matrix parameters
FIXED_C_FN = 5.0
FIXED_C_FP = 1.0
SENSITIVITY_RATIOS = [2, 3, 4, 5, 7, 10, 15, 20]

LGD = 0.45
MIN_EXPOSURE_TWD = 5000.0
LIMIT_BAL_EXPOSURE_FRAC = 0.10
REVIEW_COST_TWD = 1500.0

# Focal Loss hyperparameters
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.75


def compute_exposure_costs(df_clean: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Compute Bahnsen-style client-specific C_FN,i and C_FP,i in TWD."""
    bill1 = df_clean["BILL_AMT1"].to_numpy(dtype=np.float64)
    limit_bal = df_clean["LIMIT_BAL"].to_numpy(dtype=np.float64)
    exposure = np.maximum.reduce([
        bill1,
        LIMIT_BAL_EXPOSURE_FRAC * limit_bal,
        np.full_like(bill1, MIN_EXPOSURE_TWD),
    ])
    c_fn = LGD * exposure
    c_fp = np.full_like(c_fn, REVIEW_COST_TWD)
    return c_fn, c_fp


def total_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    c_fn: float | np.ndarray,
    c_fp: float | np.ndarray,
) -> float:
    """Compute asymmetric total financial cost: sum(C_FN * FN + C_FP * FP)."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    fn_mask = (y_t == 1) & (y_p == 0)
    fp_mask = (y_t == 0) & (y_p == 1)
    c_fn_arr = np.broadcast_to(np.asarray(c_fn, dtype=np.float64), y_t.shape)
    c_fp_arr = np.broadcast_to(np.asarray(c_fp, dtype=np.float64), y_t.shape)
    return float(c_fn_arr[fn_mask].sum() + c_fp_arr[fp_mask].sum())


def cost_sweep_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    c_fn: float | np.ndarray,
    c_fp: float | np.ndarray,
    n_grid: int = 200,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Evaluate total cost over a uniform threshold grid and return (taus, costs, best_tau)."""
    taus = np.linspace(0.01, 0.99, n_grid)
    costs = np.array([total_cost(y_true, (y_prob >= t).astype(np.int64), c_fn, c_fp) for t in taus])
    best_tau = float(taus[int(np.argmin(costs))])
    return taus, costs, best_tau


def prior_shift_correct(p_s: np.ndarray, pi_true: float, pi_train: float) -> np.ndarray:
    """Analytic Bayes prior-shift recalibration (Proposition 3 / Dal Pozzolo et al., 2015)."""
    p_clip = np.clip(np.asarray(p_s, dtype=np.float64), EPS, 1.0 - EPS)
    shift = np.log((pi_true * (1.0 - pi_train)) / ((1.0 - pi_true) * pi_train))
    return expit(logit(p_clip) + shift)


def fit_platt_scaler(oof_prob: np.ndarray, y_true: np.ndarray) -> LogisticRegression:
    """Fit Platt (sigmoid) scaling on logit-transformed probabilities strictly on OOF data."""
    z = logit(np.clip(oof_prob, EPS, 1.0 - EPS)).reshape(-1, 1)
    cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
    cal.fit(z, y_true)
    return cal


def apply_platt_scaler(cal: LogisticRegression, prob: np.ndarray) -> np.ndarray:
    z = logit(np.clip(prob, EPS, 1.0 - EPS)).reshape(-1, 1)
    return cal.predict_proba(z)[:, 1]


def fit_isotonic_calibrator(oof_prob: np.ndarray, y_true: np.ndarray) -> IsotonicRegression:
    cal = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    cal.fit(np.clip(oof_prob, 0.0, 1.0), y_true)
    return cal


# ---------------- Custom Focal Loss (LightGBM) ----------------
def focal_loss_objective(
    y_true: np.ndarray,
    y_pred_margin: np.ndarray,
    alpha: float = FOCAL_ALPHA,
    gamma: float = FOCAL_GAMMA,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact binary Focal Loss gradient and positive-floored Hessian wrt raw margin z."""
    p = expit(np.clip(y_pred_margin, -25.0, 25.0))
    p_safe = np.clip(p, EPS, 1.0 - EPS)
    y = y_true.astype(np.float64)

    # Exact gradient
    g_pos = alpha * ((1.0 - p_safe) ** gamma) * (gamma * p_safe * np.log(p_safe) + p_safe - 1.0)
    g_neg = -(1.0 - alpha) * (p_safe ** gamma) * (gamma * (1.0 - p_safe) * np.log(1.0 - p_safe) - p_safe)
    grad = np.where(y == 1.0, g_pos, g_neg)

    # Exact Hessian via analytic derivative wrt z (dp/dz = p*(1-p))
    pq = p_safe * (1.0 - p_safe)
    # Pos branch: d/dp [g_pos] * pq
    u_pos = gamma * p_safe * np.log(p_safe) + p_safe - 1.0
    du_pos_dp = gamma * (np.log(p_safe) + 1.0) + 1.0
    h_pos = alpha * (
        -gamma * ((1.0 - p_safe) ** max(gamma - 1.0, 0.0)) * u_pos
        + ((1.0 - p_safe) ** gamma) * du_pos_dp
    ) * pq
    # Neg branch: d/dp [g_neg] * pq
    u_neg = gamma * (1.0 - p_safe) * np.log(1.0 - p_safe) - p_safe
    du_neg_dp = -gamma * (np.log(1.0 - p_safe) + 1.0) - 1.0
    h_neg = -(1.0 - alpha) * (
        gamma * (p_safe ** max(gamma - 1.0, 0.0)) * u_neg
        + (p_safe ** gamma) * du_neg_dp
    ) * pq
    hess = np.maximum(np.where(y == 1.0, h_pos, h_neg), 1e-4)
    return grad, hess


def lgb_focal_objective(
    y_true: np.ndarray,
    y_pred_margin: np.ndarray,
    weight: np.ndarray | None = None,
    group: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """LightGBM sklearn-API wrapper for binary Focal Loss (accepts optional weight/group)."""
    return focal_loss_objective(y_true, y_pred_margin, alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA)


def verify_focal_loss_derivatives() -> None:
    """Finite-difference unit check confirming exact Focal Loss gradient & Hessian."""
    def loss_fn(y, z):
        p = np.clip(expit(z), EPS, 1.0 - EPS)
        return np.where(
            y == 1,
            -FOCAL_ALPHA * ((1 - p) ** FOCAL_GAMMA) * np.log(p),
            -(1 - FOCAL_ALPHA) * (p ** FOCAL_GAMMA) * np.log(1 - p),
        )

    y = np.array([1.0, 1.0, 0.0, 0.0])
    z = np.array([-1.2, 0.7, -0.8, 1.1])
    eps = 1e-5
    g_num = (loss_fn(y, z + eps) - loss_fn(y, z - eps)) / (2 * eps)
    h_num = (loss_fn(y, z + eps) - 2 * loss_fn(y, z) + loss_fn(y, z - eps)) / (eps ** 2)
    g, h = focal_loss_objective(y, z)
    max_g_err = float(np.max(np.abs(g - g_num)))
    assert max_g_err < 1e-6, f"Focal grad mismatch: {max_g_err}"
    # Check Hessian matches numerical where convex (positive)
    pos_mask = h_num > 1e-3
    if pos_mask.any():
        max_h_err = float(np.max(np.abs(h[pos_mask] - h_num[pos_mask])))
        assert max_h_err < 1e-4, f"Focal hess mismatch: {max_h_err}"
    print(f"[PASS] Focal Loss gradient verified (max err={max_g_err:.2e}).")


def _build_lr_pipeline(feature_cols: list[str], class_weight=None) -> Pipeline:
    num_cols = [c for c in feature_cols if c not in NOMINAL_COLS]
    preproc = ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), NOMINAL_COLS),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("preproc", preproc),
        ("clf", LogisticRegression(C=1.0, max_iter=1500, solver="lbfgs",
                                   class_weight=class_weight, random_state=RANDOM_SEED)),
    ])


def _build_lgbm(scale_pos_weight: float = 1.0, objective: str | Any = "binary") -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective=objective,
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        min_child_samples=30,
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1,
        random_state=RANDOM_SEED,
        verbose=-1,
    )


def _fit_cv_and_test(
    X: pd.DataFrame,
    y: np.ndarray,
    splits,
    builder,
    sample_weight_full: np.ndarray | None = None,
    use_smote: bool = False,
    is_margin_model: bool = False,
    is_lr: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit model across locked 5 CV folds (OOF) + full train refit (test)."""
    oof = np.zeros(len(splits.train_idx), dtype=np.float64)
    t0 = time.perf_counter()

    for tr_idx, va_idx, va_pos in splits.iter_folds():
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va = X.iloc[va_idx]
        model = builder()

        if use_smote:
            # Fit scaler + OHE before SMOTE when linear; SMOTE directly on numeric frame for trees
            if is_lr:
                preproc = model.named_steps["preproc"]
                X_tr_t = preproc.fit_transform(X_tr)
                X_va_t = preproc.transform(X_va)
                X_res, y_res = SMOTE(random_state=RANDOM_SEED).fit_resample(X_tr_t, y_tr)
                model.named_steps["clf"].fit(X_res, y_res)
                raw = model.named_steps["clf"].predict_proba(X_va_t)[:, 1]
            else:
                X_res, y_res = SMOTE(random_state=RANDOM_SEED).fit_resample(X_tr, y_tr)
                model.fit(X_res, y_res)
                raw = model.predict_proba(X_va)[:, 1]
        elif sample_weight_full is not None:
            sw_tr = sample_weight_full[tr_idx]
            if is_lr:
                model.fit(X_tr, y_tr, clf__sample_weight=sw_tr)
            else:
                model.fit(X_tr, y_tr, sample_weight=sw_tr)
            raw = model.predict_proba(X_va)[:, 1]
        else:
            model.fit(X_tr, y_tr)
            if is_margin_model:
                raw = expit(model.predict(X_va, raw_score=True))
            else:
                raw = model.predict_proba(X_va)[:, 1]
        oof[va_pos] = raw

    # Refit once on full training split
    full_model = builder()
    X_full_tr, y_full_tr = X.iloc[splits.train_idx], y[splits.train_idx]
    X_full_te = X.iloc[splits.test_idx]
    if use_smote:
        if is_lr:
            preproc = full_model.named_steps["preproc"]
            X_tr_t = preproc.fit_transform(X_full_tr)
            X_te_t = preproc.transform(X_full_te)
            X_res, y_res = SMOTE(random_state=RANDOM_SEED).fit_resample(X_tr_t, y_full_tr)
            full_model.named_steps["clf"].fit(X_res, y_res)
            test_prob = full_model.named_steps["clf"].predict_proba(X_te_t)[:, 1]
        else:
            X_res, y_res = SMOTE(random_state=RANDOM_SEED).fit_resample(X_full_tr, y_full_tr)
            full_model.fit(X_res, y_res)
            test_prob = full_model.predict_proba(X_full_te)[:, 1]
    elif sample_weight_full is not None:
        sw_tr = sample_weight_full[splits.train_idx]
        if is_lr:
            full_model.fit(X_full_tr, y_full_tr, clf__sample_weight=sw_tr)
        else:
            full_model.fit(X_full_tr, y_full_tr, sample_weight=sw_tr)
        test_prob = full_model.predict_proba(X_full_te)[:, 1]
    else:
        full_model.fit(X_full_tr, y_full_tr)
        if is_margin_model:
            test_prob = expit(full_model.predict(X_full_te, raw_score=True))
        else:
            test_prob = full_model.predict_proba(X_full_te)[:, 1]

    elapsed = time.perf_counter() - t0
    return oof, test_prob, elapsed


def _eval_strategy_row(
    family: str,
    strategy: str,
    y_test: np.ndarray,
    p_test: np.ndarray,
    threshold: float | np.ndarray,
    c_fn_fix: float,
    c_fp_fix: float,
    ref_cost_fix: float,
    c_fn_exp: np.ndarray,
    c_fp_exp: np.ndarray,
    ref_cost_exp: float,
    threshold_label: str,
) -> dict[str, Any]:
    m = compute_classification_metrics(y_test, p_test, threshold=threshold)
    y_pred = (p_test >= threshold).astype(np.int64)
    cost_fix = total_cost(y_test, y_pred, c_fn_fix, c_fp_fix)
    cost_exp = total_cost(y_test, y_pred, c_fn_exp, c_fp_exp)
    sav_fix_pct = 100.0 * (ref_cost_fix - cost_fix) / ref_cost_fix if ref_cost_fix else 0.0
    sav_exp_pct = 100.0 * (ref_cost_exp - cost_exp) / ref_cost_exp if ref_cost_exp else 0.0

    return {
        "family": family,
        "strategy": strategy,
        "threshold_rule": threshold_label,
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "roc_auc": m["roc_auc"],
        "pr_auc": m["pr_auc"],
        "brier": m["brier"],
        "ece": m["ece"],
        "cost_fixed": cost_fix,
        "cost_fixed_per_acct": cost_fix / len(y_test),
        "savings_fixed_vs_default_pct": sav_fix_pct,
        "cost_exposure_twd": cost_exp,
        "cost_exposure_per_acct_twd": cost_exp / len(y_test),
        "savings_exposure_vs_default_pct": sav_exp_pct,
        "n_flagged": m["n_predicted_positive"],
        "tp": m["tp"],
        "fp": m["fp"],
        "fn": m["fn"],
    }


def _export_phase4_latex(
    df_fix: pd.DataFrame,
    df_exp: pd.DataFrame,
    df_sens: pd.DataFrame,
    df_cal: pd.DataFrame,
) -> None:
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

    # Fixed cost table (LightGBM + LogReg)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Fixed Asymmetric Cost Evaluation ($C_{FN}=5, C_{FP}=1$, Bayes $\tau^*=0.167$) on Untouched Holdout Test Set ($n=5{,}993$)}",
        r"\label{tab:cost_comparison_fixed}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l l c c c c c c c}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Strategy / Threshold} & \textbf{Prec.} & \textbf{Rec.} & \textbf{F1} & \textbf{Brier} & \textbf{ECE} & \textbf{Total Cost} & \textbf{Saved vs. 0.5} \\",
        r"\midrule",
    ]
    for _, r in df_fix.iterrows():
        lines.append(
            f"{esc(r['family'])} & {esc(r['strategy'])} ({esc(r['threshold_rule'])}) & "
            f"{r['precision']:.3f} & {r['recall']:.3f} & {r['f1']:.3f} & "
            f"{r['brier']:.4f} & {r['ece']:.4f} & {r['cost_fixed']:,.0f} & "
            f"{r['savings_fixed_vs_default_pct']:+.2f}\\% \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (PAPER_TABLES_DIR / "cost_comparison_fixed.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Example-dependent exposure cost table (TWD)
    lines2 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Example-Dependent Exposure Cost Evaluation ($\mathrm{LGD}=0.45$, $C_{FP}=1{,}500$ TWD) on Untouched Holdout ($n=5{,}993$)}",
        r"\label{tab:cost_comparison_example_dep}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l l c c c c c c}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Strategy / Threshold} & \textbf{Flagged} & \textbf{Recall} & \textbf{ECE} & \textbf{Total Cost (M TWD)} & \textbf{Per Acct (TWD)} & \textbf{Saved vs. 0.5} \\",
        r"\midrule",
    ]
    for _, r in df_exp.iterrows():
        lines2.append(
            f"{esc(r['family'])} & {esc(r['strategy'])} ({esc(r['threshold_rule'])}) & "
            f"{int(r['n_flagged']):,} & {r['recall']:.3f} & {r['ece']:.4f} & "
            f"{r['cost_exposure_twd']/1e6:.2f} & {r['cost_exposure_per_acct_twd']:,.0f} & "
            f"{r['savings_exposure_vs_default_pct']:+.2f}\\% \\\\"
        )
    lines2.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (PAPER_TABLES_DIR / "cost_comparison_example_dep.tex").write_text("\n".join(lines2) + "\n", encoding="utf-8")

    # Calibration distortion table
    lines3 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Probability Calibration Before vs. After Recalibration (Holdout, $n=5{,}993$)}",
        r"\label{tab:calibration_summary}",
        r"\begin{tabular}{l c c c c}",
        r"\toprule",
        r"\textbf{Method (LightGBM / BRF)} & \textbf{PR-AUC} & \textbf{Brier} & \textbf{ECE} & \textbf{LogLoss} \\",
        r"\midrule",
    ]
    for _, r in df_cal.iterrows():
        lines3.append(
            f"{esc(r['label'])} & {r['pr_auc']:.4f} & {r['brier']:.4f} & {r['ece']:.4f} & {r['log_loss']:.4f} \\\\"
        )
    lines3.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (PAPER_TABLES_DIR / "calibration_summary.tex").write_text("\n".join(lines3) + "\n", encoding="utf-8")

    # Sensitivity table
    lines4 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Cost-Ratio Sensitivity Sweep ($C_{FN}/C_{FP}$, LightGBM Holdout)}",
        r"\label{tab:sensitivity_table}",
        r"\begin{tabular}{c c c c c c}",
        r"\toprule",
        r"$C_{FN}/C_{FP}$ & $\tau^*$ & $\hat{\tau}^*_{OOF}$ & \textbf{Cost@0.5} & \textbf{Cost@$\tau^*$} & \textbf{Saved} \\",
        r"\midrule",
    ]
    for _, r in df_sens.iterrows():
        lines4.append(
            f"{int(r['ratio'])}:1 & {r['tau_bayes']:.3f} & {r['tau_oof']:.3f} & "
            f"{r['cost_default']:,.0f} & {r['cost_bayes']:,.0f} & {r['savings_bayes_pct']:+.2f}\\% \\\\"
        )
    lines4.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (PAPER_TABLES_DIR / "sensitivity_table.tex").write_text("\n".join(lines4) + "\n", encoding="utf-8")


def run_phase4() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    verify_focal_loss_derivatives()

    df_clean = pd.read_csv(CLEANED_CSV_PATH)
    df_log = pd.read_csv(LOG_TRANSFORM_CSV_PATH)
    feature_cols = [c for c in df_clean.columns if c != TARGET_COL]
    X_clean = df_clean[feature_cols]
    # Phase 3 discovery: collapsing PAY_* {-2,-1,0}->0 boosts LogReg PR-AUC 0.5047->0.5309
    X_log_lr = df_log[feature_cols].copy()
    for c in CLEAN_PAY_STATUS_COLS:
        X_log_lr[c] = X_log_lr[c].replace({-2: 0, -1: 0})
    y = df_clean[TARGET_COL].to_numpy(dtype=np.int64)

    splits = load_splits()
    verify_splits(splits, y)
    y_train, y_test = y[splits.train_idx], y[splits.test_idx]
    pi_true = float(y_train.mean())

    # Exposure costs (Bahnsen-style, TWD)
    c_fn_exp_all, c_fp_exp_all = compute_exposure_costs(df_clean)
    c_fn_exp_tr, c_fp_exp_tr = c_fn_exp_all[splits.train_idx], c_fp_exp_all[splits.train_idx]
    c_fn_exp_te, c_fp_exp_te = c_fn_exp_all[splits.test_idx], c_fp_exp_all[splits.test_idx]
    tau_i_te = c_fp_exp_te / (c_fp_exp_te + c_fn_exp_te)

    # Exposure-weighted training sample weights (scaled around mean=1 for numerical stability)
    sw_exp_all = np.where(y == 1, c_fn_exp_all, c_fp_exp_all)
    sw_exp_all = sw_exp_all / sw_exp_all[splits.train_idx].mean()

    tau_bayes_fix = FIXED_C_FP / (FIXED_C_FP + FIXED_C_FN)
    pi_weighted_5 = (FIXED_C_FN * pi_true) / (FIXED_C_FN * pi_true + FIXED_C_FP * (1.0 - pi_true))
    pi_smote = 0.5

    print(f"[INFO] True train prior pi={pi_true:.4f} | Fixed Bayes tau*={tau_bayes_fix:.4f} | "
          f"Weighted(5:1) eff. prior={pi_weighted_5:.4f}")
    print(f"[INFO] Holdout exposure C_FN,i median={np.median(c_fn_exp_te):,.0f} TWD, "
          f"mean={np.mean(c_fn_exp_te):,.0f} TWD, C_FP={REVIEW_COST_TWD:,.0f} TWD")

    # Load Phase 3 baselines (including Balanced RF!)
    base_npz = np.load(RESULTS_DIR / "oof_and_test_baselines.npz")
    oof_lgb_base = base_npz["oof_lgbm"]
    test_lgb_base = base_npz["test_lgbm"]
    oof_brf = base_npz["oof_balanced_rf"]
    test_brf = base_npz["test_balanced_rf"]

    # Train Phase 4 variants (strictly inside locked CV folds)
    print("[INFO] Fitting Phase 4 models across locked 5-fold CV + holdout...")
    oof_lr_col, test_lr_col, t = _fit_cv_and_test(
        X_log_lr, y, splits, lambda: _build_lr_pipeline(feature_cols), is_lr=True
    )
    print(f"  LR (collapsed PAY_*, unweighted):     {t:.2f}s")

    oof_lr_cw5, test_lr_cw5, t = _fit_cv_and_test(
        X_log_lr, y, splits,
        lambda: _build_lr_pipeline(feature_cols, class_weight={0: 1.0, 1: FIXED_C_FN}),
        is_lr=True,
    )
    print(f"  LR (class_weight 5:1):                {t:.2f}s")

    oof_lr_exp, test_lr_exp, t = _fit_cv_and_test(
        X_log_lr, y, splits, lambda: _build_lr_pipeline(feature_cols),
        sample_weight_full=sw_exp_all, is_lr=True,
    )
    print(f"  LR (exposure-weighted):               {t:.2f}s")

    oof_lr_smote, test_lr_smote, t = _fit_cv_and_test(
        X_log_lr, y, splits, lambda: _build_lr_pipeline(feature_cols),
        use_smote=True, is_lr=True,
    )
    print(f"  LR (SMOTE):                           {t:.2f}s")

    oof_lgb_cw5, test_lgb_cw5, t = _fit_cv_and_test(
        X_clean, y, splits, lambda: _build_lgbm(scale_pos_weight=FIXED_C_FN)
    )
    print(f"  LightGBM (scale_pos_weight=5):        {t:.2f}s")

    oof_lgb_exp, test_lgb_exp, t = _fit_cv_and_test(
        X_clean, y, splits, lambda: _build_lgbm(), sample_weight_full=sw_exp_all
    )
    print(f"  LightGBM (exposure-weighted):         {t:.2f}s")

    oof_lgb_focal, test_lgb_focal, t = _fit_cv_and_test(
        X_clean, y, splits, lambda: _build_lgbm(objective=lgb_focal_objective),
        is_margin_model=True,
    )
    print(f"  LightGBM (Focal gamma=2, alpha=0.75): {t:.2f}s")

    oof_lgb_smote, test_lgb_smote, t = _fit_cv_and_test(
        X_clean, y, splits, lambda: _build_lgbm(), use_smote=True
    )
    print(f"  LightGBM (SMOTE):                     {t:.2f}s")

    # Analytic prior-shift recalibrations (Proposition 3)
    oof_lgb_cw5_pf = prior_shift_correct(oof_lgb_cw5, pi_true, pi_weighted_5)
    test_lgb_cw5_pf = prior_shift_correct(test_lgb_cw5, pi_true, pi_weighted_5)
    oof_lr_cw5_pf = prior_shift_correct(oof_lr_cw5, pi_true, pi_weighted_5)
    test_lr_cw5_pf = prior_shift_correct(test_lr_cw5, pi_true, pi_weighted_5)

    oof_lgb_smote_pf = prior_shift_correct(oof_lgb_smote, pi_true, pi_smote)
    test_lgb_smote_pf = prior_shift_correct(test_lgb_smote, pi_true, pi_smote)
    oof_lr_smote_pf = prior_shift_correct(oof_lr_smote, pi_true, pi_smote)
    test_lr_smote_pf = prior_shift_correct(test_lr_smote, pi_true, pi_smote)

    oof_brf_pf = prior_shift_correct(oof_brf, pi_true, pi_smote)
    test_brf_pf = prior_shift_correct(test_brf, pi_true, pi_smote)

    # Post-hoc Platt & Isotonic calibration fit STRICTLY on OOF probabilities
    platt_lgb = fit_platt_scaler(oof_lgb_base, y_train)
    test_lgb_platt = apply_platt_scaler(platt_lgb, test_lgb_base)

    iso_lgb = fit_isotonic_calibrator(oof_lgb_base, y_train)
    test_lgb_iso = iso_lgb.predict(test_lgb_base)

    platt_lgb_smote = fit_platt_scaler(oof_lgb_smote, y_train)
    test_lgb_smote_platt = apply_platt_scaler(platt_lgb_smote, test_lgb_smote)

    platt_lgb_focal = fit_platt_scaler(oof_lgb_focal, y_train)
    test_lgb_focal_platt = apply_platt_scaler(platt_lgb_focal, test_lgb_focal)

    platt_lgb_exp = fit_platt_scaler(oof_lgb_exp, y_train)
    test_lgb_exp_platt = apply_platt_scaler(platt_lgb_exp, test_lgb_exp)

    platt_lgb_cw5 = fit_platt_scaler(oof_lgb_cw5, y_train)
    test_lgb_cw5_platt = apply_platt_scaler(platt_lgb_cw5, test_lgb_cw5)

    platt_lr_exp = fit_platt_scaler(oof_lr_exp, y_train)
    test_lr_exp_platt = apply_platt_scaler(platt_lr_exp, test_lr_exp)

    platt_brf = fit_platt_scaler(oof_brf, y_train)
    test_brf_platt = apply_platt_scaler(platt_brf, test_brf)

    # Empirical OOF-minimized fixed thresholds (ZERO test peeking)
    _, _, tau_oof_lgb = cost_sweep_curve(y_train, oof_lgb_base, FIXED_C_FN, FIXED_C_FP)
    _, _, tau_oof_lr = cost_sweep_curve(y_train, oof_lr_col, FIXED_C_FN, FIXED_C_FP)
    _, _, tau_oof_focal = cost_sweep_curve(y_train, apply_platt_scaler(platt_lgb_focal, oof_lgb_focal), FIXED_C_FN, FIXED_C_FP)

    # Naive baselines on holdout
    naive_approve_fix = total_cost(y_test, np.zeros_like(y_test), FIXED_C_FN, FIXED_C_FP)
    naive_reject_fix = total_cost(y_test, np.ones_like(y_test), FIXED_C_FN, FIXED_C_FP)
    naive_approve_exp = total_cost(y_test, np.zeros_like(y_test), c_fn_exp_te, c_fp_exp_te)
    naive_reject_exp = total_cost(y_test, np.ones_like(y_test), c_fn_exp_te, c_fp_exp_te)

    ref_fix_lgb = total_cost(y_test, (test_lgb_base >= 0.5).astype(np.int64), FIXED_C_FN, FIXED_C_FP)
    ref_exp_lgb = total_cost(y_test, (test_lgb_base >= 0.5).astype(np.int64), c_fn_exp_te, c_fp_exp_te)

    print(f"\n[INFO] Naive holdout costs — Fixed(5:1): ApproveAll={naive_approve_fix:,.0f}, RejectAll={naive_reject_fix:,.0f}, LGB@0.5={ref_fix_lgb:,.0f}")
    print(f"[INFO] Naive holdout costs — Exposure(TWD): ApproveAll={naive_approve_exp/1e6:.2f}M, RejectAll={naive_reject_exp/1e6:.2f}M, LGB@0.5={ref_exp_lgb/1e6:.2f}M")

    # Build Fixed Cost Evaluation Table
    fixed_specs = [
        ("LightGBM", "Unweighted Default", test_lgb_base, 0.5, "tau=0.50"),
        ("LightGBM", "Bayes Fixed", test_lgb_base, tau_bayes_fix, "tau*=0.167"),
        ("LightGBM", "OOF-Optimal Fixed", test_lgb_base, tau_oof_lgb, f"tau={tau_oof_lgb:.3f}"),
        ("LightGBM", "Platt + Bayes", test_lgb_platt, tau_bayes_fix, "tau*=0.167"),
        ("LightGBM", "Isotonic + Bayes", test_lgb_iso, tau_bayes_fix, "tau*=0.167"),
        ("LightGBM", "CS-Weight (5:1) raw", test_lgb_cw5, 0.5, "tau=0.50"),
        ("LightGBM", "CS-Weight Double-Count!", test_lgb_cw5, tau_bayes_fix, "tau*=0.167"),
        ("LightGBM", "CS-Weight + Prior Fix", test_lgb_cw5_pf, tau_bayes_fix, "tau*=0.167"),
        ("LightGBM", "CS-Weight + Platt", test_lgb_cw5_platt, tau_bayes_fix, "tau*=0.167"),
        ("LightGBM", "SMOTE raw", test_lgb_smote, 0.5, "tau=0.50"),
        ("LightGBM", "SMOTE + Prior Fix", test_lgb_smote_pf, tau_bayes_fix, "tau*=0.167"),
        ("LightGBM", "SMOTE + Platt", test_lgb_smote_platt, tau_bayes_fix, "tau*=0.167"),
        ("LightGBM", "Focal Loss raw", test_lgb_focal, 0.5, "tau=0.50"),
        ("LightGBM", "Focal Loss + Platt", test_lgb_focal_platt, tau_bayes_fix, "tau*=0.167"),
        ("Balanced RF", "Raw", test_brf, 0.5, "tau=0.50"),
        ("Balanced RF", "Prior Fix + Bayes", test_brf_pf, tau_bayes_fix, "tau*=0.167"),
        ("LogReg (Col.)", "Unweighted Default", test_lr_col, 0.5, "tau=0.50"),
        ("LogReg (Col.)", "Bayes Fixed", test_lr_col, tau_bayes_fix, "tau*=0.167"),
        ("LogReg (Col.)", "OOF-Optimal Fixed", test_lr_col, tau_oof_lr, f"tau={tau_oof_lr:.3f}"),
        ("LogReg (Col.)", "CS-Weight (5:1) raw", test_lr_cw5, 0.5, "tau=0.50"),
        ("LogReg (Col.)", "CS-Weight + Prior Fix", test_lr_cw5_pf, tau_bayes_fix, "tau*=0.167"),
        ("LogReg (Col.)", "SMOTE + Prior Fix", test_lr_smote_pf, tau_bayes_fix, "tau*=0.167"),
    ]
    fix_rows = [
        _eval_strategy_row(fam, st, y_test, p, thr, FIXED_C_FN, FIXED_C_FP, ref_fix_lgb,
                           c_fn_exp_te, c_fp_exp_te, ref_exp_lgb, lbl)
        for fam, st, p, thr, lbl in fixed_specs
    ]
    df_fix = pd.DataFrame(fix_rows)

    # Build Example-Dependent Exposure Cost Table
    exp_specs = [
        ("LightGBM", "Unweighted Default", test_lgb_base, 0.5, "tau=0.50"),
        ("LightGBM", "Bayes Fixed (5:1)", test_lgb_base, tau_bayes_fix, "tau=0.167"),
        ("LightGBM", "Instance-Dep. Bayes", test_lgb_base, tau_i_te, "tau_i*"),
        ("LightGBM", "Platt + Instance-Dep.", test_lgb_platt, tau_i_te, "tau_i*"),
        ("LightGBM", "Isotonic + Instance-Dep.", test_lgb_iso, tau_i_te, "tau_i*"),
        ("LightGBM", "Exposure-Wt. raw", test_lgb_exp, 0.5, "tau=0.50"),
        ("LightGBM", "Exposure-Wt. + Platt", test_lgb_exp_platt, tau_i_te, "tau_i*"),
        ("LightGBM", "CS-Weight + Prior Fix", test_lgb_cw5_pf, tau_i_te, "tau_i*"),
        ("LightGBM", "SMOTE raw", test_lgb_smote, 0.5, "tau=0.50"),
        ("LightGBM", "SMOTE + Platt", test_lgb_smote_platt, tau_i_te, "tau_i*"),
        ("LightGBM", "Focal Loss + Platt", test_lgb_focal_platt, tau_i_te, "tau_i*"),
        ("LogReg (Col.)", "Unweighted Default", test_lr_col, 0.5, "tau=0.50"),
        ("LogReg (Col.)", "Instance-Dep. Bayes", test_lr_col, tau_i_te, "tau_i*"),
        ("LogReg (Col.)", "Exposure-Wt. + Platt", test_lr_exp_platt, tau_i_te, "tau_i*"),
    ]
    exp_rows = [
        _eval_strategy_row(fam, st, y_test, p, thr, FIXED_C_FN, FIXED_C_FP, ref_fix_lgb,
                           c_fn_exp_te, c_fp_exp_te, ref_exp_lgb, lbl)
        for fam, st, p, thr, lbl in exp_specs
    ]
    df_exp = pd.DataFrame(exp_rows)

    # Calibration distortion summary
    cal_items = [
        ("LightGBM (Unweighted)", test_lgb_base),
        ("LightGBM (+ Platt)", test_lgb_platt),
        ("LightGBM (+ Isotonic)", test_lgb_iso),
        ("LightGBM (CS-Weight 5:1)", test_lgb_cw5),
        ("LightGBM (CS-Wt + Prior Fix)", test_lgb_cw5_pf),
        ("LightGBM (SMOTE raw)", test_lgb_smote),
        ("LightGBM (SMOTE + Prior Fix)", test_lgb_smote_pf),
        ("LightGBM (SMOTE + Platt)", test_lgb_smote_platt),
        ("LightGBM (Focal raw)", test_lgb_focal),
        ("LightGBM (Focal + Platt)", test_lgb_focal_platt),
        ("LightGBM (Exposure-Wt raw)", test_lgb_exp),
        ("LightGBM (Exposure-Wt + Platt)", test_lgb_exp_platt),
        ("Balanced RF (raw)", test_brf),
        ("Balanced RF (+ Prior Fix)", test_brf_pf),
        ("Balanced RF (+ Platt)", test_brf_platt),
    ]
    cal_rows = []
    for label, p in cal_items:
        m = compute_classification_metrics(y_test, p, threshold=0.5)
        cal_rows.append({"label": label, "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"],
                         "brier": m["brier"], "ece": m["ece"], "ece_quantile": m["ece_quantile"],
                         "log_loss": m["log_loss"]})
    df_cal = pd.DataFrame(cal_rows)

    # Sensitivity sweep (C_FN/C_FP in 2..20)
    sens_rows = []
    for r in SENSITIVITY_RATIOS:
        tb = 1.0 / (1.0 + r)
        _, _, t_oof = cost_sweep_curve(y_train, oof_lgb_base, float(r), 1.0)
        c_def = total_cost(y_test, (test_lgb_base >= 0.5).astype(np.int64), float(r), 1.0)
        c_bay = total_cost(y_test, (test_lgb_base >= tb).astype(np.int64), float(r), 1.0)
        c_oof = total_cost(y_test, (test_lgb_base >= t_oof).astype(np.int64), float(r), 1.0)
        c_pla = total_cost(y_test, (test_lgb_platt >= tb).astype(np.int64), float(r), 1.0)
        sens_rows.append({
            "ratio": r,
            "tau_bayes": tb,
            "tau_oof": t_oof,
            "cost_default": c_def,
            "cost_bayes": c_bay,
            "cost_oof": c_oof,
            "cost_platt_bayes": c_pla,
            "savings_bayes_pct": 100.0 * (c_def - c_bay) / c_def,
            "savings_oof_pct": 100.0 * (c_def - c_oof) / c_def,
            "savings_platt_pct": 100.0 * (c_def - c_pla) / c_def,
        })
    df_sens = pd.DataFrame(sens_rows)

    # Persist all arrays for Phases 5-6
    np.savez_compressed(
        RESULTS_DIR / "oof_and_test_phase4.npz",
        y_train=y_train,
        y_test=y_test,
        c_fn_exp_tr=c_fn_exp_tr,
        c_fp_exp_tr=c_fp_exp_tr,
        c_fn_exp_te=c_fn_exp_te,
        c_fp_exp_te=c_fp_exp_te,
        tau_i_te=tau_i_te,
        oof_lgb_base=oof_lgb_base, test_lgb_base=test_lgb_base,
        test_lgb_platt=test_lgb_platt, test_lgb_iso=test_lgb_iso,
        oof_lgb_cw5=oof_lgb_cw5, test_lgb_cw5=test_lgb_cw5,
        oof_lgb_cw5_pf=oof_lgb_cw5_pf, test_lgb_cw5_pf=test_lgb_cw5_pf,
        test_lgb_cw5_platt=test_lgb_cw5_platt,
        oof_lgb_exp=oof_lgb_exp, test_lgb_exp=test_lgb_exp,
        test_lgb_exp_platt=test_lgb_exp_platt,
        oof_lgb_focal=oof_lgb_focal, test_lgb_focal=test_lgb_focal,
        test_lgb_focal_platt=test_lgb_focal_platt,
        oof_lgb_smote=oof_lgb_smote, test_lgb_smote=test_lgb_smote,
        oof_lgb_smote_pf=oof_lgb_smote_pf, test_lgb_smote_pf=test_lgb_smote_pf,
        test_lgb_smote_platt=test_lgb_smote_platt,
        oof_brf=oof_brf, test_brf=test_brf,
        oof_brf_pf=oof_brf_pf, test_brf_pf=test_brf_pf,
        test_brf_platt=test_brf_platt,
        oof_lr_col=oof_lr_col, test_lr_col=test_lr_col,
        oof_lr_cw5=oof_lr_cw5, test_lr_cw5=test_lr_cw5,
        oof_lr_cw5_pf=oof_lr_cw5_pf, test_lr_cw5_pf=test_lr_cw5_pf,
        oof_lr_exp=oof_lr_exp, test_lr_exp=test_lr_exp,
        test_lr_exp_platt=test_lr_exp_platt,
        oof_lr_smote=oof_lr_smote, test_lr_smote=test_lr_smote,
        oof_lr_smote_pf=oof_lr_smote_pf, test_lr_smote_pf=test_lr_smote_pf,
    )

    df_fix.to_csv(RESULTS_DIR / "cost_fixed_results.csv", index=False)
    df_exp.to_csv(RESULTS_DIR / "cost_exposure_results.csv", index=False)
    df_cal.to_csv(RESULTS_DIR / "calibration_summary.csv", index=False)
    df_sens.to_csv(RESULTS_DIR / "sensitivity_sweep.csv", index=False)

    summary = {
        "naive_baselines": {
            "fixed_approve_all": naive_approve_fix,
            "fixed_reject_all": naive_reject_fix,
            "fixed_lgb_default_05": ref_fix_lgb,
            "exposure_approve_all_twd": naive_approve_exp,
            "exposure_reject_all_twd": naive_reject_exp,
            "exposure_lgb_default_05_twd": ref_exp_lgb,
        },
        "thresholds": {
            "tau_bayes_fixed_5_to_1": tau_bayes_fix,
            "tau_oof_lgb_fixed": tau_oof_lgb,
            "tau_oof_lr_fixed": tau_oof_lr,
            "tau_oof_focal_platt": tau_oof_focal,
        },
        "parameters": {
            "pi_true_train": pi_true,
            "pi_weighted_5_to_1": pi_weighted_5,
            "lgd": LGD,
            "review_cost_twd": REVIEW_COST_TWD,
            "min_exposure_twd": MIN_EXPOSURE_TWD,
            "focal_gamma": FOCAL_GAMMA,
            "focal_alpha": FOCAL_ALPHA,
        },
    }
    (RESULTS_DIR / "phase4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _export_phase4_latex(df_fix, df_exp, df_sens, df_cal)

    print("\n=== FIXED COST (5:1) TOP LINES (Holdout n=5,993) ===")
    print(df_fix[["family", "strategy", "threshold_rule", "recall", "ece", "cost_fixed", "savings_fixed_vs_default_pct"]].to_string(index=False))
    print("\n=== EXPOSURE COST (TWD, LGD=0.45) (Holdout n=5,993) ===")
    print(df_exp[["family", "strategy", "threshold_rule", "n_flagged", "recall", "cost_exposure_twd", "savings_exposure_vs_default_pct"]].to_string(index=False))
    print("\n=== CALIBRATION DISTORTION SUMMARY ===")
    print(df_cal[["label", "pr_auc", "brier", "ece", "log_loss"]].to_string(index=False))
    print(f"\n[INFO] Saved Phase 4 results to {RESULTS_DIR} and LaTeX tables to {PAPER_TABLES_DIR}")
    return summary


if __name__ == "__main__":
    run_phase4()
