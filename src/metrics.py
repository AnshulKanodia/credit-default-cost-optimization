"""Phase 2: Shared classification, ranking, calibration, and cost-summary metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import ECE_N_BINS

EPS = 1e-15


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = ECE_N_BINS,
    strategy: str = "uniform",
) -> float:
    """Compute Expected Calibration Error (ECE).

    Args:
        y_true: Binary ground-truth labels in {0, 1}.
        y_prob: Predicted positive-class probabilities in [0, 1].
        n_bins: Number of reliability bins.
        strategy: "uniform" (equal-width bins on [0, 1]) or "quantile" (equal-mass bins).
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y_t)
    if n == 0:
        return 0.0

    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges) < 2:
            return float(abs(y_t.mean() - p.mean()))
    else:
        raise ValueError(f"Unsupported ECE strategy: {strategy!r}")

    ece = 0.0
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if i == len(edges) - 2:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        acc = float(y_t[mask].mean())
        conf = float(p[mask].mean())
        ece += (count / n) * abs(acc - conf)
    return float(ece)


def max_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = ECE_N_BINS,
) -> float:
    """Compute Maximum Calibration Error (MCE) over equal-width bins."""
    y_t = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mce = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        if mask.any():
            mce = max(mce, abs(float(y_t[mask].mean()) - float(p[mask].mean())))
    return float(mce)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float | np.ndarray = 0.5,
    n_bins: int = ECE_N_BINS,
) -> dict[str, Any]:
    """Compute full ranking, thresholded classification, and calibration metrics."""
    y_t = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    p_ll = np.clip(p, EPS, 1.0 - EPS)
    y_pred = (p >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()

    return {
        "precision": float(precision_score(y_t, y_pred, zero_division=0)),
        "recall": float(recall_score(y_t, y_pred, zero_division=0)),
        "f1": float(f1_score(y_t, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_t, p)),
        "pr_auc": float(average_precision_score(y_t, p)),
        "brier": float(brier_score_loss(y_t, p)),
        "ece": expected_calibration_error(y_t, p, n_bins=n_bins, strategy="uniform"),
        "ece_quantile": expected_calibration_error(y_t, p, n_bins=n_bins, strategy="quantile"),
        "mce": max_calibration_error(y_t, p, n_bins=n_bins),
        "log_loss": float(log_loss(y_t, p_ll, labels=[0, 1])),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "n_predicted_positive": int(tp + fp),
    }


def summarize_fold_metrics(fold_metrics: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Aggregate per-fold metric dicts into `{metric: {'mean': ..., 'std': ...}}`."""
    keys = [
        k for k, v in fold_metrics[0].items()
        if isinstance(v, (int, float))
    ]
    summary: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([float(fm[k]) for fm in fold_metrics], dtype=np.float64)
        summary[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        }
    return summary
