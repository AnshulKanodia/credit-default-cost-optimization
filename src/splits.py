"""Phase 2: Reproducible zero-leakage stratified train/test and 5-fold CV splits.

Persists exact row indices for the cleaned UCI dataset (`credit_card_default_cleaned.csv`)
to `data/processed/splits.npz` and metadata to `data/processed/splits_metadata.json` so that
every model, ablation, calibration, and cost-optimization experiment evaluates on identical folds.

Protocol:
  - Fixed Stratified 80/20 Train/Test holdout (test set locked away until final evaluation).
  - 5-Fold Stratified CV strictly inside the training set for out-of-fold (OOF) probability
    generation, calibration fitting, model selection, and threshold optimization.

Usage:
  python -m src.splits
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from src.config import (
    CLEANED_CSV_PATH,
    N_FOLDS,
    RANDOM_SEED,
    SPLITS_META_PATH,
    SPLITS_NPZ_PATH,
    TARGET_COL,
    TEST_SIZE,
)


@dataclass(frozen=True)
class DataSplits:
    """Container for locked holdout and inner CV index arrays."""

    train_idx: np.ndarray
    test_idx: np.ndarray
    cv_fold_of_train_pos: np.ndarray  # length = len(train_idx), values in {0..n_folds-1}
    n_folds: int

    def iter_folds(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield `(tr_row_idx, va_row_idx, va_train_pos)` for each CV fold.

        - `tr_row_idx`: global row indices in `df` for fitting the fold pipeline.
        - `va_row_idx`: global row indices in `df` for predicting OOF probabilities.
        - `va_train_pos`: positions within `train_idx` (0..len(train_idx)-1) for storing OOF arrays.
        """
        folds = []
        for k in range(self.n_folds):
            va_mask = self.cv_fold_of_train_pos == k
            tr_mask = ~va_mask
            folds.append((
                self.train_idx[tr_mask],
                self.train_idx[va_mask],
                np.flatnonzero(va_mask),
            ))
        return folds


def create_and_save_splits(
    y: np.ndarray | pd.Series,
    test_size: float = TEST_SIZE,
    n_folds: int = N_FOLDS,
    random_state: int = RANDOM_SEED,
    force: bool = False,
) -> tuple[DataSplits, dict[str, Any]]:
    """Create and persist stratified 80/20 holdout + inner 5-fold CV indices."""
    y_arr = np.asarray(y, dtype=np.int64)
    if SPLITS_NPZ_PATH.exists() and SPLITS_META_PATH.exists() and not force:
        splits = load_splits()
        meta = json.loads(SPLITS_META_PATH.read_text(encoding="utf-8"))
        # Verify dataset size still matches persisted splits
        if meta.get("n_total") == int(len(y_arr)):
            return splits, meta

    sss = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_idx, test_idx = next(sss.split(np.zeros(len(y_arr)), y_arr))
    train_idx = np.sort(train_idx)
    test_idx = np.sort(test_idx)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    cv_fold_of_train_pos = np.full(len(train_idx), -1, dtype=np.int64)
    fold_stats: list[dict[str, Any]] = []

    for fold_id, (_, va_pos) in enumerate(skf.split(np.zeros(len(train_idx)), y_arr[train_idx])):
        cv_fold_of_train_pos[va_pos] = fold_id
        va_y = y_arr[train_idx[va_pos]]
        fold_stats.append({
            "fold": fold_id,
            "n_val": int(len(va_y)),
            "n_default": int(va_y.sum()),
            "default_rate_pct": round(100.0 * float(va_y.mean()), 4),
        })

    assert (cv_fold_of_train_pos >= 0).all(), "Every training row must be assigned to a CV fold."
    splits = DataSplits(
        train_idx=train_idx,
        test_idx=test_idx,
        cv_fold_of_train_pos=cv_fold_of_train_pos,
        n_folds=n_folds,
    )

    SPLITS_NPZ_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        SPLITS_NPZ_PATH,
        train_idx=train_idx,
        test_idx=test_idx,
        cv_fold_of_train_pos=cv_fold_of_train_pos,
        n_folds=np.array([n_folds], dtype=np.int64),
    )

    metadata: dict[str, Any] = {
        "random_state": random_state,
        "test_size": test_size,
        "n_folds": n_folds,
        "n_total": int(len(y_arr)),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "train_default_count": int(y_arr[train_idx].sum()),
        "train_default_rate_pct": round(100.0 * float(y_arr[train_idx].mean()), 4),
        "test_default_count": int(y_arr[test_idx].sum()),
        "test_default_rate_pct": round(100.0 * float(y_arr[test_idx].mean()), 4),
        "cv_folds": fold_stats,
    }
    SPLITS_META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return splits, metadata


def load_splits() -> DataSplits:
    """Load persisted stratified split indices."""
    if not SPLITS_NPZ_PATH.exists():
        raise FileNotFoundError(
            f"Split indices not found at {SPLITS_NPZ_PATH}. Run `python -m src.splits` first."
        )
    data = np.load(SPLITS_NPZ_PATH)
    return DataSplits(
        train_idx=data["train_idx"],
        test_idx=data["test_idx"],
        cv_fold_of_train_pos=data["cv_fold_of_train_pos"],
        n_folds=int(data["n_folds"][0]),
    )


def verify_splits(splits: DataSplits, y: np.ndarray | pd.Series) -> None:
    """Assert strict disjointness, full coverage, and valid fold assignment."""
    y_arr = np.asarray(y, dtype=np.int64)
    n_total = len(y_arr)

    assert len(np.intersect1d(splits.train_idx, splits.test_idx)) == 0, "Train/test leakage!"
    assert len(splits.train_idx) + len(splits.test_idx) == n_total, "Missing/duplicate rows!"
    assert np.array_equal(
        np.sort(np.concatenate([splits.train_idx, splits.test_idx])),
        np.arange(n_total),
    ), "Split indices do not form an exact partition of dataset rows!"

    seen_val: list[np.ndarray] = []
    for tr_idx, va_idx, va_pos in splits.iter_folds():
        assert len(np.intersect1d(tr_idx, va_idx)) == 0, "Fold train/val leakage!"
        assert len(np.intersect1d(va_idx, splits.test_idx)) == 0, "Fold val/test leakage!"
        assert np.array_equal(splits.train_idx[va_pos], va_idx), "OOF position mismatch!"
        seen_val.append(va_idx)

    all_val = np.sort(np.concatenate(seen_val))
    assert np.array_equal(all_val, np.sort(splits.train_idx)), "CV folds do not cover train_idx!"


def main() -> None:
    df = pd.read_csv(CLEANED_CSV_PATH, usecols=[TARGET_COL])
    y = df[TARGET_COL].to_numpy()
    splits, meta = create_and_save_splits(y, force=False)
    verify_splits(splits, y)

    print("[INFO] Zero-leakage splits verified and saved:")
    print(f"       NPZ:  {SPLITS_NPZ_PATH}")
    print(f"       Meta: {SPLITS_META_PATH}")
    print(f"       Total rows: {meta['n_total']:,} | Train: {meta['n_train']:,} "
          f"({meta['train_default_rate_pct']:.2f}% default) | "
          f"Test: {meta['n_test']:,} ({meta['test_default_rate_pct']:.2f}% default)")
    for f in meta["cv_folds"]:
        print(f"       Fold {f['fold']}: n_val={f['n_val']:,}, "
              f"defaults={f['n_default']:,} ({f['default_rate_pct']:.2f}%)")


if __name__ == "__main__":
    main()
