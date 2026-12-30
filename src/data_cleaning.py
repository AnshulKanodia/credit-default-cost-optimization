"""Week 1 pipeline: acquire, audit, clean, and summarize the UCI Credit Card Default dataset.

Generates:
  - data/processed/credit_card_default_cleaned.csv
  - data/processed/credit_card_default_log_transformed.csv
  - data/processed/week1_audit_report.json
  - data/processed/cleaning_summary_before_after.csv
  - data/processed/cleaning_summary_before_after.md
  - paper/tables/cleaning_summary.tex
  - paper/tables/skewness_summary.tex
  - plots/week1_data_audit_diagnostics.png (unless --no-plots is passed)

Usage:
  python -m src.data_cleaning
  python -m src.data_cleaning --force-download
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    AUDIT_JSON_PATH,
    BILL_AMT_COLS,
    CLEANED_CSV_PATH,
    CONTINUOUS_MONETARY_COLS,
    ID_COL,
    PAPER_TABLES_DIR,
    PAY_AMT_COLS,
    PAY_STATUS_COLS,
    PLOTS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RAW_TARGET_COL,
    RAW_XLS_PATH,
    SUMMARY_CSV_PATH,
    SUMMARY_MD_PATH,
    SUMMARY_TEX_PATH,
    TARGET_COL,
    UCI_DATASET_URL,
    UNDOCUMENTED_EDUCATION_CODES,
    UNDOCUMENTED_MARRIAGE_CODES,
)

LOG_TRANSFORMED_CSV_PATH = PROCESSED_DATA_DIR / "credit_card_default_log_transformed.csv"
SKEWNESS_TEX_PATH = PAPER_TABLES_DIR / "skewness_summary.tex"
DIAGNOSTIC_PLOT_PATH = PLOTS_DIR / "week1_data_audit_diagnostics.png"


def ensure_directories() -> None:
    """Ensure all required output directories exist."""
    for path in (RAW_DATA_DIR, PROCESSED_DATA_DIR, PLOTS_DIR, PAPER_TABLES_DIR):
        path.mkdir(parents=True, exist_ok=True)


def download_dataset(force: bool = False) -> Path:
    """Download the official UCI Default of Credit Card Clients .xls file."""
    ensure_directories()
    if RAW_XLS_PATH.exists() and not force:
        print(f"[INFO] Raw dataset already exists at: {RAW_XLS_PATH}")
        return RAW_XLS_PATH

    print(f"[INFO] Downloading dataset from UCI repository...\n       {UCI_DATASET_URL}")
    urllib.request.urlretrieve(UCI_DATASET_URL, RAW_XLS_PATH)
    size_mb = RAW_XLS_PATH.stat().st_size / (1024 * 1024)
    print(f"[INFO] Saved raw dataset to {RAW_XLS_PATH} ({size_mb:.2f} MB)")
    return RAW_XLS_PATH


def load_raw_dataset(path: Path = RAW_XLS_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw UCI .xls file using header row 1 while recording header metadata."""
    # Row 0 contains generic labels (Unnamed: 0, X1..X23, Y); row 1 contains actual names.
    header_preview = pd.read_excel(path, header=0, nrows=2)
    header_info = {
        "has_extra_top_header_row": "X1" in header_preview.columns and "Y" in header_preview.columns,
        "top_header_sample": list(header_preview.columns[:6]) + ["...", header_preview.columns[-1]],
    }
    df_raw = pd.read_excel(path, header=1)
    return df_raw, header_info


def signed_log1p(series: pd.Series) -> pd.Series:
    """Apply sign-preserving log(1 + |x|) transform for heavy-tailed signed monetary amounts."""
    return np.sign(series) * np.log1p(np.abs(series))


def audit_dataset(df: pd.DataFrame, is_raw: bool = True) -> dict[str, Any]:
    """Compute a comprehensive data-quality audit dictionary."""
    target_col = RAW_TARGET_COL if is_raw and RAW_TARGET_COL in df.columns else TARGET_COL
    pay_cols = PAY_STATUS_COLS if is_raw and "PAY_0" in df.columns else [
        "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"
    ]
    id_present = ID_COL in df.columns

    feature_target_cols = [c for c in df.columns if c != ID_COL]
    feature_only_cols = [c for c in feature_target_cols if c != target_col]

    dup_exact_all = int(df.duplicated(keep="first").sum())
    dup_excl_id = int(df.duplicated(subset=feature_target_cols, keep="first").sum())
    dup_feature_only = int(df.duplicated(subset=feature_only_cols, keep="first").sum())
    conflicting_label_excess = dup_feature_only - dup_excl_id

    edu_invalid = int(df["EDUCATION"].isin(UNDOCUMENTED_EDUCATION_CODES).sum())
    mar_invalid = int(df["MARRIAGE"].isin(UNDOCUMENTED_MARRIAGE_CODES).sum())

    pay_neg2_total = int(sum((df[c] == -2).sum() for c in pay_cols))
    pay_zero_total = int(sum((df[c] == 0).sum() for c in pay_cols))
    pay_neg2_rows = int((df[pay_cols] == -2).any(axis=1).sum())
    pay_zero_rows = int((df[pay_cols] == 0).any(axis=1).sum())

    neg_bill_counts = {c: int((df[c] < 0).sum()) for c in BILL_AMT_COLS}
    neg_bill_rows = int((df[BILL_AMT_COLS] < 0).any(axis=1).sum())
    neg_pay_counts = {c: int((df[c] < 0).sum()) for c in PAY_AMT_COLS}

    y = df[target_col]
    n_rows = int(len(df))
    n_default = int((y == 1).sum())
    n_non_default = int((y == 0).sum())
    default_rate = 100.0 * n_default / n_rows if n_rows else 0.0
    non_default_rate = 100.0 * n_non_default / n_rows if n_rows else 0.0

    skewness = {
        c: round(float(df[c].skew()), 4)
        for c in ["AGE"] + CONTINUOUS_MONETARY_COLS
        if c in df.columns
    }
    max_abs_skew_monetary = max(abs(skewness[c]) for c in CONTINUOUS_MONETARY_COLS)
    mean_abs_skew_monetary = float(
        np.mean([abs(skewness[c]) for c in CONTINUOUS_MONETARY_COLS])
    )

    return {
        "n_rows": n_rows,
        "n_cols": int(df.shape[1]),
        "id_col_present": id_present,
        "null_cells": int(df.isna().sum().sum()),
        "dup_exact_all_cols": dup_exact_all,
        "dup_excl_id_keep_first": dup_excl_id,
        "dup_feature_only_keep_first": dup_feature_only,
        "conflicting_label_excess_dups": int(conflicting_label_excess),
        "education_value_counts": {int(k): int(v) for k, v in df["EDUCATION"].value_counts().sort_index().items()},
        "education_undocumented_rows": edu_invalid,
        "marriage_value_counts": {int(k): int(v) for k, v in df["MARRIAGE"].value_counts().sort_index().items()},
        "marriage_undocumented_rows": mar_invalid,
        "sex_value_counts": {int(k): int(v) for k, v in df["SEX"].value_counts().sort_index().items()},
        "pay_status_neg2_cells": pay_neg2_total,
        "pay_status_neg2_rows": pay_neg2_rows,
        "pay_status_zero_cells": pay_zero_total,
        "pay_status_zero_rows": pay_zero_rows,
        "negative_bill_amt_by_col": neg_bill_counts,
        "negative_bill_amt_rows": neg_bill_rows,
        "negative_pay_amt_by_col": neg_pay_counts,
        "age_min": int(df["AGE"].min()),
        "age_max": int(df["AGE"].max()),
        "n_default": n_default,
        "n_non_default": n_non_default,
        "default_rate_pct": round(default_rate, 4),
        "non_default_rate_pct": round(non_default_rate, 4),
        "imbalance_ratio_neg_to_pos": round(n_non_default / n_default, 4) if n_default else None,
        "skewness": skewness,
        "max_abs_skew_monetary": round(max_abs_skew_monetary, 4),
        "mean_abs_skew_monetary": round(mean_abs_skew_monetary, 4),
    }


def clean_dataset(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically clean the raw dataset and produce both canonical and log-transformed versions.

    Cleaning steps:
      1. Standardize schema: drop surrogate key `ID`, rename `PAY_0` -> `PAY_1`,
         rename `default payment next month` -> `DEFAULT`.
      2. Remove exact duplicate records across all features and target (keep first).
         (Conflicting-label identical-feature records are preserved and audited,
          since distinct borrowers can share identical coarse attributes.)
      3. Consolidate undocumented/filler categorical codes:
         - EDUCATION {0, 5, 6} -> 4 ('Others')
         - MARRIAGE  {0}       -> 3 ('Others')
      4. Preserve economically meaningful repayment status codes (-2 = inactive/no bill,
         0 = revolving/paid minimum) and negative BILL_AMT values (credit overpayments).
      5. Enforce compact integer dtypes and construct a companion dataset with stateless,
         leakage-free log transforms (`log1p` for non-negative LIMIT_BAL/PAY_AMT*,
         `signed_log1p` for signed BILL_AMT*). Feature scaling (e.g., RobustScaler)
         must be fit ONLY on the training split in Weeks 2-3 to prevent data leakage.
    """
    df = df_raw.copy()

    # 1. Standardize column names & drop surrogate ID
    rename_map = {
        "PAY_0": "PAY_1",
        RAW_TARGET_COL: TARGET_COL,
    }
    df = df.rename(columns=rename_map)
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    # 2. Remove exact duplicate records (identical features and target)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)

    # 3. Consolidate undocumented categorical filler codes
    df["EDUCATION"] = df["EDUCATION"].replace(list(UNDOCUMENTED_EDUCATION_CODES), 4)
    df["MARRIAGE"] = df["MARRIAGE"].replace(list(UNDOCUMENTED_MARRIAGE_CODES), 3)

    # 4. Enforce integer types where values are whole numbers
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) and (df[col] % 1 == 0).all():
            df[col] = df[col].astype("int64")

    # 5. Companion dataset with stateless monotonic log transforms (zero leakage)
    df_log = df.copy()
    df_log["LIMIT_BAL"] = np.log1p(df_log["LIMIT_BAL"])
    for col in PAY_AMT_COLS:
        df_log[col] = np.log1p(df_log[col].clip(lower=0))
    for col in BILL_AMT_COLS:
        df_log[col] = signed_log1p(df_log[col])

    return df, df_log


def build_robust_scaler() -> RobustScaler:
    """Factory returning an unfitted RobustScaler for leak-free use inside CV/train pipelines."""
    return RobustScaler()


def build_summary_dataframe(
    raw_audit: dict[str, Any],
    clean_audit: dict[str, Any],
    log_skew_stats: dict[str, float],
) -> pd.DataFrame:
    """Build the Before vs. After Cleaning Summary Table for reporting and LaTeX."""
    rows = [
        (
            "Total Records (Rows)",
            f"{raw_audit['n_rows']:,}",
            f"{clean_audit['n_rows']:,}",
            f"{clean_audit['n_rows'] - raw_audit['n_rows']:+,} exact duplicates removed",
        ),
        (
            "Columns (Features + Target)",
            f"{raw_audit['n_cols']} (incl. ID)",
            f"{clean_audit['n_cols']} (ID dropped)",
            "Renamed PAY_0 -> PAY_1, target -> DEFAULT",
        ),
        (
            "Missing Values (NaN Cells)",
            f"{raw_audit['null_cells']:,}",
            f"{clean_audit['null_cells']:,}",
            "No imputation required",
        ),
        (
            "Exact Duplicate Rows (excl. ID)",
            f"{raw_audit['dup_excl_id_keep_first']:,}",
            f"{clean_audit['dup_excl_id_keep_first']:,}",
            "Deduplicated (keep='first')",
        ),
        (
            "Feature-Only Conflicting-Label Rows",
            f"{raw_audit['conflicting_label_excess_dups']:,}",
            f"{clean_audit['conflicting_label_excess_dups']:,}",
            "Retained (valid coarse-feature collisions)",
        ),
        (
            "Undocumented EDUCATION {0,5,6}",
            f"{raw_audit['education_undocumented_rows']:,}",
            f"{clean_audit['education_undocumented_rows']:,}",
            "Consolidated to code 4 (Others)",
        ),
        (
            "Undocumented MARRIAGE {0}",
            f"{raw_audit['marriage_undocumented_rows']:,}",
            f"{clean_audit['marriage_undocumented_rows']:,}",
            "Consolidated to code 3 (Others)",
        ),
        (
            "PAY_* Code -2 / 0 (Rows w/ Any)",
            f"{raw_audit['pay_status_neg2_rows']:,} / {raw_audit['pay_status_zero_rows']:,}",
            f"{clean_audit['pay_status_neg2_rows']:,} / {clean_audit['pay_status_zero_rows']:,}",
            "Preserved (inactive / revolving signal)",
        ),
        (
            "Negative BILL_AMT Rows (Credit Bal.)",
            f"{raw_audit['negative_bill_amt_rows']:,}",
            f"{clean_audit['negative_bill_amt_rows']:,}",
            "Preserved; signed log1p handles negatives",
        ),
        (
            "Non-Default Class (DEFAULT = 0)",
            f"{raw_audit['n_non_default']:,} ({raw_audit['non_default_rate_pct']:.2f}%)",
            f"{clean_audit['n_non_default']:,} ({clean_audit['non_default_rate_pct']:.2f}%)",
            f"{clean_audit['n_non_default'] - raw_audit['n_non_default']:+,} rows",
        ),
        (
            "Default Class (DEFAULT = 1)",
            f"{raw_audit['n_default']:,} ({raw_audit['default_rate_pct']:.2f}%)",
            f"{clean_audit['n_default']:,} ({clean_audit['default_rate_pct']:.2f}%)",
            f"{clean_audit['n_default'] - raw_audit['n_default']:+,} rows",
        ),
        (
            "Imbalance Ratio (Non-Def : Def)",
            f"{raw_audit['imbalance_ratio_neg_to_pos']:.2f} : 1",
            f"{clean_audit['imbalance_ratio_neg_to_pos']:.2f} : 1",
            "Class balance preserved",
        ),
        (
            "Max |Skewness| (Monetary Cols)",
            f"{raw_audit['max_abs_skew_monetary']:.2f}",
            f"{log_skew_stats['max_abs_skew_after']:.2f} (log1p)",
            f"Mean |skew|: {raw_audit['mean_abs_skew_monetary']:.2f} -> {log_skew_stats['mean_abs_skew_after']:.2f}",
        ),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Before Cleaning", "After Cleaning", "Action / Note"])


def escape_latex(text: str) -> str:
    """Escape special LaTeX characters in plain-text table cells."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    out = str(text)
    for k, v in replacements.items():
        out = out.replace(k, v)
    return out


def export_summary_tables(
    summary_df: pd.DataFrame,
    raw_audit: dict[str, Any],
    clean_audit: dict[str, Any],
    df_log: pd.DataFrame,
) -> None:
    """Write summary tables as CSV, Markdown, and IEEE-ready LaTeX."""
    summary_df.to_csv(SUMMARY_CSV_PATH, index=False)

    # Markdown table
    headers = list(summary_df.columns)
    md_lines = [
        "# Before vs. After Database Cleaning Summary",
        "",
        "Dataset: **UCI Default of Credit Card Clients (Taiwan, ID 350)**",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in summary_df.iterrows():
        md_lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    md_lines.extend([
        "",
        "> **Note on Scaling & Leakage:** The canonical file `credit_card_default_cleaned.csv` retains raw monetary magnitudes (TWD) for cost-sensitive dollar-loss calculations and tree-based models. The companion file `credit_card_default_log_transformed.csv` applies only stateless monotonic transforms (`log1p` / `signed_log1p`). Stateful scalers such as `RobustScaler` are fit exclusively inside the training split during Weeks 2–3.",
        "",
    ])
    SUMMARY_MD_PATH.write_text("\n".join(md_lines), encoding="utf-8")

    # IEEE LaTeX summary table
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Summary of UCI Credit Card Default Dataset Before and After Deterministic Cleaning}",
        r"\label{tab:cleaning_summary}",
        r"\begin{tabular}{l l l l}",
        r"\toprule",
        r"\textbf{Metric} & \textbf{Before Cleaning} & \textbf{After Cleaning} & \textbf{Action / Note} \\",
        r"\midrule",
    ]
    for _, row in summary_df.iterrows():
        cells = [
            escape_latex(row[col]).replace(" -> ", r" $\rightarrow$ ")
            for col in ("Metric", "Before Cleaning", "After Cleaning", "Action / Note")
        ]
        tex_lines.append(" & ".join(cells) + r" \\")
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    SUMMARY_TEX_PATH.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    # Compact monetary skewness LaTeX table
    skew_tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Sample Skewness of Monetary Features Before and After Monotonic Log Transform}",
        r"\label{tab:skewness_summary}",
        r"\begin{tabular}{l r r l}",
        r"\toprule",
        r"\textbf{Feature} & \textbf{Raw Skew} & \textbf{Log Skew} & \textbf{Transform} \\",
        r"\midrule",
    ]
    for col in CONTINUOUS_MONETARY_COLS:
        raw_s = clean_audit["skewness"][col]
        log_s = float(df_log[col].skew())
        tfm = r"$\mathrm{sign}(x)\ln(1+|x|)$" if col in BILL_AMT_COLS else r"$\ln(1+x)$"
        skew_tex.append(f"{escape_latex(col)} & {raw_s:.2f} & {log_s:.2f} & {tfm} \\\\")
    skew_tex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    SKEWNESS_TEX_PATH.write_text("\n".join(skew_tex) + "\n", encoding="utf-8")


def generate_diagnostic_plot(
    df_raw: pd.DataFrame,
    df_clean: pd.DataFrame,
    df_log: pd.DataFrame,
) -> None:
    """Create a 300-DPI diagnostic figure illustrating raw messiness vs. cleaned features."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=300)

    # Panel A: Monetary skewness before vs. after stateless log transform
    cols = CONTINUOUS_MONETARY_COLS
    raw_skews = [abs(float(df_clean[c].skew())) for c in cols]
    log_skews = [abs(float(df_log[c].skew())) for c in cols]
    y_pos = np.arange(len(cols))
    height = 0.38
    axes[0].barh(y_pos + height / 2, raw_skews, height=height, color="#C0392B", alpha=0.88, label="Raw |Skew|")
    axes[0].barh(y_pos - height / 2, log_skews, height=height, color="#1F618D", alpha=0.88, label="Log1p |Skew|")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(cols, fontsize=7.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("|Sample Skewness|")
    axes[0].set_title("(a) Monetary Feature Skewness")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower right", frameon=True)

    # Panel B: PAY_AMT2 raw vs. log1p distribution (most severely skewed feature)
    pay2_raw = df_clean["PAY_AMT2"]
    pay2_pos = pay2_raw[pay2_raw > 0]
    axes[1].hist(np.log1p(pay2_raw), bins=40, color="#2E86AB", edgecolor="white", linewidth=0.3, alpha=0.9)
    axes[1].set_title(f"(b) PAY_AMT2 After log1p (Skew {pay2_raw.skew():.2f} -> {df_log['PAY_AMT2'].skew():.2f})")
    axes[1].set_xlabel("log1p(PAY_AMT2 [TWD])")
    axes[1].set_ylabel("Client Count")
    axes[1].axvline(np.log1p(pay2_pos.median()), color="#C0392B", linestyle="--", linewidth=1.2,
                    label=f"Non-zero median ({pay2_pos.median():,.0f})")
    axes[1].legend(frameon=True)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    # Panel C: Undocumented categorical consolidation counts
    edu_raw = df_raw["EDUCATION"].value_counts().sort_index()
    edu_clean = df_clean["EDUCATION"].value_counts().sort_index()
    all_codes = sorted(set(edu_raw.index) | set(edu_clean.index))
    x = np.arange(len(all_codes))
    w = 0.38
    axes[2].bar(x - w / 2, [edu_raw.get(c, 0) for c in all_codes], width=w, color="#7F8C8D", label="Raw")
    axes[2].bar(x + w / 2, [edu_clean.get(c, 0) for c in all_codes], width=w, color="#117A65", label="Cleaned")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([str(c) for c in all_codes])
    axes[2].set_xlabel("EDUCATION Code (0, 5, 6 -> 4: Others)")
    axes[2].set_ylabel("Client Count")
    axes[2].set_title("(c) EDUCATION Code Consolidation")
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)
    axes[2].legend(frameon=True)

    fig.tight_layout()
    fig.savefig(DIAGNOSTIC_PLOT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved diagnostic plot to: {DIAGNOSTIC_PLOT_PATH}")


def run_pipeline(force_download: bool = False, make_plots: bool = True) -> dict[str, Any]:
    """Execute the full Week 1 download, audit, cleaning, and table generation pipeline."""
    ensure_directories()
    raw_path = download_dataset(force=force_download)
    df_raw, header_info = load_raw_dataset(raw_path)

    raw_audit = audit_dataset(df_raw, is_raw=True)
    df_clean, df_log = clean_dataset(df_raw)
    clean_audit = audit_dataset(df_clean, is_raw=False)

    log_skew_by_col = {c: round(float(df_log[c].skew()), 4) for c in CONTINUOUS_MONETARY_COLS}
    log_skew_stats = {
        "max_abs_skew_after": round(max(abs(v) for v in log_skew_by_col.values()), 4),
        "mean_abs_skew_after": round(float(np.mean([abs(v) for v in log_skew_by_col.values()])), 4),
        "by_col": log_skew_by_col,
    }

    # Save cleaned datasets
    df_clean.to_csv(CLEANED_CSV_PATH, index=False)
    df_log.to_csv(LOG_TRANSFORMED_CSV_PATH, index=False)

    # Build and export summary tables
    summary_df = build_summary_dataframe(raw_audit, clean_audit, log_skew_stats)
    export_summary_tables(summary_df, raw_audit, clean_audit, df_log)

    # Save structured audit JSON
    audit_report = {
        "dataset": "Default of Credit Card Clients (Taiwan, UCI ID 350)",
        "source_url": UCI_DATASET_URL,
        "header_metadata": header_info,
        "before_cleaning": raw_audit,
        "after_cleaning": clean_audit,
        "log_transformed_skewness": log_skew_stats,
        "outputs": {
            "cleaned_csv": str(CLEANED_CSV_PATH.relative_to(PROCESSED_DATA_DIR.parent.parent)),
            "log_transformed_csv": str(LOG_TRANSFORMED_CSV_PATH.relative_to(PROCESSED_DATA_DIR.parent.parent)),
            "summary_csv": str(SUMMARY_CSV_PATH.relative_to(PROCESSED_DATA_DIR.parent.parent)),
            "summary_md": str(SUMMARY_MD_PATH.relative_to(PROCESSED_DATA_DIR.parent.parent)),
            "summary_tex": str(SUMMARY_TEX_PATH.relative_to(PROCESSED_DATA_DIR.parent.parent)),
            "skewness_tex": str(SKEWNESS_TEX_PATH.relative_to(PROCESSED_DATA_DIR.parent.parent)),
        },
    }
    AUDIT_JSON_PATH.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")

    if make_plots:
        generate_diagnostic_plot(df_raw, df_clean, df_log)

    print("\n=== BEFORE vs. AFTER CLEANING SUMMARY ===")
    print(summary_df.to_string(index=False))
    print(f"\n[INFO] Cleaned CSV:       {CLEANED_CSV_PATH}")
    print(f"[INFO] Log-transform CSV: {LOG_TRANSFORMED_CSV_PATH}")
    print(f"[INFO] Audit JSON:        {AUDIT_JSON_PATH}")
    print(f"[INFO] Summary CSV:       {SUMMARY_CSV_PATH}")
    print(f"[INFO] Summary Markdown:  {SUMMARY_MD_PATH}")
    print(f"[INFO] LaTeX Table:       {SUMMARY_TEX_PATH}")
    print(f"[INFO] Skewness LaTeX:    {SKEWNESS_TEX_PATH}")
    return audit_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Week 1: Download, audit, and clean the UCI Default of Credit Card Clients dataset."
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download the raw .xls file from UCI even if it already exists locally.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating the Week 1 diagnostic figure.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(force_download=args.force_download, make_plots=not args.no_plots)
