"""Centralized configuration, paths, and dataset schema constants."""

from pathlib import Path

# Project directory layout
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PLOTS_DIR = PROJECT_ROOT / "plots"
PAPER_DIR = PROJECT_ROOT / "paper"
PAPER_TABLES_DIR = PAPER_DIR / "tables"
RESULTS_DIR = PROJECT_ROOT / "results"

# Primary dataset source (UCI Machine Learning Repository ID 350)
UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/"
    "default%20of%20credit%20card%20clients.xls"
)
RAW_XLS_PATH = RAW_DATA_DIR / "default_of_credit_card_clients.xls"
CLEANED_CSV_PATH = PROCESSED_DATA_DIR / "credit_card_default_cleaned.csv"
SCALED_CSV_PATH = PROCESSED_DATA_DIR / "credit_card_default_scaled.csv"
AUDIT_JSON_PATH = PROCESSED_DATA_DIR / "week1_audit_report.json"
SUMMARY_CSV_PATH = PROCESSED_DATA_DIR / "cleaning_summary_before_after.csv"
SUMMARY_MD_PATH = PROCESSED_DATA_DIR / "cleaning_summary_before_after.md"
SUMMARY_TEX_PATH = PAPER_TABLES_DIR / "cleaning_summary.tex"

# Reproducibility & validation protocol (Phase 2)
RANDOM_SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5
ECE_N_BINS = 10

SPLITS_NPZ_PATH = PROCESSED_DATA_DIR / "splits.npz"
SPLITS_META_PATH = PROCESSED_DATA_DIR / "splits_metadata.json"

# Column schema
RAW_TARGET_COL = "default payment next month"
TARGET_COL = "DEFAULT"
ID_COL = "ID"

CONTINUOUS_MONETARY_COLS = [
    "LIMIT_BAL",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]

BILL_AMT_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
PAY_STATUS_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

# Official UCI data dictionary codes
# SEX: 1 = male, 2 = female
VALID_SEX_CODES = {1, 2}

# EDUCATION: 1 = graduate school, 2 = university, 3 = high school, 4 = others
# Undocumented / filler codes observed in raw data: 0, 5, 6 -> consolidated to 4 (others)
VALID_EDUCATION_CODES = {1, 2, 3, 4}
UNDOCUMENTED_EDUCATION_CODES = {0, 5, 6}

# MARRIAGE: 1 = married, 2 = single, 3 = others
# Undocumented / filler code observed in raw data: 0 -> consolidated to 3 (others)
VALID_MARRIAGE_CODES = {1, 2, 3}
UNDOCUMENTED_MARRIAGE_CODES = {0}

# Repayment status (PAY_0..PAY_6):
# Official UCI description lists: -1 = pay duly, 1..9 = payment delay for 1..9 months.
# Empirical raw data also contains -2 (no consumption / inactive) and 0 (revolving / paid minimum).
DOCUMENTED_PAY_STATUS_STRICT = {-1, 1, 2, 3, 4, 5, 6, 7, 8, 9}
EMPIRICAL_PAY_STATUS_EXTENDED = {-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
