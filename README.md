[![DOI](https://zenodo.org/badge/github/1517886934.svg)](https://doi.org/10.5281/zenodo.25787359)

# Convex Loss & Threshold Optimization for Credit Card Default Detection

Reproducible empirical study demonstrating how disciplined data auditing, calibrated convex/focal loss training, analytic prior-shift recalibration, and Bayes-optimal thresholding outperform default `0.50` probability cutoffs on imbalanced financial tabular data (**UCI Taiwan Credit Card Default**, `22.13%` default, plus cross-regime validation on **OpenML ULB European Credit Card Fraud**, `0.172%` fraud).

See [PROJECT_CHECKLIST.md](PROJECT_CHECKLIST.md) for the completed 7-phase research checklist (**100% Complete**).

---

## Project Structure

```text
├── data/
│   ├── raw/                  # Downloaded UCI .xls & cached OpenML ULB CSV
│   └── processed/            # Cleaned datasets, locked splits.npz, audit JSON & tables
├── notebooks/                # Interactive companion notebooks (01–03)
├── paper/                    # Self-contained Overleaf-ready IEEEtran manuscript
│   ├── main.tex              # Complete IEEE 2-column paper
│   ├── references.bib        # 15 verified/annotated bibliography entries
│   ├── figures/              # 7 vector PDF figures copied for Overleaf
│   ├── tables/               # 10 auto-generated IEEE booktabs LaTeX tables
│   └── math_derivations.md   # Standalone proofs & derivations reference
├── plots/                    # 7 figures in BOTH vector .pdf and 300-DPI .png
├── results/                  # Cached OOF/test predictions, CSV metrics, JSON reports
├── src/                      # Modular reproducible Python pipeline
│   ├── config.py             # Paths, schema, and constants
│   ├── data_cleaning.py      # Phase 1: acquisition, audit, cleaning, summary tables
│   ├── splits.py             # Phase 2: locked 80/20 holdout + 5-fold stratified CV
│   ├── metrics.py            # Phase 2: classification, PR-AUC, Brier, ECE, MCE
│   ├── baselines.py          # Phase 3: 5 model families (5-fold CV + holdout)
│   ├── ablations.py          # Phase 3: scaling/skewness, PAY_*, raw-vs-cleaned
│   ├── cost_optimization.py  # Phase 4: dual cost matrices, Focal, SMOTE, prior-shift fix
│   ├── stats_tests.py        # Phase 5: bootstrap 95% CIs, paired boot, McNemar, Wilcoxon
│   ├── ulb_experiment.py     # Phase 5: ULB fraud cross-regime benchmark (OpenML 1597)
│   ├── xgboost_benchmark.py  # Optional/Bonus: XGBoost 3.5.0 on identical locked splits
│   └── plotting.py           # Phase 6: all 7 vector PDF + 300-DPI PNG figures
├── PROJECT_CHECKLIST.md
└── requirements.txt
```

---

## Reproduce Entire Study (CPU-Only)

```powershell
pip install -r requirements.txt

python -m src.data_cleaning       # Phase 1: download, audit, clean UCI dataset
python -m src.splits              # Phase 2: lock 80/20 + 5-fold CV indices
python -m src.baselines           # Phase 3a: 5-fold CV + holdout baseline models
python -m src.ablations           # Phase 3b: preprocessing, PAY_*, raw-vs-cleaned
python -m src.cost_optimization   # Phase 4: dual cost matrices, Focal, SMOTE, calibration
python -m src.stats_tests         # Phase 5a: bootstrap CIs & paired significance tests
python -m src.ulb_experiment      # Phase 5b: ULB fraud cross-regime generalization
python -m src.xgboost_benchmark   # Bonus: XGBoost (CPU hist) on locked splits
python -m src.plotting            # Phase 6: generate all 7 PDF + 300-DPI PNG figures
```

---

## Compile Paper on Overleaf

1. Zip the entire **`paper/`** folder (`main.tex`, `references.bib`, `figures/`, `tables/`).
2. Upload to **Overleaf** as a new project and compile with **`pdfLaTeX`** (standard `IEEEtran.cls`).
3. **Before final submission:**
   - Replace `Your Name` / affiliation / email placeholders in `paper/main.tex`.
   - Confirm exact page numbers and DOIs for `zhou2025cost` and `dastidar2024machine` in `paper/references.bib`.
   - If your target venue enforces a strict 8-page limit, trim float sizes or move secondary tables (`skewness_summary.tex`, `cleaning_ablation.tex`) to an appendix / supplementary file.
