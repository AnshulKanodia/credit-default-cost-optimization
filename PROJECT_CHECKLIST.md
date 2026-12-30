# Research Paper Project Checklist (Phase-Based Roadmap)

**Working Title:** *Convex Loss & Threshold Optimization for Credit Card Default Detection*  
**Target Format:** **8-page IEEE 2-Column Conference Paper** (Overleaf-ready; easily trimmable to 6 pages or expandable to a 14–18 page journal article in Phase 8)  
**Primary Dataset:** UCI Default of Credit Card Clients (Taiwan, ID 350 — 29,965 cleaned rows, 22.13% default)  
**Optional Cross-Regime Dataset:** ULB European Credit Card Fraud (284,807 rows, 0.172% fraud)  
**Hardware Constraint:** CPU-only Python (Intel Core i7 13th Gen, 16GB RAM)

---

## Overall Progress

| Phase | Milestone | Weight | Status |
| :--- | :--- | :---: | :---: |
| **Phase 1** | Workspace, Data Acquisition & Cleaning Pipeline | **15%** | ✅ Done |
| **Phase 2** | Environment Setup & Zero-Leakage Validation Protocol | **5%** | ✅ Done |
| **Phase 3** | Baseline Models, Calibration Diagnostics & Ablations | **15%** | ✅ Done |
| **Phase 4** | Mathematical Theory, Dual Cost Matrices & Advanced Methods | **25%** | ✅ Done |
| **Phase 5** | Statistical Significance & Cross-Regime Generalization | **10%** | ✅ Done |
| **Phase 6** | Publication-Ready Vector Figures & LaTeX Tables | **5%** | ✅ Done |
| **Phase 7** | 8-Page IEEE 2-Column Manuscript & Submission Polish | **25%** | ✅ Done |
| **Total** | | **100%** | **100% Complete** |

*(Phase 8 — Optional Post-Submission Journal Extension — is tracked separately below.)*

---

## Phase 1 — Workspace, Data Acquisition & Cleaning Pipeline *(15% — Done)*
- [x] Create reproducible workspace (`data/`, `notebooks/`, `src/`, `plots/`, `paper/`, `results/`).
- [x] Configure project metadata (`requirements.txt`, `.gitignore`, `README.md`, `src/config.py`, `paper/references.bib`).
- [x] Download official UCI `.xls` dataset (`data/raw/default_of_credit_card_clients.xls`).
- [x] Audit raw messiness: two-row header quirk, NaNs, exact duplicates, conflicting-label feature collisions, undocumented `EDUCATION`/`MARRIAGE` codes, `PAY_*` `-2`/`0` codes, negative `BILL_AMT` balances, and extreme monetary skewness.
- [x] Build deterministic, leakage-free cleaning pipeline (`src/data_cleaning.py` + `notebooks/01_week1_cleaning_audit.ipynb`):
  - [x] Drop surrogate `ID`, rename `PAY_0` → `PAY_1`, target → `DEFAULT`.
  - [x] Remove 35 exact feature+target duplicates (`30,000 → 29,965`).
  - [x] Consolidate `EDUCATION {0,5,6} → 4` (345 rows) and `MARRIAGE {0} → 3` (54 rows).
  - [x] Preserve economically meaningful `PAY_* {-2, 0}` and negative `BILL_AMT` credit balances.
  - [x] Create companion stateless `log1p` / `signed_log1p` dataset (`max |skew|: 30.45 → 2.09`).
- [x] Export **Before vs. After Cleaning Summary Table** (CSV, Markdown, IEEE LaTeX `paper/tables/cleaning_summary.tex`) + skewness table (`paper/tables/skewness_summary.tex`).
- [x] Generate Phase 1 diagnostic plot (`plots/week1_data_audit_diagnostics.png`).

---

## Phase 2 — Environment Setup & Zero-Leakage Validation Protocol *(5% — Done)*
- [x] Install CPU-friendly packages (`xgboost`, `lightgbm`, `imbalanced-learn`, `seaborn`). *(Note: `lightgbm 4.7.0`, `imblearn 0.14.2`, `seaborn 0.13.2`, `sklearn 1.9.1` import cleanly. Local `xgboost.dll` is blocked by Windows Application Control policy `WinError 4551`; use `HistGradientBoostingClassifier` + `LightGBM` locally and optionally run `XGBoost` in Google Colab for final comparison.)*
- [x] Create `src/splits.py` implementing a strict zero-leakage evaluation protocol:
  - [x] Fixed **Stratified 80/20 Train/Test holdout** (test set locked away until final evaluation: `Train = 23,972`, `Test = 5,993`, both `22.13%` default).
  - [x] **5-Fold Stratified CV** inside the training set to produce **out-of-fold (OOF)** probabilities for model selection, calibration, and threshold tuning.
  - [x] Persist exact split indices to disk (`data/processed/splits.npz` and `data/processed/splits_metadata.json`) so every model, ablation, and cost experiment evaluates on identical folds.
- [x] Verify split disjointness, coverage, and stratification (all assertions pass).
- [x] Create shared metrics utility (`src/metrics.py`): Precision, Recall, F1, ROC-AUC, **PR-AUC** (Average Precision), **Brier Score**, **Expected Calibration Error (ECE)** (uniform & quantile), MCE, Log-Loss, and confusion matrix counts (`TP, FP, TN, FN`).

---

## Phase 3 — Baseline Models, Calibration Diagnostics & Ablations *(15% — Done)*
- [x] Train baseline & benchmark model suite (`src/baselines.py`) at default `τ = 0.5` across all 5 CV folds + untouched test set:
  - [x] Logistic Regression (L2-regularized convex baseline, `log1p + RobustScaler + OHE`)
  - [x] Random Forest
  - [x] LightGBM (CPU)
  - [x] HistGradientBoosting (CPU histogram GBDT; local counterpart to XGBoost)
  - [x] Balanced Random Forest (`imblearn`) — imbalanced-learning benchmark
  - [x] **XGBoost (CPU `hist`, v3.5.0)** — added via `src/xgboost_benchmark.py` on identical `splits.npz` (`PR-AUC=0.5602±0.0253`, `ROC-AUC=0.7859`, `Brier=0.1333`, `ECE=0.0125`; `paper/tables/xgboost_summary.tex` & integrated into `baseline_results.tex`)
- [x] Record **mean ± std** across 5 folds + holdout test metrics (Precision, Recall, F1, ROC-AUC, PR-AUC, Brier, ECE, Log-Loss, CPU fit time).
- [x] Run **data cleaning & preprocessing ablation study (`src/ablations.py`)**:
  - [x] Raw uncleaned vs. cleaned dataset impact on metrics & calibration
  - [x] Unscaled vs. `RobustScaler` vs. `log1p + RobustScaler` (linear vs. tree models)
  - [x] Retaining `PAY_* {-2, 0}` codes vs. collapsing to `0` *(key finding: LogReg jumps PR-AUC `0.5047→0.5309` when collapsed due to non-monotonic risk curve; LightGBM retains higher ROC-AUC when preserved!)*
- [x] Save structured results (`results/baseline_metrics.json`, `results/oof_and_test_baselines.npz`, `results/cleaning_ablation.csv/json`) and generate LaTeX tables (`paper/tables/baseline_results.tex`, `paper/tables/cleaning_ablation.tex`).
- [x] Add interactive companion notebook (`notebooks/02_baselines_and_ablations.ipynb`).

---

## Phase 4 — Mathematical Theory, Dual Cost Matrices & Advanced Methods *(25% — Done)*
- [x] **Formal mathematical derivations (`paper/math_derivations.md` — draft for Section IV):**
  - [x] Convexity of unweighted & cost-weighted binary cross-entropy loss (Hessian PSD proof).
  - [x] Closed-form Bayes-optimal fixed threshold ($\tau^* = \frac{C_{FP}}{C_{FP} + C_{FN}}$) and **instance-dependent threshold** ($\tau_i^* = \frac{C_{FP,i}}{C_{FP,i} + C_{FN,i}}$).
  - [x] Analytic prior-shift probability distortion under class weighting / SMOTE and recalibration mapping (Dal Pozzolo et al., 2015).
  - [x] Binary Focal Loss gradient & Hessian remark (numerically verified to `max err = 3.79e-12`).
- [x] **Dual asymmetric cost matrix engine (`src/cost_optimization.py`):**
  - [x] **(A) Fixed Cost Matrix:** $C_{FN}=5, C_{FP}=1$ (plus sensitivity sweep $C_{FN}/C_{FP} \in \{2..20\}$).
  - [x] **(B) Example-Dependent Exposure Cost Matrix (Bahnsen et al., 2015):** $E_i = \max(\text{BILL\_AMT1}_i, 0.10\cdot\text{LIMIT\_BAL}_i, 5{,}000)$, $\mathrm{LGD}=0.45$, $C_{FP}=1{,}500\text{ TWD}$.
  - [x] Naive benchmarks: *Approve All*, *Reject All*, and *Default `τ = 0.50`*.
- [x] **Full strategy comparison (OOF-tuned thresholds/calibrators → untouched holdout test evaluation):**
  - [x] Default cutoff (`τ = 0.50`), Bayes fixed ($\tau^*$), empirical OOF ($\hat{\tau}^*$), instance-dependent ($\tau_i^*$).
  - [x] Cost-sensitive class weighting (raw, **double-counting trap**, analytic **prior-shift fix**, Platt).
  - [x] Exposure-weighted convex loss (`sample_weight`), custom **Focal Loss** ($\gamma=2, \alpha=0.75$), **SMOTE** (raw, prior-fix, Platt), **Balanced RF** (raw, prior-fix, Platt), Platt vs. Isotonic calibration.
- [x] Save all arrays & tables (`results/oof_and_test_phase4.npz`, `results/cost_fixed_results.csv`, `results/cost_exposure_results.csv`, `results/calibration_summary.csv`, `results/sensitivity_sweep.csv`, `paper/tables/cost_comparison_*.tex`, `calibration_summary.tex`, `sensitivity_table.tex`) + companion notebook (`notebooks/03_cost_optimization.ipynb`).

---

## Phase 5 — Statistical Significance & Cross-Regime Generalization *(10% — Done)*
- [x] **Statistical testing (`src/stats_tests.py`):**
  - [x] Stratified bootstrap 95% confidence intervals (`B = 1,000` resamples) for Fixed Cost, Exposure Cost (TWD), Cost Savings %, PR-AUC, and Brier Score.
  - [x] Paired significance tests (**Wilcoxon signed-rank** across 5 CV folds, **paired bootstrap p-values** on holdout cost differences, and **McNemar's exact binomial test**).
  - [x] Exported `results/stats_significance.json`, `results/stats_bootstrap_ci.csv`, `results/stats_paired_tests.csv`, and `paper/tables/stats_significance.tex`.
- [x] **Cross-regime generalization test (`src/ulb_experiment.py`):**
  - [x] Downloaded & cached **ULB European Credit Card Fraud** via OpenML ID 1597 (`284,807` raw → `275,663` deduplicated, `0.172%` fraud).
  - [x] Caught & stabilized unregularized LightGBM gradient divergence under `scale_pos_weight=50` (`reg_lambda=5.0`, `lr=0.03`).
  - [x] Exported `results/ulb_summary.json`, `results/ulb_results.csv`, `results/oof_and_test_ulb.npz`, and `paper/tables/ulb_summary.tex`.

---

## Phase 6 — Publication-Ready Vector Figures & LaTeX Tables *(5% — Done)*
- [x] Centralized plotting module (`src/plotting.py`) exporting **both vector `.pdf` and 300-DPI `.png`** at IEEE column dimensions (all visually inspected, zero overlaps/clipping):
  - [x] Fig 1: Data Cleaning & Skewness Diagnostics (`fig1_data_audit_diagnostics.pdf/.png`)
  - [x] Fig 2: Total Expected Cost vs. Threshold $\tau$ (`fig2_cost_vs_threshold.pdf/.png`)
  - [x] Fig 3: Precision-Recall Curves w/ iso-F1 contours & operating points (`fig3_precision_recall_curves.pdf/.png`)
  - [x] Fig 4: **Calibration Reliability Diagrams** before vs. after recalibration (`fig4_calibration_reliability.pdf/.png`)
  - [x] Fig 5: Cost-Ratio Sensitivity Curve (`fig5_sensitivity_curve.pdf/.png`)
  - [x] Fig 6: Strategy Cost-Savings Bar Chart w/ 95% Bootstrap CIs (`fig6_cost_savings_bars.pdf/.png`)
  - [x] Fig 7: Cross-Regime Taiwan vs. ULB Comparison (`fig7_cross_regime_comparison.pdf/.png`)
- [x] Auto-exported all LaTeX tables to `paper/tables/`:
  - [x] `cleaning_summary.tex`, `skewness_summary.tex`
  - [x] `baseline_results.tex`, `cleaning_ablation.tex`
  - [x] `cost_comparison_fixed.tex`, `cost_comparison_example_dep.tex`
  - [x] `calibration_summary.tex`, `sensitivity_table.tex`
  - [x] `stats_significance.tex`, `ulb_summary.tex`

---

## Phase 7 — 8-Page IEEE 2-Column Manuscript & Submission Polish *(25% — Done)*
- [x] Expanded & verified `paper/references.bib` (15/15 cited keys present; all 7 core credit/fraud references verified against publisher records — including `zhou2025cost` SciTePress DOI and `dastidar2024machine` *IEEE Access* vol. 12).
- [x] Copied all 7 vector `.pdf` figures into `paper/figures/` so `paper/` is a self-contained, Overleaf-zip-ready package.
- [x] Drafted complete Overleaf-ready `paper/main.tex` (`IEEEtran` 2-column):
  - [x] Abstract & Index Terms
  - [x] I. Introduction (motivation, gaps, 4 contributions)
  - [x] II. Related Work (+ side-by-side comparison matrix `tab:related_work`)
  - [x] III. Datasets & Leakage-Free Cleaning Pipeline (Taiwan UCI + OpenML ULB fraud)
  - [x] IV. Mathematical Formulation & Proofs (Propositions 1–3, Double-Counting Corollary, Focal Loss Remark)
  - [x] V. Experimental Setup (zero-leakage protocol, CPU models, dual cost matrices, stats tests)
  - [x] VI. Results & Tradeoff Analysis (baselines, ablations, fixed & exposure costs, calibration, sensitivity, stats significance, cross-regime ULB comparison)
  - [x] VII. Limitations & Threats to Validity (incl. LGD proxy, vintage, stratified split, Windows `xgboost.dll` note, `n=5` Wilcoxon minimum)
  - [x] VIII. Conclusion & Future Work
- [x] Automated LaTeX integrity validation passed:
  - [x] `10/10` `\input{tables/*.tex}` files exist
  - [x] `7/7` `\includegraphics{figures/*.pdf}` files exist
  - [x] `15/15` `\cite{...}` keys defined in `references.bib`
  - [x] `22/22` `\ref` / `\eqref` labels matched
  - [x] Balanced `\begin` / `\end` environments
- [x] Updated `README.md` with full end-to-end reproduction & Overleaf instructions. *(Note: `pdflatex` is not installed locally; upload `paper/` to Overleaf to compile and adjust float placement if targeting a strict 8-page conference cap.)*

---

## Phase 8 (Optional Post-Submission) — 14–18 Page Journal Extension
- [ ] Extend conference paper by ~30–40% new material: additional public credit datasets (e.g., German Credit / LendingClub / Give Me Some Credit), temporal drift analysis, conformal prediction / abstention bands, and full proofs appendix.
