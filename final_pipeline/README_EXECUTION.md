# Reproducible Execution Guide — Marketing Research Final Project

**Group Members:** Syed Moosa Raza, Ahmad Shahzad, Noman Ali, Ahmad Ameen, Muzammil Jabbar, and M. Ali Rasheed  
**Instructor:** Mr. Waqas  
**Institution:** COMSATS University Islamabad, Sahiwal Campus  
**Data Source:** Official YouTube Data API v3 (`30,500` top-level comments across `71` review videos, `61` channels, and `6` e-commerce verticals)

---

## 1. Environment Setup

Install the verified dependencies inside a Python 3.11+ virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Script Execution Order

Run all scripts sequentially from inside `final_pipeline/`:

| Step | Script | Purpose & Key Outputs |
|---:|---|---|
| 1 | `01_youtube_crawler.py` | *(Optional — raw corpus already collected)* Official YouTube Data API v3 collector (requires `YOUTUBE_API_KEY` in a local `.env` file). |
| 2 | `02_data_cleaning_and_iio_extraction.py` | Cleans the 30,500 raw API comments, applies the English + Roman-Urdu IIO rulebook and disjoint-span / commerce quality guards, partitions strictly into **Sheet 1** (`30,500`), **Sheet 2** (`68` Organic Complete), and **Sheet 3** (`720` strictly 2-of-3 single-missing-dimension), and computes nominal **Krippendorff's α** separately for `Issue`, `Intervention`, and `Outcome`. |
| 3 | `03_ml_stratified_group_cv_and_shap.py` | Benchmarks Random Forest, XGBoost, and CatBoost (`cat_features`) on zero-imputation observed pools (`S2+S3`) via **Stratified Group 5-Fold CV + 20% Video-Grouped Held-Out Test** (zero overlapping `Video_ID`s), confusion matrices, OvR ROC curves, and exact TreeSHAP Beeswarm + Waterfall explanations; then refits each winning balanced classifier on its observed pool with OOF-calibrated prior exponents to predict ONLY the single missing dimension in Sheet 3 → **Sheet 4** (`720`) & **Sheet 5** (`788`). |
| 4 | `04_statistical_mediation_and_diagnostics.py` | Executes descriptives, chi-square & Cramér's V, 3-way contingency cube + Poisson log-linear hierarchy + Haberman adjusted residuals (BH-FDR & Bonferroni), MNLogit (`Path a`, `Path c`, `Paths b & c'`), counterfactual g-computation categorical mediation (non-causal), VIF, Hausman-McFadden IIA, AIC/BIC/Pseudo-R², 1,000-iteration stratified bootstrap CIs, and sensitivity analyses. |
| 5 | `05_generate_visualizations.py` | Renders all 34 standalone single-panel 300-DPI Times New Roman figures (`fig01_theoretical_framework.png` through `fig34_sens_alt_video_splits.png`; zero multi-panel grids). |
| 6 | `06_build_excel_and_manuscript.py` | Assembles `Complete Research Dataset.xlsx` (13 formatted sheets in exact instructor order with clickable `Video_URL` links across Sheets 1–5, `Is_Duplicate_Text` on Sheet 1, `Confidence_Tier` on Sheet 4, and `13_Pipeline_Summary_Notes`), `Manuscript.docx` (Möller et al., 2024 Portrait layout in 100% Times New Roman with 34 separated figures packed 2-per-page and EndNote CWYW dynamic citations), and `SSCI_References_EndNote.ris` (14 verified Clarivate SSCI/SCIE articles: 13 SSCI, 1 SCIE). |

```powershell
python 02_data_cleaning_and_iio_extraction.py
python 03_ml_stratified_group_cv_and_shap.py
python 04_statistical_mediation_and_diagnostics.py
python 05_generate_visualizations.py
python 06_build_excel_and_manuscript.py
```

## 3. Data Integrity & Reproducibility Notes

- **Zero Target Leakage:** All TF-IDF, Truncated SVD, Chi-Square feature selection, and categorical encoders fit strictly inside training folds / training videos. Automated assertions block all label, span, and provenance columns from entering `X`.
- **Zero Video Leakage:** Every held-out test set and cross-validation fold uses `StratifiedGroupKFold` grouped strictly by `Video_ID` so no video appears in both train and validation/test splits.
- **Zero Fabricated Coder Ratings:** Because the legacy dual-coder workbook contained zero completed Coder 2 entries, `02_data_cleaning_and_iio_extraction.py` reports transparent protocol-vs-protocol structural reliability (`Protocol A` rule-span coder vs. `Protocol B` video-grouped out-of-fold classifier audit).
- **Non-Causal Mediation Framing:** All multinomial counterfactual mediation statistics quantify theoretically framed, narrated relationships in cross-sectional YouTube comments, not proof of causal effects.
