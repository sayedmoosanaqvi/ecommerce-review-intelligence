# E-Commerce Review Intelligence — Issue–Intervention–Outcome (IIO) Pipeline

An end-to-end, reproducible data-engineering, explainable machine-learning, and statistical mediation pipeline for studying **fake, sponsored, and manipulated online reviews** in public YouTube e-commerce comment threads using the **Official YouTube Data API v3** and an **Issue–Intervention–Outcome (IIO)** analytical framework.

> **Repository Layout Note:**
> - **[`final_pipeline/`](final_pipeline/)** contains the finalized **6-stage Group-7 IIO Research Pipeline (`01`–`06`)** covering data collection, rule-span extraction & reliability auditing, video-grouped ML/TreeSHAP modeling, multinomial counterfactual mediation & log-linear residual diagnostics, 34 publication-grade charts, and workbook/manuscript assembly.
> - **[`src/`](src/)**, **[`notebooks/`](notebooks/)**, and **[`reports/`](reports/)** preserve the earlier **Phase-1 Cross-Platform Storefront vs. YouTube 3-Tier Benchmark** (Classical ML, custom PyTorch BiLSTM + Masked Attention, fine-tuned `XLM-RoBERTa-base`, and offline FastAPI demo).

---

## 1. Project Overview

Online shoppers increasingly verify storefront claims inside YouTube product and service review comment sections, where discussions expose undisclosed sponsorships, counterfeit specifications, bot astroturfing, rating–reality contradictions, and pre-purchase skepticism across English and Roman-Urdu code-mixed text.

This pipeline ingests **`30,500` top-level viewer comments** collected strictly via the official **YouTube Data API v3** (`71` review videos, `61` channels, `6` e-commerce verticals, 600-comment/video cap), structures valid consumer complaints into a **5-class Issue–Intervention–Outcome (IIO)** taxonomy, imputes **only the single missing dimension** on strict 2-of-3 comments using video-grouped classifiers (`StratifiedGroupKFold` by `Video_ID`, zero video overlap), explains feature attributions via exact **TreeSHAP**, and quantifies non-causal associative pathways via **multinomial logistic regression (MNLogit)**, **counterfactual g-computation mediation (1,000 stratified bootstrap resamples)**, and **3-way Poisson log-linear Haberman residual analysis**.

### Five-Class IIO Taxonomy

| Code | Issue (`IIO_Issue`) | Intervention (`IIO_Intervention`) | Outcome (`IIO_Outcome`) |
| :--- | :--- | :--- | :--- |
| **IIO-1** | Paid Sponsorship Bias (`Biased Paid Sponsorship & Promotional Misguidance`) | `INT-1` Unsponsored Verification & Sponsorship Disclosure Audit | `OUT-1` Informed Buyer Protection & Reduced Hype-Driven Regret |
| **IIO-2** | Counterfeit / False Spec (`Counterfeit / Replica Goods & False Specification Claims`) | `INT-2` Seller Authenticity Verification & Refund / Return Escalation | `OUT-2` Financial Loss Recovery & Counterfeit Avoidance |
| **IIO-3** | Bot Astroturfing (`Bot Astroturfing & Manipulated Comment Section`) | `INT-3` Automated Bot-Pattern Filtering & Verified-Buyer Cross-Check | `OUT-3` Restored Comment Credibility & Scam Awareness |
| **IIO-4** | Rating-Reality Gap (`Rating-Reality Contradiction & Concealed Product Defect`) | `INT-4` Critical Review Filtering & Warranty / Replacement Claim | `OUT-4` Defect Accountability & Reduced Post-Purchase Loss |
| **IIO-5** | Pre-Purchase Doubt (`Pre-Purchase Legitimacy Doubt & Comparative Scam Risk`) | `INT-5` Peer Community Q&A & Side-by-Side Spec Verification | `OUT-5` High-Confidence Purchase Decision & Scam Prevention |

---

## 2. End-to-End Pipeline Architecture

```mermaid
flowchart TD
    S1["01_youtube_crawler.py<br/>Official YouTube Data API v3<br/>30,500 raw comments · 71 videos · 61 channels · 6 verticals"]
    S2["02_data_cleaning_and_iio_extraction.py<br/>English + Roman-Urdu IIO rulebook · Disjoint-span & WC ≥ 6 guards<br/>68 Organic 3-of-3 (Sheet 2) · 720 Strict 2-of-3 (Sheet 3)<br/>Nominal Krippendorff's α (Issue / Intervention / Outcome)"]
    S3["03_ml_stratified_group_cv_and_shap.py<br/>StratifiedGroupKFold by Video_ID (0 video overlap)<br/>Random Forest · XGBoost · CatBoost (native cat_features)<br/>Exact TreeSHAP Beeswarm + Waterfall<br/>Imputes ONLY 1 missing cell → Sheet 4 (720) & Sheet 5 (788)"]
    S4["04_statistical_mediation_and_diagnostics.py<br/>Chi-Square & Cramér's V · MNLogit + VIF + Hausman-McFadden IIA<br/>Counterfactual g-computation mediation (1,000 bootstrap resamples)<br/>3-way Poisson log-linear & Haberman residuals (Bonferroni & BH-FDR)"]
    S5["05_generate_visualizations.py<br/>34 standalone single-panel 300-DPI Times New Roman figures<br/>(ROC, Confusion Matrices, SHAP Beeswarm/Waterfall, Sankey, Heatmaps, CIs)"]
    S6["06_build_excel_and_manuscript.py<br/>13-sheet Excel workbook (32,796 clickable Video_URL hyperlinks)<br/>Möller-style Portrait .docx (EndNote CWYW XML) + 14-ref .ris"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6
```

### Methodological Guardrails Built Into Code
- **Zero Target Leakage:** Automated assertions in `03_ml_stratified_group_cv_and_shap.py` block all target labels, extracted evidence spans, `Record_Origin`, `Missing_Dimension`, and prior prediction columns from feature matrices `X`. TF-IDF, Truncated SVD, Chi-Square feature selection, and categorical encoders fit strictly inside training folds.
- **Zero Video Leakage:** All held-out test splits (`20%`) and 5-fold cross-validation splits use `StratifiedGroupKFold` grouped strictly by `Video_ID` (`Video_Overlap = 0`), preventing thread-specific memorization.
- **Strict Single-Cell Imputation:** Sheet 3 retains only comments with exactly 2 observed IIO dimensions (`358` missing Outcome, `300` missing Intervention, `62` missing Issue). Sheet 4 imputes only that single blank cell while preserving both observed spans verbatim.
- **Transparent Uncertainty & Non-Causal Framing:** Every Sheet 4 prediction carries calibrated probability confidence tiers (`155/720` or `21.53%` flagged **Low** confidence `< 0.40`). All mediation estimates represent **non-causal narrated associations** in cross-sectional comments, not causal proof.

---

## 3. Verified Results Summary

### 3.1 Corpus Partitioning & Assignment 3 Reconciliation

| Corpus Partition / Audit Stage | Comments | % of Raw | Notes |
| :--- | :---: | :---: | :--- |
| **Sheet 1 — Raw YouTube API v3 Corpus** | **30,500** | **100.00%** | 71 videos, 61 channels, 6 verticals (Electronics 9,077; Fashion 8,168; Digital Services 6,886; Home & Kitchen 3,973; General E-Commerce 1,374; Beauty & Care 1,022) |
| **Sheet 2 — Organic Complete (3-of-3)** | **68** | 0.22% | All 3 IIO dimensions organically explicit; locked 68/68 to Assignment 3 |
| **Sheet 3 — Strict 2-of-3 (1 Missing Dim)** | **720** | 2.36% | Missing Outcome: `358` · Missing Intervention: `300` · Missing Issue: `62` |
| **Sheet 4 — Predicted Complete** | **720** | — | Imputes 1 missing cell/row; Confidence tiers: High (`≥ 0.60`): `309` (`42.92%`), Medium (`0.40–0.60`): `256` (`35.56%`), **Low (`< 0.40`): `155` (`21.53%`)** |
| **Sheet 5 — Combined Complete Corpus** | **788** | **2.58%** | `68` Organic (`8.63%`) + `720` Predicted (`91.37%`) across 61 videos & 52 channels |
| *A3 Reconciliation (`2,130` partial pool)* | *1,227 + 55 + 848* | *6.98%* | `1,227` Issue-only (2 dims missing) excluded + `55` borderline 1-cue excluded + `848` 2-of-3 candidates (`468` I+O, `380` I+V) |
| *Excluded — 2-of-3 Quality Guards* | *199* | *0.65%* | Overlapping/double-counted spans, `WC < 6` slogans, or non-commerce pleas |
| *Excluded — Non-IIO, Duplicates & Noise* | *28,231* | *92.56%* | Exact sum check: `68 + 720 + 1,227 + 55 + 199 + 28,231 = 30,500` |

### 3.2 Structural Coding Reliability (Nominal Krippendorff's α)

Evaluated transparently on observed labels (`S2 + S3`, Protocol A rule-span + full-reading coding vs. Protocol B video-grouped out-of-fold linear text audit; `0` fabricated human Coder-2 entries):

| Dimension | Observed Units (`n`) | Unique Videos | % Agreement | Nominal Krippendorff's α | Benchmark (`≥ 0.667`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Issue** | 726 | 61 | 60.88% | **0.3925** | Below threshold (documented) |
| **Intervention** | 488 | 58 | 62.30% | **0.4830** | Below threshold (documented) |
| **Outcome** | 430 | 54 | 64.42% | **0.4637** | Below threshold (documented) |

### 3.3 Video-Grouped Supervised ML Benchmark (Zero-Imputation Observed Labels)

Evaluated on 100% observed labels (`S2 + S3`) using a 20% video-grouped held-out test set and 5-fold `StratifiedGroupKFold` CV (`Video_ID` overlap = `0`):

| Target (`Train / Test Videos`) | Model | 5-Fold CV Macro-F1 (Mean ± SD) | Test Accuracy | **Test Macro-F1** | Test OvR Macro AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`IIO_Issue`** (`n = 726`; `48 / 13`) | **Random Forest** *(Winner)* | `0.4791 ± 0.0544` | 59.44% | **`0.5446`** | `0.8061` |
| | XGBoost | `0.5062 ± 0.0520` | 49.65% | `0.4127` | `0.7648` |
| | CatBoost (`cat_features`) | `0.5226 ± 0.0615` | 53.85% | `0.4789` | `0.8059` |
| **`IIO_Intervention`** (`n = 488`; `44 / 14`) | Random Forest | `0.5238 ± 0.0760` | 71.13% | `0.7375` | `0.9325` |
| | XGBoost | `0.5103 ± 0.0361` | 65.98% | `0.6921` | `0.9044` |
| | **CatBoost (`cat_features`)** *(Winner)* | `0.5708 ± 0.0413` | 71.13% | **`0.7424`** | **`0.9364`** |
| **`IIO_Outcome`** (`n = 430`; `44 / 10`) | Random Forest | `0.5271 ± 0.1436` | 68.24% | `0.5318` | `0.8390` |
| | **XGBoost** *(Winner)* | `0.5103 ± 0.0857` | 69.41% | **`0.5578`** | `0.8069` |
| | CatBoost (`cat_features`) | `0.4938 ± 0.0888` | 71.76% | `0.5550` | `0.8913` |

### 3.4 Statistical Associations, Mediation & Diagnostics (`N = 788` Combined)

| Analysis Block | Key Verified Statistics | Interpretive Note |
| :--- | :--- | :--- |
| **Chi-Square & Cramér's V** | `V = 0.2116` (Int × Out) · `0.2150` (Iss × Out) · `0.2160` (Iss × Int) · `0.2802` (Cat × Int) · **`0.3081`** (Cat × Iss); all `p < .001` | Medium-to-large omnibus associations across IIO dimensions and product verticals |
| **MNLogit Fit (McFadden R²)** | Path *a* (`Issue → Int`): **`0.1458`** · Path *c* (`Issue → Out`): **`0.2010`** · Paths *b & c'* (`Issue + Int → Out`): **`0.2314`** (all LLR `p < .001`) | Adding `Intervention` reduces AIC (`1680.00 → 1650.97`) and improves fit |
| **Collinearity & IIA Diagnostics** | **Max `VIF = 2.461`** (`Cat_Reg_Digital_Services`; all `< 5`); Hausman–McFadden IIA **not rejected** across all tested omissions (`p ≥ 0.9916` / `H < 0`) | No multicollinearity violation; IIA assumption holds |
| **Counterfactual g-Computation Mediation** *(1,000 stratified bootstrap resamples; 1,000/1,000 converged)* | **`4 / 15` indirect paths (`ACME`) exclude zero** at 95% CI: `IIO-1/3 → OUT-5` (`+0.0440`), `IIO-5 → OUT-5` (`+0.0443`), `IIO-5 → OUT-2` (`-0.0191`), `IIO-5 → OUT-4` (`-0.0321`) *(vs. `IIO-4` ref)* | **Non-causal narrated associations** in cross-sectional YouTube comments, not causal proof |
| **3-Way Poisson Log-Linear & Haberman Residuals** *(125 cells)* | M2 All Two-Way **`G²(64) = 67.666`** (`p = 0.3532`; `ΔG²(48) = 380.582`, `p < .001` vs. M1); **`7` over-represented & `4` under-represented** cells survive Bonferroni (`|z| > 3.5401`); `13` over / `8` under under BH-FDR (`q < .05`) | Two-way associations account for joint structure; strongest positive cell: `IIO-2 × INT-2 × OUT-2` (`Obs = 78`, `z = +13.765`) |
| **Deliverables Built (`06`)** | 13-sheet formatted workbook with **`32,796` clickable `Video_URL` hyperlinks** (`30,500 + 68 + 720 + 720 + 788`) + 34 standalone 300-DPI figures + Möller-style Portrait `.docx` | Word/Excel deliverables and raw comment exports are excluded from git for privacy & originality |

---

## 4. How to Reproduce Locally

### Prerequisites
- Python **3.11+**
- A Google Cloud **YouTube Data API v3** key (required only if re-crawling raw comments with Script `01`)

### Step 1: Environment Setup

```powershell
git clone https://github.com/sayedmoosanaqvi/ecommerce-review-intelligence.git
cd ecommerce-review-intelligence

python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r final_pipeline/requirements.txt
```

*(To run both `final_pipeline/` and the Phase-1 PyTorch/FastAPI scripts in `src/`, install the combined root file with `pip install -r requirements.txt`.)*

### Step 2: Configure API Key via Environment Variable (Never Commit `.env`)

Create a local `.env` file (already gitignored) or export `YOUTUBE_API_KEY` in your shell:

```powershell
$env:YOUTUBE_API_KEY = "YOUR_YOUTUBE_DATA_API_V3_KEY"
```

### Step 3: Run Pipeline Scripts in Exact Order (`01` → `06`)

> **Path Note:** Scripts `02`–`06` read the locally collected raw CSV (`data/raw/youtube_ecommerce_comments_raw.csv`) and write intermediate tables, charts, and final outputs to configurable `Path` constants defined at the top of each script (`RAW_CSV`, `INTERM_DIR`, `CHART_DIR`, `WORK_DIR`). Update those directory constants to match your local workspace before executing on a new machine.

```powershell
cd final_pipeline

# 1. Collect public YouTube comments via YouTube Data API v3 (optional if raw CSV exists)
python 01_youtube_crawler.py

# 2. Clean corpus, apply English + Roman-Urdu IIO rulebook, partition Sheets 1-3 & Krippendorff's alpha
python 02_data_cleaning_and_iio_extraction.py

# 3. Video-grouped 5-fold StratifiedGroupKFold CV, RF/XGB/CatBoost benchmark, TreeSHAP & Sheet 4/5 imputation
python 03_ml_stratified_group_cv_and_shap.py

# 4. Chi-square, Cramér's V, MNLogit, VIF, IIA, 1,000-bootstrap counterfactual mediation & 3-way Haberman residuals
python 04_statistical_mediation_and_diagnostics.py

# 5. Render all 34 standalone 300-DPI Times New Roman figures
python 05_generate_visualizations.py

# 6. Build 13-sheet Excel workbook (32,796 clickable Video_URLs), RIS library, and Portrait .docx manuscript
python 06_build_excel_and_manuscript.py
```

---

## 5. Repository Structure

```text
ecommerce-review-intelligence/
├── final_pipeline/                                   # Finalized Group-7 IIO Pipeline (Scripts 01–06)
│   ├── 01_youtube_crawler.py                         # Official YouTube Data API v3 collector (600/video cap)
│   ├── 02_data_cleaning_and_iio_extraction.py        # Cleaning, IIO rulebook, Sheets 1–3 partition & Krippendorff's α
│   ├── 03_ml_stratified_group_cv_and_shap.py         # Video-grouped RF/XGB/CatBoost CV, TreeSHAP & single-cell imputation
│   ├── 04_statistical_mediation_and_diagnostics.py   # Chi-square, Cramér's V, MNLogit, VIF/IIA, bootstrap mediation, Haberman residuals
│   ├── 05_generate_visualizations.py                 # 34 standalone 300-DPI Times New Roman publication figures
│   ├── 06_build_excel_and_manuscript.py              # 13-sheet Excel workbook + Möller-style Portrait .docx + EndNote CWYW XML
│   ├── requirements.txt                              # Exact dependencies for the finalized IIO pipeline
│   └── README_EXECUTION.md                           # Step-by-step execution notes for Scripts 01–06
├── src/                                              # Phase-1 Cross-Platform Amazon/YouTube ML & FastAPI benchmark
│   ├── 01_youtube_crawler.py                         # Phase-1 YouTube collector
│   ├── 02_amazon_streamer.py                         # Streaming loader for Amazon Reviews 2023
│   ├── 03_data_audit_and_splits.py                   # Target-leakage audit & product-grouped splits
│   ├── 04_train_classical_ml.py                      # 10-model Scikit-Learn grid & 5-fold GroupKFold CV
│   ├── 06_cross_platform_analysis.py                 # Offline CPU domain-shift & entropy benchmark
│   ├── 07_live_fyp_demo.py                           # Zero-API FastAPI microservice & attention heatmap UI
│   └── make_colab_notebook.py                        # Colab notebook generator for BiLSTM & XLM-RoBERTa
├── notebooks/
│   └── 05_tier2_tier3_pytorch_gpu.ipynb              # Phase-1 GPU training notebook (BiLSTM + XLM-RoBERTa-base)
├── reports/                                          # Phase-1 benchmark CSVs, confusion matrices & domain-shift plots
├── data/annotated/
│   └── Human_Annotation_Workbook_800.xlsx            # Phase-1 annotation template (audited read-only in Script 02)
├── .gitignore                                        # Excludes .env, API keys, raw CSV dumps, .docx/.xlsx deliverables & caches
├── requirements.txt                                  # Combined environment dependencies
└── README.md
```

---

## 6. Preserved Phase-1 Benchmark Highlights (`src/` & `reports/`)

The repository preserves the earlier zero-API cross-platform benchmark comparing structured Amazon storefront reviews (`29,934` cleaned, de-leaked across `24,753` `parent_asin`s) against unstructured YouTube comments (`28,354` cleaned):
- **Leakage Ablation (`TF-IDF + LR`):** Removing `2,034` auto-generated star titles corrected test Macro-F1 from `0.7083` to an honest `0.6948`.
- **Three-Tier Held-Out Test (`n = 4,522`):** Classical `TF-IDF + LR` (`0.6948` Macro-F1) → Scratch PyTorch **BiLSTM + Masked Attention** (`0.7013` Macro-F1) → Fine-tuned **`XLM-RoBERTa-base`** (`0.7482` Macro-F1; `Mixed_Neutral` F1 improved from `0.4693` to `0.5301`).
- **Offline FastAPI Microservice (`src/07_live_fyp_demo.py`):** Serves Tier-1 + Tier-2 predictions, token-level attention heatmaps, and rating-vs.-text contradiction alerts locally on CPU at sub-2 ms batch latency.

---

## 7. Clarivate SSCI / SCIE Literature Grounding (14 References, 2023–2025)

The analytical framework, YouTube comment sampling cap (`600`/video), fake-review cue taxonomy, and reporting structure draw on **14 verified Clarivate-indexed peer-reviewed articles** (13 SSCI, 1 SCIE) encoded in `final_pipeline/06_build_excel_and_manuscript.py`:

| # | Citation | Journal | DOI |
|---:|---|---|---|
| 1 | Borghi & Ratcharak (2025) | *Psychology & Marketing*, 42(7), 1932–1945 | https://doi.org/10.1002/mar.22212 |
| 2 | Filieri, Acikgoz, & Du (2023) | *Journal of Business Research*, 160, 113774 | https://doi.org/10.1016/j.jbusres.2023.113774 |
| 3 | Hajek, Hikkerova, & Sahut (2023) | *Journal of Business Research*, 167, 114143 | https://doi.org/10.1016/j.jbusres.2023.114143 |
| 4 | Harrison-Walker & Jiang (2023) | *Journal of Business Research*, 160, 113780 | https://doi.org/10.1016/j.jbusres.2023.113780 |
| 5 | Le, Lai, Nguyen, & Le (2025) | *SAGE Open*, 15(3), 21582440251381530 | https://doi.org/10.1177/21582440251381530 |
| 6 | Li, Zhang, Pedersen, Liu, & Zhang (2023) | *Journal of Business Research*, 162, 113895 | https://doi.org/10.1016/j.jbusres.2023.113895 |
| 7 | Luo, Luo, Nan, & Li (2023) | *Decision Support Systems*, 175, 114045 *(SCIE)* | https://doi.org/10.1016/j.dss.2023.114045 |
| 8 | Möller, Vermeer, & Baumgartner (2024) | *Social Science Computer Review*, 42(1), 162–185 | https://doi.org/10.1177/08944393231173895 |
| 9 | Nugroho & Wang (2024) | *Information Technology & People*, 37(4), 1560–1586 | https://doi.org/10.1108/ITP-11-2021-0838 |
| 10 | Park, Kim, & Mariani (2025) | *Journal of Business Research*, 201, 115734 | https://doi.org/10.1016/j.jbusres.2025.115734 |
| 11 | Román, Riquelme, & Iacobucci (2023) | *Journal of Business Research*, 156, 113466 | https://doi.org/10.1016/j.jbusres.2022.113466 |
| 12 | Román, Riquelme, & Iacobucci (2024) | *Journal of Retailing and Consumer Services*, 80, 103907 | https://doi.org/10.1016/j.jretconser.2024.103907 |
| 13 | Rynarzewska & Pelletier (2025) | *Public Relations Review*, 51(3), 102584 | https://doi.org/10.1016/j.pubrev.2025.102584 |
| 14 | Zhao, Tang, Zhang, & Lyu (2025) | *Journal of Retailing and Consumer Services*, 87, 104400 | https://doi.org/10.1016/j.jretconser.2025.104400 |

---

## 8. Privacy, Compliance & Data Governance

- **API Compliance:** All comments were collected exclusively through the official Google YouTube Data API v3 (`googleapiclient`). No scraping or private user data extraction was performed.
- **Public Repository Exclusions:** Raw user comment dumps (`data/raw/`), generated submission files (`Manuscript.docx`, `Complete Research Dataset.xlsx`), student contact documents, and local `.env` secrets are intentionally excluded via `.gitignore`.
