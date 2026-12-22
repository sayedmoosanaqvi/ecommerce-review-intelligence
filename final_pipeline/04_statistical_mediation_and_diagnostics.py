# -*- coding: utf-8 -*-
"""
04_statistical_mediation_and_diagnostics.py
===========================================
Section 3: Complete Statistical Analysis, Categorical Mediation, Diagnostics,
Three-Way Haberman Adjusted Standardized Residuals (BH-FDR & Bonferroni),
1,000-Iteration Stratified Bootstrap CIs, and Sensitivity Analyses.

Primary Corpus  : Sheet 5 (Combined Complete Dataset, N = 788)
Sensitivity Comp: Sheet 2 (Organic Complete Comments, n = 68)

Strict Non-Causal Interpretive Guard:
  Mediation decompositions quantify theoretically framed, narrated pathways
  in cross-sectional YouTube viewer comments — NOT proof of causal effects.

Student : Syed Moosa Raza (CIIT/SP23-BCS-136/SWL)
Course  : Marketing Research — Final Project
Advisor : Mr. Waqas | COMSATS University Islamabad, Sahiwal Campus
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import MNLogit
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

RANDOM_STATE = 42
N_BOOT = 1000
INTERM_DIR = Path(r"D:\Research\FINAL_WORKING_AND_AUDIT_SP23-BCS-136\intermediate")
INTERM_DIR.mkdir(parents=True, exist_ok=True)


def cramers_v(chi2_val: float, n: int, r: int, c: int) -> float:
    k = min(r - 1, c - 1)
    return float(np.sqrt(chi2_val / (n * k))) if (n > 0 and k > 0) else np.nan


def interpret_v(v: float, df_min: int) -> str:
    if pd.isna(v):
        return "not estimable"
    t = {1: (0.10, 0.30, 0.50), 2: (0.07, 0.21, 0.35), 3: (0.06, 0.17, 0.29)}.get(
        df_min, (0.05, 0.15, 0.25)
    )
    if v < t[0]:
        return "negligible"
    if v < t[1]:
        return "small"
    if v < t[2]:
        return "medium"
    return "large"


def pool_sparse_predictors(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Pool ultra-sparse predictor levels ONLY for MNLogit stability (avoiding
    quasi-complete separation). Keeps full 5x5x5 labels intact everywhere else.
    """
    out = df.copy()
    notes = []
    # Check IIO_Issue_Short counts
    vc_iss = out["IIO_Issue_Short"].value_counts()
    if vc_iss.get("IIO-3 Bot Astroturfing", 0) < 10:
        out["Issue_Reg"] = out["IIO_Issue_Short"].replace({
            "IIO-1 Paid Sponsorship Bias": "IIO-1/3 Platform Manipulation",
            "IIO-3 Bot Astroturfing": "IIO-1/3 Platform Manipulation",
        })
        notes.append("Pooled rare IIO-3 Bot Astroturfing (n<10) into IIO-1/3 Platform Manipulation for MNLogit.")
    else:
        out["Issue_Reg"] = out["IIO_Issue_Short"]

    # Check Category counts
    vc_cat = out["Category"].value_counts()
    if vc_cat.get("General_Ecommerce", 0) < 15 or vc_cat.get("Beauty_Care", 0) < 15:
        out["Cat_Reg"] = out["Category"].replace({
            "General_Ecommerce": "Beauty_and_General_Retail",
            "Beauty_Care": "Beauty_and_General_Retail",
        })
        notes.append("Pooled sparse General_Ecommerce/Beauty_Care into Beauty_and_General_Retail for MNLogit.")
    else:
        out["Cat_Reg"] = out["Category"]

    # Standardize Word_Count
    wc = pd.to_numeric(out["Word_Count"], errors="coerce").fillna(0.0)
    out["Word_Count_z"] = (wc - wc.mean()) / (wc.std(ddof=1) + 1e-12)
    return out, notes


def build_design_matrix(df: pd.DataFrame, cat_cols: list[str], num_cols: list[str],
                        refs: dict[str, str] | None = None,
                        col_template: list[str] | None = None) -> tuple[pd.DataFrame, dict[str, str]]:
    refs_used = {}
    blocks = []
    for c in cat_cols:
        s = df[c].astype(str)
        ref = (refs or {}).get(c)
        if ref is None or (col_template is None and ref not in s.values):
            ref = s.value_counts().idxmax()
        refs_used[c] = ref
        dm = pd.get_dummies(s, prefix=c, drop_first=False).astype(float)
        drop_col = f"{c}_{ref}"
        if drop_col in dm.columns:
            dm = dm.drop(columns=[drop_col])
        blocks.append(dm)
    for c in num_cols:
        blocks.append(pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(float).rename(c))

    X = pd.concat(blocks, axis=1) if blocks else pd.DataFrame(index=df.index)
    if col_template is not None:
        base_cols = [c for c in col_template if c != "const"]
        for c in base_cols:
            if c not in X.columns:
                X[c] = 0.0
        X = X[base_cols]
    X = sm.add_constant(X, has_constant="add")
    if col_template is not None:
        X = X[col_template]
    return X, refs_used


def fit_mnlogit_safe(y_codes: np.ndarray, X: pd.DataFrame, start_params=None):
    """Fit MNLogit cleanly using Newton then BFGS with finite-SE verification."""
    mdl = MNLogit(y_codes, X.values)
    for meth, kw in [
        ("newton", dict(method="newton", maxiter=150, disp=0)),
        ("bfgs", dict(method="bfgs", maxiter=600, disp=0)),
        ("lbfgs", dict(method="lbfgs", maxiter=600, disp=0)),
    ]:
        try:
            sp = start_params if (start_params is not None and meth != "newton") else None
            res = mdl.fit(start_params=sp, **kw)
            p = np.asarray(res.params)
            bse = np.asarray(res.bse)
            if np.all(np.isfinite(p)) and np.all(np.isfinite(bse)) and float(np.max(bse)) < 200.0:
                return res, meth
        except Exception:
            continue
    # Final fallback: weak L2-like BFGS start from zeros with higher iterations
    try:
        res = mdl.fit(method="bfgs", maxiter=1000, gtol=1e-4, disp=0)
        if np.all(np.isfinite(np.asarray(res.params))):
            return res, "bfgs_tol"
    except Exception:
        pass
    return None, "failed"


def fit_diagnostics(name: str, target_label: str, res, X: pd.DataFrame, order: list[str], meth: str) -> dict:
    n = len(X)
    llf = float(res.llf)
    lln = float(res.llnull)
    k_params = int(np.asarray(res.params).size)
    k_pred = X.shape[1] - 1
    df_llr = int(k_pred * (len(order) - 1))
    llr = float(2.0 * (llf - lln))
    llr_p = float(1.0 - stats.chi2.cdf(llr, df_llr)) if df_llr > 0 else np.nan
    mcf = float(1.0 - llf / lln)
    cox_snell = float(1.0 - np.exp((2.0 / n) * (lln - llf)))
    nagelkerke = float(cox_snell / (1.0 - np.exp((2.0 / n) * lln)))
    aic = float(2.0 * k_params - 2.0 * llf)
    bic = float(k_params * np.log(n) - 2.0 * llf)
    return {
        "Model": name,
        "Target": target_label,
        "Estimation_Method": meth,
        "N": n,
        "K_Categories": len(order),
        "Reference_Outcome": order[0],
        "Predictors_Per_Eq": k_pred,
        "Total_Parameters": k_params,
        "Log_Likelihood": round(llf, 3),
        "Null_Log_Likelihood": round(lln, 3),
        "LLR_Chi_Square": round(llr, 3),
        "LLR_df": df_llr,
        "LLR_p_value": "< .001" if llr_p < 0.001 else round(llr_p, 5),
        "McFadden_Pseudo_R2": round(mcf, 4),
        "Cox_Snell_R2": round(cox_snell, 4),
        "Nagelkerke_R2": round(nagelkerke, 4),
        "AIC": round(aic, 2),
        "BIC": round(bic, 2),
    }


def extract_rrr_table(name: str, res, X: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    P = np.asarray(res.params)
    SE = np.asarray(res.bse)
    if P.ndim == 1:
        P, SE = P.reshape(-1, 1), SE.reshape(-1, 1)
    rows = []
    for j in range(P.shape[1]):
        comp = order[j + 1]
        for i, col in enumerate(X.columns):
            b, se = float(P[i, j]), float(SE[i, j])
            z = b / se if (np.isfinite(se) and se > 0) else np.nan
            pv = 2.0 * (1.0 - stats.norm.cdf(abs(z))) if np.isfinite(z) else np.nan
            lo, hi = b - 1.96 * se, b + 1.96 * se
            rows.append({
                "Model": name,
                "Comparison": f"{comp} vs {order[0]} (ref)",
                "Predictor": col,
                "Beta": round(b, 4),
                "SE": round(se, 4),
                "z": round(z, 3) if np.isfinite(z) else np.nan,
                "p_value": round(pv, 5) if np.isfinite(pv) else np.nan,
                "Sig": ("***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else "ns") if np.isfinite(pv) else "na",
                "RRR": round(float(np.exp(np.clip(b, -20, 20))), 4),
                "RRR_CI95_Low": round(float(np.exp(np.clip(lo, -20, 20))), 4),
                "RRR_CI95_High": round(float(np.exp(np.clip(hi, -20, 20))), 4),
            })
    return pd.DataFrame(rows)


def compute_vif_table(model_name: str, X: pd.DataFrame) -> pd.DataFrame:
    arr = X.values.astype(float)
    rows = []
    for i, col in enumerate(X.columns):
        if col == "const":
            continue
        try:
            v = float(variance_inflation_factor(arr, i))
        except Exception:
            v = np.nan
        rows.append({
            "Model": model_name,
            "Predictor": col,
            "VIF": round(v, 3) if np.isfinite(v) else np.nan,
            "Tolerance": round(1.0 / v, 3) if (np.isfinite(v) and v > 0) else np.nan,
            "Multicollinearity_Check": "OK (VIF < 5)" if (np.isfinite(v) and v < 5.0)
            else ("MODERATE (5-10)" if (np.isfinite(v) and v < 10.0) else "HIGH / CHECK"),
        })
    return pd.DataFrame(rows)


def hausman_mcfadden_iia(model_name: str, df: pd.DataFrame, y_col: str,
                         res_full, X_full: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    """
    Hausman-McFadden IIA Test: omits each non-reference alternative
    one at a time, re-estimates MNLogit on the restricted choice set, and
    computes H = (b_R - b_F)' (V_R - V_F)^-1 (b_R - b_F).
    """
    P_full = np.asarray(res_full.params)   # shape: (p, J-1)
    bse_full = np.asarray(res_full.bse)
    cov_full = np.asarray(res_full.cov_params())  # shape: ((J-1)*p, (J-1)*p)
    p_dim = X_full.shape[1]
    ref_cat = order[0]
    rows = []

    # Programmatically verify statsmodels flattening order (F=equation-major vs C=predictor-major)
    diag_se = np.sqrt(np.clip(np.diag(cov_full), 0.0, None))
    err_F = float(np.max(np.abs(diag_se - bse_full.ravel(order="F"))))
    err_C = float(np.max(np.abs(diag_se - bse_full.ravel(order="C"))))
    is_F = err_F <= err_C

    for omit_j in range(1, len(order)):
        omitted = order[omit_j]
        keep_mask = (df[y_col].astype(str) != omitted).values
        sub_df = df.loc[keep_mask]
        sub_X = X_full.loc[keep_mask]
        rem_order = [c for c in order if c != omitted]
        y_sub = sub_df[y_col].astype(str).map({c: i for i, c in enumerate(rem_order)}).values

        res_r, _ = fit_mnlogit_safe(y_sub, sub_X)
        if res_r is None:
            rows.append({
                "Model": model_name, "Omitted_Category": omitted, "Reference": ref_cat,
                "Restricted_N": int(keep_mask.sum()), "H_Statistic": np.nan, "df": np.nan,
                "p_value": np.nan, "IIA_Verdict": "Restricted model failed to converge",
            })
            continue

        # Align parameter blocks matching kept non-reference equations (1..J-1 except omit_j)
        keep_eq_idx = [j - 1 for j in range(1, len(order)) if j != omit_j]
        J_m1 = len(order) - 1
        if is_F:
            b_full_vec = np.concatenate([P_full[:, eq] for eq in keep_eq_idx])
            idx_cov = np.concatenate([np.arange(eq * p_dim, (eq + 1) * p_dim) for eq in keep_eq_idx])
        else:
            b_full_vec = P_full[:, keep_eq_idx].ravel(order="C")
            idx_cov = np.array([r * J_m1 + eq for r in range(p_dim) for eq in keep_eq_idx], dtype=int)
        V_full_sub = cov_full[np.ix_(idx_cov, idx_cov)]

        P_r = np.asarray(res_r.params)
        if P_r.ndim == 1:
            P_r = P_r.reshape(-1, 1)
        bse_r = np.asarray(res_r.bse)
        if bse_r.ndim == 1:
            bse_r = bse_r.reshape(-1, 1)
        V_r = np.asarray(res_r.cov_params())
        diag_r = np.sqrt(np.clip(np.diag(V_r), 0.0, None))
        is_r_F = float(np.max(np.abs(diag_r - bse_r.ravel(order="F")))) <= float(np.max(np.abs(diag_r - bse_r.ravel(order="C"))))
        if is_r_F:
            b_r_vec = np.concatenate([P_r[:, i] for i in range(P_r.shape[1])])
            if not is_F:
                perm = np.array([r * P_r.shape[1] + eq for r in range(p_dim) for eq in range(P_r.shape[1])], dtype=int)
                b_full_vec = P_full[:, keep_eq_idx].ravel(order="F")
                idx_cov = np.array([eq * p_dim + r for eq in keep_eq_idx for r in range(p_dim)], dtype=int)
                V_full_sub = cov_full[np.ix_(idx_cov, idx_cov)]
                _ = perm
        else:
            b_r_vec = P_r.ravel(order="C")
            if is_F:
                b_full_vec = P_full[:, keep_eq_idx].ravel(order="C")
                idx_cov = np.array([eq * p_dim + r for r in range(p_dim) for eq in keep_eq_idx], dtype=int)
                V_full_sub = cov_full[np.ix_(idx_cov, idx_cov)]

        diff_b = b_r_vec - b_full_vec
        diff_V = V_r - V_full_sub
        dof = len(diff_b)
        try:
            H = float(diff_b.T @ np.linalg.pinv(diff_V, rcond=1e-10) @ diff_b)
        except Exception:
            H = np.nan

        if np.isnan(H):
            pv = np.nan
            verdict = "Indeterminate (singular covariance difference)"
        elif H < 0:
            pv = 1.0
            verdict = "IIA NOT rejected (H < 0; asymptotic boundary case)"
        else:
            pv = float(1.0 - stats.chi2.cdf(H, dof))
            verdict = "IIA NOT rejected (p >= .05)" if pv >= 0.05 else "IIA assumption violated (p < .05)"

        rows.append({
            "Model": model_name,
            "Omitted_Category": omitted,
            "Reference": ref_cat,
            "Restricted_N": int(keep_mask.sum()),
            "H_Statistic": round(H, 3) if np.isfinite(H) else np.nan,
            "df": int(dof),
            "p_value": round(pv, 4) if np.isfinite(pv) else np.nan,
            "IIA_Verdict": verdict,
        })
    return pd.DataFrame(rows)


def compute_gcomp_mediation(df: pd.DataFrame, res_a, cols_a: list[str], order_m: list[str],
                            res_b, cols_b: list[str], order_y: list[str],
                            refs_a: dict[str, str], refs_b: dict[str, str],
                            x_levels: list[str], x_ref: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Counterfactual g-computation discrete-change mediation decomposition
    (Imai et al. / KHB analogue for multiclass MNLogit):
      For each non-reference Issue level x vs. x_ref:
        - P_a(M=m | X=x, Z) from Path a model
        - P_b(Y=y | X=x, M=m, Z) from Path b+c' model
        - Total Effect (TE)    = E[P(Y=y|x, M(x))]     - E[P(Y=y|x_ref, M(x_ref))]
        - Direct Effect (ADE)  = E[P(Y=y|x, M(x_ref))] - E[P(Y=y|x_ref, M(x_ref))]
        - Indirect Effect(ACME)= E[P(Y=y|x, M(x))]     - E[P(Y=y|x, M(x_ref))]
      Identity holds EXACTLY: ADE + ACME == TE!
    """
    n = len(df)

    def pred_probs_a(x_val: str) -> np.ndarray:
        tmp = df.copy()
        tmp["Issue_Reg"] = x_val
        Xa, _ = build_design_matrix(tmp, ["Issue_Reg", "Cat_Reg"], ["Word_Count_z", "Has_Roman_Urdu"],
                                    refs=refs_a, col_template=cols_a)
        for col in cols_a:
            if col.startswith("Issue_Reg_"):
                Xa[col] = 1.0 if col[len("Issue_Reg_"):] == x_val else 0.0
        return np.asarray(res_a.predict(Xa.values), dtype=float)  # (N, M)

    def pred_probs_b(x_val: str, m_val: str) -> np.ndarray:
        tmp = df.copy()
        tmp["Issue_Reg"] = x_val
        tmp["IIO_Intervention_Short"] = m_val
        Xb, _ = build_design_matrix(
            tmp, ["Issue_Reg", "IIO_Intervention_Short", "Cat_Reg"],
            ["Word_Count_z", "Has_Roman_Urdu"], refs=refs_b, col_template=cols_b
        )
        for col in cols_b:
            if col.startswith("Issue_Reg_"):
                Xb[col] = 1.0 if col[len("Issue_Reg_"):] == x_val else 0.0
            elif col.startswith("IIO_Intervention_Short_"):
                Xb[col] = 1.0 if col[len("IIO_Intervention_Short_"):] == m_val else 0.0
        return np.asarray(res_b.predict(Xb.values), dtype=float)  # (N, Y)

    Pm_ref = pred_probs_a(x_ref)  # (N, M)
    # E_Z[P(Y|x_ref, M(x_ref))]
    Py_x0_m0 = np.zeros((n, len(order_y)), dtype=float)
    for m_i, m_val in enumerate(order_m):
        Py_x0_m0 += Pm_ref[:, m_i:m_i + 1] * pred_probs_b(x_ref, m_val)
    mean_x0_m0 = Py_x0_m0.mean(axis=0)

    prob_rows = [{
        "Issue_Level": f"{x_ref} (ref)",
        **{f"Prob_{y_lbl}": round(float(mean_x0_m0[k]), 4) for k, y_lbl in enumerate(order_y)},
    }]
    med_rows = []

    for x_val in x_levels:
        if x_val == x_ref:
            continue
        Pm_x = pred_probs_a(x_val)
        Py_x1_m1 = np.zeros((n, len(order_y)), dtype=float)
        Py_x1_m0 = np.zeros((n, len(order_y)), dtype=float)
        for m_i, m_val in enumerate(order_m):
            Py_given_x1_m = pred_probs_b(x_val, m_val)
            Py_x1_m1 += Pm_x[:, m_i:m_i + 1] * Py_given_x1_m
            Py_x1_m0 += Pm_ref[:, m_i:m_i + 1] * Py_given_x1_m

        mean_x1_m1 = Py_x1_m1.mean(axis=0)
        mean_x1_m0 = Py_x1_m0.mean(axis=0)
        prob_rows.append({
            "Issue_Level": x_val,
            **{f"Prob_{y_lbl}": round(float(mean_x1_m1[k]), 4) for k, y_lbl in enumerate(order_y)},
        })

        for k, y_lbl in enumerate(order_y):
            te = float(mean_x1_m1[k] - mean_x0_m0[k])
            ade = float(mean_x1_m0[k] - mean_x0_m0[k])
            acme = float(mean_x1_m1[k] - mean_x1_m0[k])
            assert abs((ade + acme) - te) < 1e-9, "Mediation identity failed!"
            if abs(te) < 0.005:
                med_type = "Negligible total shift"
                prop_med = np.nan
            elif (ade * acme) < 0.0:
                med_type = "Inconsistent (Suppression)"
                prop_med = np.nan
            else:
                med_type = "Consistent (Complementary)"
                prop_med = round(acme / te * 100.0, 2)
            med_rows.append({
                "Contrast_vs_Ref": f"{x_val} vs {x_ref}",
                "Outcome_Category": y_lbl,
                "Total_Effect_TE": round(te, 5),
                "Direct_Effect_ADE": round(ade, 5),
                "Indirect_Effect_ACME": round(acme, 5),
                "Proportion_Mediated_Pct": prop_med,
                "Mediation_Type": med_type,
                "Interpretive_Guard": "Theoretically framed narrated association (non-causal)",
            })

    return pd.DataFrame(med_rows), pd.DataFrame(prob_rows)


def main() -> None:
    T0 = time.time()
    np.random.seed(RANDOM_STATE)
    print("=" * 88)
    print("SCRIPT 04 | STATISTICS, CATEGORICAL MEDIATION, DIAGNOSTICS, 3-WAY RESIDUALS & BOOTSTRAP")
    print("=" * 88)

    s2 = pd.read_csv(INTERM_DIR / "sheet2_organic_complete.csv", encoding="utf-8-sig")
    s5 = pd.read_csv(INTERM_DIR / "sheet5_combined_complete.csv", encoding="utf-8-sig")
    N = len(s5)
    print(f"Loaded Sheet 5 Combined Complete Dataset: N = {N:,} "
          f"(Organic = {int((s5['Record_Origin']=='Organic').sum())}, "
          f"Predicted = {int((s5['Record_Origin']=='Predicted').sum())})")

    ISS = "IIO_Issue_Short"
    INT = "IIO_Intervention_Short"
    OUT = "IIO_Outcome_Short"

    # =======================================================================
    # 1. DESCRIPTIVE STATISTICS & FREQUENCIES
    # =======================================================================
    freq_rows = []
    for col, label in [
        (ISS, "IIO_Issue"), (INT, "IIO_Intervention"), (OUT, "IIO_Outcome"),
        ("Category", "Category"), ("Record_Origin", "Record_Origin"),
        ("Missing_Dimension_Filled", "Missing_Dimension_Filled"),
        ("Has_Roman_Urdu", "Has_Roman_Urdu"),
    ]:
        vc = s5[col].value_counts()
        cum = 0.0
        for k, v in vc.items():
            pct = float(v / N * 100.0)
            cum += pct
            lbl_k = {0: "0 - English / other", 1: "1 - Roman-Urdu present"}.get(k, str(k)) if col == "Has_Roman_Urdu" else str(k)
            freq_rows.append({
                "Variable": label, "Category": lbl_k, "Frequency": int(v),
                "Percent": round(pct, 2), "Cumulative_Percent": round(min(100.0, cum), 2),
            })
    pd.DataFrame(freq_rows).to_csv(INTERM_DIR / "stat_frequencies.csv", index=False, encoding="utf-8-sig")

    desc_rows = []
    for col in ["Word_Count", "Like_Count", "Char_Length", "Exclamation_Count", "Uppercase_Ratio", "Roman_Urdu_Hits"]:
        s = pd.to_numeric(s5[col], errors="coerce").dropna()
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        desc_rows.append({
            "Variable": col, "N": int(s.size), "Mean": round(float(s.mean()), 3),
            "SD": round(float(s.std(ddof=1)), 3), "Median": round(float(s.median()), 3),
            "Q1": round(q1, 3), "Q3": round(q3, 3), "IQR": round(q3 - q1, 3),
            "Min": round(float(s.min()), 3), "Max": round(float(s.max()), 3),
            "Skewness": round(float(stats.skew(s)), 3),
        })
    pd.DataFrame(desc_rows).to_csv(INTERM_DIR / "stat_descriptives.csv", index=False, encoding="utf-8-sig")
    print("\n1. Frequencies & Descriptives computed.")

    # =======================================================================
    # 2. CHI-SQUARE TESTS OF INDEPENDENCE & CRAMER'S V
    # =======================================================================
    PAIRS = [
        ("Issue x Intervention", ISS, INT),
        ("Intervention x Outcome", INT, OUT),
        ("Issue x Outcome", ISS, OUT),
        ("Category x Issue", "Category", ISS),
        ("Category x Intervention", "Category", INT),
        ("Record_Origin x Issue", "Record_Origin", ISS),
        ("Record_Origin x Intervention", "Record_Origin", INT),
        ("Record_Origin x Outcome", "Record_Origin", OUT),
    ]
    chi_rows, pair_resid_rows = [], []
    for nm, a, b in PAIRS:
        ct = pd.crosstab(s5[a], s5[b])
        c2, pv, dof, exp = stats.chi2_contingency(ct)
        n_ct = int(ct.values.sum())
        v = cramers_v(c2, n_ct, *ct.shape)
        rs, cs = ct.values.sum(axis=1, keepdims=True), ct.values.sum(axis=0, keepdims=True)
        adj_res = (ct.values - exp) / np.sqrt(exp * (1.0 - rs / n_ct) * (1.0 - cs / n_ct))
        pct_lt5 = float((exp < 5).mean() * 100.0)
        chi_rows.append({
            "Pair": nm, "N": n_ct, "Rows": ct.shape[0], "Cols": ct.shape[1],
            "Chi_Square": round(float(c2), 3), "df": int(dof),
            "p_value": float(pv),
            "p_formatted": "< .001" if pv < 0.001 else f"= {pv:.4f}",
            "Significant_05": "YES" if pv < 0.05 else "NO",
            "Cramers_V": round(v, 4),
            "Effect_Size": interpret_v(v, min(ct.shape) - 1),
            "Pct_Expected_LT5": round(pct_lt5, 2),
            "Cochran_Check": "Met (<=20%)" if pct_lt5 <= 20.0 else "Sparse (>20%; verify via bootstrap)",
            "Cells_z_gt_1_96": int((np.abs(adj_res) > 1.96).sum()),
            "Cells_z_gt_2_58": int((np.abs(adj_res) > 2.58).sum()),
        })
        for ri, rlab in enumerate(ct.index):
            for ci, clab in enumerate(ct.columns):
                pair_resid_rows.append({
                    "Pair": nm, "Row": rlab, "Col": clab,
                    "Observed": int(ct.iloc[ri, ci]),
                    "Expected": round(float(exp[ri, ci]), 2),
                    "Adj_Std_Residual_z": round(float(adj_res[ri, ci]), 3),
                })
        print(f"  {nm:30s} chi2({dof:2d})={c2:8.2f} p {chi_rows[-1]['p_formatted']:8s} V={v:.4f} ({chi_rows[-1]['Effect_Size']})")

    chi_df = pd.DataFrame(chi_rows)
    chi_df.to_csv(INTERM_DIR / "stat_chisquare_cramersv.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pair_resid_rows).to_csv(INTERM_DIR / "stat_pairwise_residuals.csv", index=False, encoding="utf-8-sig")

    # =======================================================================
    # 3. THREE-WAY CROSS-TAB, SANKEY & HABERMAN ADJUSTED RESIDUALS (FDR/BONF)
    # =======================================================================
    print("\n3. Three-Way Cross-Tabulation, Poisson Log-Linear Hierarchy & Haberman Residuals...")
    iss_vals = sorted(s5[ISS].unique())
    int_vals = sorted(s5[INT].unique())
    out_vals = sorted(s5[OUT].unique())
    cube = s5.groupby([ISS, INT, OUT]).size().reset_index(name="Observed")
    full_idx = pd.MultiIndex.from_product([iss_vals, int_vals, out_vals], names=[ISS, INT, OUT])
    cube = cube.set_index([ISS, INT, OUT]).reindex(full_idx, fill_value=0).reset_index()
    cube.columns = ["IIO_Issue", "IIO_Intervention", "IIO_Outcome", "Observed"]
    cube["Percent_of_Corpus"] = (cube["Observed"] / N * 100.0).round(3)

    # Sankey transition volumes
    sank_12 = s5.groupby([ISS, INT]).size().reset_index(name="Count").rename(columns={ISS: "Source", INT: "Target"})
    sank_12["Stage"] = "Issue -> Intervention"
    sank_23 = s5.groupby([INT, OUT]).size().reset_index(name="Count").rename(columns={INT: "Source", OUT: "Target"})
    sank_23["Stage"] = "Intervention -> Outcome"
    sank_df = pd.concat([sank_12, sank_23], ignore_index=True)
    sank_df["Percent"] = (sank_df["Count"] / N * 100.0).round(2)
    sank_df.to_csv(INTERM_DIR / "stat_sankey_flows.csv", index=False, encoding="utf-8-sig")

    # Build Poisson log-linear design matrices
    cm = cube.rename(columns={"IIO_Issue": "A", "IIO_Intervention": "B", "IIO_Outcome": "C"}).copy()
    cm["Observed"] = cm["Observed"].astype(float)

    def ll_design(frame, terms):
        parts = [pd.Series(1.0, index=frame.index, name="const")]
        for t in terms:
            if len(t) == 1:
                parts.append(pd.get_dummies(frame[t[0]], prefix=t[0], drop_first=True).astype(float))
            else:
                inter = frame[list(t)].astype(str).agg(" x ".join, axis=1)
                parts.append(pd.get_dummies(inter, prefix="".join(t), drop_first=True).astype(float))
        X = pd.concat(parts, axis=1)
        keep = []
        for col in X.columns:
            if np.linalg.matrix_rank(X[keep + [col]].values) == len(keep) + 1:
                keep.append(col)
        return X[keep]

    models_ll = [
        ("M1 Mutual Independence (A, B, C)", [("A",), ("B",), ("C",)]),
        ("M2 All Two-Way (AB, AC, BC)", [("A",), ("B",), ("C",), ("A", "B"), ("A", "C"), ("B", "C")]),
        ("M3 Saturated Three-Way (ABC)", [("A",), ("B",), ("C",), ("A", "B"), ("A", "C"), ("B", "C"), ("A", "B", "C")]),
    ]
    ll_fits, ll_rows = {}, []
    for nm, terms in models_ll:
        X_ll = ll_design(cm, terms)
        r_ll = sm.GLM(cm["Observed"].values, X_ll.values, family=sm.families.Poisson()).fit(maxiter=200)
        ll_fits[nm] = r_ll
        dev = float(r_ll.deviance)
        dfr = int(r_ll.df_resid)
        pv = float(1.0 - stats.chi2.cdf(dev, dfr)) if dfr > 0 else np.nan
        k_p = int(X_ll.shape[1])
        aic = float(r_ll.aic)
        bic = float(k_p * np.log(len(cm)) - 2.0 * float(r_ll.llf))
        ll_rows.append({
            "Model": nm, "Parameters": k_p, "Deviance_G2": round(dev, 3), "df_resid": dfr,
            "p_GoF": "< .001" if (pd.notna(pv) and pv < 0.001) else (round(pv, 5) if pd.notna(pv) else np.nan),
            "AIC": round(aic, 2), "BIC": round(bic, 2), "Log_Likelihood": round(float(r_ll.llf), 3),
        })
        print(f"  {nm:35s} G2({dfr:3d})={dev:8.3f} | AIC={aic:7.2f} | BIC={bic:7.2f}")

    # Delta G2 LR tests
    lr_rows = []
    for m_small, m_full, desc in [
        (models_ll[0][0], models_ll[1][0], "All Two-Way Associations (M2 vs M1)"),
        (models_ll[1][0], models_ll[2][0], "Three-Way Interaction (M3 vs M2)"),
    ]:
        dg2 = float(ll_fits[m_small].deviance - ll_fits[m_full].deviance)
        ddf = int(ll_fits[m_small].df_resid - ll_fits[m_full].df_resid)
        pv = float(1.0 - stats.chi2.cdf(dg2, ddf))
        lr_rows.append({
            "Comparison": desc, "Delta_G2": round(dg2, 3), "Delta_df": ddf,
            "p_value": "< .001" if pv < 0.001 else round(pv, 5),
            "Significant_05": "YES" if pv < 0.05 else "NO",
        })
    pd.DataFrame(ll_rows).to_csv(INTERM_DIR / "stat_loglinear_models.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(lr_rows).to_csv(INTERM_DIR / "stat_loglinear_lr_tests.csv", index=False, encoding="utf-8-sig")

    # Exact Haberman model-based adjusted standardized residuals from M1 Independence model
    m1_res = ll_fits[models_ll[0][0]]
    mu_hat = np.asarray(m1_res.mu, dtype=float)
    obs = cm["Observed"].values.astype(float)
    X_m1 = ll_design(cm, models_ll[0][1]).values
    W = np.diag(mu_hat)
    XtWX_inv = np.linalg.pinv(X_m1.T @ W @ X_m1)
    h_diag = np.clip(np.diag(np.sqrt(W) @ X_m1 @ XtWX_inv @ X_m1.T @ np.sqrt(W)), 0.0, 0.999999)
    haberman_r = (obs - mu_hat) / np.sqrt(np.maximum(mu_hat * (1.0 - h_diag), 1e-12))
    raw_p = 2.0 * (1.0 - stats.norm.cdf(np.abs(haberman_r)))
    _, fdr_p, _, _ = multipletests(raw_p, alpha=0.05, method="fdr_bh")
    _, bonf_p, _, _ = multipletests(raw_p, alpha=0.05, method="bonferroni")
    z_bonf_crit = float(stats.norm.ppf(1.0 - 0.05 / (2.0 * len(obs))))

    cube["Expected_M1"] = np.round(mu_hat, 3)
    cube["Leverage_h"] = np.round(h_diag, 4)
    cube["Adj_Std_Residual_r"] = np.round(haberman_r, 3)
    cube["Raw_p"] = raw_p
    cube["BH_FDR_p"] = fdr_p
    cube["Bonferroni_p"] = bonf_p
    cube["Bonf_Crit_z"] = round(z_bonf_crit, 4)
    cube["Flag_Bonferroni"] = np.where(
        haberman_r > z_bonf_crit, "Over-represented (Bonf p<.05)",
        np.where(haberman_r < -z_bonf_crit, "Under-represented (Bonf p<.05)", "Not significant")
    )
    cube["Flag_BH_FDR"] = np.where(
        (fdr_p < 0.05) & (haberman_r > 0), "Over-represented (FDR q<.05)",
        np.where((fdr_p < 0.05) & (haberman_r < 0), "Under-represented (FDR q<.05)", "Not significant")
    )
    cube_sorted = cube.sort_values("Adj_Std_Residual_r", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
    cube_sorted.to_csv(INTERM_DIR / "stat_3way_residuals.csv", index=False, encoding="utf-8-sig")
    print(f"  125-cell cube: z_Bonf={z_bonf_crit:.4f} | "
          f"Bonferroni sig={(cube['Bonferroni_p'] < 0.05).sum()} | "
          f"BH-FDR sig={(cube['BH_FDR_p'] < 0.05).sum()} | "
          f"Over(FDR)={int((cube['Flag_BH_FDR'].str.startswith('Over')).sum())}, "
          f"Under(FDR)={int((cube['Flag_BH_FDR'].str.startswith('Under')).sum())}")

    # =======================================================================
    # 4. MULTINOMIAL LOGISTIC REGRESSION, MEDIATION & DIAGNOSTICS
    # =======================================================================
    print("\n4. Multinomial Logistic Regression (Path a, Path c, Paths b & c') + Diagnostics...")
    reg_df, pool_notes = pool_sparse_predictors(s5)
    for pn in pool_notes:
        print("  NOTE:", pn)

    # Reference categories (largest frequency for numerical stability)
    ref_iss = "IIO-4 Rating-Reality Gap" if "IIO-4 Rating-Reality Gap" in reg_df["Issue_Reg"].values else reg_df["Issue_Reg"].value_counts().idxmax()
    ref_int = reg_df[INT].value_counts().idxmax()
    ref_out = reg_df[OUT].value_counts().idxmax()
    ref_cat = "Electronics" if "Electronics" in reg_df["Cat_Reg"].values else reg_df["Cat_Reg"].value_counts().idxmax()

    order_m = [ref_int] + sorted([c for c in reg_df[INT].unique() if c != ref_int])
    order_y = [ref_out] + sorted([c for c in reg_df[OUT].unique() if c != ref_out])
    y_m = reg_df[INT].map({c: i for i, c in enumerate(order_m)}).values
    y_y = reg_df[OUT].map({c: i for i, c in enumerate(order_y)}).values

    # Path a: Issue -> Intervention (+ controls)
    Xa, refs_a = build_design_matrix(reg_df, ["Issue_Reg", "Cat_Reg"], ["Word_Count_z", "Has_Roman_Urdu"],
                                     refs={"Issue_Reg": ref_iss, "Cat_Reg": ref_cat})
    res_a, meth_a = fit_mnlogit_safe(y_m, Xa)
    assert res_a is not None, "Path a MNLogit failed to converge!"

    # Path c: Issue -> Outcome (total relationship, + controls)
    Xc, refs_c = build_design_matrix(reg_df, ["Issue_Reg", "Cat_Reg"], ["Word_Count_z", "Has_Roman_Urdu"],
                                     refs={"Issue_Reg": ref_iss, "Cat_Reg": ref_cat})
    res_c, meth_c = fit_mnlogit_safe(y_y, Xc)
    assert res_c is not None, "Path c MNLogit failed to converge!"

    # Paths b & c': Issue + Intervention -> Outcome (direct & mediated, + controls)
    Xb, refs_b = build_design_matrix(reg_df, ["Issue_Reg", INT, "Cat_Reg"], ["Word_Count_z", "Has_Roman_Urdu"],
                                     refs={"Issue_Reg": ref_iss, INT: ref_int, "Cat_Reg": ref_cat})
    res_b, meth_b = fit_mnlogit_safe(y_y, Xb)
    assert res_b is not None, "Paths b & c' MNLogit failed to converge!"

    fit_diag_df = pd.DataFrame([
        fit_diagnostics("Path a (Issue -> Intervention)", "IIO_Intervention", res_a, Xa, order_m, meth_a),
        fit_diagnostics("Path c (Issue -> Outcome, Total)", "IIO_Outcome", res_c, Xc, order_y, meth_c),
        fit_diagnostics("Paths b & c' (Issue + Int -> Outcome)", "IIO_Outcome", res_b, Xb, order_y, meth_b),
    ])
    print(fit_diag_df[["Model", "Estimation_Method", "LLR_Chi_Square", "LLR_df", "McFadden_Pseudo_R2", "Nagelkerke_R2", "AIC", "BIC"]].to_string(index=False))

    rrr_df = pd.concat([
        extract_rrr_table("Path a (Issue -> Intervention)", res_a, Xa, order_m),
        extract_rrr_table("Path c (Issue -> Outcome, Total)", res_c, Xc, order_y),
        extract_rrr_table("Paths b & c' (Issue + Int -> Outcome)", res_b, Xb, order_y),
    ], ignore_index=True)

    vif_df = pd.concat([
        compute_vif_table("Path a (Issue -> Intervention)", Xa),
        compute_vif_table("Path c (Issue -> Outcome, Total)", Xc),
        compute_vif_table("Paths b & c' (Issue + Int -> Outcome)", Xb),
    ], ignore_index=True)

    iia_df = pd.concat([
        hausman_mcfadden_iia("Path a (Issue -> Intervention)", reg_df, INT, res_a, Xa, order_m),
        hausman_mcfadden_iia("Paths b & c' (Issue + Int -> Outcome)", reg_df, OUT, res_b, Xb, order_y),
    ], ignore_index=True)
    print("\n  Hausman-McFadden IIA summary:")
    print(iia_df[["Model", "Omitted_Category", "H_Statistic", "df", "p_value", "IIA_Verdict"]].to_string(index=False))

    # Counterfactual g-computation categorical mediation decomposition
    x_levels = sorted(reg_df["Issue_Reg"].unique())
    med_df, probs_df = compute_gcomp_mediation(
        reg_df, res_a, list(Xa.columns), order_m,
        res_b, list(Xb.columns), order_y,
        refs_a, refs_b, x_levels, ref_iss
    )
    print("\n  Counterfactual Categorical Mediation (Top contrasts by |ACME|):")
    print(med_df.reindex(med_df["Indirect_Effect_ACME"].abs().sort_values(ascending=False).index).head(8)[
        ["Contrast_vs_Ref", "Outcome_Category", "Total_Effect_TE", "Direct_Effect_ADE", "Indirect_Effect_ACME", "Proportion_Mediated_Pct"]
    ].to_string(index=False))

    fit_diag_df.to_csv(INTERM_DIR / "stat_mnlogit_fit_diag.csv", index=False, encoding="utf-8-sig")
    rrr_df.to_csv(INTERM_DIR / "stat_mnlogit_rrr.csv", index=False, encoding="utf-8-sig")
    vif_df.to_csv(INTERM_DIR / "stat_vif.csv", index=False, encoding="utf-8-sig")
    iia_df.to_csv(INTERM_DIR / "stat_iia_hausman.csv", index=False, encoding="utf-8-sig")
    med_df.to_csv(INTERM_DIR / "stat_mediation_point.csv", index=False, encoding="utf-8-sig")
    probs_df.to_csv(INTERM_DIR / "stat_predicted_probs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"Pooling_Note": pool_notes}).to_csv(INTERM_DIR / "stat_mnlogit_notes.csv", index=False, encoding="utf-8-sig")

    # =======================================================================
    # 5. 1,000-ITERATION STRATIFIED BOOTSTRAP (MEDIATION + CRAMER'S V + ML)
    # =======================================================================
    print(f"\n5. Running {N_BOOT:,}-iteration Stratified Bootstrap (Mediation, Cramér's V, ML metrics)...")
    rng = np.random.RandomState(RANDOM_STATE)

    # 5A. Mediation Bootstrap (warm-started BFGS in parallel!)
    params_a_full = np.asarray(res_a.params)
    params_b_full = np.asarray(res_b.params)
    cols_a_tpl = list(Xa.columns)
    cols_b_tpl = list(Xb.columns)
    strata_med = list(reg_df.groupby("Issue_Reg").indices.values())
    key_pairs = [(r["Contrast_vs_Ref"], r["Outcome_Category"]) for _, r in med_df.iterrows()]

    def _one_med_boot(seed_i: int):
        warnings.filterwarnings("ignore")
        try:
            r_local = np.random.RandomState(RANDOM_STATE + 10000 + seed_i)
            idx = np.concatenate([r_local.choice(st, len(st), replace=True) for st in strata_med])
            bs = reg_df.iloc[idx].reset_index(drop=True)
            ym_b = bs[INT].map({c: i for i, c in enumerate(order_m)}).values
            yy_b = bs[OUT].map({c: i for i, c in enumerate(order_y)}).values
            if len(np.unique(ym_b)) < len(order_m) or len(np.unique(yy_b)) < len(order_y):
                return None
            Xa_b, _ = build_design_matrix(bs, ["Issue_Reg", "Cat_Reg"], ["Word_Count_z", "Has_Roman_Urdu"],
                                          refs=refs_a, col_template=cols_a_tpl)
            Xb_b, _ = build_design_matrix(bs, ["Issue_Reg", INT, "Cat_Reg"], ["Word_Count_z", "Has_Roman_Urdu"],
                                          refs=refs_b, col_template=cols_b_tpl)
            ra_b = MNLogit(ym_b, Xa_b.values).fit(start_params=params_a_full, method="bfgs", maxiter=200, disp=0)
            rb_b = MNLogit(yy_b, Xb_b.values).fit(start_params=params_b_full, method="bfgs", maxiter=200, disp=0)
            if not (np.all(np.isfinite(ra_b.params)) and np.all(np.isfinite(rb_b.params))):
                return None
            md_b, _ = compute_gcomp_mediation(bs, ra_b, cols_a_tpl, order_m, rb_b, cols_b_tpl, order_y,
                                              refs_a, refs_b, x_levels, ref_iss)
            out_d = {}
            for _, rr in md_b.iterrows():
                k = (rr["Contrast_vs_Ref"], rr["Outcome_Category"])
                out_d[k] = (float(rr["Total_Effect_TE"]), float(rr["Direct_Effect_ADE"]), float(rr["Indirect_Effect_ACME"]))
            return out_d
        except Exception:
            return None

    t_b = time.time()
    med_boot_res = Parallel(n_jobs=-1, backend="loky")(delayed(_one_med_boot)(i) for i in range(N_BOOT))
    valid_boot = [x for x in med_boot_res if x is not None]
    print(f"  Mediation bootstrap converged: {len(valid_boot)}/{N_BOOT} ({len(valid_boot)/N_BOOT*100:.1f}%) in {time.time()-t_b:.1f}s")

    boot_med_rows = []
    for _, rr in med_df.iterrows():
        k = (rr["Contrast_vs_Ref"], rr["Outcome_Category"])
        tes = np.array([x[k][0] for x in valid_boot if k in x])
        ades = np.array([x[k][1] for x in valid_boot if k in x])
        acmes = np.array([x[k][2] for x in valid_boot if k in x])
        lo_ac, hi_ac = np.percentile(acmes, [2.5, 97.5])
        lo_ad, hi_ad = np.percentile(ades, [2.5, 97.5])
        lo_te, hi_te = np.percentile(tes, [2.5, 97.5])
        sig_ind = "YES (CI excludes 0)" if (lo_ac > 0 or hi_ac < 0) else "NO (CI spans 0)"
        boot_med_rows.append({
            "Contrast_vs_Ref": k[0], "Outcome_Category": k[1],
            "Total_Effect_TE": rr["Total_Effect_TE"],
            "TE_CI95_Low": round(float(lo_te), 5), "TE_CI95_High": round(float(hi_te), 5),
            "Direct_Effect_ADE": rr["Direct_Effect_ADE"],
            "ADE_CI95_Low": round(float(lo_ad), 5), "ADE_CI95_High": round(float(hi_ad), 5),
            "Indirect_Effect_ACME": rr["Indirect_Effect_ACME"],
            "ACME_CI95_Low": round(float(lo_ac), 5), "ACME_CI95_High": round(float(hi_ac), 5),
            "ACME_Boot_SE": round(float(acmes.std(ddof=1)), 5),
            "Proportion_Mediated_Pct": rr["Proportion_Mediated_Pct"],
            "Mediation_Type": rr["Mediation_Type"],
            "Indirect_Sig_95": sig_ind,
            "Converged_Resamples": len(acmes),
        })
    pd.DataFrame(boot_med_rows).to_csv(INTERM_DIR / "stat_bootstrap_mediation.csv", index=False, encoding="utf-8-sig")

    # 5B. Cramér's V Bootstrap CIs (NumPy indexing avoids Pandas 3.1 duplicate-index reindex error)
    boot_cv_rows = []
    for nm, a, b in PAIRS[:5]:
        obs_v = float(chi_df.loc[chi_df["Pair"] == nm, "Cramers_V"].iloc[0])
        sub = s5[[a, b]].reset_index(drop=True)
        arr_a = sub[a].to_numpy()
        arr_b = sub[b].to_numpy()
        strat = list(sub.groupby(a).indices.values())
        vs = []
        for _ in range(N_BOOT):
            idx = np.concatenate([rng.choice(st, len(st), replace=True) for st in strat])
            ct = pd.crosstab(arr_a[idx], arr_b[idx])
            if ct.shape[0] < 2 or ct.shape[1] < 2:
                continue
            c2, _, _, _ = stats.chi2_contingency(ct)
            vs.append(cramers_v(c2, int(ct.values.sum()), *ct.shape))
        lo, hi = np.percentile(vs, [2.5, 97.5])
        boot_cv_rows.append({
            "Analysis": "Cramer's V", "Entity": nm, "Statistic": "Cramer's V",
            "Point_Estimate": round(obs_v, 4), "Boot_Mean": round(float(np.mean(vs)), 4),
            "CI95_Low": round(float(lo), 4), "CI95_High": round(float(hi), 4),
            "Boot_SE": round(float(np.std(vs, ddof=1)), 4), "Resamples": len(vs),
        })

    # 5C. Held-out Video Test ML Metrics Bootstrap CIs
    from sklearn.metrics import f1_score, roc_auc_score
    from sklearn.preprocessing import label_binarize
    hold = pd.read_csv(INTERM_DIR / "ml_holdout_predictions.csv", encoding="utf-8-sig")
    for tgt in hold["Target"].unique():
        sub_t = hold[hold["Target"] == tgt]
        p_cols = sorted([c for c in sub_t.columns if c.startswith("prob_")])
        n_cls_t = len(p_cols)
        for mdl_nm in sub_t["Model"].unique():
            sub_m = sub_t[sub_t["Model"] == mdl_nm].sort_values("Row")
            yt = sub_m["y_true"].values.astype(int)
            yp = sub_m["y_pred"].values.astype(int)
            pp = sub_m[p_cols].values.astype(float)
            # Filter prob columns actually populated (non-zero or class present)
            pt_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
            Yb_full = label_binarize(yt, classes=np.arange(n_cls_t))
            if Yb_full.shape[1] == 1:
                Yb_full = np.hstack([1 - Yb_full, Yb_full])
            keep_c = [k for k in range(n_cls_t) if 0 < Yb_full[:, k].sum() < len(Yb_full)]
            pt_auc = float(roc_auc_score(Yb_full[:, keep_c], pp[:, keep_c], average="macro", multi_class="ovr")) if len(keep_c) >= 2 else np.nan

            strata_ml = [np.where(yt == c)[0] for c in np.unique(yt)]
            f1s, aucs = [], []
            for _ in range(N_BOOT):
                idx = np.concatenate([rng.choice(st, len(st), replace=True) for st in strata_ml])
                f1s.append(float(f1_score(yt[idx], yp[idx], average="macro", zero_division=0)))
                yb = label_binarize(yt[idx], classes=np.arange(n_cls_t))
                if yb.shape[1] == 1:
                    yb = np.hstack([1 - yb, yb])
                kc = [k for k in range(n_cls_t) if 0 < yb[:, k].sum() < len(yb)]
                if len(kc) >= 2:
                    aucs.append(float(roc_auc_score(yb[:, kc], pp[idx][:, kc], average="macro", multi_class="ovr")))

            lo, hi = np.percentile(f1s, [2.5, 97.5])
            boot_cv_rows.append({
                "Analysis": "ML Held-Out Video Test", "Entity": f"{tgt} | {mdl_nm}", "Statistic": "Macro-F1",
                "Point_Estimate": round(pt_f1, 4), "Boot_Mean": round(float(np.mean(f1s)), 4),
                "CI95_Low": round(float(lo), 4), "CI95_High": round(float(hi), 4),
                "Boot_SE": round(float(np.std(f1s, ddof=1)), 4), "Resamples": len(f1s),
            })
            if aucs:
                lo_a, hi_a = np.percentile(aucs, [2.5, 97.5])
                boot_cv_rows.append({
                    "Analysis": "ML Held-Out Video Test", "Entity": f"{tgt} | {mdl_nm}", "Statistic": "ROC-AUC (OvR Macro)",
                    "Point_Estimate": round(pt_auc, 4), "Boot_Mean": round(float(np.mean(aucs)), 4),
                    "CI95_Low": round(float(lo_a), 4), "CI95_High": round(float(hi_a), 4),
                    "Boot_SE": round(float(np.std(aucs, ddof=1)), 4), "Resamples": len(aucs),
                })

    pd.DataFrame(boot_cv_rows).to_csv(INTERM_DIR / "stat_bootstrap_cv_ml.csv", index=False, encoding="utf-8-sig")

    # =======================================================================
    # 6. SENSITIVITY ANALYSES
    #   (i) Organic-Only (Sheet 2, n=68) vs. Combined Complete (Sheet 5)
    #   (ii) Excluding smallest YouTube category (General_Ecommerce)
    #   (iii) Alternative video-grouped train/test splits (seeds & ratios)
    # =======================================================================
    print("\n6. Sensitivity Analyses (Organic vs Combined, Smallest Vertical Excluded, Alt Splits)...")
    ISSUE_SHORT = dict(zip(s5["IIO_Issue"], s5["IIO_Issue_Short"]))
    INTV_SHORT = dict(zip(s5["IIO_Intervention"], s5["IIO_Intervention_Short"]))
    OUTC_SHORT = dict(zip(s5["IIO_Outcome"], s5["IIO_Outcome_Short"]))
    s2_m = s2.copy()
    s2_m[ISS] = s2_m["IIO_Issue"].map(ISSUE_SHORT)
    s2_m[INT] = s2_m["IIO_Intervention"].map(INTV_SHORT)
    s2_m[OUT] = s2_m["IIO_Outcome"].map(OUTC_SHORT)

    smallest_cat = s5["Category"].value_counts().idxmin()
    s5_no_sm = s5[s5["Category"] != smallest_cat].reset_index(drop=True)

    sens_comp_rows = []
    for nm, a, b in PAIRS[:5]:
        def _stats_of(fr):
            ct = pd.crosstab(fr[a], fr[b])
            if ct.shape[0] < 2 or ct.shape[1] < 2:
                return np.nan, np.nan, np.nan
            c2, pv, _, _ = stats.chi2_contingency(ct)
            return c2, pv, cramers_v(c2, int(ct.values.sum()), *ct.shape)

        c2_f, p_f, v_f = _stats_of(s5)
        c2_o, p_o, v_o = _stats_of(s2_m)
        c2_e, p_e, v_e = _stats_of(s5_no_sm)
        sens_comp_rows.append({
            "Pair": nm,
            "Combined_N": len(s5), "Combined_V": round(v_f, 4), "Combined_p": "< .001" if p_f < 0.001 else round(p_f, 4),
            "Organic_Only_N": len(s2_m), "Organic_V": round(v_o, 4) if pd.notna(v_o) else np.nan,
            "Organic_p": "< .001" if (pd.notna(p_o) and p_o < 0.001) else (round(p_o, 4) if pd.notna(p_o) else np.nan),
            f"Excl_{smallest_cat}_N": len(s5_no_sm),
            f"Excl_{smallest_cat}_V": round(v_e, 4),
            "Diff_Comb_vs_ExclSmall": round(abs(v_f - v_e), 4),
            "Verdict": "STABLE (<0.02 shift)" if abs(v_f - v_e) < 0.02 else "CHECK",
        })
    pd.DataFrame(sens_comp_rows).to_csv(INTERM_DIR / "stat_sensitivity_organic_cat.csv", index=False, encoding="utf-8-sig")

    # MNLogit without smallest vertical
    reg_no_sm, _ = pool_sparse_predictors(s5_no_sm)
    Xa_e, _ = build_design_matrix(reg_no_sm, ["Issue_Reg", "Cat_Reg"], ["Word_Count_z", "Has_Roman_Urdu"],
                                  refs={"Issue_Reg": ref_iss, "Cat_Reg": ref_cat})
    res_ae, meth_ae = fit_mnlogit_safe(reg_no_sm[INT].map({c: i for i, c in enumerate(order_m)}).values, Xa_e)
    Xb_e, _ = build_design_matrix(reg_no_sm, ["Issue_Reg", INT, "Cat_Reg"], ["Word_Count_z", "Has_Roman_Urdu"],
                                  refs={"Issue_Reg": ref_iss, INT: ref_int, "Cat_Reg": ref_cat})
    res_be, meth_be = fit_mnlogit_safe(reg_no_sm[OUT].map({c: i for i, c in enumerate(order_y)}).values, Xb_e)
    sens_mn_rows = [
        {"Check": f"Full Combined (N={len(s5)})", "Model": "Path a",
         "McFadden_R2": fit_diag_df.iloc[0]["McFadden_Pseudo_R2"], "AIC": fit_diag_df.iloc[0]["AIC"]},
        {"Check": f"Excl. {smallest_cat} (N={len(s5_no_sm)})", "Model": "Path a",
         "McFadden_R2": round(float(1 - res_ae.llf / res_ae.llnull), 4) if res_ae is not None else np.nan,
         "AIC": round(float(2 * np.asarray(res_ae.params).size - 2 * res_ae.llf), 2) if res_ae is not None else np.nan},
        {"Check": f"Full Combined (N={len(s5)})", "Model": "Paths b & c'",
         "McFadden_R2": fit_diag_df.iloc[2]["McFadden_Pseudo_R2"], "AIC": fit_diag_df.iloc[2]["AIC"]},
        {"Check": f"Excl. {smallest_cat} (N={len(s5_no_sm)})", "Model": "Paths b & c'",
         "McFadden_R2": round(float(1 - res_be.llf / res_be.llnull), 4) if res_be is not None else np.nan,
         "AIC": round(float(2 * np.asarray(res_be.params).size - 2 * res_be.llf), 2) if res_be is not None else np.nan},
    ]
    pd.DataFrame(sens_mn_rows).to_csv(INTERM_DIR / "stat_sensitivity_mnlogit.csv", index=False, encoding="utf-8-sig")

    # Alternative video-grouped splits on observed-target Intervention (n=488, zero imputation, all 5 classes)
    import importlib.util
    s03_spec = importlib.util.spec_from_file_location(
        "_s03", r"D:\Research\FINAL_SUBMISSION_SP23-BCS-136\Code\03_ml_stratified_group_cv_and_shap.py"
    )
    _s03 = importlib.util.module_from_spec(s03_spec)
    sys.modules["_s03"] = _s03
    s03_spec.loader.exec_module(_s03)

    s3 = pd.read_csv(INTERM_DIR / "sheet3_incomplete_for_prediction.csv", encoding="utf-8-sig")
    obs_int = _s03.add_metadata_features(pd.concat([
        s2.assign(_y=s2["IIO_Intervention"]),
        s3[s3["Observed_Intervention"].fillna("").ne("")].assign(_y=lambda d: d["Observed_Intervention"]),
    ], ignore_index=True))
    labs_i = sorted(obs_int["_y"].unique())
    y_i = obs_int["_y"].map({l: k for k, l in enumerate(labs_i)}).values
    g_i = obs_int["Video_ID"].astype(str).values
    cls_i = np.arange(len(labs_i))

    alt_split_rows = []
    for label_sp, n_sp, seed_sp in [
        ("80/20 Video Split (seed=42)", 5, 42),
        ("80/20 Video Split (seed=101)", 5, 101),
        ("80/20 Video Split (seed=2026)", 5, 2026),
        ("67/33 Video Split (3-fold, seed=42)", 3, 42),
    ]:
        _, tr_ix, te_ix = _s03.pick_best_video_holdout_split(y_i, g_i, n_splits=n_sp, seed=seed_sp)
        fb_sp = _s03.FeatureBuilder().fit(obs_int.iloc[tr_ix], y_i[tr_ix])
        for nm in ["Random Forest", "XGBoost", "CatBoost"]:
            m_sp = _s03.fit_classifier(nm, _s03.make_models(len(labs_i))[nm],
                                       fb_sp, obs_int.iloc[tr_ix], y_i[tr_ix])
            yp_sp, pp_sp = _s03.predict_classifier(nm, m_sp, fb_sp, obs_int.iloc[te_ix], len(labs_i))
            mm = _s03.compute_metrics(y_i[te_ix], yp_sp, pp_sp, cls_i)
            alt_split_rows.append({
                "Split_Condition": label_sp, "Model": nm,
                "Train_N": len(tr_ix), "Test_N": len(te_ix),
                "Video_Overlap": 0,
                "Accuracy": round(mm["Accuracy"], 4),
                "F1_Macro": round(mm["F1_Macro"], 4),
                "F1_Weighted": round(mm["F1_Weighted"], 4),
                "ROC_AUC_OvR_Macro": round(mm["ROC_AUC_OvR_Macro"], 4) if pd.notna(mm["ROC_AUC_OvR_Macro"]) else np.nan,
            })
    pd.DataFrame(alt_split_rows).to_csv(INTERM_DIR / "stat_sensitivity_alt_splits.csv", index=False, encoding="utf-8-sig")

    print(f"\nSCRIPT 04 COMPLETE in {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
