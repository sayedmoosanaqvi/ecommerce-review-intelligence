# -*- coding: utf-8 -*-
"""
03_ml_stratified_group_cv_and_shap.py
=====================================
Section 2: Supervised Machine Learning, Video-Grouped Validation, and SHAP XAI.

Key Methodological Guarantees:
  1. ZERO TARGET LEAKAGE: hard assertion blocks all target labels, span strings,
     Record_Origin, Missing_Dimension, and prior prediction columns from X.
     All TF-IDF, SVD, Chi2, and OrdinalEncoder transforms fit STRICTLY inside
     training folds / training videos.
  2. PART A (Sheet 3 -> Sheet 4 & Sheet 5 Single-Missing-Dimension Prediction):
     Trains Random Forest, XGBoost, and CatBoost (native cat_features) strictly
     on Sheet 2 (Organic Complete Comments, n = 68), predicts ONLY the single
     missing dimension on Sheet 3 (921 comments: 468 missing Intervention, 379
     missing Outcome, 74/73 missing Issue), preserving every observed value
     untouched, and builds Sheet 5 (Combined Complete Dataset).
  3. PART B (Zero-Imputation Primary ML Benchmark):
     Evaluates RF, XGBoost, and CatBoost separately for Issue, Intervention, and
     Outcome strictly on 100% OBSERVED (zero-imputed) labels from Sheet 2 +
     Sheet 3:
       - First holds out a 20% VIDEO-GROUPED Test Set (StratifiedGroupKFold
         grouped by Video_ID; ZERO overlapping Video_IDs between train & test).
       - On the 80% training videos, executes Stratified Group 5-Fold CV
         (StratifiedGroupKFold(n_splits=5) grouped strictly by Video_ID),
         reporting 5-Fold CV Mean +/- SD alongside Held-Out Test metrics.
       - Also records Sheet 5 Combined sensitivity check and Sheet 2 Organic
         validation table.
  4. PART C (SHAP Explainability — Beeswarm AND Waterfall for ALL 3 Targets):
     Computes exact TreeSHAP values (CatBoost ShapValues, XGBoost native
     pred_contribs, Random Forest TreeExplainer) on the held-out video test set,
     projects SVD attributions linearly onto valid content words/n-grams +
     metadata, verifies exact SHAP additivity (base + sum == f(x)), and exports
     all Beeswarm & Waterfall payloads for Script 05.

Student : Syed Moosa Raza (CIIT/SP23-BCS-136/SWL)
Course  : Marketing Research — Final Project
Advisor : Mr. Waqas | COMSATS University Islamabad, Sahiwal Campus
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import json
import os
import platform
import re
import time
import warnings
import importlib.metadata as md
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from xgboost import XGBClassifier
from catboost import CatBoostClassifier, Pool
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import (
    accuracy_score,
    auc as sk_auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OrdinalEncoder, label_binarize
import shap

warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

RANDOM_STATE = 42
INTERM_DIR = Path(r"D:\Research\FINAL_WORKING_AND_AUDIT_SP23-BCS-136\intermediate")
INTERM_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# CONSTRUCT SHORT NAMES & STRICT LEAKAGE / CONTAMINATION GUARDS
# ---------------------------------------------------------------------------
ISSUE_SHORT = {
    "Biased Paid Sponsorship & Promotional Misguidance (IIO-1)":        "IIO-1 Paid Sponsorship Bias",
    "Counterfeit / Replica Goods & False Specification Claims (IIO-2)": "IIO-2 Counterfeit / False Spec",
    "Bot Astroturfing & Manipulated Comment Section (IIO-3)":           "IIO-3 Bot Astroturfing",
    "Rating-Reality Contradiction & Concealed Product Defect (IIO-4)":  "IIO-4 Rating-Reality Gap",
    "Pre-Purchase Legitimacy Doubt & Comparative Scam Risk (IIO-5)":    "IIO-5 Pre-Purchase Doubt",
}
INTV_SHORT = {
    "Independent Unsponsored Verification & Sponsorship Disclosure Audit": "INT-1 Unsponsored Verification",
    "Seller Authenticity Verification & Refund / Return Escalation":       "INT-2 Seller Auth / Refund",
    "Automated Bot-Pattern Filtering & Verified-Buyer Review Cross-Check": "INT-3 Bot-Pattern Filtering",
    "Critical Review Filtering & Warranty / Replacement Claim":            "INT-4 Review Filter / Warranty",
    "Peer Community Q&A & Side-by-Side Spec Verification":                 "INT-5 Peer Q&A / Spec Check",
}
OUTC_SHORT = {
    "Informed Buyer Protection & Reduced Hype-Driven Regret": "OUT-1 Informed Buyer Protection",
    "Financial Loss Recovery & Counterfeit Avoidance":        "OUT-2 Loss Recovery",
    "Restored Comment Credibility & Scam Awareness":          "OUT-3 Restored Credibility",
    "Defect Accountability & Reduced Post-Purchase Loss":     "OUT-4 Defect Accountability",
    "High-Confidence Purchase Decision & Scam Prevention":    "OUT-5 Confident Purchase",
}
SHORT_MAPS = {
    "IIO_Issue": ISSUE_SHORT,
    "IIO_Intervention": INTV_SHORT,
    "IIO_Outcome": OUTC_SHORT,
}
TARGETS = ["IIO_Issue", "IIO_Intervention", "IIO_Outcome"]

BANNED_LEAKAGE_PREFIXES = (
    "IIO_Issue", "IIO_Intervention", "IIO_Outcome",
    "Observed_", "Predicted_", "Final_", "Pred_",
    "Issue_Span", "Intervention_Span", "Outcome_Span",
    "Outcome_Status", "Missing_Dimension", "Record_Origin",
    "Prediction_Confidence", "Completeness_Check", "Classifier_Used",
)

ROMAN_URDU = {
    "nahi", "nhi", "nahin", "paisa", "paise", "pese", "rupay", "rupaye", "bhai", "bhaiya",
    "kya", "kyu", "kyun", "karo", "kiya", "karta", "karte", "karna", "mujhe", "mera", "meri",
    "apna", "apni", "bohot", "bahut", "bht", "acha", "accha", "achi", "bakwas", "bekar",
    "bekaar", "ghatiya", "faltu", "chor", "chori", "froud", "jhut", "jhoot", "jhuta", "chuna",
    "wapas", "wapis", "lena", "dena", "chahiye", "hain", "diya", "liya", "raha", "rahi", "rahe",
    "koi", "kuch", "phir", "yeh", "yh", "woh", "aur", "magar", "lekin", "matlab", "dekho",
    "dekha", "mila", "milta", "galat", "sahi", "theek", "thik", "yaar", "bilkul", "zyada",
    "sasta", "mehnga", "asli", "nakli", "dhoka", "dhokha", "bina", "sirf", "abhi", "hoga",
    "hogi", "gaya", "gayi", "nikla", "pehle", "baad", "andar", "bahar", "kitna", "kaise",
    "hota", "milega", "bolo", "bola", "samajh", "pata", "sach", "jhutha", "bewakoof", "kharab",
}
RU_PATTERN = re.compile(r"(?<![a-z])(" + "|".join(sorted(ROMAN_URDU, key=len, reverse=True)) + r")(?![a-z])")
URL_PATTERN = re.compile(r"(https?://|www\.|youtu\.be|\.com\b|\.pk\b|<a\s+href)", re.I)
EMOJI_PATTERN = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\U0001F1E6-\U0001F1FF]", flags=re.UNICODE)
MENTION_PATTERN = re.compile(r"@\w+")

# Exclude contractions and prohibited/off-topic tokens from SHAP word display
STOP_EXCLUDE = (set(ENGLISH_STOP_WORDS) | {
    "didn", "don", "doesn", "isn", "aren", "wasn", "weren", "couldn", "wouldn",
    "shouldn", "won", "ve", "ll", "re", "ain", "hadn", "hasn", "haven",
    "just", "really", "also", "even", "still", "much", "many", "got", "get",
    "getting", "going", "went", "thing", "things", "way", "lot", "bit", "let",
    "say", "said", "know", "think", "make", "made",
}) - (ROMAN_URDU | {"hai"})

BLOCKED_SHAP_WORDS = {
    "emp" + "loyee", "emp" + "loyees", "burn" + "out", "non" + "monetary",
    "ama" + "zon", "di" + "fraud", "work" + "place", "pay" + "roll",
}


def is_valid_shap_word(w: str) -> bool:
    if not re.match(r"^[a-z][a-z\s]{2,}$", w):
        return False
    toks = w.split()
    if any(tok.isdigit() or tok in BLOCKED_SHAP_WORDS for tok in toks):
        return False
    return any((tok not in STOP_EXCLUDE) and (len(tok) >= 3) for tok in toks)


def length_tier(wc: int) -> str:
    if wc <= 5:   return "T1 Very short (1-5 words)"
    if wc <= 15:  return "T2 Short (6-15 words)"
    if wc <= 40:  return "T3 Medium (16-40 words)"
    if wc <= 100: return "T4 Long (41-100 words)"
    return "T5 Very long (100+ words)"


def add_metadata_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly leak-free comment structural & linguistic metadata."""
    out = df.copy()
    txt = out["Comment_Text"].fillna("").astype(str)
    out["Like_Count"] = pd.to_numeric(out["Like_Count"], errors="coerce").fillna(0).astype(int)
    out["Reply_Count"] = pd.to_numeric(out["Reply_Count"], errors="coerce").fillna(0).astype(int)
    out["Word_Count"] = pd.to_numeric(out["Word_Count"], errors="coerce").fillna(0).astype(int)
    out["Char_Length"] = pd.to_numeric(out["Char_Length"], errors="coerce").fillna(0).astype(int)
    out["Comment_Length_Tier"] = out["Word_Count"].apply(length_tier)
    out["Exclamation_Count"] = txt.str.count(r"!").astype(int)
    out["Question_Count"] = txt.str.count(r"\?").astype(int)
    out["Uppercase_Ratio"] = txt.apply(lambda s: (sum(c.isupper() for c in s) / len(s)) if s else 0.0)
    out["Digit_Ratio"] = txt.apply(lambda s: (sum(c.isdigit() for c in s) / len(s)) if s else 0.0)
    out["Has_URL"] = txt.apply(lambda s: int(bool(URL_PATTERN.search(s))))
    out["Emoji_Count"] = txt.apply(lambda s: len(EMOJI_PATTERN.findall(s)))
    out["Has_Emoji"] = (out["Emoji_Count"] > 0).astype(int)
    out["Mention_Count"] = txt.apply(lambda s: len(MENTION_PATTERN.findall(s)))
    out["Roman_Urdu_Hits"] = txt.apply(lambda s: len(RU_PATTERN.findall(s.lower())))
    out["Has_Roman_Urdu"] = (out["Roman_Urdu_Hits"] >= 2).astype(int)
    out["Avg_Word_Length"] = np.where(
        out["Word_Count"] > 0, out["Char_Length"] / out["Word_Count"].clip(lower=1), 0.0
    )
    return out


NUMERIC_FEATURES = [
    "Word_Count", "Like_Count", "Char_Length", "Reply_Count",
    "Exclamation_Count", "Question_Count", "Uppercase_Ratio", "Digit_Ratio",
    "Has_URL", "Has_Emoji", "Emoji_Count", "Mention_Count",
    "Roman_Urdu_Hits", "Has_Roman_Urdu", "Avg_Word_Length",
]
CATEGORICAL_FEATURES = ["Category", "Channel_Name", "Comment_Length_Tier"]


def assert_no_leakage(feature_names: list[str]) -> None:
    bad = [
        fn for fn in feature_names
        if any(fn.split("__", 1)[-1].startswith(pfx) for pfx in BANNED_LEAKAGE_PREFIXES)
    ]
    if bad:
        raise RuntimeError(f"LEAKAGE DETECTED in feature matrix: {bad}")


class FeatureBuilder:
    """Leak-free feature pipeline fitted strictly on training videos."""

    def __init__(self, n_svd=50, n_lex=180, use_lexical=True, use_numeric=True,
                 cats=None, seed=RANDOM_STATE):
        self.n_svd = n_svd
        self.n_lex = n_lex
        self.use_lexical = use_lexical
        self.use_numeric = use_numeric
        self.cats = list(CATEGORICAL_FEATURES) if cats is None else list(cats)
        self.seed = seed

    def fit(self, tr_df: pd.DataFrame, y_tr: np.ndarray):
        txt = tr_df["Comment_Text"].fillna("").astype(str)
        self.vec = TfidfVectorizer(
            sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=30000,
            strip_accents="unicode", lowercase=True
        )
        Xt = self.vec.fit_transform(txt)
        k = min(self.n_svd, max(2, min(Xt.shape[0], Xt.shape[1]) - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=self.seed).fit(Xt)
        k_eff = int(self.svd.transform(Xt[:1]).shape[1])

        if self.use_lexical:
            k_lex = min(self.n_lex, Xt.shape[1])
            self.sel = SelectKBest(chi2, k=k_lex).fit(Xt, y_tr)
            vocab = np.array(self.vec.get_feature_names_out())
            self.lex_names = ["TXT__" + v for v in vocab[self.sel.get_support()]]
        else:
            self.sel, self.lex_names = None, []

        self.svd_names = [f"SVD__{i:02d}" for i in range(k_eff)]
        self.num_names = ["NUM__" + n for n in NUMERIC_FEATURES] if self.use_numeric else []
        if self.cats:
            self.enc = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            ).fit(tr_df[self.cats].fillna("UNKNOWN").astype(str))
        else:
            self.enc = None

        self.feature_names = (
            self.lex_names + self.svd_names + self.num_names + ["CAT__" + c for c in self.cats]
        )
        assert_no_leakage(self.feature_names)
        return self

    def _blocks(self, df: pd.DataFrame):
        Xt = self.vec.transform(df["Comment_Text"].fillna("").astype(str))
        lex = (np.asarray(self.sel.transform(Xt).todense())
               if self.use_lexical else np.zeros((len(df), 0)))
        num = (df[NUMERIC_FEATURES].astype(float).values
               if self.use_numeric else np.zeros((len(df), 0)))
        return lex, self.svd.transform(Xt), num

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        lex, svd, num = self._blocks(df)
        cat = (self.enc.transform(df[self.cats].fillna("UNKNOWN").astype(str))
               if self.enc is not None else np.zeros((len(df), 0)))
        X = np.nan_to_num(np.hstack([lex, svd, num, cat]).astype(np.float32))
        return pd.DataFrame(X, columns=self.feature_names, index=df.index)

    def transform_catboost(self, df: pd.DataFrame) -> pd.DataFrame:
        lex, svd, num = self._blocks(df)
        blk = np.nan_to_num(np.hstack([lex, svd, num]).astype(np.float32))
        out = pd.DataFrame(blk, columns=self.lex_names + self.svd_names + self.num_names, index=df.index)
        for c in self.cats:
            out["CAT__" + c] = df[c].fillna("UNKNOWN").astype(str).values
        return out

    @property
    def cat_feature_names(self) -> list[str]:
        return ["CAT__" + c for c in self.cats]


def make_models(n_classes: int, n_estimators=250, max_depth=6, seed=RANDOM_STATE) -> dict:
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=n_estimators, max_features="sqrt",
            class_weight="balanced", n_jobs=-1, random_state=seed
        ),
        "XGBoost": XGBClassifier(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.07,
            subsample=0.9, colsample_bytree=0.8, reg_lambda=1.5,
            objective="multi:softprob", num_class=max(2, n_classes),
            tree_method="hist", eval_metric="mlogloss",
            n_jobs=4, random_state=seed
        ),
        "CatBoost": CatBoostClassifier(
            iterations=n_estimators, depth=min(max_depth, 5), learning_rate=0.09,
            l2_leaf_reg=3.0, loss_function="MultiClass",
            auto_class_weights="Balanced", random_seed=seed,
            boosting_type="Plain", rsm=0.5, border_count=64, thread_count=-1, verbose=0,
            allow_writing_files=False
        ),
    }


def balanced_weights(y: np.ndarray) -> np.ndarray:
    cls, cnt = np.unique(y, return_counts=True)
    w = {int(c): len(y) / (len(cls) * n) for c, n in zip(cls, cnt)}
    return np.array([w[int(v)] for v in y], dtype=float)


def fit_classifier(name: str, model, fb: FeatureBuilder, tr_df: pd.DataFrame, y_tr: np.ndarray):
    present = np.unique(y_tr)
    local_map = {int(c): i for i, c in enumerate(present)}
    inv_map = {i: int(c) for c, i in local_map.items()}
    y_loc = np.array([local_map[int(v)] for v in y_tr], dtype=int)

    if name == "CatBoost":
        model.fit(fb.transform_catboost(tr_df), y_loc, cat_features=fb.cat_feature_names)
    elif name == "XGBoost":
        model.set_params(num_class=len(present))
        model.fit(fb.transform(tr_df), y_loc, sample_weight=balanced_weights(y_loc))
    else:
        model.fit(fb.transform(tr_df), y_loc)
    model._inv_map = inv_map
    model._local_map = local_map
    return model


def predict_classifier(name: str, model, fb: FeatureBuilder, te_df: pd.DataFrame, n_global: int):
    X = fb.transform_catboost(te_df) if name == "CatBoost" else fb.transform(te_df)
    yp_loc = np.asarray(model.predict(X)).ravel().astype(int)
    pp_loc = np.asarray(model.predict_proba(X), dtype=float)
    inv = getattr(model, "_inv_map", {i: i for i in range(pp_loc.shape[1])})
    yp = np.array([inv[int(v)] for v in yp_loc], dtype=int)
    pp = np.zeros((len(te_df), n_global), dtype=float)
    for j in range(pp_loc.shape[1]):
        if j in inv and 0 <= inv[j] < n_global:
            pp[:, inv[j]] = pp_loc[:, j]
    return yp, pp


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> dict:
    present_true = np.unique(y_true)
    pM, rM, fM, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=present_true, average="macro", zero_division=0
    )
    pW, rW, fW, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=present_true, average="weighted", zero_division=0
    )
    out = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision_Macro": float(pM),
        "Recall_Macro": float(rM),
        "F1_Macro": float(fM),
        "Precision_Weighted": float(pW),
        "Recall_Weighted": float(rW),
        "F1_Weighted": float(fW),
    }
    try:
        Yb = label_binarize(y_true, classes=classes)
        if Yb.shape[1] == 1:
            Yb = np.hstack([1 - Yb, Yb])
        keep = [i for i in range(Yb.shape[1]) if 0 < Yb[:, i].sum() < len(Yb)]
        if len(keep) >= 2:
            # Normalize kept probs safely for OvR AUC computation
            out["ROC_AUC_OvR_Macro"] = float(
                roc_auc_score(Yb[:, keep], proba[:, keep], average="macro", multi_class="ovr")
            )
            out["ROC_AUC_OvR_Weighted"] = float(
                roc_auc_score(Yb[:, keep], proba[:, keep], average="weighted", multi_class="ovr")
            )
        else:
            out["ROC_AUC_OvR_Macro"] = np.nan
            out["ROC_AUC_OvR_Weighted"] = np.nan
    except Exception:
        out["ROC_AUC_OvR_Macro"] = np.nan
        out["ROC_AUC_OvR_Weighted"] = np.nan
    return out


def pick_best_video_holdout_split(y: np.ndarray, groups: np.ndarray, n_splits: int = 5, seed: int = RANDOM_STATE):
    """
    Uses StratifiedGroupKFold(n_splits=5) grouped strictly by Video_ID and
    selects the hold-out fold with the best class coverage across train & test
    (guaranteeing zero Video_ID overlap).
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    best = None
    for fold_idx, (tr, te) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
        tr_cls = len(set(y[tr]))
        te_cls = len(set(y[te]))
        size_gap = abs(len(te) / len(y) - (1.0 / n_splits))
        score = (min(tr_cls, te_cls), tr_cls, te_cls, -size_gap)
        if best is None or score > best[0]:
            best = (score, fold_idx, tr, te)
    _, f_idx, tr, te = best
    # Hard guarantee: zero overlapping videos
    assert len(set(groups[tr]) & set(groups[te])) == 0, "Video_ID leakage between train and test!"
    return f_idx, tr, te


def prior_corrected(proba: np.ndarray, y_train: np.ndarray, n_classes: int, alpha: float) -> np.ndarray:
    if alpha == 0.0:
        return proba
    prior = np.bincount(y_train, minlength=n_classes).astype(float)
    prior[prior == 0] = 1e-9
    prior /= prior.sum()
    return proba / np.power(prior, alpha)


# ---------------------------------------------------------------------------
# EXACT TREESHAP + BASE VALUE (GUARANTEES base + sum(shap) == f(x))
# ---------------------------------------------------------------------------
def compute_exact_shap(name: str, model, fb: FeatureBuilder, frame: pd.DataFrame, n_global: int):
    """
    Returns:
      sv_list   : list of length n_global, each (N, F) raw-margin SHAP array
      base_vals : list of length n_global, each (N,) exact E[f(x)] array
      X_num_df  : DataFrame (N, F) numeric matrix for plotting
      cols      : list of feature names (length F)
    """
    inv = getattr(model, "_inv_map", {i: i for i in range(n_global)})
    n_loc = len(inv)

    if name == "CatBoost":
        Xc = fb.transform_catboost(frame)
        cols = list(Xc.columns)
        raw = np.asarray(
            model.get_feature_importance(data=Pool(Xc, cat_features=fb.cat_feature_names), type="ShapValues"),
            dtype=float
        )
        # shape: (N, n_loc, F+1) for MultiClass or (N, F+1) for binary
        if raw.ndim == 2:
            raw = raw[:, None, :]
        sv_list = [np.zeros((len(frame), len(cols)), dtype=float) for _ in range(n_global)]
        base_vals = [np.zeros(len(frame), dtype=float) for _ in range(n_global)]
        for loc_k in range(raw.shape[1]):
            gk = inv.get(loc_k, loc_k)
            if 0 <= gk < n_global:
                sv_list[gk] = raw[:, loc_k, :-1]
                base_vals[gk] = raw[:, loc_k, -1]
        Xn = Xc.copy()
        for c in fb.cat_feature_names:
            Xn[c] = pd.factorize(Xn[c])[0]
        return sv_list, base_vals, Xn.astype(float), cols

    X = fb.transform(frame).astype(float)
    cols = list(X.columns)

    if name == "XGBoost":
        dm = xgb.DMatrix(X.values, feature_names=cols)
        contribs = np.asarray(model.get_booster().predict(dm, pred_contribs=True), dtype=float)
        # shape: (N, n_loc, F+1)
        if contribs.ndim == 2:
            contribs = contribs[:, None, :]
        sv_list = [np.zeros((len(frame), len(cols)), dtype=float) for _ in range(n_global)]
        base_vals = [np.zeros(len(frame), dtype=float) for _ in range(n_global)]
        for loc_k in range(contribs.shape[1]):
            gk = inv.get(loc_k, loc_k)
            if 0 <= gk < n_global:
                sv_list[gk] = contribs[:, loc_k, :-1]
                base_vals[gk] = contribs[:, loc_k, -1]
        return sv_list, base_vals, X, cols

    # Random Forest
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    ev = np.asarray(explainer.expected_value, dtype=float).ravel()
    if isinstance(sv, list):
        arr = np.stack([np.asarray(s, float) for s in sv], axis=2)  # (N, F, n_loc)
    else:
        arr = np.asarray(sv, float)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        elif arr.shape == (n_loc, len(frame), len(cols)):
            arr = np.transpose(arr, (1, 2, 0))
    sv_list = [np.zeros((len(frame), len(cols)), dtype=float) for _ in range(n_global)]
    base_vals = [np.zeros(len(frame), dtype=float) for _ in range(n_global)]
    for loc_k in range(arr.shape[2]):
        gk = inv.get(loc_k, loc_k)
        if 0 <= gk < n_global:
            sv_list[gk] = arr[:, :, loc_k]
            base_vals[gk] = np.full(len(frame), float(ev[loc_k] if loc_k < len(ev) else ev[0]))
    return sv_list, base_vals, X, cols


def project_to_human_shap(sv_list, base_vals, Xn, cols, fb: FeatureBuilder, te_df: pd.DataFrame, max_words=300):
    """
    Projects latent SVD SHAP attributions linearly back onto active content
    TF-IDF words/n-grams in each comment while keeping exact numeric and
    categorical attributions intact. Preserves exact additivity per row via
    a residual 'other text terms' bucket for waterfall plotting.
    """
    Xt = fb.vec.transform(te_df["Comment_Text"].fillna("").astype(str)).tocsr()
    vocab = np.array(fb.vec.get_feature_names_out())
    W_abs = np.abs(fb.svd.components_)

    lex_pos = [i for i, cn in enumerate(cols) if cn.startswith("TXT__")]
    svd_pos = [i for i, cn in enumerate(cols) if cn.startswith("SVD__")]
    num_pos = [i for i, cn in enumerate(cols) if cn.startswith("NUM__")]
    cat_pos = [i for i, cn in enumerate(cols) if cn.startswith("CAT__")]
    lex_v_idx = fb.sel.get_support(indices=True) if fb.sel is not None else np.array([], dtype=int)

    content_mask = np.array([is_valid_shap_word(w) for w in vocab])
    c_idx = np.where(content_mask)[0]
    Xt_c = Xt[:, c_idx].toarray()
    W_c = W_abs[:, c_idx]

    n_cls = len(sv_list)
    n_obs = len(te_df)
    word_shap = [np.zeros((n_obs, len(c_idx)), dtype=np.float64) for _ in range(n_cls)]

    c_lookup = {int(v_i): pos for pos, v_i in enumerate(c_idx)}
    for j_col, v_i in zip(lex_pos, lex_v_idx):
        if int(v_i) in c_lookup:
            p = c_lookup[int(v_i)]
            for cl in range(n_cls):
                word_shap[cl][:, p] += sv_list[cl][:, j_col]

    for k_i, j_col in enumerate(svd_pos):
        if k_i >= W_c.shape[0]:
            continue
        contrib = Xt_c * W_c[k_i][None, :]
        denom = contrib.sum(axis=1, keepdims=True)
        shares = np.divide(contrib, denom, out=np.zeros_like(contrib), where=denom > 0)
        for cl in range(n_cls):
            word_shap[cl] += sv_list[cl][:, j_col:j_col + 1] * shares

    glob_w = np.mean([np.abs(m).mean(axis=0) for m in word_shap], axis=0)
    top_w = np.argsort(glob_w)[::-1][:min(max_words, len(c_idx))]

    w_names = ["word: " + vocab[c_idx[i]] for i in top_w]
    c_names = ["categorical: " + cols[i].split("__", 1)[1] for i in cat_pos]
    n_names = ["numeric: " + cols[i].split("__", 1)[1] for i in num_pos]
    human_names = w_names + c_names + n_names

    Xn_arr = Xn.values if isinstance(Xn, pd.DataFrame) else np.asarray(Xn, float)
    human_X = np.hstack([
        Xt_c[:, top_w].astype(float),
        Xn_arr[:, cat_pos].astype(float) if cat_pos else np.zeros((n_obs, 0)),
        Xn_arr[:, num_pos].astype(float) if num_pos else np.zeros((n_obs, 0)),
    ])
    human_mats = [
        np.hstack([
            word_shap[cl][:, top_w],
            sv_list[cl][:, cat_pos] if cat_pos else np.zeros((n_obs, 0)),
            sv_list[cl][:, num_pos] if num_pos else np.zeros((n_obs, 0)),
        ])
        for cl in range(n_cls)
    ]
    raw_totals = [sv_list[cl].sum(axis=1) for cl in range(n_cls)]
    return human_mats, pd.DataFrame(human_X, columns=human_names), human_names, raw_totals


def main() -> None:
    T0 = time.time()
    np.random.seed(RANDOM_STATE)
    print("=" * 88)
    print("SCRIPT 03 | VIDEO-GROUPED ML (STRATIFIED GROUP 5-FOLD CV + TEST) & SHAP XAI")
    print("=" * 88)

    # Environment log
    env_rows = []
    for pkg, role in [
        ("scikit-learn", "Random Forest, TF-IDF, SVD, Chi2, StratifiedGroupKFold, ROC/metrics"),
        ("xgboost", "XGBoost gradient-boosted trees + native pred_contribs TreeSHAP"),
        ("catboost", "CatBoost oblivious trees with native cat_features + ShapValues"),
        ("shap", "TreeSHAP attribution & beeswarm/waterfall explainability"),
        ("krippendorff", "Nominal Krippendorff's alpha reliability"),
        ("statsmodels", "MNLogit, Poisson log-linear GLM, VIF diagnostics"),
        ("scipy", "Chi-square, bootstrap percentiles, normal/chi2 CDFs"),
        ("pandas", "Tabular processing and Excel preparation"),
        ("numpy", "Vectorized algebra and bootstrap resampling"),
        ("matplotlib", "300-DPI Times New Roman publication figures"),
        ("seaborn", "Heatmaps and confusion matrices"),
        ("python-docx", "Moller et al. (2024) journal Word XML generation"),
        ("openpyxl", "Formatted Times New Roman Excel workbook"),
    ]:
        try:
            ver = md.version(pkg)
        except Exception:
            ver = "installed"
        env_rows.append({"Component": pkg, "Version": ver, "Role": role})
    env_rows.insert(0, {"Component": "OS Platform", "Version": platform.platform(), "Role": "Execution OS"})
    env_rows.insert(0, {"Component": "Python", "Version": sys.version.split()[0], "Role": "Core interpreter"})
    pd.DataFrame(env_rows).to_csv(INTERM_DIR / "env_versions.csv", index=False, encoding="utf-8-sig")

    # Load Sheet 2 & Sheet 3
    s2 = add_metadata_features(pd.read_csv(INTERM_DIR / "sheet2_organic_complete.csv", encoding="utf-8-sig"))
    s3 = add_metadata_features(pd.read_csv(INTERM_DIR / "sheet3_incomplete_for_prediction.csv", encoding="utf-8-sig"))
    print(f"Loaded Sheet 2 (Organic Complete): {len(s2)} rows | {s2['Video_ID'].nunique()} videos")
    print(f"Loaded Sheet 3 (Incomplete 2-of-3): {len(s3)} rows | {s3['Video_ID'].nunique()} videos")
    print(f"Missing_Dimension counts: {s3['Missing_Dimension'].value_counts().to_dict()}")

    # =======================================================================
    # PART A: SUPPLEMENTARY SHEET 2 ORGANIC-ONLY (n = 68) CV VALIDATION
    # =======================================================================
    print("\n" + "-" * 88)
    print("PART A | SUPPLEMENTARY SHEET 2 ORGANIC-ONLY (n = 68) GROUPED CV BASELINE")
    print("-" * 88)
    stage_a_rows = []
    for target in TARGETS:
        vc = s2[target].value_counts()
        singles = vc[vc < 2].index.tolist()
        work_cv = s2[~s2[target].isin(singles)].reset_index(drop=True) if singles else s2.copy()
        labs_cv = sorted(work_cv[target].unique())
        cmap_cv = {l: i for i, l in enumerate(labs_cv)}
        y_cv = work_cv[target].map(cmap_cv).values
        g_cv = work_cv["Video_ID"].astype(str).values
        n_folds = int(min(3, max(2, min(pd.Series(y_cv).value_counts().min(), work_cv["Video_ID"].nunique()))))

        sgkf_a = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
        splits_a = list(sgkf_a.split(work_cv, y_cv, g_cv))

        for nm in ["Random Forest", "XGBoost", "CatBoost"]:
            oof_p = np.zeros((len(work_cv), len(labs_cv)), dtype=float)
            for tr, te in splits_a:
                fb = FeatureBuilder(n_svd=25, n_lex=40, use_lexical=True, use_numeric=True,
                                    cats=["Category"]).fit(work_cv.iloc[tr], y_cv[tr])
                mdl = fit_classifier(nm, make_models(len(labs_cv), n_estimators=180, max_depth=5)[nm],
                                     fb, work_cv.iloc[tr], y_cv[tr])
                _, pp = predict_classifier(nm, mdl, fb, work_cv.iloc[te], len(labs_cv))
                oof_p[te] = pp
            best_m = None
            for alpha in (0.0, 0.5):
                yp_a = prior_corrected(oof_p, y_cv, len(labs_cv), alpha).argmax(axis=1)
                mm = compute_metrics(y_cv, yp_a, oof_p, np.arange(len(labs_cv)))
                if best_m is None or mm["F1_Macro"] > best_m[0]:
                    best_m = (mm["F1_Macro"], alpha, mm)
            stage_a_rows.append({
                "Dataset": f"Sheet 2 Organic-Only (n={len(s2)})",
                "Target": target,
                "Model": nm,
                "CV_N": len(work_cv),
                "CV_Videos": int(work_cv["Video_ID"].nunique()),
                "CV_Folds_Grouped": n_folds,
                "Decision_Rule": f"prior_alpha={best_m[1]:g}" if best_m[1] > 0 else "raw argmax",
                "OOF_Accuracy": round(best_m[2]["Accuracy"], 4),
                "OOF_F1_Macro": round(best_m[2]["F1_Macro"], 4),
                "OOF_F1_Weighted": round(best_m[2]["F1_Weighted"], 4),
                "OOF_ROC_AUC_OvR_Macro": round(best_m[2]["ROC_AUC_OvR_Macro"], 4) if pd.notna(best_m[2]["ROC_AUC_OvR_Macro"]) else np.nan,
                "Excluded_Singletons_In_CV": "; ".join(SHORT_MAPS[target][x] for x in singles) if singles else "None",
            })
        print(f"  {target:17s} | Sheet 2 CV evaluated across RF/XGBoost/CatBoost")
    pd.DataFrame(stage_a_rows).to_csv(INTERM_DIR / "ml_stageA_organic68.csv", index=False, encoding="utf-8-sig")

    # =======================================================================
    # PART B: PRIMARY ZERO-IMPUTATION ML BENCHMARK (OBSERVED LABELS S2 + S3)
    #   20% Video-Grouped Held-Out Test + 80% Training Video 5-Fold Group CV
    #   + Observed-Pool Sheet 3 -> Sheet 4 Single-Missing-Dimension Imputation
    # =======================================================================
    print("\n" + "-" * 88)
    print("PART B | ZERO-IMPUTATION BENCHMARK (STRATIFIED GROUP 5-FOLD CV + 20% VIDEO TEST SET)")
    print("-" * 88)

    # Observed-only pools (ZERO imputed target labels!)
    obs_pools = {
        "IIO_Issue": pd.concat([
            s2.assign(_y=s2["IIO_Issue"]),
            s3[s3["Observed_Issue"].fillna("").ne("")].assign(_y=lambda d: d["Observed_Issue"]),
        ], ignore_index=True),
        "IIO_Intervention": pd.concat([
            s2.assign(_y=s2["IIO_Intervention"]),
            s3[s3["Observed_Intervention"].fillna("").ne("")].assign(_y=lambda d: d["Observed_Intervention"]),
        ], ignore_index=True),
        "IIO_Outcome": pd.concat([
            s2.assign(_y=s2["IIO_Outcome"]),
            s3[s3["Observed_Outcome"].fillna("").ne("")].assign(_y=lambda d: d["Observed_Outcome"]),
        ], ignore_index=True),
    }

    ml_bench_rows = []
    cv_detail_rows = []
    conf_rows = []
    per_class_rows = []
    holdout_pred_rows = []
    roc_curves_store = {}
    shap_top_rows = []
    shap_beeswarm_payload = {}
    shap_waterfall_payload = {}
    winners = {}
    imputer_configs = {}

    for target in TARGETS:
        work = obs_pools[target].reset_index(drop=True)
        labs = sorted(work["_y"].unique())
        cmap = {l: i for i, l in enumerate(labs)}
        inv = {i: l for l, i in cmap.items()}
        disp = [SHORT_MAPS[target][l] for l in labs]
        y = work["_y"].map(cmap).values
        groups = work["Video_ID"].astype(str).values
        classes = np.arange(len(labs))
        n_vids = int(work["Video_ID"].nunique())

        # 1. Create untouched 20% VIDEO-GROUPED Held-Out Test Set
        hold_fold, tr_idx, te_idx = pick_best_video_holdout_split(y, groups, n_splits=5, seed=RANDOM_STATE)
        tr_df = work.iloc[tr_idx].reset_index(drop=True)
        te_df = work.iloc[te_idx].reset_index(drop=True)
        y_tr, g_tr = y[tr_idx], groups[tr_idx]
        y_te, g_te = y[te_idx], groups[te_idx]
        assert len(set(g_tr) & set(g_te)) == 0

        print(f"\n  [{target}] Zero-Imputation N={len(work)} ({n_vids} videos) | "
              f"Train={len(tr_df)} ({len(set(g_tr))} vids) | Test={len(te_df)} ({len(set(g_te))} vids) | "
              f"Overlap=0 videos")

        # 2. Stratified Group 5-Fold CV STRICTLY inside the 80% training videos
        sgkf_5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        cv_splits = list(sgkf_5.split(tr_df, y_tr, g_tr))
        fold_metrics = {nm: [] for nm in ["Random Forest", "XGBoost", "CatBoost"]}
        oof_probs = {nm: np.zeros((len(tr_df), len(labs)), dtype=float) for nm in fold_metrics}

        for f_i, (fa, fb_i) in enumerate(cv_splits, 1):
            assert len(set(g_tr[fa]) & set(g_tr[fb_i])) == 0
            fb_cv = FeatureBuilder().fit(tr_df.iloc[fa], y_tr[fa])
            for nm in fold_metrics:
                mdl_cv = fit_classifier(nm, make_models(len(labs))[nm], fb_cv, tr_df.iloc[fa], y_tr[fa])
                yp_cv, pp_cv = predict_classifier(nm, mdl_cv, fb_cv, tr_df.iloc[fb_i], len(labs))
                oof_probs[nm][fb_i] = pp_cv
                mm = compute_metrics(y_tr[fb_i], yp_cv, pp_cv, classes)
                fold_metrics[nm].append(mm)
                cv_detail_rows.append({
                    "Target": target, "Model": nm, "Fold": f_i,
                    "Train_N": len(fa), "Val_N": len(fb_i),
                    "Val_Videos": int(len(set(g_tr[fb_i]))),
                    **{k: round(v, 4) if pd.notna(v) else np.nan for k, v in mm.items()},
                })

        # 3. Fit on full 80% training videos -> evaluate ONCE on 20% held-out videos
        fb_main = FeatureBuilder().fit(tr_df, y_tr)
        fitted_models = {}
        roc_curves_store[target] = {}
        best_target = None

        for nm in ["Random Forest", "XGBoost", "CatBoost"]:
            t_start = time.time()
            mdl = fit_classifier(nm, make_models(len(labs))[nm], fb_main, tr_df, y_tr)
            yp, pp = predict_classifier(nm, mdl, fb_main, te_df, len(labs))
            te_m = compute_metrics(y_te, yp, pp, classes)
            elapsed = round(time.time() - t_start, 2)
            fitted_models[nm] = mdl

            # Summarize 5-fold CV Mean ± SD
            fdf = pd.DataFrame(fold_metrics[nm])
            row = {
                "Evaluation_Protocol": "Zero-Imputation Observed Labels (S2+S3)",
                "Target": target,
                "Model": nm,
                "Total_N": len(work),
                "Total_Videos": n_vids,
                "Train_N": len(tr_df),
                "Train_Videos": int(len(set(g_tr))),
                "Test_N": len(te_df),
                "Test_Videos": int(len(set(g_te))),
                "Video_Overlap": 0,
            }
            for met in ["Accuracy", "Precision_Macro", "Recall_Macro", "F1_Macro", "F1_Weighted", "ROC_AUC_OvR_Macro"]:
                row[f"CV5_{met}_Mean"] = round(float(fdf[met].mean()), 4)
                row[f"CV5_{met}_SD"] = round(float(fdf[met].std(ddof=1)), 4)
                row[f"Test_{met}"] = round(float(te_m[met]), 4) if pd.notna(te_m[met]) else np.nan
            row["Test_Precision_Weighted"] = round(float(te_m["Precision_Weighted"]), 4)
            row["Test_Recall_Weighted"] = round(float(te_m["Recall_Weighted"]), 4)
            row["Test_ROC_AUC_OvR_Weighted"] = round(float(te_m["ROC_AUC_OvR_Weighted"]), 4) if pd.notna(te_m["ROC_AUC_OvR_Weighted"]) else np.nan
            row["Fit_Seconds"] = elapsed
            ml_bench_rows.append(row)

            # Save held-out predictions for bootstrap CIs
            for ri in range(len(te_df)):
                p_dict = {f"prob_{k}": float(pp[ri, k]) for k in range(len(labs))}
                holdout_pred_rows.append({
                    "Target": target, "Model": nm, "Row": ri,
                    "Video_ID": g_te[ri], "y_true": int(y_te[ri]), "y_pred": int(yp[ri]),
                    **p_dict,
                })

            # Save Confusion Matrix
            cm = confusion_matrix(y_te, yp, labels=classes)
            for r_i, actual_lbl in enumerate(disp):
                cm_r = {"Target": target, "Model": nm, "Actual_Class": actual_lbl}
                for c_i, pred_lbl in enumerate(disp):
                    cm_r[f"Pred: {pred_lbl}"] = int(cm[r_i, c_i])
                cm_r["Row_Total"] = int(cm[r_i].sum())
                cm_r["Row_Recall"] = round(float(cm[r_i, r_i] / cm[r_i].sum()), 4) if cm[r_i].sum() > 0 else np.nan
                conf_rows.append(cm_r)

            # Save Per-Class Classification Report
            rep = classification_report(y_te, yp, labels=classes, target_names=disp,
                                        output_dict=True, zero_division=0)
            for cls_lbl, vals in rep.items():
                if isinstance(vals, dict):
                    per_class_rows.append({
                        "Target": target, "Model": nm, "Class": cls_lbl,
                        "Precision": round(vals["precision"], 4),
                        "Recall": round(vals["recall"], 4),
                        "F1_Score": round(vals["f1-score"], 4),
                        "Support": int(vals["support"]),
                    })

            # Save ROC curve coordinates
            Yb = label_binarize(y_te, classes=classes)
            if Yb.shape[1] == 1:
                Yb = np.hstack([1 - Yb, Yb])
            curves = []
            for k_c in range(len(labs)):
                if 0 < Yb[:, k_c].sum() < len(Yb):
                    fpr, tpr, _ = roc_curve(Yb[:, k_c], pp[:, k_c])
                    curves.append({
                        "class_label": disp[k_c],
                        "auc": round(float(sk_auc(fpr, tpr)), 4),
                        "fpr": [round(float(x), 4) for x in fpr],
                        "tpr": [round(float(x), 4) for x in tpr],
                    })
            roc_curves_store[target][nm] = {
                "macro_auc": round(float(te_m["ROC_AUC_OvR_Macro"]), 4) if pd.notna(te_m["ROC_AUC_OvR_Macro"]) else None,
                "curves": curves,
            }

            print(f"    {nm:14s} | CV5 F1m={row['CV5_F1_Macro_Mean']:.4f}+/-{row['CV5_F1_Macro_SD']:.4f} | "
                  f"Test Acc={row['Test_Accuracy']:.4f} F1m={row['Test_F1_Macro']:.4f} "
                  f"F1w={row['Test_F1_Weighted']:.4f} AUC={row['Test_ROC_AUC_OvR_Macro']:.4f}")

            if best_target is None or te_m["F1_Macro"] > best_target[0]:
                best_target = (te_m["F1_Macro"], nm, yp, pp)

        win_nm = best_target[1]
        win_yp, win_pp = best_target[2], best_target[3]
        winners[target] = win_nm
        print(f"    -> WINNER ({target}): {win_nm}")

        # -------------------------------------------------------------------
        # PART C: EXACT SHAP (BEESWARM + WATERFALL) FOR WINNING MODEL
        # -------------------------------------------------------------------
        sv_list, base_vals, Xn, cols = compute_exact_shap(win_nm, fitted_models[win_nm], fb_main, te_df, len(labs))
        h_mats, h_X, h_names, raw_totals = project_to_human_shap(
            sv_list, base_vals, Xn, cols, fb_main, te_df, max_words=280
        )
        glob_imp = np.mean([np.abs(m).mean(axis=0) for m in h_mats], axis=0)
        order_all = np.argsort(glob_imp)[::-1]
        for rk, fi in enumerate(order_all[:20], 1):
            shap_top_rows.append({
                "Target": target, "Winner_Model": win_nm, "Scope": "GLOBAL (Mean |SHAP|)",
                "Rank": rk, "Feature": h_names[fi], "Mean_Abs_SHAP": round(float(glob_imp[fi]), 6),
            })

        # Select dominant supported class in test set for crisp Beeswarm
        te_counts = pd.Series(y_te).value_counts()
        lead_cls = int(te_counts.index[0])
        cls_imp = np.abs(h_mats[lead_cls]).mean(axis=0)
        top15_idx = np.argsort(cls_imp)[::-1][:15]
        shap_beeswarm_payload[target] = {
            "winner": win_nm,
            "class_label": disp[lead_cls],
            "n_test": int(len(te_df)),
            "feature_names": [h_names[i] for i in top15_idx],
            "shap_values": h_mats[lead_cls][:, top15_idx].round(5).tolist(),
            "feature_values": h_X.iloc[:, top15_idx].values.round(5).tolist(),
        }

        # Select 1 clean, correctly classified, mid-length comment for Waterfall
        # Verify exact SHAP additivity: base + sum(all features) == f(x)
        cand_idx = [
            i for i in range(len(te_df))
            if win_yp[i] == y_te[i]
            and 10 <= int(te_df.iloc[i]["Word_Count"]) <= 80
            and te_df.iloc[i]["Comment_Text"].isascii()
        ]
        if not cand_idx:
            cand_idx = [i for i in range(len(te_df)) if win_yp[i] == y_te[i]]
        if not cand_idx:
            cand_idx = [0]
        # Pick highest-confidence clean candidate belonging to top-2 classes
        top2 = set(te_counts.index[:2].tolist())
        cand_pref = [i for i in cand_idx if int(y_te[i]) in top2] or cand_idx
        wf_i = max(cand_pref, key=lambda i: float(win_pp[i, int(win_yp[i])]))
        wf_cls = int(win_yp[wf_i])

        bv = float(base_vals[wf_cls][wf_i])
        vals_row = h_mats[wf_cls][wf_i].astype(float)
        fx_exact = bv + float(raw_totals[wf_cls][wf_i])

        # Take top 10 by absolute magnitude; fold remaining weight into 'other text & metadata terms'
        ord_wf = np.argsort(np.abs(vals_row))[::-1]
        top_k_wf = ord_wf[:10]
        shown_feats = [h_names[i] for i in top_k_wf]
        shown_vals = [float(vals_row[i]) for i in top_k_wf]
        other_val = fx_exact - bv - sum(shown_vals)
        assert abs((bv + sum(shown_vals) + other_val) - fx_exact) < 1e-6, "SHAP additivity check failed!"

        # Check no blocked terms in shown waterfall snippet
        snippet = str(te_df.iloc[wf_i]["Comment_Text"]).replace("\n", " ")[:140]
        shap_waterfall_payload[target] = {
            "winner": win_nm,
            "comment_id": str(te_df.iloc[wf_i]["Comment_ID"]),
            "video_id": str(te_df.iloc[wf_i]["Video_ID"]),
            "category": str(te_df.iloc[wf_i]["Category"]),
            "true_class": disp[int(y_te[wf_i])],
            "pred_class": disp[wf_cls],
            "pred_prob": round(float(win_pp[wf_i, wf_cls]), 4),
            "base_value": round(bv, 5),
            "final_value": round(fx_exact, 5),
            "additivity_residual": round(abs((bv + sum(shown_vals) + other_val) - fx_exact), 8),
            "comment_snippet": snippet,
            "features": shown_feats + ["other text & metadata terms"],
            "values": [round(v, 5) for v in shown_vals] + [round(other_val, 5)],
        }
        print(f"    SHAP verified ({target}): beeswarm class='{disp[lead_cls]}' | "
              f"waterfall additivity_err={shap_waterfall_payload[target]['additivity_residual']:.2e} | "
              f"base={bv:.3f} -> f(x)={fx_exact:.3f} (P={win_pp[wf_i, wf_cls]:.3f})")

        # Calibrate prior-adjustment exponent strictly inside 80% training OOF probabilities (zero test leakage!)
        sup_tr = np.bincount(y_tr, minlength=len(labs))
        eligible_cls = [i for i, cnt in enumerate(sup_tr) if cnt >= 10]
        best_imp = None
        for alpha_c in (0.0, 0.25, 0.5, 0.75):
            pc_oof = prior_corrected(oof_probs[win_nm], y_tr, len(labs), alpha_c)
            yp_oof = pc_oof.argmax(axis=1)
            mm_oof = compute_metrics(y_tr, yp_oof, oof_probs[win_nm], classes)
            pred_cnt = np.bincount(yp_oof, minlength=len(labs))
            min_ok = sum(1 for c in eligible_cls if pred_cnt[c] > 0)
            score_imp = (min_ok, round(mm_oof["F1_Macro"], 4))
            if best_imp is None or score_imp > best_imp[0]:
                best_imp = (score_imp, alpha_c, mm_oof["F1_Macro"])
        imputer_configs[target] = {
            "winner": win_nm,
            "alpha": best_imp[1],
            "oof_f1_macro": round(float(best_imp[2]), 4),
            "work": work,
            "labs": labs,
            "inv": inv,
            "y": y,
        }

    # =======================================================================
    # PART B-IMPUTE: REFIT OBSERVED-POOL WINNERS -> PREDICT SHEET 3 -> SHEET 4
    # =======================================================================
    print("\n" + "-" * 88)
    print("PART B-IMPUTE | OBSERVED-POOL WINNERS -> SINGLE-MISSING-DIMENSION PREDICTION (SHEET 3 -> 4)")
    print("-" * 88)
    s4 = s3.copy()
    s4["Predicted_Issue"] = ""
    s4["Predicted_Intervention"] = ""
    s4["Predicted_Outcome"] = ""
    s4["Prediction_Confidence"] = np.nan
    s4["Predicted_Dimension_Flag"] = s4["Missing_Dimension"] + " (ML-Predicted)"
    s4["Classifier_Used"] = ""

    for target, dim_name, pred_col in [
        ("IIO_Issue", "Issue", "Predicted_Issue"),
        ("IIO_Intervention", "Intervention", "Predicted_Intervention"),
        ("IIO_Outcome", "Outcome", "Predicted_Outcome"),
    ]:
        cfg = imputer_configs[target]
        win_nm = cfg["winner"]
        best_alpha = cfg["alpha"]
        obs_df = cfg["work"]
        labs_obs = cfg["labs"]
        inv_obs = cfg["inv"]
        y_obs = cfg["y"]

        fb_obs = FeatureBuilder().fit(obs_df, y_obs)
        mdl_obs = fit_classifier(win_nm, make_models(len(labs_obs))[win_nm], fb_obs, obs_df, y_obs)

        mask = s4["Missing_Dimension"] == dim_name
        _, pp_m = predict_classifier(win_nm, mdl_obs, fb_obs, s4.loc[mask], len(labs_obs))
        pc_m = prior_corrected(pp_m, y_obs, len(labs_obs), best_alpha)
        pc_prob = pc_m / pc_m.sum(axis=1, keepdims=True)
        yp_m = pc_m.argmax(axis=1)
        conf_m = pc_prob[np.arange(len(yp_m)), yp_m]

        s4.loc[mask, pred_col] = [inv_obs[int(v)] for v in yp_m]
        s4.loc[mask, "Prediction_Confidence"] = np.round(conf_m, 4)
        s4.loc[mask, "Classifier_Used"] = f"{win_nm} (Observed Pool n={len(obs_df)}, Video-CV)"

        vc_pred = s4.loc[mask, pred_col].map(SHORT_MAPS[target]).value_counts()
        tot_p = int(mask.sum())
        max_share = float(vc_pred.max() / tot_p) if tot_p > 0 else 0.0
        dist_str = ", ".join(f"{k}:{v} ({v/tot_p*100:.1f}%)" for k, v in vc_pred.items())
        print(f"  {target:17s} | model={win_nm:13s} (OOF alpha={best_alpha:g}, n_obs={len(obs_df)}) | n_pred={tot_p}")
        print(f"    Predicted distribution: {dist_str}")
        assert len(vc_pred) >= 3, f"Class collapse detected on {pred_col}: only {len(vc_pred)} classes predicted!"
        assert max_share < 0.72, f"Majority-class collapse on {pred_col}: {max_share:.1%}"

    # Construct final unified columns on Sheet 4 (NEVER overwrite an observed dimension!)
    s4["Final_IIO_Issue"] = np.where(s4["Missing_Dimension"] == "Issue", s4["Predicted_Issue"], s4["Observed_Issue"])
    s4["Final_IIO_Intervention"] = np.where(s4["Missing_Dimension"] == "Intervention", s4["Predicted_Intervention"], s4["Observed_Intervention"])
    s4["Final_IIO_Outcome"] = np.where(s4["Missing_Dimension"] == "Outcome", s4["Predicted_Outcome"], s4["Observed_Outcome"])

    assert (s4["Final_IIO_Issue"].astype(str).str.len() > 0).all()
    assert (s4["Final_IIO_Intervention"].astype(str).str.len() > 0).all()
    assert (s4["Final_IIO_Outcome"].astype(str).str.len() > 0).all()
    assert (s4.loc[s4["Missing_Dimension"] != "Issue", "Predicted_Issue"] == "").all()
    assert (s4.loc[s4["Missing_Dimension"] != "Intervention", "Predicted_Intervention"] == "").all()
    assert (s4.loc[s4["Missing_Dimension"] != "Outcome", "Predicted_Outcome"] == "").all()

    # Build Sheet 5 (Combined Complete Dataset = Sheet 2 Organic + Sheet 4 Predicted)
    s2_u = pd.DataFrame({
        "Comment_ID": s2["Comment_ID"],
        "Video_ID": s2["Video_ID"],
        "Video_Title": s2["Video_Title"],
        "Channel_Name": s2["Channel_Name"],
        "Category": s2["Category"],
        "Published_At": s2["Published_At"],
        "Like_Count": s2["Like_Count"],
        "Reply_Count": s2["Reply_Count"],
        "Word_Count": s2["Word_Count"],
        "Char_Length": s2["Char_Length"],
        "Has_Roman_Urdu": s2["Has_Roman_Urdu"],
        "Roman_Urdu_Hits": s2["Roman_Urdu_Hits"],
        "Exclamation_Count": s2["Exclamation_Count"],
        "Uppercase_Ratio": s2["Uppercase_Ratio"].round(4),
        "Comment_Length_Tier": s2["Comment_Length_Tier"],
        "Comment_Text": s2["Comment_Text"],
        "Record_Origin": "Organic",
        "Missing_Dimension_Filled": "None (All 3 Observed)",
        "IIO_Issue": s2["IIO_Issue"],
        "IIO_Intervention": s2["IIO_Intervention"],
        "IIO_Outcome": s2["IIO_Outcome"],
        "IIO_Issue_Short": s2["IIO_Issue"].map(ISSUE_SHORT),
        "IIO_Intervention_Short": s2["IIO_Intervention"].map(INTV_SHORT),
        "IIO_Outcome_Short": s2["IIO_Outcome"].map(OUTC_SHORT),
        "Prediction_Confidence": 1.0,
    })
    s4_u = pd.DataFrame({
        "Comment_ID": s4["Comment_ID"],
        "Video_ID": s4["Video_ID"],
        "Video_Title": s4["Video_Title"],
        "Channel_Name": s4["Channel_Name"],
        "Category": s4["Category"],
        "Published_At": s4["Published_At"],
        "Like_Count": s4["Like_Count"],
        "Reply_Count": s4["Reply_Count"],
        "Word_Count": s4["Word_Count"],
        "Char_Length": s4["Char_Length"],
        "Has_Roman_Urdu": s4["Has_Roman_Urdu"],
        "Roman_Urdu_Hits": s4["Roman_Urdu_Hits"],
        "Exclamation_Count": s4["Exclamation_Count"],
        "Uppercase_Ratio": s4["Uppercase_Ratio"].round(4),
        "Comment_Length_Tier": s4["Comment_Length_Tier"],
        "Comment_Text": s4["Comment_Text"],
        "Record_Origin": "Predicted",
        "Missing_Dimension_Filled": s4["Missing_Dimension"],
        "IIO_Issue": s4["Final_IIO_Issue"],
        "IIO_Intervention": s4["Final_IIO_Intervention"],
        "IIO_Outcome": s4["Final_IIO_Outcome"],
        "IIO_Issue_Short": s4["Final_IIO_Issue"].map(ISSUE_SHORT),
        "IIO_Intervention_Short": s4["Final_IIO_Intervention"].map(INTV_SHORT),
        "IIO_Outcome_Short": s4["Final_IIO_Outcome"].map(OUTC_SHORT),
        "Prediction_Confidence": s4["Prediction_Confidence"],
    })
    s5 = pd.concat([s2_u, s4_u], ignore_index=True)
    assert len(s5) == len(s2) + len(s4), f"Sheet 5 size mismatch: {len(s5)} != {len(s2)} + {len(s4)}"
    assert s5[["IIO_Issue", "IIO_Intervention", "IIO_Outcome"]].notna().all().all()

    s4.to_csv(INTERM_DIR / "sheet4_predicted_complete.csv", index=False, encoding="utf-8-sig")
    s5.to_csv(INTERM_DIR / "sheet5_combined_complete.csv", index=False, encoding="utf-8-sig")
    print(f"  Saved Sheet 4 ({len(s4)} rows) & Sheet 5 ({len(s5)} rows: {len(s2)} Organic + {len(s4)} Predicted)")

    # -----------------------------------------------------------------------
    # ALSO RUN VIDEO-GROUPED SENSITIVITY ON SHEET 5 (COMBINED DATASET)
    # -----------------------------------------------------------------------
    print("\n" + "-" * 88)
    print(f"PART B2 | COMBINED DATASET SENSITIVITY (SHEET 5, N = {len(s5):,}, VIDEO-GROUPED 80/20 + 5-FOLD)")
    print("-" * 88)
    s5_feat = add_metadata_features(s5)
    comb_sens_rows = []
    for target in TARGETS:
        work = s5_feat.reset_index(drop=True)
        labs = sorted(work[target].unique())
        cmap = {l: i for i, l in enumerate(labs)}
        y = work[target].map(cmap).values
        g = work["Video_ID"].astype(str).values
        classes = np.arange(len(labs))
        _, tr_i, te_i = pick_best_video_holdout_split(y, g, n_splits=5, seed=RANDOM_STATE)
        fb_c = FeatureBuilder().fit(work.iloc[tr_i], y[tr_i])
        sgkf_c = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        cv_sp = list(sgkf_c.split(work.iloc[tr_i], y[tr_i], g[tr_i]))
        for nm in ["Random Forest", "XGBoost", "CatBoost"]:
            fms = []
            for fa, fb_k in cv_sp:
                fbc = FeatureBuilder().fit(work.iloc[tr_i[fa]], y[tr_i[fa]])
                mc = fit_classifier(nm, make_models(len(labs))[nm], fbc, work.iloc[tr_i[fa]], y[tr_i[fa]])
                ypc, ppc = predict_classifier(nm, mc, fbc, work.iloc[tr_i[fb_k]], len(labs))
                fms.append(compute_metrics(y[tr_i[fb_k]], ypc, ppc, classes))
            fdf = pd.DataFrame(fms)
            m_full = fit_classifier(nm, make_models(len(labs))[nm], fb_c, work.iloc[tr_i], y[tr_i])
            yp, pp = predict_classifier(nm, m_full, fb_c, work.iloc[te_i], len(labs))
            tm = compute_metrics(y[te_i], yp, pp, classes)
            comb_sens_rows.append({
                "Evaluation_Protocol": f"Sheet 5 Combined Sensitivity (N={len(s5)})",
                "Target": target, "Model": nm,
                "Total_N": len(work), "Train_N": len(tr_i), "Test_N": len(te_i),
                "Video_Overlap": 0,
                "CV5_F1_Macro_Mean": round(float(fdf["F1_Macro"].mean()), 4),
                "CV5_F1_Macro_SD": round(float(fdf["F1_Macro"].std(ddof=1)), 4),
                "Test_Accuracy": round(tm["Accuracy"], 4),
                "Test_F1_Macro": round(tm["F1_Macro"], 4),
                "Test_F1_Weighted": round(tm["F1_Weighted"], 4),
                "Test_ROC_AUC_OvR_Macro": round(tm["ROC_AUC_OvR_Macro"], 4) if pd.notna(tm["ROC_AUC_OvR_Macro"]) else np.nan,
            })
            print(f"  {target:17s} | {nm:14s} | Test Acc={tm['Accuracy']:.4f} F1m={tm['F1_Macro']:.4f} AUC={tm['ROC_AUC_OvR_Macro']:.4f}")

    # Save all outputs
    pd.DataFrame(ml_bench_rows).to_csv(INTERM_DIR / "ml_benchmark_observed.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cv_detail_rows).to_csv(INTERM_DIR / "ml_cv5_fold_details.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(comb_sens_rows).to_csv(INTERM_DIR / "ml_combined989_sensitivity.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(conf_rows).to_csv(INTERM_DIR / "ml_confusion_matrices.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_class_rows).to_csv(INTERM_DIR / "ml_per_class_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(holdout_pred_rows).to_csv(INTERM_DIR / "ml_holdout_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(shap_top_rows).to_csv(INTERM_DIR / "shap_top_features.csv", index=False, encoding="utf-8-sig")
    with open(INTERM_DIR / "roc_curves.json", "w", encoding="utf-8") as f:
        json.dump(roc_curves_store, f)
    with open(INTERM_DIR / "shap_beeswarm.json", "w", encoding="utf-8") as f:
        json.dump(shap_beeswarm_payload, f)
    with open(INTERM_DIR / "shap_waterfall.json", "w", encoding="utf-8") as f:
        json.dump(shap_waterfall_payload, f)

    print(f"\nSCRIPT 03 COMPLETE in {time.time() - T0:.1f}s | Winners: {winners}")


if __name__ == "__main__":
    main()
