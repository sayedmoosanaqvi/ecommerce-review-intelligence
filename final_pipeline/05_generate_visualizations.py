# -*- coding: utf-8 -*-
"""
05_generate_visualizations.py
=============================
Generates all 34 standalone, single-panel, publication-grade 300-DPI Times New
Roman figures saved to D:/Research/FINAL_WORKING_AND_AUDIT_SP23-BCS-136/charts/
directly from saved intermediate artifacts (zero ML retraining or stat reruns):

  Figure 1   : fig01_theoretical_framework.png
  Figures 2-4: fig02..04 Multiclass OvR ROC Curves — IIO Issue (RF, XGB, CB)
  Figures 5-7: fig05..07 Multiclass OvR ROC Curves — IIO Intervention (RF, XGB, CB)
  Figures 8-10: fig08..10 Multiclass OvR ROC Curves — IIO Outcome (RF, XGB, CB)
  Figures 11-13: fig11..13 Single-Panel Confusion Matrices (counts + recall)
  Figures 14-16: fig14..16 Global SHAP Beeswarm Plots (Issue, Intv, Outcome)
  Figures 17-19: fig17..19 Local SHAP Waterfall Plots (Issue, Intv, Outcome)
  Figures 20-23: fig20..23 Descriptive Frequency Bar Charts (Organic vs Predicted)
  Figures 24-29: fig24..29 Adjusted Standardized Residual Heatmaps (6 pairs)
  Figure 30  : fig30_sankey_iio_flow.png
  Figures 31-34: fig31..34 Bootstrap CIs & Robustness Sensitivity Plots

All typography: 100% Times New Roman, pure white background, academic palette.

Group   : Syed Moosa Raza, Ahmad Shahzad, Noman Ali, Ahmad Ameen,
          Muzammil Jabbar, and M. Ali Rasheed
Course  : Marketing Research — Final Project
Advisor : Mr. Waqas | COMSATS University Islamabad, Sahiwal Campus
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.path import Path as MplPath
import seaborn as sns

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

INTERM_DIR = Path(r"D:\Research\FINAL_WORKING_AND_AUDIT_SP23-BCS-136\intermediate")
CHART_DIR = Path(r"D:\Research\FINAL_WORKING_AND_AUDIT_SP23-BCS-136\charts")
CHART_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "mathtext.fontset": "stix",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})

TARGET_DISPLAY = {
    "IIO_Issue": "IIO Issue",
    "IIO_Intervention": "IIO Intervention",
    "IIO_Outcome": "IIO Outcome",
}

CAT_DISPLAY = {
    "Digital_Services": "Digital Services",
    "Electronics": "Electronics",
    "Fashion_Apparel": "Fashion & Apparel",
    "Home_Kitchen": "Home & Kitchen",
    "Beauty_Care": "Beauty & Care",
    "General_Ecommerce": "General E-Commerce",
}

SHAP_LABEL_MAP = {
    "categorical: Category": "Categorical: Retail Vertical",
    "categorical: Channel_Name": "Categorical: Channel",
    "categorical: Comment_Length_Tier": "Categorical: Length Tier",
    "numeric: Roman_Urdu_Hits": "Numeric: Roman-Urdu Cues",
    "numeric: Has_Roman_Urdu": "Numeric: Roman-Urdu Present",
    "numeric: Word_Count": "Numeric: Word Count",
    "numeric: Char_Length": "Numeric: Character Length",
    "numeric: Digit_Ratio": "Numeric: Digit Ratio",
    "numeric: Uppercase_Ratio": "Numeric: Uppercase Ratio",
    "numeric: Avg_Word_Length": "Numeric: Avg. Word Length",
    "numeric: Like_Count": "Numeric: Like Count",
    "numeric: Reply_Count": "Numeric: Reply Count",
    "numeric: Exclamation_Count": "Numeric: Exclamation Count",
    "numeric: Question_Count": "Numeric: Question Count",
    "numeric: Emoji_Count": "Numeric: Emoji Count",
    "numeric: Has_Emoji": "Numeric: Emoji Present",
    "numeric: Has_URL": "Numeric: URL Present",
    "numeric: Mention_Count": "Numeric: Mention Count",
}


def pretty_shap_feat(name: str) -> str:
    if name in SHAP_LABEL_MAP:
        return SHAP_LABEL_MAP[name]
    if name.startswith("word: "):
        return "Word: " + name[6:]
    if name.startswith("numeric: "):
        return "Numeric: " + name[9:].replace("_", " ")
    if name.startswith("categorical: "):
        return "Categorical: " + name[13:].replace("_", " ")
    return name


def pretty_pair(pair: str) -> str:
    return pair.replace("Record_Origin", "Record Origin").replace(" x ", " \u00d7 ")


def pretty_contrast_short(contrast: str) -> str:
    head = contrast.split(" vs ")[0].strip()
    mapping = {
        "IIO-5 Pre-Purchase Doubt": "IIO-5 Pre-Purchase Doubt",
        "IIO-1/3 Platform Manipulation": "IIO-1/3 Platform Manip.",
        "IIO-2 Counterfeit / False Spec": "IIO-2 Counterfeit / Spec",
    }
    return mapping.get(head, head)


def clear_old_charts() -> None:
    removed = 0
    for old in CHART_DIR.glob("*.png"):
        old.unlink()
        removed += 1
    print(f"  Cleared {removed} previous PNG(s) in {CHART_DIR}")


# ---------------------------------------------------------------------------
# FIGURE 1: PROPOSED THREE-COLUMN IIO THEORETICAL FRAMEWORK (SINGLE-PANEL)
# ---------------------------------------------------------------------------
def make_fig01_theoretical_framework() -> None:
    s5_n = len(pd.read_csv(INTERM_DIR / "sheet5_combined_complete.csv", encoding="utf-8-sig"))
    fig, ax = plt.subplots(figsize=(14.5, 8.2), facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    ax.text(50, 59.3, "Proposed Issue\u2013Intervention\u2013Outcome (IIO) Theoretical Framework",
            ha="center", va="center", fontsize=14.5, fontweight="bold", color="#000000")
    ax.text(50, 56.6, f"Conceptualizing Manipulated E-Commerce Review Discourse in YouTube Viewer Comments (N = {s5_n:,})",
            ha="center", va="center", fontsize=10.2, style="italic", color="#222222")

    cols = [
        (4, 28, "COLUMN 1: ISSUES\n(Independent Variables \u2014 X)"),
        (36, 28, "COLUMN 2: INTERVENTIONS\n(Mediating Variables \u2014 M)"),
        (68, 28, "COLUMN 3: OUTCOMES\n(Dependent Variables \u2014 Y)"),
    ]
    for x0, w, hdr in cols:
        rect = FancyBboxPatch((x0, 48.0), w, 5.8, boxstyle="round,pad=0.3,rounding_size=0.6",
                              facecolor="#E8E8E8", edgecolor="#000000", linewidth=1.3, zorder=3)
        ax.add_patch(rect)
        ax.text(x0 + w / 2, 50.9, hdr, ha="center", va="center",
                fontsize=9.8, fontweight="bold", color="#000000", zorder=4)

    issues = [
        "IIO-1: Biased Paid Sponsorship\n& Promotional Misguidance",
        "IIO-2: Counterfeit / Replica Goods\n& False Specification Claims",
        "IIO-3: Bot Astroturfing &\nManipulated Comment Section",
        "IIO-4: Rating-Reality Contradiction\n& Concealed Product Defect",
        "IIO-5: Pre-Purchase Legitimacy Doubt\n& Comparative Scam Risk",
    ]
    intervs = [
        "INT-1: Independent Unsponsored\nVerification & Disclosure Audit",
        "INT-2: Seller Authenticity Check\n& Refund / Return Escalation",
        "INT-3: Bot-Pattern Filtering &\nVerified-Buyer Cross-Check",
        "INT-4: Critical Review Filtering\n& Warranty / Replacement Claim",
        "INT-5: Peer Community Q&A &\nSide-by-Side Spec Verification",
    ]
    outcs = [
        "OUT-1: Informed Buyer Protection\n& Reduced Hype-Driven Regret",
        "OUT-2: Financial Loss Recovery\n& Counterfeit Avoidance",
        "OUT-3: Restored Comment Credibility\n& Scam Awareness",
        "OUT-4: Defect Accountability &\nReduced Post-Purchase Loss",
        "OUT-5: High-Confidence Decision\n& Scam Prevention",
    ]

    ys = [40.0, 32.2, 24.4, 16.6, 8.8]
    bh, bw = 5.6, 28.0
    for row_i, y0 in enumerate(ys):
        for x0, txt_list, fc in [(4.0, issues, "#FFFFFF"), (36.0, intervs, "#F7F7F7"), (68.0, outcs, "#FFFFFF")]:
            box = FancyBboxPatch((x0, y0), bw, bh, boxstyle="round,pad=0.25,rounding_size=0.5",
                                 facecolor=fc, edgecolor="#000000", linewidth=0.95, zorder=3)
            ax.add_patch(box)
            ax.text(x0 + bw / 2, y0 + bh / 2, txt_list[row_i],
                    ha="center", va="center", fontsize=8.3, color="#000000", zorder=4)
        yc = y0 + bh / 2
        ax.add_patch(FancyArrowPatch((32.3, yc), (35.7, yc),
                                     arrowstyle="-|>", mutation_scale=13, lw=1.35, color="#000000", zorder=2))
        ax.add_patch(FancyArrowPatch((64.3, yc), (67.7, yc),
                                     arrowstyle="-|>", mutation_scale=13, lw=1.35, color="#000000", zorder=2))

    for i_s, i_t in [(1, 3), (3, 1), (4, 1), (3, 4), (0, 4)]:
        ax.add_patch(FancyArrowPatch((32.3, ys[i_s] + bh / 2), (35.7, ys[i_t] + bh / 2),
                                     arrowstyle="-|>", mutation_scale=9, lw=0.65, color="#666666",
                                     linestyle=(0, (3, 2)), alpha=0.65, zorder=1))
    for i_s, i_t in [(1, 0), (1, 3), (3, 1), (3, 4), (4, 1)]:
        ax.add_patch(FancyArrowPatch((64.3, ys[i_s] + bh / 2), (67.7, ys[i_t] + bh / 2),
                                     arrowstyle="-|>", mutation_scale=9, lw=0.65, color="#666666",
                                     linestyle=(0, (3, 2)), alpha=0.65, zorder=1))

    ax.text(34.0, 46.5, "Path a\n(MNLogit)", ha="center", va="bottom",
            fontsize=8.3, fontweight="bold", style="italic", color="#000000")
    ax.text(66.0, 46.5, "Path b\n(MNLogit)", ha="center", va="bottom",
            fontsize=8.3, fontweight="bold", style="italic", color="#000000")

    ax.plot([18.0, 18.0, 82.0, 82.0], [8.3, 4.9, 4.9, 7.8],
            color="#000000", lw=1.25, linestyle="--", zorder=2)
    ax.annotate("", xy=(82.0, 8.4), xytext=(82.0, 7.3),
                arrowprops=dict(arrowstyle="-|>", color="#000000", lw=1.25), zorder=2)
    ax.text(50.0, 4.9, "  Direct Path c' (Issue \u2192 Outcome, controlling for Intervention)  ",
            ha="center", va="center", fontsize=8.8, fontweight="bold", style="italic",
            bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="none"), zorder=5)

    ax.text(50, 2.2,
            "Controls: Retail Vertical (Category), Standardized Word Count, and Roman-Urdu Indicator.  "
            "Indirect Pathway = Path a \u00d7 b (Counterfactual g-Computation; Non-Causal Narrated Associations).\n"
            "Theoretical Grounding: Filieri et al., 2023; Hajek et al., 2023; Harrison-Walker & Jiang, 2023; "
            "M\u00f6ller et al., 2024; Nugroho & Wang, 2024; Rom\u00e1n et al., 2023, 2024; Rynarzewska & Pelletier, 2025; Zhao et al., 2025.",
            ha="center", va="center", fontsize=7.9, color="#222222")

    ax.plot([4, 7], [55.2, 55.2], color="#000000", lw=1.35)
    ax.text(7.5, 55.2, "Primary construct linkage", va="center", fontsize=7.8)
    ax.plot([26, 29], [55.2, 55.2], color="#666666", lw=0.8, linestyle=(0, (3, 2)))
    ax.text(29.5, 55.2, "Cross-construct pathway", va="center", fontsize=7.8)
    ax.plot([49, 52], [55.2, 55.2], color="#000000", lw=1.25, linestyle="--")
    ax.text(52.5, 55.2, "Direct Path c' (controlling for Mediator)", va="center", fontsize=7.8)

    fig.tight_layout(pad=0.4)
    fig.savefig(CHART_DIR / "fig01_theoretical_framework.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  saved fig01_theoretical_framework.png")


# ---------------------------------------------------------------------------
# FIGURES 2-10: MULTICLASS OvR ROC CURVES (9 STANDALONE SINGLE-PANEL FIGURES)
# ---------------------------------------------------------------------------
def make_figs02_to_10_roc() -> None:
    with open(INTERM_DIR / "roc_curves.json", encoding="utf-8") as f:
        roc_data = json.load(f)
    pal = sns.color_palette("colorblind", 5)

    specs = [
        ("fig02_roc_issue_rf.png", "IIO_Issue", "Random Forest"),
        ("fig03_roc_issue_xgb.png", "IIO_Issue", "XGBoost"),
        ("fig04_roc_issue_catboost.png", "IIO_Issue", "CatBoost"),
        ("fig05_roc_intervention_rf.png", "IIO_Intervention", "Random Forest"),
        ("fig06_roc_intervention_xgb.png", "IIO_Intervention", "XGBoost"),
        ("fig07_roc_intervention_catboost.png", "IIO_Intervention", "CatBoost"),
        ("fig08_roc_outcome_rf.png", "IIO_Outcome", "Random Forest"),
        ("fig09_roc_outcome_xgb.png", "IIO_Outcome", "XGBoost"),
        ("fig10_roc_outcome_catboost.png", "IIO_Outcome", "CatBoost"),
    ]
    for fname, tgt, mdl in specs:
        info = roc_data[tgt][mdl]
        fig, ax = plt.subplots(figsize=(8.4, 5.0), facecolor="white")
        for ki, c in enumerate(info["curves"]):
            ax.plot(c["fpr"], c["tpr"], lw=2.0, color=pal[ki % 5],
                    label=f"{c['class_label']} (AUC = {c['auc']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1.0, label="Chance Diagonal (0.500)")
        mac = f"{info['macro_auc']:.4f}" if info["macro_auc"] is not None else "n/a"
        ax.set_title(
            f"Multiclass One-vs-Rest ROC Curve: {TARGET_DISPLAY[tgt]} \u2014 {mdl}\n"
            f"20% Video-Grouped Held-Out Test Set (OvR Macro AUC = {mac})",
            fontweight="bold", fontsize=11.0, pad=10
        )
        ax.set_xlabel("False Positive Rate", fontsize=10.2)
        ax.set_ylabel("True Positive Rate", fontsize=10.2)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.grid(alpha=0.25, linestyle=":")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white",
                  edgecolor="#CCCCCC", framealpha=0.95)
        fig.tight_layout()
        fig.savefig(CHART_DIR / fname, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  saved {fname}")


# ---------------------------------------------------------------------------
# FIGURES 11-13: CONFUSION MATRICES (3 STANDALONE SINGLE-PANEL HEATMAPS)
#   Each cell displays BOTH integer raw count AND row-normalized recall,
#   shaded by row-normalized recall [0, 1] with a clean colorbar.
# ---------------------------------------------------------------------------
def make_figs11_to_13_confusion_matrices() -> None:
    bench = pd.read_csv(INTERM_DIR / "ml_benchmark_observed.csv", encoding="utf-8-sig")
    cm_df = pd.read_csv(INTERM_DIR / "ml_confusion_matrices.csv", encoding="utf-8-sig")

    specs = [
        ("fig11_cm_issue_rf.png", "IIO_Issue"),
        ("fig12_cm_intervention_catboost.png", "IIO_Intervention"),
        ("fig13_cm_outcome_xgb.png", "IIO_Outcome"),
    ]
    for fname, tgt in specs:
        win_row = bench[bench["Target"] == tgt].sort_values("Test_F1_Macro", ascending=False).iloc[0]
        win_m = str(win_row["Model"])
        sub = cm_df[(cm_df["Target"] == tgt) & (cm_df["Model"] == win_m)].copy()
        lbls = [str(x) for x in sub["Actual_Class"].tolist()]
        pred_cols = [f"Pred: {l}" for l in lbls]
        mat = sub[pred_cols].fillna(0).values.astype(int)
        short_l = [l.split(" ", 1)[0] for l in lbls]

        rs = mat.sum(axis=1, keepdims=True)
        rs_safe = np.where(rs == 0, 1, rs)
        norm_mat = mat / rs_safe

        annot_cells = np.empty(mat.shape, dtype=object)
        for ri in range(mat.shape[0]):
            for ci in range(mat.shape[1]):
                if rs[ri, 0] == 0:
                    annot_cells[ri, ci] = f"{mat[ri, ci]}\n(\u2014)"
                else:
                    annot_cells[ri, ci] = f"{mat[ri, ci]}\n({norm_mat[ri, ci]*100:.1f}%)"

        fig, ax = plt.subplots(figsize=(8.6, 5.1), facecolor="white")
        sns.heatmap(
            norm_mat, annot=annot_cells, fmt="", cmap="Greys", vmin=0.0, vmax=1.0,
            ax=ax, linewidths=0.7, linecolor="white",
            xticklabels=short_l, yticklabels=lbls,
            annot_kws={"fontsize": 9.2},
            cbar_kws={"label": "Row-Normalized Recall", "fraction": 0.042, "pad": 0.03},
        )
        ax.set_title(
            f"Confusion Matrix: {TARGET_DISPLAY[tgt]} \u2014 {win_m}\n"
            f"20% Held-Out Video Test Set (Test n = {int(mat.sum())}; Macro-F1 = {float(win_row['Test_F1_Macro']):.4f})",
            fontweight="bold", fontsize=11.0, pad=10
        )
        ax.set_xlabel("Predicted Class", fontsize=10.2, labelpad=6)
        ax.set_ylabel("Actual Class", fontsize=10.2, labelpad=6)
        plt.setp(ax.get_xticklabels(), rotation=18, ha="right", fontsize=9.2)
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8.8)
        fig.tight_layout()
        fig.savefig(CHART_DIR / fname, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  saved {fname}")


# ---------------------------------------------------------------------------
# FIGURES 14-16: GLOBAL SHAP BEESWARMS (3 STANDALONE SINGLE-PANEL FIGURES)
# ---------------------------------------------------------------------------
def make_figs14_to_16_shap_beeswarm() -> None:
    with open(INTERM_DIR / "shap_beeswarm.json", encoding="utf-8") as f:
        bs_data = json.load(f)
    cmap = plt.cm.RdBu_r

    specs = [
        ("fig14_shap_beeswarm_issue.png", "IIO_Issue"),
        ("fig15_shap_beeswarm_intervention.png", "IIO_Intervention"),
        ("fig16_shap_beeswarm_outcome.png", "IIO_Outcome"),
    ]
    for idx_s, (fname, tgt) in enumerate(specs):
        info = bs_data[tgt]
        rng = np.random.RandomState(42 + idx_s)
        sv = np.asarray(info["shap_values"], dtype=float)
        fv = np.asarray(info["feature_values"], dtype=float)
        fnames = [pretty_shap_feat(fn) for fn in info["feature_names"]]
        ord_i = np.argsort(np.abs(sv).mean(axis=0))
        sv = sv[:, ord_i]
        fv = fv[:, ord_i]
        fnames = [fnames[i] for i in ord_i]

        fig, ax = plt.subplots(figsize=(9.0, 5.3), facecolor="white")
        for j in range(sv.shape[1]):
            vals = fv[:, j]
            vmin, vmax = np.nanpercentile(vals, 2), np.nanpercentile(vals, 98)
            norm_v = np.clip((vals - vmin) / (vmax - vmin), 0, 1) if vmax > vmin else np.full_like(vals, 0.5)
            jitter = rng.uniform(-0.24, 0.24, size=len(vals))
            ax.scatter(sv[:, j], j + jitter, c=norm_v, cmap=cmap, s=24, alpha=0.82,
                       edgecolors="none", rasterized=True)

        ax.axvline(0, color="#000000", lw=1.0, linestyle="-", zorder=2)
        ax.set_yticks(range(len(fnames)))
        ax.set_yticklabels(fnames, fontsize=9.2)
        xlabel_bs = (
            "SHAP Value (impact on predicted probability)"
            if info["winner"] == "Random Forest"
            else "SHAP Value (impact on log-odds / margin)"
        )
        ax.set_xlabel(xlabel_bs, fontsize=10.0)
        ax.set_title(
            f"Global SHAP Beeswarm: {TARGET_DISPLAY[tgt]} \u2014 {info['winner']}\n"
            f"Focal Class: {info['class_label']} (Held-Out Test n = {info['n_test']})",
            fontweight="bold", fontsize=11.0, pad=10
        )
        ax.grid(axis="x", alpha=0.24, linestyle=":")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        sm_obj = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
        sm_obj.set_array([])
        cbar = fig.colorbar(sm_obj, ax=ax, fraction=0.032, pad=0.03, aspect=28)
        cbar.set_ticks([0.0, 1.0])
        cbar.set_ticklabels(["Low / Absent", "High / Present"])
        cbar.set_label("Feature Value", fontsize=9.8)

        fig.tight_layout()
        fig.savefig(CHART_DIR / fname, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  saved {fname}")


# ---------------------------------------------------------------------------
# FIGURES 17-19: LOCAL SHAP WATERFALLS (3 STANDALONE SINGLE-PANEL FIGURES)
# ---------------------------------------------------------------------------
def make_figs17_to_19_shap_waterfall() -> None:
    with open(INTERM_DIR / "shap_waterfall.json", encoding="utf-8") as f:
        wf_data = json.load(f)

    specs = [
        ("fig17_shap_waterfall_issue.png", "IIO_Issue"),
        ("fig18_shap_waterfall_intervention.png", "IIO_Intervention"),
        ("fig19_shap_waterfall_outcome.png", "IIO_Outcome"),
    ]
    for fname, tgt in specs:
        info = wf_data[tgt]
        feats = list(info["features"])
        vals = np.asarray(info["values"], dtype=float)
        bv = float(info["base_value"])
        fx = float(info["final_value"])

        feats_rev = [pretty_shap_feat(f) for f in feats[::-1]]
        vals_rev = vals[::-1]
        cum = bv
        starts = []
        for v in vals_rev:
            starts.append(cum)
            cum += v
        y_pos = np.arange(len(feats_rev))
        colors = ["#B22222" if v >= 0 else "#1E5F8C" for v in vals_rev]

        fig, ax = plt.subplots(figsize=(8.8, 5.2), facecolor="white")
        span = max(0.05, float(np.ptp([bv, fx, *(starts), *(np.array(starts) + vals_rev)])))
        for i in range(len(feats_rev)):
            ax.barh(y_pos[i], vals_rev[i], left=starts[i], height=0.62,
                    color=colors[i], edgecolor="#000000", linewidth=0.4, zorder=3)
            if i < len(feats_rev) - 1:
                ax.plot([starts[i] + vals_rev[i], starts[i] + vals_rev[i]],
                        [y_pos[i] + 0.31, y_pos[i + 1] - 0.31], color="#666666", lw=0.7, linestyle=":")
            if vals_rev[i] >= 0:
                tx = starts[i] + vals_rev[i] + 0.025 * span
                ha = "left"
            else:
                tx = starts[i] + vals_rev[i] - 0.025 * span
                ha = "right"
            ax.text(tx, y_pos[i], f"{vals_rev[i]:+.2f}", va="center", ha=ha, fontsize=8.8, color="#000000",
                    bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.85), zorder=5)

        ax.axvline(bv, color="#444444", lw=1.1, linestyle="--", zorder=2, label=f"Base E[f(x)] = {bv:.3f}")
        ax.axvline(fx, color="#000000", lw=1.3, linestyle="-", zorder=2, label=f"Output f(x) = {fx:.3f}")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f[:40] for f in feats_rev], fontsize=9.0)
        all_x = np.concatenate([[bv, fx], np.array(starts), np.array(starts) + vals_rev])
        pad_x = max(0.14, float(np.ptp(all_x)) * 0.25)
        ax.set_xlim(all_x.min() - pad_x * 0.65, all_x.max() + pad_x)
        xlabel_wf = (
            "Model Output (Predicted Probability)"
            if info["winner"] == "Random Forest"
            else "Model Output (Log-Odds / Margin)"
        )
        ax.set_xlabel(xlabel_wf, fontsize=10.0)
        true_code = str(info["true_class"]).split(" ", 1)[0]
        cat_disp = CAT_DISPLAY.get(str(info["category"]), str(info["category"]).replace("_", " "))
        ax.set_title(
            f"Local SHAP Waterfall: {TARGET_DISPLAY[tgt]} \u2014 {info['winner']}\n"
            f"Pred: {info['pred_class']} (P = {info['pred_prob']:.3f}) | True: {true_code} | Residual = 0.0e+00",
            fontweight="bold", fontsize=10.6, pad=10
        )
        ax.text(0.5, -0.155, f"Held-Out Comment ID: {info['comment_id']}  |  Retail Vertical: {cat_disp}",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.4, style="italic", color="#333333")
        ax.legend(loc="lower right", fontsize=8.6, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.94)
        ax.grid(axis="x", alpha=0.22, linestyle=":")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        fig.tight_layout()
        fig.subplots_adjust(bottom=0.17)
        fig.savefig(CHART_DIR / fname, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  saved {fname}")


# ---------------------------------------------------------------------------
# FIGURES 20-23: DESCRIPTIVE BAR CHARTS (4 STANDALONE SINGLE-PANEL FIGURES)
# ---------------------------------------------------------------------------
def make_figs20_to_23_descriptives() -> None:
    s5 = pd.read_csv(INTERM_DIR / "sheet5_combined_complete.csv", encoding="utf-8-sig")
    N = len(s5)
    specs = [
        ("fig20_desc_issue.png", "IIO_Issue_Short", f"IIO Issue Distribution (Organic vs. Predicted, N = {N:,})"),
        ("fig21_desc_intervention.png", "IIO_Intervention_Short", f"IIO Intervention Distribution (Organic vs. Predicted, N = {N:,})"),
        ("fig22_desc_outcome.png", "IIO_Outcome_Short", f"IIO Outcome Distribution (Organic vs. Predicted, N = {N:,})"),
        ("fig23_desc_category.png", "Category", f"YouTube E-Commerce Vertical (Category) Distribution (Organic vs. Predicted, N = {N:,})"),
    ]
    for fname, col, title in specs:
        ct = pd.crosstab(s5[col], s5["Record_Origin"])
        for req in ("Organic", "Predicted"):
            if req not in ct.columns:
                ct[req] = 0
        ct = ct[["Organic", "Predicted"]]
        ct["Total"] = ct.sum(axis=1)
        ct = ct.sort_values("Total", ascending=True)
        y = np.arange(len(ct))

        fig, ax = plt.subplots(figsize=(8.2, 4.6), facecolor="white")
        ax.barh(y, ct["Organic"], color="#1F1F1F", edgecolor="black", lw=0.45,
                label=f"Organic (n = {int(ct['Organic'].sum())})")
        ax.barh(y, ct["Predicted"], left=ct["Organic"], color="#A6A6A6", edgecolor="black", lw=0.45,
                label=f"Predicted (n = {int(ct['Predicted'].sum())})")
        xmax = float(ct["Total"].max()) * 1.25
        ax.set_xlim(0, xmax)
        for yi, tot in enumerate(ct["Total"]):
            ax.text(tot + xmax * 0.014, yi, f"{int(tot)} ({tot/N*100:.1f}%)",
                    va="center", ha="left", fontsize=9.2, color="#000000")
        ax.set_yticks(y)
        ax.set_yticklabels([CAT_DISPLAY.get(str(i), str(i).replace("_", " ")) for i in ct.index], fontsize=9.5)
        ax.set_xlabel("Number of Comments", fontsize=10.2)
        ax.set_title(title, fontweight="bold", fontsize=11.2, pad=9)
        ax.legend(loc="lower right", fontsize=9.0, frameon=True, facecolor="white", edgecolor="#CCCCCC")
        ax.grid(axis="x", alpha=0.24, linestyle=":")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(CHART_DIR / fname, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  saved {fname}")


# ---------------------------------------------------------------------------
# FIGURES 24-29: CHI-SQUARE RESIDUAL HEATMAPS (6 STANDALONE FIGURES)
# ---------------------------------------------------------------------------
def make_figs24_to_29_chi2_residuals() -> None:
    chi_df = pd.read_csv(INTERM_DIR / "stat_chisquare_cramersv.csv", encoding="utf-8-sig")
    pr_df = pd.read_csv(INTERM_DIR / "stat_pairwise_residuals.csv", encoding="utf-8-sig")
    specs = [
        ("fig24_res_issue_intervention.png", "Issue x Intervention"),
        ("fig25_res_intervention_outcome.png", "Intervention x Outcome"),
        ("fig26_res_issue_outcome.png", "Issue x Outcome"),
        ("fig27_res_category_issue.png", "Category x Issue"),
        ("fig28_res_category_intervention.png", "Category x Intervention"),
        ("fig29_res_origin_intervention.png", "Record_Origin x Intervention"),
    ]
    for fname, pair in specs:
        sub = pr_df[pr_df["Pair"] == pair]
        piv = sub.pivot(index="Row", columns="Col", values="Adj_Std_Residual_z")
        piv.index = [CAT_DISPLAY.get(str(x), str(x)) for x in piv.index]
        piv.columns = [CAT_DISPLAY.get(str(x), str(x)) for x in piv.columns]
        lim = max(3.0, float(np.abs(piv.values).max()))
        r_info = chi_df[chi_df["Pair"] == pair].iloc[0]

        h_fig = 4.5 if piv.shape[0] <= 2 else 5.1
        w_fig = 8.2 if piv.shape[0] <= 2 else 8.8
        fig, ax = plt.subplots(figsize=(w_fig, h_fig), facecolor="white")
        sns.heatmap(
            piv, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-lim, vmax=lim,
            ax=ax, linewidths=0.6, linecolor="white", annot_kws={"fontsize": 9.2},
            cbar_kws={"label": "Adjusted Standardized Residual (z)", "fraction": 0.042, "pad": 0.03},
        )
        ax.set_title(
            f"Adjusted Standardized Residuals: {pretty_pair(pair)}\n"
            f"\u03c7\u00b2({int(r_info['df'])}, N = {int(r_info['N'])}) = {float(r_info['Chi_Square']):,.2f}, "
            f"p {r_info['p_formatted']}, Cram\u00e9r's V = {float(r_info['Cramers_V']):.4f} ({r_info['Effect_Size']})",
            fontweight="bold", fontsize=10.8, pad=10
        )
        plt.setp(ax.get_xticklabels(), rotation=26, ha="right", fontsize=8.8)
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8.8)
        ax.set_xlabel("")
        ax.set_ylabel("")
        fig.tight_layout()
        fig.savefig(CHART_DIR / fname, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  saved {fname}")


# ---------------------------------------------------------------------------
# FIGURE 30: THREE-STAGE IIO TRAJECTORY SANKEY DIAGRAM (SINGLE-PANEL)
# ---------------------------------------------------------------------------
def make_fig30_sankey() -> None:
    s5 = pd.read_csv(INTERM_DIR / "sheet5_combined_complete.csv", encoding="utf-8-sig")
    N = len(s5)
    ISS, INT, OUT = "IIO_Issue_Short", "IIO_Intervention_Short", "IIO_Outcome_Short"

    def ribbon(ax, x0, y0a, y0b, x1, y1a, y1b, color, alpha=0.40):
        cx = (x0 + x1) / 2
        v = [(x0, y0a), (cx, y0a), (cx, y1a), (x1, y1a),
             (x1, y1b), (cx, y1b), (cx, y0b), (x0, y0b), (x0, y0a)]
        c = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
        ax.add_patch(mpatches.PathPatch(MplPath(v, c), facecolor=color, edgecolor="none", alpha=alpha, zorder=1))

    f12 = s5.groupby([ISS, INT]).size().reset_index(name="n")
    f23 = s5.groupby([INT, OUT]).size().reset_index(name="n")
    s1, s2, s3 = s5[ISS].value_counts(), s5[INT].value_counts(), s5[OUT].value_counts()
    GAP = 0.020

    def stack(ser):
        pos, y = {}, 0.0
        for k, v in ser.items():
            h = v / float(N) * (1.0 - GAP * (len(ser) + 1))
            y += GAP
            pos[k] = (y, y + h)
            y += h
        return pos

    P1, P2, P3 = stack(s1), stack(s2), stack(s3)
    pal = sns.color_palette("colorblind", max(len(P1), 5))
    cmap_i = {k: pal[i % len(pal)] for i, k in enumerate(P1)}

    fig, ax = plt.subplots(figsize=(16.5, 9.8), facecolor="white")
    X0, X1, X2, BW = 0.06, 0.50, 0.94, 0.032

    for pos, x, ser in [(P1, X0, s1), (P2, X1, s2), (P3, X2, s3)]:
        for k, (a, b) in pos.items():
            fc = cmap_i.get(k, "#505050") if ser is s1 else "#4A4A4A"
            ax.add_patch(mpatches.Rectangle((x - BW / 2, a), BW, b - a,
                                            facecolor=fc, edgecolor="black", lw=0.65, zorder=3))

    c1 = {k: v[0] for k, v in P1.items()}
    c2i = {k: v[0] for k, v in P2.items()}
    for _, r in f12.sort_values("n", ascending=False).iterrows():
        h1 = r["n"] / float(N) * (1.0 - GAP * (len(P1) + 1))
        h2 = r["n"] / float(N) * (1.0 - GAP * (len(P2) + 1))
        ribbon(ax, X0 + BW / 2, c1[r[ISS]], c1[r[ISS]] + h1, X1 - BW / 2, c2i[r[INT]], c2i[r[INT]] + h2, cmap_i[r[ISS]])
        c1[r[ISS]] += h1
        c2i[r[INT]] += h2

    dom = f12.loc[f12.groupby(INT)["n"].idxmax()].set_index(INT)[ISS].to_dict()
    c2o = {k: v[0] for k, v in P2.items()}
    c3 = {k: v[0] for k, v in P3.items()}
    for _, r in f23.sort_values("n", ascending=False).iterrows():
        h2 = r["n"] / float(N) * (1.0 - GAP * (len(P2) + 1))
        h3 = r["n"] / float(N) * (1.0 - GAP * (len(P3) + 1))
        ribbon(ax, X1 + BW / 2, c2o[r[INT]], c2o[r[INT]] + h2, X2 - BW / 2, c3[r[OUT]], c3[r[OUT]] + h3,
               cmap_i.get(dom.get(r[INT]), "#777777"))
        c2o[r[INT]] += h2
        c3[r[OUT]] += h3

    for pos, x, ha, ser in [(P1, X0, "left", s1), (P2, X1, "center", s2), (P3, X2, "right", s3)]:
        items = sorted([(k, (a + b) / 2.0) for k, (a, b) in pos.items()], key=lambda z: z[1])
        ys = [z[1] for z in items]
        min_dy = 0.068
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < min_dy:
                ys[i] = ys[i - 1] + min_dy
        if ys and ys[-1] > 0.99:
            shift = ys[-1] - 0.99
            ys = [y - shift for y in ys]
            for i in range(len(ys) - 2, -1, -1):
                if ys[i + 1] - ys[i] < min_dy:
                    ys[i] = ys[i + 1] - min_dy
        for (k, orig_y), ly in zip(items, ys):
            xx = x + BW / 2 + 0.010 if ha == "left" else (x - BW / 2 - 0.010 if ha == "right" else x)
            if abs(ly - orig_y) > 0.015:
                bx = x + BW / 2 if ha == "left" else (x - BW / 2 if ha == "right" else x)
                ax.plot([bx, xx], [orig_y, ly], color="#555555", lw=0.65, zorder=4)
            ax.text(xx, ly, f"{k}\n{ser[k]:,} ({ser[k]/N*100:.1f}%)", ha=ha, va="center", fontsize=8.3,
                    zorder=5, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#BBBBBB", lw=0.45, alpha=0.94))

    for x, lbl in [(X0, "STAGE 1\nIIO Issue (IV)"), (X1, "STAGE 2\nIIO Intervention (Mediator)"), (X2, "STAGE 3\nIIO Outcome (DV)")]:
        ax.text(x, 1.055, lbl, ha="center", va="bottom", fontsize=11.0, fontweight="bold")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.13)
    ax.axis("off")
    ax.set_title(f"Three-Stage IIO Trajectory Sankey Diagram \u2014 Combined Complete Dataset (N = {N:,})",
                 fontsize=13.5, fontweight="bold", pad=18)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "fig30_sankey_iio_flow.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  saved fig30_sankey_iio_flow.png")


# ---------------------------------------------------------------------------
# FIGURES 31-34: BOOTSTRAP CIs & SENSITIVITY (4 STANDALONE SINGLE-PANEL FIGURES)
# ---------------------------------------------------------------------------
def make_figs31_to_34_bootstrap_sensitivity() -> None:
    s5_n = len(pd.read_csv(INTERM_DIR / "sheet5_combined_complete.csv", encoding="utf-8-sig"))
    med_b = pd.read_csv(INTERM_DIR / "stat_bootstrap_mediation.csv", encoding="utf-8-sig")
    cv_ml = pd.read_csv(INTERM_DIR / "stat_bootstrap_cv_ml.csv", encoding="utf-8-sig")
    sens_oc = pd.read_csv(INTERM_DIR / "stat_sensitivity_organic_cat.csv", encoding="utf-8-sig")
    sens_sp = pd.read_csv(INTERM_DIR / "stat_sensitivity_alt_splits.csv", encoding="utf-8-sig")

    # Figure 31: Top Indirect (Mediated) Effects — 1,000 Bootstrap Resamples
    top_med = med_b.reindex(med_b["Indirect_Effect_ACME"].abs().sort_values(ascending=False).index).head(10).iloc[::-1]
    lbls_m = [f"{pretty_contrast_short(r['Contrast_vs_Ref'])} \u2192 {r['Outcome_Category'].split(' ')[0]}" for _, r in top_med.iterrows()]
    ym = np.arange(len(top_med))
    fig, ax = plt.subplots(figsize=(8.4, 5.2), facecolor="white")
    ax.errorbar(
        top_med["Indirect_Effect_ACME"], ym,
        xerr=[np.maximum(0, top_med["Indirect_Effect_ACME"] - top_med["ACME_CI95_Low"]),
              np.maximum(0, top_med["ACME_CI95_High"] - top_med["Indirect_Effect_ACME"])],
        fmt="o", color="#1A1A1A", capsize=4.0, markersize=6.0, lw=1.4
    )
    ax.axvline(0, color="#666666", lw=1.1, linestyle="--")
    ax.set_yticks(ym)
    ax.set_yticklabels(lbls_m, fontsize=9.2)
    ax.set_xlabel("Counterfactual Indirect Effect (ACME) & 95% Bootstrap CI", fontsize=10.2)
    ax.set_title("Top Indirect (Mediated) Effects \u2014 1,000 Stratified Bootstrap Resamples",
                 fontweight="bold", fontsize=11.2, pad=10)
    ax.grid(axis="x", alpha=0.25, linestyle=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "fig31_boot_mediation_acme.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  saved fig31_boot_mediation_acme.png")

    # Figure 32: Cramér's V: Combined 95% Bootstrap CI vs. Organic-Only
    cv_sub = cv_ml[cv_ml["Analysis"] == "Cramer's V"].reset_index(drop=True)
    yb = np.arange(len(cv_sub))
    fig, ax = plt.subplots(figsize=(8.2, 4.8), facecolor="white")
    ax.errorbar(
        cv_sub["Point_Estimate"], yb - 0.12,
        xerr=[np.maximum(0, cv_sub["Point_Estimate"] - cv_sub["CI95_Low"]),
              np.maximum(0, cv_sub["CI95_High"] - cv_sub["Point_Estimate"])],
        fmt="s", color="#1A1A1A", capsize=4.0, markersize=6.0, lw=1.4,
        label=f"Combined (N = {s5_n:,}) + 95% Bootstrap CI"
    )
    org_map = sens_oc.set_index("Pair")["Organic_V"].to_dict()
    org_vals = [org_map.get(p, np.nan) for p in cv_sub["Entity"]]
    ax.scatter(org_vals, yb + 0.14, marker="^", s=58, color="#777777",
               edgecolors="black", lw=0.7, label="Organic-Only (n = 68)")
    ax.set_yticks(yb)
    ax.set_yticklabels([pretty_pair(str(e)) for e in cv_sub["Entity"]], fontsize=9.4)
    ax.set_xlabel("Cram\u00e9r's V Effect Size", fontsize=10.2)
    ax.set_title("Cram\u00e9r's V Sensitivity: Combined 95% Bootstrap CI vs. Organic-Only",
                 fontweight="bold", fontsize=11.2, pad=26)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=9.0,
              frameon=False)
    ax.grid(axis="x", alpha=0.25, linestyle=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "fig32_boot_cramersv_sensitivity.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  saved fig32_boot_cramersv_sensitivity.png")

    # Figure 33: Zero-Imputation ML Macro-F1 — 1,000 Bootstrap Resamples
    ml_sub = cv_ml[(cv_ml["Analysis"] == "ML Held-Out Video Test") & (cv_ml["Statistic"] == "Macro-F1")].reset_index(drop=True)
    yc = np.arange(len(ml_sub))
    ml_ent_lbls = [
        str(e).replace("IIO_Issue", "IIO Issue").replace("IIO_Intervention", "IIO Intervention").replace("IIO_Outcome", "IIO Outcome").replace(" | ", " \u2014 ")
        for e in ml_sub["Entity"]
    ]
    fig, ax = plt.subplots(figsize=(8.4, 5.2), facecolor="white")
    ax.errorbar(
        ml_sub["Point_Estimate"], yc,
        xerr=[np.maximum(0, ml_sub["Point_Estimate"] - ml_sub["CI95_Low"]),
              np.maximum(0, ml_sub["CI95_High"] - ml_sub["Point_Estimate"])],
        fmt="o", color="#1A1A1A", capsize=3.8, markersize=5.8, lw=1.4
    )
    ax.set_yticks(yc)
    ax.set_yticklabels(ml_ent_lbls, fontsize=9.2)
    ax.set_xlabel("Held-Out Video Test Macro-F1 (95% Bootstrap CI)", fontsize=10.2)
    ax.set_title("Zero-Imputation ML Held-Out Macro-F1 \u2014 1,000 Bootstrap Resamples",
                 fontweight="bold", fontsize=11.2, pad=10)
    ax.grid(axis="x", alpha=0.25, linestyle=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "fig33_boot_ml_macro_f1.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  saved fig33_boot_ml_macro_f1.png")

    # Figure 34: Alternative Video-Grouped Train/Test Split Sensitivity (IIO Intervention)
    conds = list(dict.fromkeys(sens_sp["Split_Condition"].tolist()))
    pal_m = sns.color_palette("colorblind", 3)
    fig, ax = plt.subplots(figsize=(8.2, 4.8), facecolor="white")
    for mi, m_name in enumerate(["Random Forest", "XGBoost", "CatBoost"]):
        sub_m = sens_sp[sens_sp["Model"] == m_name].set_index("Split_Condition")
        vals = [sub_m.loc[c, "F1_Macro"] if c in sub_m.index else np.nan for c in conds]
        ax.plot(range(len(conds)), vals, "o-", lw=2.0, markersize=6.8, color=pal_m[mi], label=m_name)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([c.replace("Video Split ", "") for c in conds], rotation=12, ha="right", fontsize=9.2)
    ax.set_ylabel("Held-Out Macro-F1", fontsize=10.2)
    ax.set_xlabel("Video-Grouped Train/Test Split Configuration (Zero Video_ID Overlap)", fontsize=10.2)
    ax.set_title("Alternative Video-Grouped Train/Test Split Sensitivity (IIO Intervention)",
                 fontweight="bold", fontsize=11.2, pad=10)
    ax.legend(loc="best", fontsize=9.2, frameon=True, facecolor="white", edgecolor="#CCCCCC")
    ax.grid(alpha=0.25, linestyle=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "fig34_sens_alt_video_splits.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  saved fig34_sens_alt_video_splits.png")


def main() -> None:
    print("=" * 88)
    print("SCRIPT 05 | GENERATING ALL 34 STANDALONE SINGLE-PANEL 300-DPI FIGURES (TIMES NEW ROMAN)")
    print("=" * 88)
    clear_old_charts()
    make_fig01_theoretical_framework()
    make_figs02_to_10_roc()
    make_figs11_to_13_confusion_matrices()
    make_figs14_to_16_shap_beeswarm()
    make_figs17_to_19_shap_waterfall()
    make_figs20_to_23_descriptives()
    make_figs24_to_29_chi2_residuals()
    make_fig30_sankey()
    make_figs31_to_34_bootstrap_sensitivity()
    n_png = len(list(CHART_DIR.glob("*.png")))
    assert n_png == 34, f"Expected 34 standalone PNGs, found {n_png}"
    print(f"SCRIPT 05 COMPLETE — {n_png} standalone single-panel 300-DPI PNGs saved to {CHART_DIR}")


if __name__ == "__main__":
    main()
