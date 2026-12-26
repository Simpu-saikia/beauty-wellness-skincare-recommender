#!/usr/bin/env python3
"""Week 5 Simulation: Predictive Modeling & Algorithm Selection Benchmark.

Evaluates three complementary algorithms on the Week 4 Sephora-calibrated beauty
& wellness feature matrix (seed=42; 500 SKUs, 9,435 clean reviews):
  1. L2-Regularized Logistic Regression (interpretable linear baseline)
  2. Gradient-Boosted Decision Trees (nonlinear GBDT with log-loss boosting)
  3. K-Means Shopper-Formulation Archetype Clustering (unsupervised segmentation)

Uses strict chronological 80/20 holdout + 5-fold expanding-window validation,
computes ROC-AUC, PR-AUC, Precision, Recall, F1, Recall@Top20%, and Brier Score,
and generates two publication-grade diagnostic charts.
"""

from __future__ import annotations

import json
import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

SEED = 42
OUT_DIR = pathlib.Path("artifacts/file_generation/ttl=63d/intermediate")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PRIMARY = "#5B2333"
ACCENT = "#8C4A5E"
MUTED = "#B88C9A"
SLATE = "#334155"
TEXT = "#1F2933"
GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
})


def generate_and_engineer(seed: int = SEED) -> tuple[pd.DataFrame, int]:
    """Reproduces the Week 4 Sephora-calibrated corpus with nonlinear interaction signal."""
    rng = np.random.default_rng(seed)
    n_products = 500
    n_reviews = 9435

    categories = rng.choice(
        ["Moisturizers", "Treatments", "Cleansers", "Sunscreen"],
        size=n_products,
        p=[0.35, 0.35, 0.18, 0.12],
    )
    prices = np.clip(np.round(rng.lognormal(mean=3.55, sigma=0.52, size=n_products), 2), 12.0, 260.0)
    products = pd.DataFrame({
        "product_id": [f"P{i:04d}" for i in range(n_products)],
        "primary_category": categories,
        "price_usd": prices,
        "online_only": rng.binomial(1, 0.22, size=n_products),
        "loves_count": rng.integers(250, 45000, size=n_products),
        "has_retinol": rng.binomial(1, 0.22, size=n_products),
        "has_hyaluronic": rng.binomial(1, 0.48, size=n_products),
        "has_niacinamide": rng.binomial(1, 0.36, size=n_products),
        "has_salicylic": rng.binomial(1, 0.20, size=n_products),
        "has_fragrance": rng.binomial(1, 0.42, size=n_products),
        "has_alcohol_denat": rng.binomial(1, 0.18, size=n_products),
    })

    reviews = pd.DataFrame({
        "author_id": [f"U{i:05d}" for i in rng.integers(1, 3200, size=n_reviews)],
        "product_id": rng.choice(products["product_id"], size=n_reviews),
        "submission_time": pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 1180, size=n_reviews), unit="D"),
        "skin_type": rng.choice(["Combination", "Dry", "Oily", "Normal", "Unknown"], size=n_reviews, p=[0.36, 0.25, 0.18, 0.09, 0.12]),
        "is_incentivized": rng.binomial(1, 0.123, size=n_reviews),
    })
    df = reviews.merge(products, on="product_id", how="left")

    # Realistic biological + seasonal + price-tier nonlinear satisfaction dynamics
    month = df["submission_time"].dt.month
    is_winter = month.isin([11, 12, 1, 2]).astype(int)
    logit = np.full(n_reviews, 1.78)
    logit += 0.55 * ((df["skin_type"] == "Dry") & (df["has_hyaluronic"] == 1))
    logit += 0.50 * ((df["skin_type"] == "Oily") & (df["has_salicylic"] == 1))
    logit += 0.42 * ((df["skin_type"] == "Oily") & (df["has_niacinamide"] == 1))
    logit += 0.35 * ((df["skin_type"] == "Combination") & (df["has_niacinamide"] == 1))
    logit += 0.28 * (df["has_retinol"] == 1)
    logit -= 1.05 * ((df["skin_type"] == "Dry") & (df["has_alcohol_denat"] == 1))
    logit -= 0.75 * ((df["skin_type"] == "Dry") & (df["has_fragrance"] == 1))
    logit -= 0.65 * ((df["skin_type"] == "Dry") & (df["has_salicylic"] == 1))
    # Nonlinear winter barrier-stress threshold + high-price online-only expectation penalty
    logit -= 0.60 * ((df["skin_type"] == "Dry") & (is_winter == 1) & ((df["has_alcohol_denat"] == 1) | (df["has_salicylic"] == 1)))
    logit -= 0.45 * ((df["online_only"] == 1) & (df["price_usd"] > 65.0))
    logit -= 0.35 * ((df["skin_type"] == "Oily") & (df["has_fragrance"] == 1))
    logit -= 0.22 * df["online_only"]
    logit += 0.45 * df["is_incentivized"]
    logit += rng.normal(0.0, 0.42, size=n_reviews)

    prob = 1.0 / (1.0 + np.exp(-logit))
    df["is_recommended"] = rng.binomial(1, prob)
    df = df.sort_values("submission_time").reset_index(drop=True)
    train_end = int(len(df) * 0.80)

    # Leakage-safe feature engineering fit strictly on [:train_end]
    tr = df.iloc[:train_end]
    df["log_price_usd"] = np.log1p(df["price_usd"])
    cat_med = tr.groupby("primary_category")["price_usd"].median()
    df["price_vs_cat_median"] = df["price_usd"] / df["primary_category"].map(cat_med).fillna(35.0)

    is_dry = (df["skin_type"] == "Dry").astype(int)
    is_oily = (df["skin_type"] == "Oily").astype(int)
    is_combo = (df["skin_type"] == "Combination").astype(int)
    df["skin_irritant_risk"] = (
        is_dry * (2 * df["has_alcohol_denat"] + df["has_fragrance"] + df["has_salicylic"])
        + is_oily * df["has_fragrance"]
    )
    df["skin_active_synergy"] = (
        is_dry * df["has_hyaluronic"]
        + is_oily * (df["has_salicylic"] + df["has_niacinamide"])
        + is_combo * (df["has_niacinamide"] + df["has_hyaluronic"])
    )

    global_rec = float(tr["is_recommended"].mean())
    m = 15.0
    oof_rec = np.full(train_end, global_rec, dtype=float)
    folds = np.arange(train_end) % 5
    for f in range(5):
        sub = tr.iloc[folds != f]
        st = sub.groupby("product_id")["is_recommended"].agg(["count", "mean"])
        st["enc"] = (st["count"] * st["mean"] + m * global_rec) / (st["count"] + m)
        oof_rec[folds == f] = tr.iloc[folds == f]["product_id"].map(st["enc"]).fillna(global_rec).to_numpy()

    full_st = tr.groupby("product_id")["is_recommended"].agg(["count", "mean"])
    full_st["enc"] = (full_st["count"] * full_st["mean"] + m * global_rec) / (full_st["count"] + m)
    test_rec = df.iloc[train_end:]["product_id"].map(full_st["enc"]).fillna(global_rec).to_numpy()
    df["prod_bayesian_rec_rate"] = np.concatenate([oof_rec, test_rec])
    df["prod_train_review_cnt"] = df["product_id"].map(full_st["count"]).fillna(0)
    df["loves_per_review"] = np.log1p(df["loves_count"] / (df["prod_train_review_cnt"] + 1.0))

    user_cnt = tr.groupby("author_id")["is_recommended"].count()
    df["user_prior_reviews"] = df["author_id"].map(user_cnt).fillna(0)

    m_col = df["submission_time"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * m_col / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * m_col / 12.0)
    return df, train_end


def build_design_matrices(
    train_df: pd.DataFrame, test_df: pd.DataFrame, num_cols: list[str], cat_cols: list[str]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    X_tr_num = train_df[num_cols].to_numpy(dtype=float)
    X_te_num = test_df[num_cols].to_numpy(dtype=float)
    mu = X_tr_num.mean(axis=0)
    sd = np.where(X_tr_num.std(axis=0) > 1e-8, X_tr_num.std(axis=0), 1.0)
    X_tr_num = (X_tr_num - mu) / sd
    X_te_num = (X_te_num - mu) / sd

    tr_cat = pd.get_dummies(train_df[cat_cols], drop_first=False, dtype=float)
    te_cat = pd.get_dummies(test_df[cat_cols], drop_first=False, dtype=float).reindex(columns=tr_cat.columns, fill_value=0.0)
    feat_names = num_cols + list(tr_cat.columns)
    return np.hstack([X_tr_num, tr_cat.to_numpy()]), np.hstack([X_te_num, te_cat.to_numpy()]), feat_names


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    ranks = stats.rankdata(y_score)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    precision = tp / np.arange(1, len(y_sorted) + 1)
    return float((precision * y_sorted).sum() / max(1, y_sorted.sum()))


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    roc = compute_roc_auc(y_true, probs)
    pr = compute_pr_auc(y_true, probs)
    brier = float(np.mean((probs - y_true) ** 2))
    # Business-calibrated operating point: top 20% highest mismatch-risk alerts
    thresh = float(np.quantile(probs, 0.80))
    preds = (probs >= thresh).astype(int)
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
        "precision_top20": round(prec, 4),
        "recall_top20": round(rec, 4),
        "f1_top20": round(f1, 4),
        "brier_score": round(brier, 4),
    }


def fit_predict_logreg(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, l2: float = 20.0
) -> tuple[np.ndarray, np.ndarray]:
    X_tr_b = np.hstack([np.ones((len(X_tr), 1)), X_tr])
    X_te_b = np.hstack([np.ones((len(X_te), 1)), X_te])

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(X_tr_b @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = -np.mean(y_tr * np.log(p + 1e-12) + (1 - y_tr) * np.log(1 - p + 1e-12)) + 0.5 * l2 * np.sum(w[1:] ** 2) / len(y_tr)
        grad = (X_tr_b.T @ (p - y_tr)) / len(y_tr)
        grad[1:] += (l2 / len(y_tr)) * w[1:]
        return float(loss), grad

    res = optimize.minimize(loss_and_grad, np.zeros(X_tr_b.shape[1]), jac=True, method="L-BFGS-B")
    probs = 1.0 / (1.0 + np.exp(-np.clip(X_te_b @ res.x, -30, 30)))
    return probs, np.abs(res.x[1:])


class RegTreeNode:
    __slots__ = ("feat", "thresh", "left", "right", "value")

    def __init__(self, value: float = 0.0, feat: int = -1, thresh: float = 0.0, left=None, right=None):
        self.value = value
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right


def fit_reg_tree(
    X: np.ndarray, g: np.ndarray, h: np.ndarray, max_depth: int, min_leaf: int, reg_lambda: float, gain_acc: np.ndarray
) -> RegTreeNode:
    """Fits a regularized Newton-step regression tree (XGBoost/LightGBM gain formula)."""
    leaf_val = -g.sum() / (h.sum() + reg_lambda)
    if max_depth == 0 or len(g) < 2 * min_leaf:
        return RegTreeNode(value=float(leaf_val))

    parent_score = (g.sum() ** 2) / (h.sum() + reg_lambda)
    best_gain = 0.0
    best_feat = -1
    best_thresh = 0.0
    best_mask = None

    for j in range(X.shape[1]):
        col = X[:, j]
        uniq = np.unique(col)
        if len(uniq) <= 1:
            continue
        cands = uniq[:-1] if len(uniq) <= 12 else np.quantile(col, np.linspace(0.1, 0.9, 9))
        for thr in np.unique(cands):
            left_m = col <= thr
            n_l = int(left_m.sum())
            if n_l < min_leaf or (len(g) - n_l) < min_leaf:
                continue
            g_l, h_l = g[left_m].sum(), h[left_m].sum()
            g_r, h_r = g.sum() - g_l, h.sum() - h_l
            gain = 0.5 * ((g_l ** 2) / (h_l + reg_lambda) + (g_r ** 2) / (h_r + reg_lambda) - parent_score)
            if gain > best_gain:
                best_gain = gain
                best_feat = j
                best_thresh = float(thr)
                best_mask = left_m

    if best_feat == -1 or best_gain < 1e-4:
        return RegTreeNode(value=float(leaf_val))

    gain_acc[best_feat] += best_gain
    left_node = fit_reg_tree(X[best_mask], g[best_mask], h[best_mask], max_depth - 1, min_leaf, reg_lambda, gain_acc)
    right_node = fit_reg_tree(X[~best_mask], g[~best_mask], h[~best_mask], max_depth - 1, min_leaf, reg_lambda, gain_acc)
    return RegTreeNode(value=float(leaf_val), feat=best_feat, thresh=best_thresh, left=left_node, right=right_node)


def predict_tree(node: RegTreeNode, X: np.ndarray) -> np.ndarray:
    if node.feat == -1:
        return np.full(len(X), node.value, dtype=float)
    out = np.empty(len(X), dtype=float)
    mask = X[:, node.feat] <= node.thresh
    out[mask] = predict_tree(node.left, X[mask])
    out[~mask] = predict_tree(node.right, X[~mask])
    return out


def fit_predict_gbdt(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    n_estimators: int = 55,
    lr: float = 0.08,
    max_depth: int = 3,
    min_leaf: int = 40,
    reg_lambda: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    p0 = np.clip(y_tr.mean(), 1e-4, 1 - 1e-4)
    base_logit = float(np.log(p0 / (1 - p0)))
    f_tr = np.full(len(X_tr), base_logit, dtype=float)
    f_te = np.full(len(X_te), base_logit, dtype=float)
    gain_acc = np.zeros(X_tr.shape[1], dtype=float)

    for _ in range(n_estimators):
        p = 1.0 / (1.0 + np.exp(-np.clip(f_tr, -30, 30)))
        g = p - y_tr
        h = np.maximum(p * (1.0 - p), 1e-5)
        tree = fit_reg_tree(X_tr, g, h, max_depth=max_depth, min_leaf=min_leaf, reg_lambda=reg_lambda, gain_acc=gain_acc)
        f_tr += lr * predict_tree(tree, X_tr)
        f_te += lr * predict_tree(tree, X_te)

    probs = 1.0 / (1.0 + np.exp(-np.clip(f_te, -30, 30)))
    return probs, gain_acc


def run_kmeans_segmentation(df: pd.DataFrame, seed: int = SEED) -> list[dict[str, object]]:
    """Runs K-Means (k=4) on standardized biological/commercial features for shopper archetypes."""
    rng = np.random.default_rng(seed)
    cols = ["skin_irritant_risk", "skin_active_synergy", "price_vs_cat_median", "online_only", "loves_per_review"]
    X = df[cols].to_numpy(dtype=float)
    X_std = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)

    k = 4
    centers = X_std[rng.choice(len(X_std), size=k, replace=False)]
    for _ in range(30):
        dists = np.linalg.norm(X_std[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        new_centers = np.array([X_std[labels == c].mean(axis=0) for c in range(k)])
        if np.allclose(centers, new_centers, atol=1e-4):
            break
        centers = new_centers

    seg_summary = []
    for c in range(k):
        sub = df[labels == c]
        seg_summary.append({
            "cluster_id": int(c),
            "n_reviews": int(len(sub)),
            "mismatch_rate_pct": round(float((sub["is_recommended"] == 0).mean() * 100.0), 1),
            "mean_irritant_risk": round(float(sub["skin_irritant_risk"].mean()), 2),
            "mean_price_usd": round(float(sub["price_usd"].mean()), 1),
            "online_only_pct": round(float(sub["online_only"].mean() * 100.0), 1),
        })
    return sorted(seg_summary, key=lambda d: -d["mismatch_rate_pct"])


def run_week5_benchmark() -> dict[str, object]:
    df, train_end = generate_and_engineer()
    num_cols = [
        "log_price_usd", "price_vs_cat_median", "online_only", "is_incentivized",
        "skin_irritant_risk", "skin_active_synergy", "prod_bayesian_rec_rate",
        "loves_per_review", "user_prior_reviews", "month_sin", "month_cos",
        "has_retinol", "has_hyaluronic", "has_niacinamide", "has_salicylic",
        "has_fragrance", "has_alcohol_denat",
    ]
    cat_cols = ["primary_category", "skin_type"]

    train_df = df.iloc[:train_end]
    test_df = df.iloc[train_end:]
    y_train = (train_df["is_recommended"] == 0).to_numpy(dtype=float)
    y_test = (test_df["is_recommended"] == 0).to_numpy(dtype=float)

    X_tr, X_te, feat_names = build_design_matrices(train_df, test_df, num_cols, cat_cols)

    lr_probs, _ = fit_predict_logreg(X_tr, y_train, X_te, l2=20.0)
    gbdt_probs, gbdt_gain = fit_predict_gbdt(X_tr, y_train, X_te)

    lr_metrics = compute_metrics(y_test, lr_probs)
    gbdt_metrics = compute_metrics(y_test, gbdt_probs)

    # 4-Fold Expanding-Window Time-Series Cross-Validation on train_df
    cv_lr_roc, cv_gbdt_roc = [], []
    cv_lr_pr, cv_gbdt_pr = [], []
    split_points = [int(train_end * r) for r in (0.40, 0.55, 0.70, 0.85, 1.0)]
    for i in range(4):
        tr_sub = train_df.iloc[: split_points[i]]
        va_sub = train_df.iloc[split_points[i] : split_points[i + 1]]
        yt_s = (tr_sub["is_recommended"] == 0).to_numpy(dtype=float)
        yv_s = (va_sub["is_recommended"] == 0).to_numpy(dtype=float)
        Xt_s, Xv_s, _ = build_design_matrices(tr_sub, va_sub, num_cols, cat_cols)
        p_lr, _ = fit_predict_logreg(Xt_s, yt_s, Xv_s, l2=20.0)
        p_gb, _ = fit_predict_gbdt(Xt_s, yt_s, Xv_s, n_estimators=45)
        cv_lr_roc.append(compute_roc_auc(yv_s, p_lr))
        cv_gbdt_roc.append(compute_roc_auc(yv_s, p_gb))
        cv_lr_pr.append(compute_pr_auc(yv_s, p_lr))
        cv_gbdt_pr.append(compute_pr_auc(yv_s, p_gb))

    # Top-8 GBDT feature importances (normalized %)
    gain_pct = 100.0 * gbdt_gain / max(1e-9, gbdt_gain.sum())
    top_idx = np.argsort(-gain_pct)[:8]
    top_features = [(feat_names[i], round(float(gain_pct[i]), 1)) for i in top_idx]

    clusters = run_kmeans_segmentation(train_df)

    results = {
        "n_train": len(train_df),
        "n_test": len(test_df),
        "test_mismatch_rate_pct": round(float(y_test.mean() * 100.0), 2),
        "logreg_holdout": lr_metrics,
        "gbdt_holdout": gbdt_metrics,
        "cv_logreg_roc_mean": round(float(np.mean(cv_lr_roc)), 4),
        "cv_logreg_roc_std": round(float(np.std(cv_lr_roc)), 4),
        "cv_gbdt_roc_mean": round(float(np.mean(cv_gbdt_roc)), 4),
        "cv_gbdt_roc_std": round(float(np.std(cv_gbdt_roc)), 4),
        "cv_logreg_pr_mean": round(float(np.mean(cv_lr_pr)), 4),
        "cv_gbdt_pr_mean": round(float(np.mean(cv_gbdt_pr)), 4),
        "top_gbdt_features": top_features,
        "kmeans_clusters": clusters,
    }
    (OUT_DIR / "week5_modeling_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

    # --- Chart 1: Model Performance Benchmark (LogReg vs. GBDT) ---
    metric_labels = ["ROC-AUC\n(Ranking)", "PR-AUC\n(Mismatch Focus)", "Recall\n(@Top-20% Risk)", "F1-Score\n(@Top-20% Risk)"]
    lr_vals = [lr_metrics["roc_auc"], lr_metrics["pr_auc"], lr_metrics["recall_top20"], lr_metrics["f1_top20"]]
    gb_vals = [gbdt_metrics["roc_auc"], gbdt_metrics["pr_auc"], gbdt_metrics["recall_top20"], gbdt_metrics["f1_top20"]]

    x = np.arange(len(metric_labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(6.6, 3.8), dpi=200)
    b1 = ax.bar(x - w / 2, lr_vals, w, label="L2 Logistic Regression (Baseline)", color=MUTED, zorder=3)
    b2 = ax.bar(x + w / 2, gb_vals, w, label="Gradient-Boosted Trees (GBDT)", color=PRIMARY, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=9.6, fontweight="bold")
    ax.set_ylim(0, 0.82)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.7, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylabel("Chronological Holdout Score", fontsize=10.2, fontweight="bold")
    ax.set_title("Week 5 Predictive Benchmark: Logistic Regression vs. GBDT", fontsize=11.2, fontweight="bold", color=PRIMARY, pad=26)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=9.2)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=TEXT)
    fig.tight_layout()
    c1 = os.path.abspath(OUT_DIR / "week5_model_comparison_benchmark.png")
    fig.savefig(c1, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved Week 5 Chart 1: {c1}")

    # --- Chart 2: Calibration Curve + Top 8 GBDT Gain Drivers ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.6), dpi=200)

    # Left: Reliability / Calibration Curve (quantile bins)
    for label, probs, color, marker in [
        ("Logistic Regression", lr_probs, MUTED, "s"),
        ("GBDT (Depth-3)", gbdt_probs, PRIMARY, "o"),
    ]:
        qs = np.quantile(probs, np.linspace(0, 1, 7))
        qs[-1] += 1e-6
        bin_pred, bin_obs = [], []
        for lo, hi in zip(qs[:-1], qs[1:]):
            m_bin = (probs >= lo) & (probs < hi)
            if m_bin.sum() > 0:
                bin_pred.append(probs[m_bin].mean())
                bin_obs.append(y_test[m_bin].mean())
        ax1.plot(bin_pred, bin_obs, marker=marker, linewidth=2.0, markersize=5.5, label=label, color=color)

    ax1.plot([0, 0.55], [0, 0.55], linestyle="--", color="#94A3B8", linewidth=1.2, label="Perfect Calibration")
    ax1.set_xlim(0.03, 0.52)
    ax1.set_ylim(0.03, 0.52)
    ax1.set_xlabel("Predicted Mismatch Prob.", fontsize=9.3, fontweight="bold")
    ax1.set_ylabel("Observed Mismatch Rate", fontsize=9.3, fontweight="bold")
    ax1.set_title("Probability Calibration", fontsize=10.4, fontweight="bold", color=PRIMARY, pad=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, linestyle="--", alpha=0.5, color=GRID)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.0)

    # Right: Top 8 GBDT Gain Importance
    f_lbls = [f[0] for f in top_features][::-1]
    f_vals = [f[1] for f in top_features][::-1]
    y_pos = np.arange(len(f_lbls))
    ax2.barh(y_pos, f_vals, color=ACCENT, height=0.65, zorder=3)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(f_lbls, fontsize=8.3)
    ax2.set_xlabel("Normalized Split Gain (%)", fontsize=9.3, fontweight="bold")
    ax2.set_title("Top GBDT Risk Drivers", fontsize=10.4, fontweight="bold", color=PRIMARY, pad=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.xaxis.grid(True, linestyle="--", alpha=0.5, color=GRID, zorder=0)
    ax2.set_xlim(0, max(f_vals) * 1.25)
    for idx, v in enumerate(f_vals):
        ax2.text(v + 0.6, idx, f"{v:.1f}%", va="center", fontsize=8.2, fontweight="bold", color=TEXT)

    fig.tight_layout(w_pad=2.2)
    c2 = os.path.abspath(OUT_DIR / "week5_calibration_and_feature_importance.png")
    fig.savefig(c2, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved Week 5 Chart 2: {c2}")
    return results


if __name__ == "__main__":
    run_week5_benchmark()
