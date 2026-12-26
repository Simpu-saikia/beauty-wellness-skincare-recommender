#!/usr/bin/env python3
"""Week 4 Simulation: Exploratory Data Analysis (EDA) & Feature Engineering.

Runs a reproducible EDA and feature engineering workflow on a Sephora-calibrated
beauty & wellness dataset (seed=42; 500 SKUs, 9,435 clean reviews), computes
SciPy statistical tests, constructs domain-specific biological/behavioral/market
features with out-of-fold (OOF) Bayesian target encoding, benchmarks raw vs.
engineered predictive performance (ROC-AUC / PR-AUC) on a chronological holdout
split, and generates two diagnostic visualizations.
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
TEXT = "#1F2933"
GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
})


def generate_clean_beauty_corpus(seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generates a Sephora-calibrated preprocessed dataset with realistic biological signal."""
    rng = np.random.default_rng(seed)
    n_products = 500
    n_reviews = 9435

    categories = rng.choice(["Moisturizers", "Treatments", "Cleansers", "Sunscreen"], size=n_products, p=[0.35, 0.35, 0.18, 0.12])
    prices = np.clip(np.round(rng.lognormal(mean=3.55, sigma=0.52, size=n_products), 2), 12.0, 260.0)
    has_retinol = rng.binomial(1, 0.22, size=n_products)
    has_hyaluronic = rng.binomial(1, 0.48, size=n_products)
    has_niacinamide = rng.binomial(1, 0.36, size=n_products)
    has_salicylic = rng.binomial(1, 0.20, size=n_products)
    has_fragrance = rng.binomial(1, 0.42, size=n_products)
    has_alcohol_denat = rng.binomial(1, 0.18, size=n_products)
    online_only = rng.binomial(1, 0.22, size=n_products)
    loves_count = rng.integers(250, 45000, size=n_products)

    products = pd.DataFrame({
        "product_id": [f"P{i:04d}" for i in range(n_products)],
        "primary_category": categories,
        "price_usd": prices,
        "online_only": online_only,
        "loves_count": loves_count,
        "has_retinol": has_retinol,
        "has_hyaluronic": has_hyaluronic,
        "has_niacinamide": has_niacinamide,
        "has_salicylic": has_salicylic,
        "has_fragrance": has_fragrance,
        "has_alcohol_denat": has_alcohol_denat,
    })

    prod_ids = rng.choice(products["product_id"], size=n_reviews)
    skin_types = rng.choice(["Combination", "Dry", "Oily", "Normal", "Unknown"], size=n_reviews, p=[0.36, 0.25, 0.18, 0.09, 0.12])
    is_incentivized = rng.binomial(1, 0.123, size=n_reviews)
    timestamps = pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 1180, size=n_reviews), unit="D")

    reviews = pd.DataFrame({
        "author_id": [f"U{i:05d}" for i in rng.integers(1, 3200, size=n_reviews)],
        "product_id": prod_ids,
        "submission_time": timestamps,
        "skin_type": skin_types,
        "is_incentivized": is_incentivized,
    })

    df = reviews.merge(products, on="product_id", how="left")

    logit = np.full(n_reviews, 1.75)
    logit += 0.55 * ((df["skin_type"] == "Dry") & (df["has_hyaluronic"] == 1))
    logit += 0.50 * ((df["skin_type"] == "Oily") & (df["has_salicylic"] == 1))
    logit += 0.42 * ((df["skin_type"] == "Oily") & (df["has_niacinamide"] == 1))
    logit += 0.35 * ((df["skin_type"] == "Combination") & (df["has_niacinamide"] == 1))
    logit += 0.30 * (df["has_retinol"] == 1)
    logit -= 1.05 * ((df["skin_type"] == "Dry") & (df["has_alcohol_denat"] == 1))
    logit -= 0.75 * ((df["skin_type"] == "Dry") & (df["has_fragrance"] == 1))
    logit -= 0.65 * ((df["skin_type"] == "Dry") & (df["has_salicylic"] == 1))
    logit -= 0.35 * ((df["skin_type"] == "Oily") & (df["has_fragrance"] == 1))
    logit -= 0.25 * df["online_only"]
    logit += 0.45 * df["is_incentivized"]
    logit += rng.normal(0.0, 0.45, size=n_reviews)

    prob = 1.0 / (1.0 + np.exp(-logit))
    df["is_recommended"] = rng.binomial(1, prob)
    df["rating"] = np.where(
        df["is_recommended"] == 1,
        rng.choice([4, 5], size=n_reviews, p=[0.26, 0.74]),
        rng.choice([1, 2, 3], size=n_reviews, p=[0.40, 0.36, 0.24]),
    )
    return products, df.sort_values("submission_time").reset_index(drop=True)


def engineer_features(df: pd.DataFrame, train_end: int) -> pd.DataFrame:
    """Engineers biological interactions, behavioral, market, and cyclical features."""
    out = df.copy()
    train_slice = out.iloc[:train_end].copy()

    out["log_price_usd"] = np.log1p(out["price_usd"])
    cat_medians = train_slice.groupby("primary_category")["price_usd"].median()
    out["price_vs_cat_median"] = out["price_usd"] / out["primary_category"].map(cat_medians).fillna(35.0)

    is_dry = (out["skin_type"] == "Dry").astype(int)
    is_oily = (out["skin_type"] == "Oily").astype(int)
    is_combo = (out["skin_type"] == "Combination").astype(int)

    out["skin_irritant_risk"] = (
        is_dry * (2 * out["has_alcohol_denat"] + out["has_fragrance"] + out["has_salicylic"])
        + is_oily * out["has_fragrance"]
    )
    out["skin_active_synergy"] = (
        is_dry * out["has_hyaluronic"]
        + is_oily * (out["has_salicylic"] + out["has_niacinamide"])
        + is_combo * (out["has_niacinamide"] + out["has_hyaluronic"])
    )

    # Leakage-safe Out-of-Fold (OOF) Bayesian Target Encoding on train, full-train map on test
    global_rec = float(train_slice["is_recommended"].mean())
    m = 15.0
    oof_rec = np.full(train_end, global_rec, dtype=float)
    fold_ids = np.arange(train_end) % 5
    for fold in range(5):
        tr_mask = fold_ids != fold
        va_mask = fold_ids == fold
        tr_sub = train_slice.iloc[tr_mask]
        st = tr_sub.groupby("product_id")["is_recommended"].agg(["count", "mean"])
        st["enc"] = (st["count"] * st["mean"] + m * global_rec) / (st["count"] + m)
        oof_rec[va_mask] = train_slice.iloc[va_mask]["product_id"].map(st["enc"]).fillna(global_rec).to_numpy()

    full_st = train_slice.groupby("product_id")["is_recommended"].agg(["count", "mean"])
    full_st["enc"] = (full_st["count"] * full_st["mean"] + m * global_rec) / (full_st["count"] + m)
    test_rec = out.iloc[train_end:]["product_id"].map(full_st["enc"]).fillna(global_rec).to_numpy()
    out["prod_bayesian_rec_rate"] = np.concatenate([oof_rec, test_rec])

    out["prod_train_review_cnt"] = out["product_id"].map(full_st["count"]).fillna(0)
    out["loves_per_review"] = np.log1p(out["loves_count"] / (out["prod_train_review_cnt"] + 1.0))

    user_cnt = train_slice.groupby("author_id")["rating"].count()
    out["user_prior_reviews"] = out["author_id"].map(user_cnt).fillna(0)

    month = out["submission_time"].dt.month
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)

    return out


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney U rank statistic."""
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    ranks = stats.rankdata(y_score)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average Precision (PR-AUC) computed over sorted predicted probabilities."""
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    precision = tp / np.arange(1, len(y_sorted) + 1)
    return float((precision * y_sorted).sum() / max(1, y_sorted.sum()))


def fit_eval_logreg(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    y_train: np.ndarray,
    y_test: np.ndarray,
    l2: float = 20.0,
) -> tuple[float, float]:
    """Fits L2-regularized logistic regression (L-BFGS-B) strictly on train and scores test."""
    X_tr_num = train_df[num_cols].to_numpy(dtype=float)
    X_te_num = test_df[num_cols].to_numpy(dtype=float)
    mu = X_tr_num.mean(axis=0)
    sd = np.where(X_tr_num.std(axis=0) > 1e-8, X_tr_num.std(axis=0), 1.0)
    X_tr_num = (X_tr_num - mu) / sd
    X_te_num = (X_te_num - mu) / sd

    tr_cat = pd.get_dummies(train_df[cat_cols], drop_first=False, dtype=float)
    te_cat = pd.get_dummies(test_df[cat_cols], drop_first=False, dtype=float).reindex(columns=tr_cat.columns, fill_value=0.0)

    X_tr = np.hstack([np.ones((len(train_df), 1)), X_tr_num, tr_cat.to_numpy()])
    X_te = np.hstack([np.ones((len(test_df), 1)), X_te_num, te_cat.to_numpy()])

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(X_tr @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        reg = 0.5 * l2 * np.sum(w[1:] ** 2)
        loss = -np.mean(y_train * np.log(p + 1e-12) + (1 - y_train) * np.log(1 - p + 1e-12)) + reg / len(y_train)
        grad = (X_tr.T @ (p - y_train)) / len(y_train)
        grad[1:] += (l2 / len(y_train)) * w[1:]
        return float(loss), grad

    res = optimize.minimize(loss_and_grad, np.zeros(X_tr.shape[1]), jac=True, method="L-BFGS-B")
    probs = 1.0 / (1.0 + np.exp(-np.clip(X_te @ res.x, -30, 30)))
    return compute_roc_auc(y_test, probs), compute_pr_auc(y_test, probs)


def run_week4_analysis() -> dict[str, object]:
    _, df = generate_clean_beauty_corpus()
    n_rows = len(df)
    train_end = int(n_rows * 0.80)

    rho_price, p_price = stats.spearmanr(df["price_usd"], df["rating"])
    ct_inc = pd.crosstab(df["is_incentivized"], df["is_recommended"])
    chi2_inc, p_inc, _, _ = stats.chi2_contingency(ct_inc)
    ct_chan = pd.crosstab(df["online_only"], df["is_recommended"])
    chi2_chan, p_chan, _, _ = stats.chi2_contingency(ct_chan)

    skin_order = ["Dry", "Combination", "Oily", "Normal"]
    ing_cols = [
        ("has_hyaluronic", "Hyaluronic"),
        ("has_niacinamide", "Niacinamide"),
        ("has_retinol", "Retinol"),
        ("has_salicylic", "Salicylic"),
        ("has_fragrance", "Fragrance"),
        ("has_alcohol_denat", "Alcohol Denat."),
    ]
    heat_data = np.zeros((len(skin_order), len(ing_cols)))
    for r, st in enumerate(skin_order):
        sub = df[df["skin_type"] == st]
        for c, (col, _) in enumerate(ing_cols):
            heat_data[r, c] = sub[sub[col] == 1]["is_recommended"].mean() * 100.0

    fe_df = engineer_features(df, train_end)
    train_df = fe_df.iloc[:train_end]
    test_df = fe_df.iloc[train_end:]

    y_train = (train_df["is_recommended"] == 0).to_numpy(dtype=float)
    y_test = (test_df["is_recommended"] == 0).to_numpy(dtype=float)

    raw_num = ["price_usd", "loves_count", "online_only"]
    raw_cat = ["primary_category", "skin_type"]

    eng_num = [
        "log_price_usd", "price_vs_cat_median", "online_only", "is_incentivized",
        "skin_irritant_risk", "skin_active_synergy", "prod_bayesian_rec_rate",
        "loves_per_review", "user_prior_reviews", "month_sin", "month_cos",
        "has_retinol", "has_hyaluronic", "has_niacinamide", "has_salicylic",
        "has_fragrance", "has_alcohol_denat",
    ]
    eng_cat = ["primary_category", "skin_type"]

    raw_roc, raw_pr = fit_eval_logreg(train_df, test_df, raw_num, raw_cat, y_train, y_test)
    eng_roc, eng_pr = fit_eval_logreg(train_df, test_df, eng_num, eng_cat, y_train, y_test)

    results = {
        "n_clean_reviews": n_rows,
        "overall_rec_rate_pct": round(float(df["is_recommended"].mean() * 100.0), 2),
        "spearman_price_rating_rho": round(float(rho_price), 4),
        "spearman_price_rating_p": round(float(p_price), 4),
        "chi2_incentivized": round(float(chi2_inc), 2),
        "p_incentivized": round(float(p_inc), 6),
        "incentivized_rec_pct": round(float(df[df["is_incentivized"] == 1]["is_recommended"].mean() * 100.0), 2),
        "organic_rec_pct": round(float(df[df["is_incentivized"] == 0]["is_recommended"].mean() * 100.0), 2),
        "chi2_online_only": round(float(chi2_chan), 2),
        "p_online_only": round(float(p_chan), 6),
        "online_only_rec_pct": round(float(df[df["online_only"] == 1]["is_recommended"].mean() * 100.0), 2),
        "omnichannel_rec_pct": round(float(df[df["online_only"] == 0]["is_recommended"].mean() * 100.0), 2),
        "dry_alcohol_rec_pct": round(float(heat_data[0, 5]), 1),
        "dry_hyaluronic_rec_pct": round(float(heat_data[0, 0]), 1),
        "oily_salicylic_rec_pct": round(float(heat_data[2, 3]), 1),
        "raw_roc_auc": round(raw_roc, 4),
        "eng_roc_auc": round(eng_roc, 4),
        "raw_pr_auc": round(raw_pr, 4),
        "eng_pr_auc": round(eng_pr, 4),
        "roc_auc_gain_pct": round((eng_roc - raw_roc) / raw_roc * 100.0, 2),
        "pr_auc_gain_pct": round((eng_pr - raw_pr) / raw_pr * 100.0, 2),
    }
    (OUT_DIR / "week4_eda_fe_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

    # --- Chart 1: Skin-Type x Ingredient Recommendation Rate Heatmap ---
    fig, ax = plt.subplots(figsize=(6.5, 3.7), dpi=200)
    im = ax.imshow(heat_data, cmap="RdPu", aspect="auto", vmin=55, vmax=92)
    ax.set_xticks(np.arange(len(ing_cols)))
    ax.set_xticklabels([lbl for _, lbl in ing_cols], fontsize=9.5, fontweight="bold", rotation=15, ha="right")
    ax.set_yticks(np.arange(len(skin_order)))
    ax.set_yticklabels(skin_order, fontsize=10, fontweight="bold")
    ax.set_title("Simulated EDA: Recommendation Rate (%) by Skin Type × Ingredient", fontsize=11.0, fontweight="bold", color=PRIMARY, pad=12)

    for r in range(len(skin_order)):
        for c in range(len(ing_cols)):
            val = heat_data[r, c]
            txt_color = "white" if val >= 78 else TEXT
            ax.text(c, r, f"{val:.1f}%", ha="center", va="center", fontsize=9.5, fontweight="bold", color=txt_color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Recommendation Rate (%)", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    c1_path = os.path.abspath(OUT_DIR / "week4_skin_ingredient_heatmap.png")
    fig.savefig(c1_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved Week 4 Chart 1: {c1_path}")

    # --- Chart 2: Predictive Lift Comparison (Raw Baseline vs. Engineered Features) ---
    metrics = ["ROC-AUC\n(Overall Discrimination)", "PR-AUC\n(Mismatch Risk Detection)"]
    raw_vals = [raw_roc, raw_pr]
    eng_vals = [eng_roc, eng_pr]

    x = np.arange(len(metrics))
    width = 0.32
    fig, ax = plt.subplots(figsize=(6.5, 3.7), dpi=200)
    b1 = ax.bar(x - width / 2, raw_vals, width, label="Raw Baseline Features (5 cols)", color=MUTED, zorder=3)
    b2 = ax.bar(x + width / 2, eng_vals, width, label="Engineered Bio + Market Features (19 cols)", color=PRIMARY, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10.2, fontweight="bold")
    ax.set_ylim(0, 0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.7, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylabel("Chronological Holdout Score", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_title("Mismatch Prediction Lift: Raw vs. Engineered Feature Set", fontsize=11.5, fontweight="bold", color=PRIMARY, pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=9.2)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold", color=TEXT)

    fig.tight_layout()
    c2_path = os.path.abspath(OUT_DIR / "week4_feature_importance_lift.png")
    fig.savefig(c2_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved Week 4 Chart 2: {c2_path}")
    return results


if __name__ == "__main__":
    run_week4_analysis()
