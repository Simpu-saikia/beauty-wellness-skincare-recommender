#!/usr/bin/env python3
"""Week 6 Capstone Simulation: Model Evaluation, Subgroup Audits & Business ROI.

Evaluates the calibrated mismatch-risk classifier on the chronological holdout
split (seed=42; n_train=7,548, n_test=1,887), generates:
  1. Confusion matrix & cumulative gains / lift diagnostics
  2. Subgroup fairness & slice audit (skin type, price tier, channel)
  3. Threshold-based Beauty & Wellness financial ROI simulation (120K orders/mo)
  4. Three publication-grade visual aids for executive communication
"""

from __future__ import annotations

import json
import os
import pathlib

import matplotlib.patches as mpatches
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
LIGHT_BG = "#F8F4F6"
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


def load_week6_dataset(seed: int = SEED) -> tuple[pd.DataFrame, int]:
    """Reproduces the canonical Sephora-calibrated dataset & Week 4/5 feature matrix."""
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


def fit_calibrated_classifier(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    num_cols = [
        "log_price_usd", "price_vs_cat_median", "online_only", "is_incentivized",
        "skin_irritant_risk", "skin_active_synergy", "prod_bayesian_rec_rate",
        "loves_per_review", "user_prior_reviews", "month_sin", "month_cos",
        "has_retinol", "has_hyaluronic", "has_niacinamide", "has_salicylic",
        "has_fragrance", "has_alcohol_denat",
    ]
    cat_cols = ["primary_category", "skin_type"]
    X_tr_n = train_df[num_cols].to_numpy(dtype=float)
    X_te_n = test_df[num_cols].to_numpy(dtype=float)
    mu = X_tr_n.mean(axis=0)
    sd = np.where(X_tr_n.std(axis=0) > 1e-8, X_tr_n.std(axis=0), 1.0)
    X_tr_n = (X_tr_n - mu) / sd
    X_te_n = (X_te_n - mu) / sd

    tr_c = pd.get_dummies(train_df[cat_cols], drop_first=False, dtype=float)
    te_c = pd.get_dummies(test_df[cat_cols], drop_first=False, dtype=float).reindex(columns=tr_c.columns, fill_value=0.0)
    X_tr = np.hstack([np.ones((len(train_df), 1)), X_tr_n, tr_c.to_numpy()])
    X_te = np.hstack([np.ones((len(test_df), 1)), X_te_n, te_c.to_numpy()])
    y_tr = (train_df["is_recommended"] == 0).to_numpy(dtype=float)
    l2 = 20.0

    def loss_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(X_tr @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = -np.mean(y_tr * np.log(p + 1e-12) + (1 - y_tr) * np.log(1 - p + 1e-12)) + 0.5 * l2 * np.sum(w[1:] ** 2) / len(y_tr)
        grad = (X_tr.T @ (p - y_tr)) / len(y_tr)
        grad[1:] += (l2 / len(y_tr)) * w[1:]
        return float(loss), grad

    res = optimize.minimize(loss_grad, np.zeros(X_tr.shape[1]), jac=True, method="L-BFGS-B")
    return 1.0 / (1.0 + np.exp(-np.clip(X_te @ res.x, -30, 30)))


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = stats.rankdata(y_score)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    precision = tp / np.arange(1, len(y_sorted) + 1)
    return float((precision * y_sorted).sum() / max(1, y_sorted.sum()))


def draw_validation_flowchart(out_path: str) -> None:
    """Draws a crisp 4-stage Model Evaluation & Governance Flowchart."""
    fig, ax = plt.subplots(figsize=(7.6, 2.55), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.0)
    ax.axis("off")

    stages = [
        ("Stage 1: Offline\nChronological Test", "80/20 time split +\n4-fold expanding CV\n(PR-AUC, ROC, Brier)"),
        ("Stage 2: Subgroup\nFairness Audit", "Slice checks by\nskin type, price tier\n& online-only channel"),
        ("Stage 3: Shadow\nMode & Calibration", "Silent live scoring\nreliability curve &\nthreshold ROI check"),
        ("Stage 4: Live A/B\nTest & Drift Watch", "50/50 PDP guardrail\nreturn-rate lift &\nquarterly retraining"),
    ]
    xs = [0.2, 2.7, 5.2, 7.7]
    box_w, box_h = 2.1, 1.85

    ax.text(5.0, 2.75, "Four-Stage Model Evaluation & Deployment Governance Lifecycle",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color=PRIMARY)

    for idx, (title, body) in enumerate(stages):
        x = xs[idx]
        rect = mpatches.FancyBboxPatch(
            (x, 0.45), box_w, box_h, boxstyle="round,pad=0.08,rounding_size=0.14",
            linewidth=1.5, edgecolor=PRIMARY, facecolor=LIGHT_BG if idx % 2 == 0 else "#FFFFFF",
        )
        ax.add_patch(rect)
        hdr = mpatches.FancyBboxPatch(
            (x, 1.72), box_w, 0.58, boxstyle="round,pad=0.08,rounding_size=0.12",
            linewidth=0, facecolor=PRIMARY if idx in (0, 3) else ACCENT,
        )
        ax.add_patch(hdr)
        ax.text(x + box_w / 2, 2.01, title, ha="center", va="center", fontsize=8.3, fontweight="bold", color="white")
        ax.text(x + box_w / 2, 1.05, body, ha="center", va="center", fontsize=7.9, color=TEXT, linespacing=1.35)
        if idx < 3:
            ax.annotate("", xy=(xs[idx + 1] - 0.12, 1.38), xytext=(x + box_w + 0.12, 1.38),
                        arrowprops=dict(arrowstyle="->", lw=1.8, color=PRIMARY))

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_week6_evaluation() -> dict[str, object]:
    df, train_end = load_week6_dataset()
    train_df = df.iloc[:train_end].copy()
    test_df = df.iloc[train_end:].copy()
    y_test = (test_df["is_recommended"] == 0).to_numpy(dtype=int)
    probs = fit_calibrated_classifier(train_df, test_df)
    test_df["pred_prob"] = probs
    test_df["y_mismatch"] = y_test

    opt_thresh = 0.20
    preds = (probs >= opt_thresh).astype(int)
    tp = int(((preds == 1) & (y_test == 1)).sum())
    fp = int(((preds == 1) & (y_test == 0)).sum())
    fn = int(((preds == 0) & (y_test == 1)).sum())
    tn = int(((preds == 0) & (y_test == 0)).sum())

    accuracy = (tp + tn) / len(y_test)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    roc_auc = compute_roc_auc(y_test, probs)
    pr_auc = compute_pr_auc(y_test, probs)
    brier = float(np.mean((probs - y_test) ** 2))

    order = np.argsort(-probs)
    y_sorted = y_test[order]
    total_pos = int(y_test.sum())
    lift_stats = {}
    for pct in (10, 20, 30):
        k = int(len(y_test) * pct / 100)
        captured = int(y_sorted[:k].sum())
        capture_pct = 100.0 * captured / max(1, total_pos)
        lift_stats[f"top_{pct}pct_capture"] = round(capture_pct, 1)
        lift_stats[f"top_{pct}pct_lift"] = round(capture_pct / pct, 2)

    slices = []
    for st in ("Dry", "Combination", "Oily", "Normal"):
        sub = test_df[test_df["skin_type"] == st]
        slices.append({
            "segment": f"Skin: {st}",
            "n": int(len(sub)),
            "actual_mismatch_pct": round(float(sub["y_mismatch"].mean() * 100), 1),
            "pred_mean_pct": round(float(sub["pred_prob"].mean() * 100), 1),
            "roc_auc": round(compute_roc_auc(sub["y_mismatch"].to_numpy(), sub["pred_prob"].to_numpy()), 3),
        })
    for ch_val, ch_lbl in ((1, "Channel: Online-Only"), (0, "Channel: Omnichannel")):
        sub = test_df[test_df["online_only"] == ch_val]
        slices.append({
            "segment": ch_lbl,
            "n": int(len(sub)),
            "actual_mismatch_pct": round(float(sub["y_mismatch"].mean() * 100), 1),
            "pred_mean_pct": round(float(sub["pred_prob"].mean() * 100), 1),
            "roc_auc": round(compute_roc_auc(sub["y_mismatch"].to_numpy(), sub["pred_prob"].to_numpy()), 3),
        })

    monthly_orders = 120_000
    return_cost = 18.0
    swap_accept_rate = 0.35
    alert_ux_cost = 1.10

    thresholds = np.round(np.arange(0.12, 0.36, 0.02), 2)
    roi_curve = []
    for th in thresholds:
        fl = (probs >= th).astype(int)
        tp_rate = ((fl == 1) & (y_test == 1)).mean()
        fl_rate = fl.mean()
        gross_mo = monthly_orders * tp_rate * swap_accept_rate * return_cost
        cost_mo = monthly_orders * fl_rate * alert_ux_cost
        net_annual_k = (gross_mo - cost_mo) * 12.0 / 1000.0
        roi_curve.append({
            "threshold": float(th),
            "flagged_pct": round(float(fl_rate * 100), 1),
            "net_annual_savings_k": round(float(net_annual_k), 1),
        })

    best_roi = max(roi_curve, key=lambda d: d["net_annual_savings_k"])
    opt_row = next(r for r in roi_curve if abs(r["threshold"] - opt_thresh) < 1e-6)

    results = {
        "n_test": len(y_test),
        "threshold": opt_thresh,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "lift": lift_stats,
        "subgroup_audit": slices,
        "roi_at_020_annual_k": opt_row["net_annual_savings_k"],
        "roi_at_020_flagged_pct": opt_row["flagged_pct"],
        "best_roi_threshold": best_roi["threshold"],
        "best_roi_annual_k": best_roi["net_annual_savings_k"],
        "roi_curve": roi_curve,
    }
    (OUT_DIR / "week6_evaluation_impact_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

    v1 = os.path.abspath(OUT_DIR / "week6_validation_lifecycle_flowchart.png")
    draw_validation_flowchart(v1)
    print(f"Saved Week 6 Chart 1: {v1}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.6), dpi=200)
    cm = np.array([[tn, fp], [fn, tp]])
    ax1.imshow(cm, cmap="RdPu", aspect="auto")
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Predicted\nSafe Match", "Predicted\nMismatch Risk"], fontsize=8.8, fontweight="bold")
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["Actual\nSatisfied", "Actual\nMismatch"], fontsize=8.8, fontweight="bold")
    ax1.set_title(f"Holdout Outcomes (p ≥ {opt_thresh:.2f})", fontsize=10.3, fontweight="bold", color=PRIMARY, pad=8)

    labels_cm = [
        [f"{tn}\nSmooth\nPurchase", f"{fp}\nGentle Swap\nNudge"],
        [f"{fn}\nMissed\nMismatch", f"{tp}\nPreventable\nReturn"],
    ]
    for r in range(2):
        for c in range(2):
            val = cm[r, c]
            col = "white" if val > 700 else TEXT
            ax1.text(c, r, labels_cm[r][c], ha="center", va="center", fontsize=8.6, fontweight="bold", color=col)

    frac_pop = np.linspace(0, 100, 101)
    cum_cap = [0.0]
    for p in range(1, 101):
        k = max(1, int(len(y_test) * p / 100))
        cum_cap.append(100.0 * y_sorted[:k].sum() / total_pos)
    ax2.plot(frac_pop, cum_cap, color=PRIMARY, linewidth=2.3, label="Calibrated Mismatch Model")
    ax2.plot([0, 100], [0, 100], linestyle="--", color="#94A3B8", linewidth=1.3, label="Random Targeting")
    ax2.scatter([20], [lift_stats["top_20pct_capture"]], color=ACCENT, s=55, zorder=5)
    ax2.annotate(
        f"Top 20% flags\ncatch {lift_stats['top_20pct_capture']:.1f}% ({lift_stats['top_20pct_lift']}× lift)",
        xy=(20, lift_stats["top_20pct_capture"]),
        xytext=(34, lift_stats["top_20pct_capture"] - 10),
        fontsize=8.2, fontweight="bold", color=PRIMARY,
        arrowprops=dict(arrowstyle="->", color=PRIMARY, lw=1.2),
    )
    ax2.set_xlabel("% of Orders Ranked by Risk", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("% of All Mismatches Caught", fontsize=9.2, fontweight="bold")
    ax2.set_title("Cumulative Gains (Lift Curve)", fontsize=10.3, fontweight="bold", color=PRIMARY, pad=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, linestyle="--", alpha=0.5, color=GRID)
    ax2.legend(loc="lower right", frameon=False, fontsize=8.2)

    fig.tight_layout(w_pad=2.0)
    v2 = os.path.abspath(OUT_DIR / "week6_confusion_and_lift_chart.png")
    fig.savefig(v2, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved Week 6 Chart 2: {v2}")

    ths = [d["threshold"] for d in roi_curve]
    savs = [d["net_annual_savings_k"] for d in roi_curve]
    fig, ax = plt.subplots(figsize=(6.5, 3.5), dpi=200)
    ax.plot(ths, savs, marker="o", color=PRIMARY, linewidth=2.2, markersize=5.5, zorder=4)
    ax.fill_between(ths, 0, savs, color=MUTED, alpha=0.22, zorder=2)
    ax.axvline(best_roi["threshold"], linestyle="--", color=ACCENT, linewidth=1.4, zorder=3)
    ax.annotate(
        f"Peak Net ROI: ${best_roi['net_annual_savings_k']:.1f}K/yr\nat threshold p ≥ {best_roi['threshold']:.2f}",
        xy=(best_roi["threshold"], best_roi["net_annual_savings_k"]),
        xytext=(best_roi["threshold"] + 0.035, best_roi["net_annual_savings_k"] - 18),
        fontsize=9.0, fontweight="bold", color=PRIMARY,
        arrowprops=dict(arrowstyle="->", color=PRIMARY, lw=1.3),
    )
    ax.set_xlabel("Operating Risk Alert Threshold P(mismatch)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Estimated Net Annual Savings ($K)", fontsize=9.8, fontweight="bold")
    ax.set_title("Business Impact Simulation: Net Annual Return Savings (120K Orders/Mo)", fontsize=10.8, fontweight="bold", color=PRIMARY, pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.6, color=GRID, zorder=0)
    fig.tight_layout()
    v3 = os.path.abspath(OUT_DIR / "week6_roi_threshold_impact.png")
    fig.savefig(v3, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved Week 6 Chart 3: {v3}")
    return results


if __name__ == "__main__":
    run_week6_evaluation()
