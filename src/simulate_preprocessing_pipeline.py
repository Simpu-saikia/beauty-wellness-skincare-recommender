#!/usr/bin/env python3
"""Week 3 Simulation: Raw Beauty & Wellness Data Cleaning & Preprocessing Pipeline.

Generates a realistic simulated raw dataset calibrated to public Sephora beauty
characteristics (skewed prices with luxury outliers > $275, ~18% missing skin_type,
~4.5% exact/near duplicates, ~12% incentivized reviews, messy multi-variation INCI
strings, and 84.3% positive recommendation skew), executes the 7-stage cleaning
pipeline, and outputs a reproducibility JSON audit log.
"""

from __future__ import annotations

import json
import pathlib
import re

import numpy as np
import pandas as pd

SEED = 42
N_PRODUCTS = 500
N_RAW_REVIEWS = 10000
PRICE_OUTLIER_CUTOFF = 275.0


def simulate_raw_beauty_data(seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulates raw product and review tables with realistic beauty-domain flaws."""
    rng = np.random.default_rng(seed)
    base_prices = np.clip(np.round(rng.lognormal(mean=3.55, sigma=0.55, size=N_PRODUCTS), 2), 8.0, 260.0)
    outlier_idx = rng.choice(N_PRODUCTS, size=int(N_PRODUCTS * 0.012), replace=False)
    base_prices[outlier_idx] = np.round(rng.uniform(310.0, 1850.0, size=len(outlier_idx)), 2)

    inci_templates = [
        "Product variation 1: Water, Glycerin, Niacinamide, Sodium Hyaluronate, Parfum",
        "Aqua, Ascorbic Acid, Tocopherol, Ferulic Acid, Alcohol Denat.",
        "Water, Caprylic/Capric Triglyceride, Retinol, Ceramide NP, Squalane",
        "Aqua, Zinc Oxide, Titanium Dioxide, Dimethicone, Butylene Glycol",
        "Water, Salicylic Acid, Glycolic Acid, Hamamelis Virginiana, Fragrance",
        "Water, Glycerin, Palmitoyl Tripeptide-1, Panthenol, Phenoxyethanol",
    ]
    products = pd.DataFrame({
        "product_id": [f"P{i:04d}" for i in range(N_PRODUCTS)],
        "price_usd": base_prices,
        "ingredients": rng.choice(inci_templates, size=N_PRODUCTS),
    })

    base_n = 9550
    dup_n = N_RAW_REVIEWS - base_n
    skin_types = rng.choice(["Combination", "Dry", "Oily", "Normal", None], size=base_n, p=[0.36, 0.24, 0.16, 0.06, 0.18])
    is_rec = rng.choice([1, 0], size=base_n, p=[0.843, 0.157])
    ratings = np.where(is_rec == 1, rng.choice([4, 5], size=base_n, p=[0.24, 0.76]), rng.choice([1, 2, 3], size=base_n, p=[0.42, 0.35, 0.23])).astype(float)
    is_rec_f = is_rec.astype(float)
    missing_idx = rng.choice(base_n, size=115, replace=False)
    ratings[missing_idx] = np.nan
    is_rec_f[missing_idx] = np.nan

    texts = []
    for i in range(base_n):
        parts = ["Great texture and absorbs quickly."] if is_rec[i] == 1 else ["Caused redness and irritation on my cheeks."]
        if skin_types[i] is None and rng.random() < 0.32:
            parts.append(str(rng.choice(["I have very dry skin and needed hydration.", "My oily skin broke out slightly.", "Works on my combination skin."])))
        if rng.random() < 0.125:
            parts.append("I received this product complimentary from Influenster for testing.")
        texts.append(" ".join(parts))

    timestamps = pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 1180, size=base_n), unit="D")
    reviews_base = pd.DataFrame({
        "author_id": [f"U{i:05d}" for i in rng.integers(1, 3500, size=base_n)],
        "product_id": rng.choice(products["product_id"], size=base_n),
        "submission_time": timestamps,
        "rating": ratings,
        "is_recommended": is_rec_f,
        "skin_type": skin_types,
        "review_text": texts,
    })
    return products, pd.concat([reviews_base, reviews_base.sample(n=dup_n, random_state=seed)], ignore_index=True)


def run_simulation(out_audit: pathlib.Path = pathlib.Path("cleaning_audit.json")) -> dict[str, object]:
    """Runs the 7-stage cleaning pipeline and writes a reproducibility JSON audit log."""
    products_raw, reviews_raw = simulate_raw_beauty_data()
    df = reviews_raw.drop_duplicates(subset=["author_id", "product_id", "submission_time", "review_text"]).copy()
    after_dedup = len(df)
    df = df.dropna(subset=["rating", "is_recommended"], how="all").copy()

    missing_mask = df["skin_type"].isna()
    recovered = 0
    for label, pat in {"Dry": r"\b(?:dry skin|very dry)\b", "Oily": r"\b(?:oily skin|very oily)\b", "Combination": r"\b(?:combination skin|combo skin)\b"}.items():
        hit = missing_mask & df["review_text"].str.lower().str.contains(pat, regex=True)
        df.loc[hit, "skin_type"] = label
        recovered += int(hit.sum())
        missing_mask = df["skin_type"].isna()
    df["skin_type"] = df["skin_type"].fillna("Unknown")

    log_prices = np.log1p(products_raw["price_usd"])
    inc_re = re.compile(r"complimentary|incentivized|influenster", flags=re.IGNORECASE)
    df["is_incentivized"] = df["review_text"].str.contains(inc_re).astype(int)

    df = df.sort_values("submission_time").reset_index(drop=True)
    n_clean = len(df)
    train_n, val_n = int(n_clean * 0.80), int(n_clean * 0.10)
    audit = {
        "seed": SEED,
        "raw_products": len(products_raw),
        "raw_reviews": len(reviews_raw),
        "duplicates_removed": len(reviews_raw) - after_dedup,
        "missing_target_dropped": after_dedup - n_clean,
        "skin_type_recovered_regex": recovered,
        "skin_type_remaining_unknown": int((df["skin_type"] == "Unknown").sum()),
        "raw_price_skewness": round(float(products_raw["price_usd"].skew()), 3),
        "log_price_skewness": round(float(log_prices.skew()), 3),
        "incentivized_reviews_flagged": int(df["is_incentivized"].sum()),
        "splits": {"train": train_n, "val": val_n, "test": n_clean - train_n - val_n},
    }
    out_audit.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return audit


if __name__ == "__main__":
    run_simulation()
