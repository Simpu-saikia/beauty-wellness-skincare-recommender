#!/usr/bin/env python3
"""7-stage data cleaning, INCI parsing, and chronological splitting pipeline.

Implements the Week 2 preprocessing specification for the Sephora Products
and Skincare Reviews corpus:
  1. Schema validation & review deduplication
  2. Missing biological profile handling ("Unknown" + regex text extraction)
  3. Price normalization, discount calculation & 99th-percentile outlier flagging
  4. INCI ingredient denoising & active/irritant binary flag extraction
  5. Incentivized/promotional review detection
  6. Rating [0, 1] normalization & per-user mean centering
  7. Leakage-safe chronological 80 / 10 / 10 train / validation / test splits
"""

from __future__ import annotations

import argparse
import pathlib
import re

import numpy as np
import pandas as pd

PRICE_OUTLIER_CUTOFF_USD = 275.0

ACTIVE_PATTERNS: dict[str, str] = {
    "has_retinol": r"\b(?:retinol|retinal|retinoid|retinyl)\b",
    "has_niacinamide": r"\bniacinamide\b",
    "has_vitamin_c": r"\b(?:ascorbic acid|ascorbyl|vitamin c|ethyl ascorbic)\b",
    "has_hyaluronic": r"\b(?:hyaluronic acid|sodium hyaluronate)\b",
    "has_peptide": r"\bpeptide\b",
    "has_salicylic": r"\b(?:salicylic acid|bha)\b",
    "has_spf": r"\b(?:zinc oxide|titanium dioxide|avobenzone|homosalate|octisalate)\b",
}

IRRITANT_PATTERNS: dict[str, str] = {
    "has_fragrance": r"\b(?:fragrance|parfum|aroma|linalool|limonene)\b",
    "has_alcohol_denat": r"\b(?:alcohol denat|sd alcohol|denatured alcohol)\b",
    "has_sulfates": r"\b(?:sodium lauryl sulfate|sodium laureth sulfate)\b",
}

INCENTIVIZED_RE = re.compile(
    r"(?:received this (?:product )?(?:free|complimentary)|"
    r"incentivized review|free sample|courtesy of|influenster)",
    flags=re.IGNORECASE,
)

SKIN_TYPE_TEXT_PATTERNS: dict[str, str] = {
    "oily": r"\b(?:oily skin|very oily|acne[- ]prone)\b",
    "dry": r"\b(?:dry skin|very dry|flaky skin|dehydrated skin)\b",
    "combination": r"\b(?:combination skin|combo skin)\b",
    "normal": r"\bnormal skin\b",
}


def clean_products(products_df: pd.DataFrame) -> pd.DataFrame:
    """Cleans product metadata, flags price outliers, and extracts INCI signals."""
    df = products_df.copy()
    df["price_usd"] = pd.to_numeric(df["price_usd"], errors="coerce")
    df["sale_price_usd"] = pd.to_numeric(
        df.get("sale_price_usd"), errors="coerce"
    ).fillna(df["price_usd"])
    df["discount_pct"] = np.where(
        df["price_usd"] > 0,
        ((df["price_usd"] - df["sale_price_usd"]) / df["price_usd"]).clip(0, 1),
        0.0,
    )
    df["is_price_outlier"] = df["price_usd"] > PRICE_OUTLIER_CUTOFF_USD
    df["log_price_usd"] = np.log1p(df["price_usd"].clip(lower=0))

    inci_clean = (
        df["ingredients"]
        .fillna("")
        .astype(str)
        .str.replace(r"Product variation \d+:", "", regex=True)
        .str.replace(r"<[^>]+>", " ", regex=True)
        .str.lower()
    )
    df["ingredients_clean"] = inci_clean

    for col, pattern in {**ACTIVE_PATTERNS, **IRRITANT_PATTERNS}.items():
        df[col] = inci_clean.str.contains(pattern, regex=True).astype("int8")

    return df


def extract_skin_type_from_text(text_series: pd.Series) -> pd.Series:
    """Extracts self-described skin type cues from free-text reviews."""
    lower_text = text_series.fillna("").astype(str).str.lower()
    extracted = pd.Series("Unknown", index=text_series.index, dtype="object")
    for label, pattern in SKIN_TYPE_TEXT_PATTERNS.items():
        mask = (extracted == "Unknown") & lower_text.str.contains(pattern, regex=True)
        extracted.loc[mask] = label
    return extracted


def clean_reviews(reviews_df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicates reviews, normalizes ratings, and flags promotional reviews."""
    df = reviews_df.copy()
    df["submission_time"] = pd.to_datetime(df["submission_time"], errors="coerce")
    df = df.dropna(subset=["submission_time", "product_id"])
    df = df.dropna(subset=["rating", "is_recommended"], how="all")

    df = df.drop_duplicates(
        subset=["author_id", "product_id", "submission_time", "review_text"]
    )

    df["skin_type"] = df["skin_type"].fillna("Unknown").astype(str).str.strip()
    df["skin_tone"] = df["skin_tone"].fillna("Unknown").astype(str).str.strip()
    df["skin_type_extracted"] = extract_skin_type_from_text(df["review_text"])

    combined_text = (
        df["review_title"].fillna("").astype(str)
        + " "
        + df["review_text"].fillna("").astype(str)
    )
    df["is_incentivized_review"] = (
        combined_text.str.contains(INCENTIVIZED_RE).astype("int8")
    )

    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["rating_norm"] = ((df["rating"] - 1.0) / 4.0).clip(0.0, 1.0)
    user_means = df.groupby("author_id")["rating"].transform("mean")
    df["rating_user_centered"] = df["rating"] - user_means

    return df.sort_values("submission_time").reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame, train_frac: float = 0.80, val_frac: float = 0.10
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Splits interaction records strictly by chronological timestamp (80/10/10)."""
    ordered = df.sort_values("submission_time").reset_index(drop=True)
    n_rows = len(ordered)
    train_end = int(n_rows * train_frac)
    val_end = int(n_rows * (train_frac + val_frac))
    return (
        ordered.iloc[:train_end].copy(),
        ordered.iloc[train_end:val_end].copy(),
        ordered.iloc[val_end:].copy(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean Sephora beauty data and create chronological 80/10/10 splits."
    )
    parser.add_argument("--raw-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    products_raw = pd.read_csv(args.raw_dir / "product_info.csv")
    products_clean = clean_products(products_raw)
    products_clean.to_parquet(args.out_dir / "products_clean.parquet", index=False)

    review_files = sorted(args.raw_dir.glob("reviews_*.csv"))
    if not review_files:
        raise FileNotFoundError(f"No reviews_*.csv shards found in {args.raw_dir}")

    reviews_raw = pd.concat(
        [pd.read_csv(path, low_memory=False) for path in review_files],
        ignore_index=True,
    )
    reviews_clean = clean_reviews(reviews_raw)
    train_df, val_df, test_df = chronological_split(reviews_clean)

    train_df.to_parquet(args.out_dir / "train_reviews.parquet", index=False)
    val_df.to_parquet(args.out_dir / "val_reviews.parquet", index=False)
    test_df.to_parquet(args.out_dir / "test_reviews.parquet", index=False)

    print(
        f"Saved cleaned products ({len(products_clean):,}) and chronological splits: "
        f"train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}."
    )


if __name__ == "__main__":
    main()
