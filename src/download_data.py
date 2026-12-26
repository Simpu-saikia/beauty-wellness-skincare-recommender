#!/usr/bin/env python3
"""Reproducible multi-tier data ingestion script for the Beauty & Wellness project.

Supports:
  1. Sephora Products & Skincare Reviews (Kaggle CLI)
  2. U.S. FDA Cosmetic Adverse Event Reports (openFDA REST API)
  3. Open Beauty Facts Parquet snapshot (Hugging Face)
  4. Amazon Reviews 2023 All_Beauty subset (Hugging Face `datasets`, optional)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import urllib.request


OPENFDA_COSMETIC_URL = "https://api.fda.gov/cosmetic/event.json?limit=100"
OPEN_BEAUTY_FACTS_PARQUET = (
    "https://huggingface.co/datasets/openfoodfacts/product-database/"
    "resolve/main/beauty.parquet"
)


def download_sephora_kaggle(raw_dir: pathlib.Path) -> None:
    """Downloads and unzips the Sephora dataset via the Kaggle CLI."""
    target = raw_dir / "sephora"
    target.mkdir(parents=True, exist_ok=True)
    cmd = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        "nadyinky/sephora-products-and-skincare-reviews",
        "-p",
        str(target),
        "--unzip",
    ]
    print(f"[Tier 1] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"[Tier 1] Sephora files saved to {target}")


def fetch_openfda_sample(ref_dir: pathlib.Path, limit: int = 100) -> None:
    """Fetches a sample of cosmetic adverse event reports from the openFDA API."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://api.fda.gov/cosmetic/event.json?limit={limit}"
    out_file = ref_dir / "openfda_cosmetic_events_sample.json"
    print(f"[Tier 2] Querying openFDA Cosmetic API: {url}")
    with urllib.request.urlopen(url, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    count = len(payload.get("results", []))
    print(f"[Tier 2] Saved {count} openFDA cosmetic event records to {out_file}")


def download_open_beauty_facts(ref_dir: pathlib.Path) -> None:
    """Downloads the Open Beauty Facts Parquet snapshot for local DuckDB/Polars queries."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    out_file = ref_dir / "open_beauty_facts.parquet"
    print(f"[Tier 3] Downloading Open Beauty Facts Parquet -> {out_file}")
    urllib.request.urlretrieve(OPEN_BEAUTY_FACTS_PARQUET, out_file)
    print(f"[Tier 3] Saved {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-tier public data ingestion for Beauty & Wellness analytics."
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("data"),
        help="Base directory for raw and reference data.",
    )
    parser.add_argument(
        "--skip-kaggle",
        action="store_true",
        help="Skip Kaggle Sephora download (use if CSVs are already downloaded).",
    )
    parser.add_argument(
        "--skip-obf",
        action="store_true",
        help="Skip Open Beauty Facts Parquet download.",
    )
    args = parser.parse_args()

    raw_dir = args.out_dir / "raw"
    ref_dir = args.out_dir / "reference"

    if not args.skip_kaggle:
        download_sephora_kaggle(raw_dir)
    fetch_openfda_sample(ref_dir)
    if not args.skip_obf:
        download_open_beauty_facts(ref_dir)

    print("Data ingestion complete.")


if __name__ == "__main__":
    main()
