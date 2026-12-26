# Beauty & Wellness Skincare Recommendation System (Data Science Internship)

**Author:** Lakshyajyoti Saikia  
**Domain:** Beauty & Wellness E-Commerce Analytics  
**Focus:** Biological-Compatibility & Aspect-Sentiment-Aware Hybrid Recommendation Framework

## Project Overview

Online beauty and skincare retailers face high cart abandonment, non-resellable e-commerce returns, and silent customer churn because conventional recommender systems optimize for aggregate popularity rather than individual biological suitability. This project develops a **Hybrid Biological-Compatibility and Aspect-Sentiment-Aware Recommendation System** that unites marketing insights with analytical rigor:

- **Diagnostic Marketing Analytics:** Quantifying product mismatch drivers, price-to-efficacy decoupling, and customer micro-segments across skincare categories.
- **INCI Ingredient Parsing & NLP (ABSA):** Extracting structured active-ingredient/irritant vectors and five-dimensional Aspect-Based Sentiment Analysis (*Efficacy*, *Irritation/Compatibility*, *Texture*, *Scent*, *Value*) from customer reviews.
- **Hybrid Recommendation Modeling:** Benchmarking Popularity and Collaborative Filtering baselines against `LightFM` (WARP loss) and a PyTorch Two-Tower Neural Architecture with an irritation-risk penalty.
- **Explainability & Fairness Auditing:** Generating SHAP ingredient attributions and auditing `NDCG@10` parity across skin types and skin tones.

## Four-Tier Public Data Architecture (Week 2)

| Tier | Source | Role in Pipeline | Link |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Core Retail)** | Sephora Products & Skincare Reviews | Primary biological profile (`skin_type`, `skin_tone`), INCI & review corpus (8,494 SKUs; 447K+ reviews) | [Kaggle](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews) |
| **Tier 1 (Scale Validation)** | Amazon Reviews 2023 (`All_Beauty` & `Beauty_and_Personal_Care`) | Cross-platform validation & millisecond-precision sequential benchmarking | [McAuley Lab](https://amazon-reviews-2023.github.io/) |
| **Tier 2 (Regulatory)** | EU CosIng Cosmetic Ingredients Database | Canonical INCI glossary (36,501+ entries), ingredient functions & Annex IV–VI rules | [European Commission](https://single-market-economy.ec.europa.eu/sectors/cosmetics/cosmetic-ingredient-database_en) |
| **Tier 2 (Regulatory)** | California Safe Cosmetics Program (CSCP) | Daily-updated reportable chemical disclosures by brand/SKU | [CHHS Open Data](https://data.chhs.ca.gov/dataset/chemicals-in-cosmetics) |
| **Tier 2 (Regulatory)** | U.S. FDA Cosmetic Adverse Events (openFDA) | Real-world serious adverse event API (rashes, burns, allergic reactions) | [openFDA API](https://open.fda.gov/apis/cosmetic/event/) |
| **Tier 3 (Open API)** | Open Beauty Facts | Nightly Parquet/JSONL dumps, v3 barcode REST API & Period-After-Opening (PAO) tags | [Open Beauty Facts](https://world.openbeautyfacts.org/data) |
| **Tier 4 (Demand Signals)** | Google Trends & Reddit (`r/SkincareAddiction`) | Macro ingredient seasonality & unfiltered consumer routine discussions | [Google Trends](https://trends.google.com/trends/) |

## Repository Structure

```text
beauty-wellness-skincare-recommender/
├── README.md                 # Project overview, data architecture, and roadmap
├── requirements.txt          # Python dependencies
└── src/
    ├── download_data.py      # Reproducible multi-tier data & API ingestion script
    └── data_cleaning.py      # 7-stage cleaning, INCI parsing, and 80/10/10 temporal splitting
```

## Quick Start (Week 2 Data Pipeline)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Ingest public reference & retail datasets (requires Kaggle CLI for Sephora)
python src/download_data.py --out-dir data

# 3. Clean, normalize INCI flags, and create leakage-safe 80/10/10 chronological splits
python src/data_cleaning.py --raw-dir data/raw/sephora --out-dir data/processed
```

## 4-Week Execution Roadmap

- **Week 1 (Completed):** Industry research, literature review, formal problem statement, 5 research questions & hypotheses (`H1–H5`), variable dictionary, and 6-phase methodology.
- **Week 2 (Completed):** Four-tier public data sourcing strategy, data quality & relevance audit, hypothesis-to-data mapping, 7-stage cleaning pipeline (`src/download_data.py`, `src/data_cleaning.py`), and 4-module initial EDA blueprint.
- **Week 3 (Upcoming):** Execute EDA notebooks, transformer-based ABSA, hybrid model training (`LightFM` + PyTorch Two-Tower), cold-start evaluation, SHAP explainability, and subgroup fairness auditing.
- **Week 4 (Upcoming):** Interactive `Streamlit` skincare recommendation prototype, marketing CRM triggers, online A/B testing blueprint, and final presentation.
