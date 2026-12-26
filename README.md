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

## Public Datasets

1. **Primary:** [Sephora Products and Skincare Reviews (Kaggle)](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews) — 8,494 products across 303 brands with full INCI ingredient lists, skin-type/skin-tone reviewer profiles, and 447,257+ skincare reviews.
2. **Secondary Validation:** [Amazon Reviews 2023 (`All_Beauty` & `Beauty_and_Personal_Care`, McAuley Lab)](https://amazon-reviews-2023.github.io/) — large-scale temporal benchmark for cross-platform generalization and sequential next-item evaluation.

## Planned Tech Stack

- **Data & EDA:** Python 3.11+, `pandas`, `Polars`, `NumPy`, `SciPy`, `matplotlib`, `seaborn`, `Plotly`
- **NLP & Sentiment:** `transformers` (`DistilRoBERTa`), `spaCy`, `scikit-learn`
- **Modeling & Explainability:** `LightFM`, `PyTorch`, `LightGBM`, `XGBoost`, `SHAP`, `MLflow`, `Streamlit`

## 4-Week Execution Roadmap

- **Week 1 (Completed):** Industry research, literature review, formal problem statement, 5 research questions & hypotheses, variable dictionary, and 6-phase methodology (`Week1_Beauty_Wellness_Problem_Definition_Report.docx`).
- **Week 2:** Data ingestion, cleaning, leakage-safe chronological splitting (80/10/10), EDA, INCI parser, and ABSA pipeline.
- **Week 3:** Hybrid model training (`LightFM` + PyTorch Two-Tower), cold-start evaluation, SHAP explainability, and subgroup fairness auditing.
- **Week 4:** Interactive `Streamlit` prototype, marketing CRM triggers, online A/B testing blueprint, and final presentation.
