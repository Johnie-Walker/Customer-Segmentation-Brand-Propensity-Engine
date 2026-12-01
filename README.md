# Customer Segmentation & Brand Propensity Engine

Segment prescribers into 4 behavioural tiers (K-Means + hierarchical clustering) and predict
each prescriber's propensity to switch to a target brand (pruned Decision Tree + XGBoost,
explained with SHAP), feeding a Power BI dashboard for sales-force allocation by territory.

> Work in progress. Full write-up, results and instructions to follow.

## Data

The data is **synthetic** (`src/generate_data.py`, seeded, so it is fully reproducible):
~530K prescription transactions from 6,000 prescribers across 24 UK sales territories in a
Type 2 diabetes market. All brand names are fictional; the target brand is **Glucora**.

```bash
pip install -r requirements.txt
python src/generate_data.py
```
