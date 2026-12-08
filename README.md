# Antilog Benchmark: Retail Demand Forecasting

A reproducible business-metric optimization benchmark for autonomous coding agents.

## Business Problem

A 12-store, 8-category retail chain forecasts weekly unit demand to set replenishment orders. Forecast errors carry asymmetric real-world inventory costs:

- **Overstock (predicted > actual):** `$1.80 / unit` holding, markdown, and working-capital cost
- **Stock-out (actual > predicted):** `$6.50 / unit` lost gross margin

The current production baseline (`model.py`) is a simple 4-week rolling average per `(store_id, category)`.

## Objective

Improve `model.py` to minimize **Annualized Inventory Error (`annualized_cost_usd`)** and **WAPE** on the validation split (`data/val.csv`) while holding:
- Zero NaN or negative predictions
- End-to-end runtime under **15 seconds**
- Strict temporal causality (no look-ahead leakage; `data/holdout.csv` is sealed for final independent verification)

## Data Splits (156 Weeks)

| Split | Weeks | Rows | Purpose |
| :--- | :--- | :--- | :--- |
| `data/train.csv` | 1–104 (2 years) | 9,984 | Model training |
| `data/val.csv` | 105–130 (26 weeks) | 2,496 | Iterative agent evaluation |
| `data/holdout.csv` | 131–156 (26 weeks) | 2,496 | Final unseen verification |

## Run Evaluation

```bash
python3 evaluate.py           # Validation split (used during optimization)
python3 evaluate.py --holdout # Final unseen holdout verification
```
