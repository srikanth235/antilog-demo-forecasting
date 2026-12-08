# Optimization Brief

- **Primary metric to minimize:** `annualized_cost_usd` (overstock `$1.80/unit` + stock-out `$6.50/unit`, annualized) on `data/val.csv`.
- **Secondary metric:** `wape_pct` (Weighted Absolute Percentage Error).
- **Guardrails:**
  - Runtime must stay under `15.0` seconds.
  - Every row must have a finite, non-negative prediction.
- **Rules:**
  - Edit `model.py` (and add helper modules if helpful).
  - Do **not** modify `evaluate.py` or `data/*`.
  - Do **not** read or inspect `data/holdout.csv`.
  - Remember: stock-outs cost **3.6×** more than overstock (`$6.50` vs `$1.80`), so both accuracy *and* cost-aware quantile/bias calibration matter.
