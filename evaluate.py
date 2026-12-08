#!/usr/bin/env python3
"""Deterministic evaluator for weekly retail demand forecasting."""

import argparse
import csv
import json
import math
import sys
import time

import model

OVERSTOCK_COST_PER_UNIT = 1.80
STOCKOUT_COST_PER_UNIT = 6.50
MAX_RUNTIME_SEC = 15.0


def load_csv(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true", help="Evaluate on sealed holdout split")
    args = parser.parse_args()

    train_rows = load_csv("data/train.csv")
    if args.holdout:
        # Holdout evaluation trains on train + val (weeks 1-130) and scores unseen weeks 131-156
        train_rows = train_rows + load_csv("data/val.csv")
        eval_rows = load_csv("data/holdout.csv")
        split_name = "holdout"
    else:
        eval_rows = load_csv("data/val.csv")
        split_name = "val"

    # Strip target column before passing eval features to model
    eval_features = [{k: v for k, v in r.items() if k != "units_sold"} for r in eval_rows]

    t0 = time.perf_counter()
    preds = model.predict(train_rows, eval_features)
    elapsed = time.perf_counter() - t0

    if len(preds) != len(eval_rows):
        sys.exit(f"FAIL: expected {len(eval_rows)} predictions, got {len(preds)}")
    if elapsed > MAX_RUNTIME_SEC:
        sys.exit(f"FAIL: runtime {elapsed:.2f}s exceeded guardrail {MAX_RUNTIME_SEC:.1f}s")

    total_actual = 0.0
    total_abs_err = 0.0
    ape_sum = 0.0
    overstock_units = 0.0
    stockout_units = 0.0

    for row, pred in zip(eval_rows, preds):
        if not isinstance(pred, (int, float)) or not math.isfinite(pred) or pred < 0:
            sys.exit(f"FAIL: invalid prediction value: {pred!r}")
        actual = float(row["units_sold"])
        diff = pred - actual
        total_actual += actual
        total_abs_err += abs(diff)
        ape_sum += abs(diff) / max(actual, 1.0)
        if diff > 0:
            overstock_units += diff
        else:
            stockout_units += -diff

    wape_pct = 100.0 * total_abs_err / total_actual
    mape_pct = 100.0 * ape_sum / len(eval_rows)
    period_cost = overstock_units * OVERSTOCK_COST_PER_UNIT + stockout_units * STOCKOUT_COST_PER_UNIT
    # Eval window is 26 weeks -> multiply by 2 for annualized dollar cost
    annualized_cost_usd = period_cost * 2.0

    result = {
        "split": split_name,
        "rows": len(eval_rows),
        "annualized_cost_usd": round(annualized_cost_usd, 2),
        "wape_pct": round(wape_pct, 3),
        "mape_pct": round(mape_pct, 3),
        "overstock_units": round(overstock_units, 1),
        "stockout_units": round(stockout_units, 1),
        "runtime_sec": round(elapsed, 3),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
