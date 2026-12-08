"""Baseline weekly demand forecaster: 4-week rolling mean per (store_id, category).

Edit this file to minimize annualized inventory error and WAPE.
"""

from collections import defaultdict, deque


def predict(train_rows: list[dict], eval_rows: list[dict]) -> list[float]:
    """Return predicted weekly units_sold for each row in eval_rows.

    Only uses causal historical observations from train_rows (and past weeks if updated
    causally). No look-ahead into future eval_rows.
    """
    history: dict[tuple[int, str], deque[float]] = defaultdict(lambda: deque(maxlen=4))
    for row in sorted(train_rows, key=lambda r: int(r["week"])):
        key = (int(row["store_id"]), row["category"])
        history[key].append(float(row["units_sold"]))

    preds: list[float] = []
    for row in eval_rows:
        key = (int(row["store_id"]), row["category"])
        vals = history.get(key)
        pred = sum(vals) / len(vals) if vals else 80.0
        preds.append(max(0.0, pred))
    return preds
