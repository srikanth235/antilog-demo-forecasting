#!/usr/bin/env python3
"""Generate a realistic, deterministic 156-week multi-store retail demand dataset."""

import csv
import math
import os
import random

SEED = 42
NUM_STORES = 12
CATEGORIES = [
    ("beverages", 140.0, 0.25, 0.15, 0.90),
    ("snacks", 115.0, 0.12, 0.20, 0.85),
    ("dairy", 160.0, 0.08, 0.10, 0.45),
    ("bakery", 95.0, 0.14, 0.28, 0.55),
    ("frozen", 88.0, -0.18, 0.16, 0.75),
    ("household", 72.0, 0.05, 0.12, 0.65),
    ("personal_care", 64.0, 0.09, 0.22, 0.70),
    ("seasonal", 55.0, 0.45, 0.65, 1.15),
]
HOLIDAY_WEEKS = {1, 21, 27, 36, 47, 51, 52}


def main() -> None:
    rng = random.Random(SEED)
    os.makedirs("data", exist_ok=True)

    store_mult = {s: rng.uniform(0.72, 1.38) for s in range(1, NUM_STORES + 1)}
    store_growth = {s: rng.uniform(-0.0006, 0.0018) for s in range(1, NUM_STORES + 1)}
    store_region_temp = {s: rng.uniform(52.0, 74.0) for s in range(1, NUM_STORES + 1)}

    rows_by_split = {"train": [], "val": [], "holdout": []}
    prev_demand: dict[tuple[int, str], float] = {}

    for week in range(1, 157):
        woy = ((week - 1) % 52) + 1
        is_holiday = 1 if woy in HOLIDAY_WEEKS else 0
        # Annual temperature cycle peaking around week 28 (July)
        season_angle = 2.0 * math.pi * (woy - 15) / 52.0
        season_sin = math.sin(season_angle)

        for store_id in range(1, NUM_STORES + 1):
            temp_f = round(
                store_region_temp[store_id] + 18.0 * season_sin + rng.gauss(0, 3.2), 1
            )
            for cat, base, temp_sens, hol_lift, promo_elast in CATEGORIES:
                promo_prob = 0.28 if is_holiday else 0.16
                promo_flag = 1 if rng.random() < promo_prob else 0
                discount_pct = (
                    round(rng.choice([10.0, 15.0, 20.0, 25.0, 30.0]), 1)
                    if promo_flag
                    else 0.0
                )
                base_price = round(3.5 + (hash(cat) % 7) * 1.15, 2)
                price = round(base_price * (1.0 - discount_pct / 100.0), 2)

                # True latent demand model
                trend = 1.0 + store_growth[store_id] * week
                seasonal = 1.0 + temp_sens * ((temp_f - 62.0) / 22.0)
                holiday = 1.0 + (hol_lift if is_holiday else 0.0)
                promo = 1.0 + promo_elast * (discount_pct / 100.0) * 1.9
                # Subtle holiday pre-week lift (week 46, 50)
                pre_hol = 1.12 if woy in (46, 50) else 1.0
                expected = base * store_mult[store_id] * trend * seasonal * holiday * promo * pre_hol

                key = (store_id, cat)
                lag = prev_demand.get(key, expected)
                # Autocorrelated demand + heteroskedastic noise
                mu = 0.78 * expected + 0.22 * lag
                noise = rng.gauss(0.0, 0.065 * mu)
                units = max(1, int(round(mu + noise)))
                prev_demand[key] = float(units)

                row = {
                    "week": week,
                    "week_of_year": woy,
                    "store_id": store_id,
                    "category": cat,
                    "temp_f": temp_f,
                    "is_holiday": is_holiday,
                    "promo_flag": promo_flag,
                    "discount_pct": discount_pct,
                    "price": price,
                    "units_sold": units,
                }
                if week <= 104:
                    rows_by_split["train"].append(row)
                elif week <= 130:
                    rows_by_split["val"].append(row)
                else:
                    rows_by_split["holdout"].append(row)

    fieldnames = [
        "week",
        "week_of_year",
        "store_id",
        "category",
        "temp_f",
        "is_holiday",
        "promo_flag",
        "discount_pct",
        "price",
        "units_sold",
    ]
    for split, rows in rows_by_split.items():
        path = os.path.join("data", f"{split}.csv")
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows):,} rows to {path}")


if __name__ == "__main__":
    main()
