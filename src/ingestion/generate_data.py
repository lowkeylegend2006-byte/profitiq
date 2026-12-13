
from pathlib import Path

import numpy as np
import pandas as pd


def generate_retail_data(rows: int = 5000) -> pd.DataFrame:
    rng = np.random.default_rng(42)

    products = [
        ("Laptop", "Electronics", 65000, 52000),
        ("Smartphone", "Electronics", 30000, 24000),
        ("Headphones", "Electronics", 4500, 2500),
        ("Office Chair", "Furniture", 12000, 8500),
        ("Desk", "Furniture", 18000, 13500),
        ("Rice 5kg", "Groceries", 850, 680),
        ("Cooking Oil 3L", "Groceries", 950, 790),
        ("Sugar 2kg", "Groceries", 380, 310),
        ("School Bag", "Fashion", 1800, 1100),
        ("Sneakers", "Fashion", 4200, 2900),
    ]

    product_index = rng.integers(0, len(products), rows)

    selected = [products[i] for i in product_index]

    dates = pd.to_datetime(
        rng.choice(
            pd.date_range("2025-01-01", "2026-12-12", freq="D"),
            size=rows,
        )
    )

    quantities = rng.integers(1, 6, rows)

    prices = np.array([p[2] for p in selected], dtype=float)
    costs = np.array([p[3] for p in selected], dtype=float)

    discounts = rng.choice(
        [0, 0.05, 0.10, 0.15],
        size=rows,
        p=[0.60, 0.20, 0.15, 0.05],
    )

    unit_prices = prices * (1 - discounts)

    revenue = quantities * unit_prices
    cogs = quantities * costs

    data = pd.DataFrame({
        "order_id": [f"ORD-{i:06d}" for i in range(1, rows + 1)],
        "order_date": dates,
        "product": [p[0] for p in selected],
        "category": [p[1] for p in selected],
        "quantity": quantities,
        "unit_price": prices,
        "discount_rate": discounts,
        "unit_cost": costs,
        "revenue": revenue,
        "cogs": cogs,
        "gross_profit": revenue - cogs,
    })

    return data.sort_values("order_date").reset_index(drop=True)


if __name__ == "__main__":
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = generate_retail_data()

    output_file = output_dir / "retail_sales.csv"
    df.to_csv(output_file, index=False)

    print("PROFITIQ DATA GENERATION COMPLETE")
    print(f"Records generated: {len(df):,}")
    print(f"Saved to: {output_file}")
    print(f"Total revenue: KSh {df['revenue'].sum():,.2f}")
    print(f"Total gross profit: KSh {df['gross_profit'].sum():,.2f}")
