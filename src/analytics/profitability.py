
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "raw" / "retail_sales.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def load_data() -> pd.DataFrame:
    """Load and validate retail transaction data."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE, parse_dates=["order_date"])

    required_columns = [
        "order_id",
        "order_date",
        "product",
        "category",
        "quantity",
        "unit_price",
        "discount_rate",
        "unit_cost",
        "revenue",
        "cogs",
        "gross_profit",
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df[required_columns].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if df["order_id"].duplicated().any():
        raise ValueError("Duplicate transaction IDs detected.")

    if (df["quantity"] <= 0).any():
        raise ValueError("Invalid transaction quantities.")

    if (df["revenue"] < 0).any() or (df["cogs"] < 0).any():
        raise ValueError("Negative revenue or cost detected.")

    return df


def calculate_profitability(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate transaction-level profitability metrics."""

    result = df.copy()

    result["realized_unit_price"] = (
        result["unit_price"] * (1 - result["discount_rate"])
    )

    result["gross_margin"] = (
        result["gross_profit"] / result["revenue"].replace(0, pd.NA)
    ) * 100

    result["discount_amount"] = (
        result["quantity"]
        * result["unit_price"]
        * result["discount_rate"]
    )

    return result


def summarize_products(df: pd.DataFrame) -> pd.DataFrame:
    """Rank products by revenue and profitability."""

    summary = (
        df.groupby(["product", "category"], as_index=False)
        .agg(
            units_sold=("quantity", "sum"),
            revenue=("revenue", "sum"),
            cogs=("cogs", "sum"),
            gross_profit=("gross_profit", "sum"),
            transactions=("order_id", "count"),
            discount_amount=("discount_amount", "sum"),
        )
    )

    summary["gross_margin_pct"] = (
        summary["gross_profit"] / summary["revenue"] * 100
    )

    return summary.sort_values(
        "gross_profit", ascending=False
    ).reset_index(drop=True)


def summarize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Compare profitability across product categories."""

    summary = (
        df.groupby("category", as_index=False)
        .agg(
            units_sold=("quantity", "sum"),
            revenue=("revenue", "sum"),
            cogs=("cogs", "sum"),
            gross_profit=("gross_profit", "sum"),
            transactions=("order_id", "count"),
        )
    )

    summary["gross_margin_pct"] = (
        summary["gross_profit"] / summary["revenue"] * 100
    )

    return summary.sort_values(
        "gross_profit", ascending=False
    ).reset_index(drop=True)


def summarize_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate monthly sales and profit performance."""

    monthly = (
        df.set_index("order_date")
        .resample("MS")
        .agg(
            revenue=("revenue", "sum"),
            cogs=("cogs", "sum"),
            gross_profit=("gross_profit", "sum"),
            transactions=("order_id", "count"),
        )
        .reset_index()
    )

    monthly["gross_margin_pct"] = (
        monthly["gross_profit"]
        / monthly["revenue"].replace(0, pd.NA)
    ) * 100

    monthly["revenue_growth_pct"] = (
        monthly["revenue"].pct_change() * 100
    )

    return monthly


def save_reports(
    products: pd.DataFrame,
    categories: pd.DataFrame,
    monthly: pd.DataFrame,
) -> None:
    """Export analytical reports."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    products.to_csv(
        OUTPUT_DIR / "product_profitability.csv",
        index=False,
    )

    categories.to_csv(
        OUTPUT_DIR / "category_profitability.csv",
        index=False,
    )

    monthly.to_csv(
        OUTPUT_DIR / "monthly_performance.csv",
        index=False,
    )


def main() -> None:
    print("\n" + "=" * 55)
    print("          PROFITIQ PROFITABILITY ENGINE")
    print("=" * 55)

    raw_data = load_data()
    df = calculate_profitability(raw_data)

    products = summarize_products(df)
    categories = summarize_categories(df)
    monthly = summarize_monthly(df)

    save_reports(products, categories, monthly)

    total_revenue = df["revenue"].sum()
    total_cogs = df["cogs"].sum()
    total_profit = df["gross_profit"].sum()

    overall_margin = (
        total_profit / total_revenue * 100
        if total_revenue else 0
    )

    print(f"\nTransactions analysed: {len(df):,}")
    print(f"Products analysed: {df['product'].nunique()}")
    print(f"Categories analysed: {df['category'].nunique()}")

    print("\nOVERALL FINANCIAL PERFORMANCE")
    print("-" * 55)
    print(f"Revenue:      KSh {total_revenue:,.2f}")
    print(f"COGS:         KSh {total_cogs:,.2f}")
    print(f"Gross profit: KSh {total_profit:,.2f}")
    print(f"Gross margin: {overall_margin:.2f}%")

    print("\nTOP 5 PRODUCTS BY GROSS PROFIT")
    print("-" * 55)

    print(
        products[
            ["product", "revenue", "gross_profit", "gross_margin_pct"]
        ].head(5).to_string(
            index=False,
            formatters={
                "revenue": "{:,.2f}".format,
                "gross_profit": "{:,.2f}".format,
                "gross_margin_pct": "{:.2f}%".format,
            },
        )
    )

    print("\nCATEGORY PROFITABILITY")
    print("-" * 55)

    print(
        categories[
            ["category", "revenue", "gross_profit", "gross_margin_pct"]
        ].to_string(
            index=False,
            formatters={
                "revenue": "{:,.2f}".format,
                "gross_profit": "{:,.2f}".format,
                "gross_margin_pct": "{:.2f}%".format,
            },
        )
    )

    print("\nREPORTS SAVED TO:")
    print(OUTPUT_DIR)

    print("\nPROFITIQ ANALYSIS COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
