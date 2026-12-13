
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "raw" / "retail_sales.csv"
OUTPUT_DIR = ROOT / "data" / "processed"


def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Missing dataset: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE, parse_dates=["order_date"])

    required = {
        "order_id",
        "order_date",
        "product",
        "category",
        "quantity",
        "unit_price",
        "unit_cost",
        "discount_rate",
        "revenue",
        "cogs",
        "gross_profit",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    return df


def pareto_analysis(df):
    """Calculate cumulative contribution to gross profit."""

    result = (
        df.groupby("product", as_index=False)
        .agg(gross_profit=("gross_profit", "sum"))
        .sort_values("gross_profit", ascending=False)
    )

    total_profit = result["gross_profit"].sum()

    if total_profit <= 0:
        raise ValueError("Total gross profit must be positive.")

    result["profit_contribution_pct"] = (
        result["gross_profit"] / total_profit * 100
    )

    result["cumulative_profit_pct"] = (
        result["profit_contribution_pct"].cumsum()
    )

    result["pareto_group"] = (
        result["cumulative_profit_pct"] - result["profit_contribution_pct"] < 80
    ).map({
        True: "Core contributors",
        False: "Remaining contributors",
    })

    return result


def margin_analysis(df):
    """Identify products with low gross margins."""

    result = (
        df.groupby("product", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            cogs=("cogs", "sum"),
            gross_profit=("gross_profit", "sum"),
        )
    )

    result["gross_margin_pct"] = (
        result["gross_profit"] / result["revenue"] * 100
    )

    result["margin_status"] = result["gross_margin_pct"].apply(
        lambda margin:
            "Critical" if margin < 15
            else "Needs attention" if margin < 20
            else "Healthy"
    )

    return result.sort_values("gross_margin_pct")


def discount_analysis(df):
    """Measure discount impact on sales and profitability."""

    result = (
        df.groupby("discount_rate", as_index=False)
        .agg(
            transactions=("order_id", "count"),
            revenue=("revenue", "sum"),
            gross_profit=("gross_profit", "sum"),
            units_sold=("quantity", "sum"),
        )
    )

    result["gross_margin_pct"] = (
        result["gross_profit"] / result["revenue"] * 100
    )

    result["average_revenue_per_transaction"] = (
        result["revenue"] / result["transactions"]
    )

    return result.sort_values("discount_rate")


def monthly_trend_analysis(df):
    """Calculate monthly performance and identify trends."""

    result = (
        df.set_index("order_date")
        .resample("MS")
        .agg(
            revenue=("revenue", "sum"),
            gross_profit=("gross_profit", "sum"),
            transactions=("order_id", "count"),
        )
        .reset_index()
    )

    result["revenue_growth_pct"] = (
        result["revenue"].pct_change() * 100
    )

    result["profit_growth_pct"] = (
        result["gross_profit"].pct_change() * 100
    )

    result["revenue_moving_average"] = (
        result["revenue"].rolling(3, min_periods=1).mean()
    )

    return result


def save_report(data, filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data.to_csv(OUTPUT_DIR / filename, index=False)


def main():
    print("\n" + "=" * 58)
    print("          PROFITIQ ADVANCED BUSINESS INTELLIGENCE")
    print("=" * 58)

    df = load_data()

    pareto = pareto_analysis(df)
    margins = margin_analysis(df)
    discounts = discount_analysis(df)
    trends = monthly_trend_analysis(df)

    save_report(pareto, "pareto_analysis.csv")
    save_report(margins, "margin_analysis.csv")
    save_report(discounts, "discount_analysis.csv")
    save_report(trends, "monthly_trends.csv")

    print("\n1. PARETO ANALYSIS")
    print("-" * 58)

    print(
        pareto[
            [
                "product",
                "gross_profit",
                "profit_contribution_pct",
                "cumulative_profit_pct",
            ]
        ].to_string(
            index=False,
            formatters={
                "gross_profit": "{:,.2f}".format,
                "profit_contribution_pct": "{:.2f}%".format,
                "cumulative_profit_pct": "{:.2f}%".format,
            },
        )
    )

    print("\n2. LOWEST MARGIN PRODUCTS")
    print("-" * 58)

    print(
        margins[
            ["product", "gross_margin_pct", "margin_status"]
        ].head(5).to_string(
            index=False,
            formatters={
                "gross_margin_pct": "{:.2f}%".format,
            },
        )
    )

    print("\n3. DISCOUNT PERFORMANCE")
    print("-" * 58)

    print(
        discounts[
            [
                "discount_rate",
                "transactions",
                "revenue",
                "gross_margin_pct",
            ]
        ].to_string(
            index=False,
            formatters={
                "discount_rate": "{:.0%}".format,
                "revenue": "{:,.2f}".format,
                "gross_margin_pct": "{:.2f}%".format,
            },
        )
    )

    print("\n4. MONTHLY PERFORMANCE")
    print("-" * 58)

    print(
        trends[
            [
                "order_date",
                "revenue",
                "gross_profit",
                "revenue_growth_pct",
            ]
        ].tail(6).to_string(
            index=False,
            formatters={
                "revenue": "{:,.2f}".format,
                "gross_profit": "{:,.2f}".format,
                "revenue_growth_pct": lambda x:
                    "N/A" if pd.isna(x) else f"{x:.2f}%",
            },
        )
    )

    print("\nFOUR ADVANCED REPORTS GENERATED SUCCESSFULLY")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
