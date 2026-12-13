
import numpy as np
import pandas as pd


def _empty_result(message):
    return {
        "customer_data_available": False,
        "message": message,
        "metrics": {},
        "customer_summary": pd.DataFrame(),
        "cohort_retention": pd.DataFrame(),
        "segment_summary": pd.DataFrame(),
        "rfm_analysis": pd.DataFrame(),
    }


def _score(series, higher_is_better=True):
    values = series.rank(method="first", pct=True)

    if not higher_is_better:
        values = 1 - values + (1 / len(values))

    scores = np.ceil(values * 5).clip(1, 5)

    return scores.astype(int)


def _assign_segment(row):
    recency = row["recency_score"]
    frequency = row["frequency_score"]
    monetary = row["monetary_score"]

    if recency >= 4 and frequency >= 4 and monetary >= 4:
        return "Champions"

    if frequency >= 4 and monetary >= 3:
        return "Loyal Customers"

    if recency >= 4 and frequency <= 2:
        return "New Customers"

    if recency <= 2 and frequency >= 3:
        return "At Risk"

    if recency <= 2 and frequency <= 2:
        return "Hibernating"

    if recency >= 4 and frequency >= 2:
        return "Potential Loyalists"

    return "Regular Customers"

def generate_cohort_retention(orders):
    if orders.empty:
        return pd.DataFrame()

    cohort_data = orders[
        ["customer_id", "order_date"]
    ].copy()

    cohort_data["order_month"] = (
        cohort_data["order_date"].dt.to_period("M")
    )

    cohort_data["cohort_month"] = (
        cohort_data.groupby("customer_id")["order_month"]
        .transform("min")
    )

    cohort_data["cohort_index"] = (
        (cohort_data["order_month"].dt.year
         - cohort_data["cohort_month"].dt.year) * 12
        + (cohort_data["order_month"].dt.month
           - cohort_data["cohort_month"].dt.month)
    )

    cohort_counts = (
        cohort_data.groupby(
            ["cohort_month", "cohort_index"]
        )["customer_id"]
        .nunique()
        .reset_index(name="active_customers")
    )

    cohort_sizes = (
        cohort_data.groupby("cohort_month")["customer_id"]
        .nunique()
    )

    retention = cohort_counts.pivot(
        index="cohort_month",
        columns="cohort_index",
        values="active_customers",
    )

    retention = retention.div(cohort_sizes, axis=0) * 100

    retention = retention.sort_index()
    retention.columns = [
        f"Month {int(column)}"
        for column in retention.columns
    ]

    retention = retention.reset_index()

    retention["cohort_month"] = (
        retention["cohort_month"].astype(str)
    )

    retention.insert(
        1,
        "cohort_size",
        retention["cohort_month"].map(
            {
                str(month): int(size)
                for month, size in cohort_sizes.items()
            }
        ),
    )

    return retention.round(2)


def analyze_customer_data(data):
    if not isinstance(data, pd.DataFrame) or data.empty:
        return _empty_result("No business transactions are available.")

    required = [
        "customer_id",
        "order_id",
        "order_date",
        "revenue",
    ]

    missing = [column for column in required if column not in data.columns]

    if missing:
        return _empty_result(
            "Customer analysis requires: " + ", ".join(missing)
        )

    sales = data.copy()

    sales["customer_id"] = (
        sales["customer_id"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
    )

    sales = sales.dropna(subset=["customer_id"]).copy()

    if sales.empty:
        return _empty_result(
            "Customer analysis is unavailable because this dataset "
            "contains no genuine customer IDs."
        )

    sales["order_date"] = pd.to_datetime(
        sales["order_date"],
        errors="coerce",
    )

    sales["revenue"] = pd.to_numeric(
        sales["revenue"],
        errors="coerce",
    )

    sales = sales.dropna(
        subset=["order_id", "order_date", "revenue"]
    )

    if sales.empty:
        return _empty_result(
            "No valid customer transactions remain after data validation."
        )

    if "gross_profit" not in sales.columns:
        sales["gross_profit"] = 0.0

    sales["gross_profit"] = pd.to_numeric(
        sales["gross_profit"],
        errors="coerce",
    ).fillna(0)

    if "quantity" not in sales.columns:
        sales["quantity"] = 0

    sales["quantity"] = pd.to_numeric(
        sales["quantity"],
        errors="coerce",
    ).fillna(0)

    orders = (
        sales.groupby(
            ["customer_id", "order_id"],
            as_index=False,
        )
        .agg(
            order_date=("order_date", "max"),
            revenue=("revenue", "sum"),
            gross_profit=("gross_profit", "sum"),
            quantity=("quantity", "sum"),
        )
    )

    if orders.empty:
        return _empty_result("No valid customer orders were identified.")

    reference_date = orders["order_date"].max() + pd.Timedelta(days=1)
    first_date = orders["order_date"].min()

    observation_days = max(
        (reference_date - first_date).days,
        1,
    )

    observation_months = max(
        observation_days / 30.4375,
        1 / 30.4375,
    )

    customer_summary = (
        orders.groupby("customer_id")
        .agg(
            first_purchase=("order_date", "min"),
            last_purchase=("order_date", "max"),
            order_count=("order_id", "nunique"),
            total_revenue=("revenue", "sum"),
            total_gross_profit=("gross_profit", "sum"),
            total_units=("quantity", "sum"),
        )
        .reset_index()
    )

    customer_summary["recency_days"] = (
        reference_date - customer_summary["last_purchase"]
    ).dt.days

    customer_summary["average_order_value"] = (
        customer_summary["total_revenue"]
        / customer_summary["order_count"].replace(0, np.nan)
    )

    customer_summary["purchase_frequency_per_month"] = (
        customer_summary["order_count"] / observation_months
    )

    customer_summary["annualized_revenue_value_proxy"] = (
        customer_summary["total_revenue"]
        / observation_months
        * 12
    )

    customer_summary["annualized_gross_profit_proxy"] = (
        customer_summary["total_gross_profit"]
        / observation_months
        * 12
    )

    customer_summary["customer_type"] = np.where(
        customer_summary["order_count"] >= 2,
        "Returning",
        "New",
    )

    rfm = customer_summary[
        [
            "customer_id",
            "recency_days",
            "order_count",
            "total_revenue",
        ]
    ].copy()

    rfm = rfm.rename(
        columns={
            "order_count": "frequency",
            "total_revenue": "monetary",
        }
    )

    if len(rfm) >= 5:
        rfm["recency_score"] = _score(
            rfm["recency_days"],
            higher_is_better=False,
        )

        rfm["frequency_score"] = _score(
            rfm["frequency"],
            higher_is_better=True,
        )

        rfm["monetary_score"] = _score(
            rfm["monetary"],
            higher_is_better=True,
        )
    else:
        rfm["recency_score"] = 3
        rfm["frequency_score"] = 3
        rfm["monetary_score"] = 3

    rfm["rfm_score"] = (
        rfm["recency_score"].astype(str)
        + rfm["frequency_score"].astype(str)
        + rfm["monetary_score"].astype(str)
    )

    rfm["segment"] = rfm.apply(_assign_segment, axis=1)
    cohort_retention = generate_cohort_retention(orders)

    customer_summary = customer_summary.merge(
        rfm[
            [
                "customer_id",
                "recency_score",
                "frequency_score",
                "monetary_score",
                "rfm_score",
                "segment",
            ]
        ],
        on="customer_id",
        how="left",
    )

    total_customers = len(customer_summary)

    returning_customers = int(
        (customer_summary["order_count"] >= 2).sum()
    )

    new_customers = total_customers - returning_customers

    repeat_purchase_rate = (
        returning_customers / total_customers * 100
        if total_customers
        else 0
    )

    average_frequency = (
        customer_summary["order_count"].mean()
        if total_customers
        else 0
    )

    average_customer_revenue = (
        customer_summary["total_revenue"].mean()
        if total_customers
        else 0
    )

    metrics = {
        "total_customers": total_customers,
        "new_customers": new_customers,
        "returning_customers": returning_customers,
        "repeat_purchase_rate": repeat_purchase_rate,
        "average_orders_per_customer": average_frequency,
        "average_customer_revenue": average_customer_revenue,
        "observation_months": observation_months,
        "total_customer_revenue": customer_summary[
            "total_revenue"
        ].sum(),
        "annualized_revenue_value_proxy": customer_summary[
            "annualized_revenue_value_proxy"
        ].sum(),
    }

    segment_summary = (
        customer_summary.groupby("segment")
        .agg(
            customers=("customer_id", "count"),
            revenue=("total_revenue", "sum"),
            gross_profit=("total_gross_profit", "sum"),
            average_orders=("order_count", "mean"),
            average_recency_days=("recency_days", "mean"),
        )
        .reset_index()
        .sort_values("customers", ascending=False)
    )

    return {
        "customer_data_available": True,
        "message": "Customer analysis completed successfully.",
        "metrics": metrics,
        "cohort_retention": cohort_retention,
        "customer_summary": customer_summary.sort_values(
            "total_revenue",
            ascending=False,
        ),
        "segment_summary": segment_summary,
        "rfm_analysis": rfm.sort_values(
            ["recency_score", "frequency_score", "monetary_score"],
            ascending=False,
        ),
    }
