
import numpy as np
import pandas as pd


def generate_recommendations(analysis):
    recommendations = []

    products = analysis["product_summary"].copy()
    categories = analysis["category_summary"].copy()
    monthly = analysis["monthly_summary"].copy()
    hypothesis = analysis["hypothesis_testing"].copy()

    sales = analysis["sales"].copy()

    total_revenue = float(sales["revenue"].sum())
    total_profit = float(sales["gross_profit"].sum())

    overall_margin = (
        total_profit / total_revenue * 100
        if total_revenue != 0
        else 0
    )

    def add(priority, area, finding, action, evidence):
        recommendations.append({
            "priority": priority,
            "area": area,
            "finding": finding,
            "recommended_action": action,
            "evidence": evidence,
        })

    if not products.empty:
        critical = products[
            products["margin_status"] == "Critical"
        ].sort_values("revenue", ascending=False)

        attention = products[
            products["margin_status"] == "Needs attention"
        ].sort_values("revenue", ascending=False)

        for _, product in critical.head(5).iterrows():
            add(
                "High",
                "Product profitability",
                f"{product['product']} has a critical gross margin.",
                "Review supplier costs, selling prices and discount levels before increasing sales volume.",
                f"Revenue: KSh {product['revenue']:,.2f}; gross margin: {product['gross_margin_pct']:.2f}%.",
            )

        for _, product in attention.head(5).iterrows():
            add(
                "Medium",
                "Product profitability",
                f"{product['product']} has a weak gross margin.",
                "Investigate procurement costs and pricing to identify opportunities to improve its margin.",
                f"Revenue: KSh {product['revenue']:,.2f}; gross margin: {product['gross_margin_pct']:.2f}%.",
            )

        high_revenue_threshold = products["revenue"].quantile(0.75)

        high_revenue_low_margin = products[
            (products["revenue"] >= high_revenue_threshold)
            & (products["gross_margin_pct"] < overall_margin)
            & (products["margin_status"] == "Healthy")
        ]

        for _, product in high_revenue_low_margin.head(3).iterrows():
            add(
                "Medium",
                "Revenue quality",
                f"{product['product']} generates substantial revenue but has a below-average margin.",
                "Review its pricing, purchasing costs and sales mix to improve the profit earned from its revenue.",
                f"Revenue: KSh {product['revenue']:,.2f}; product margin: {product['gross_margin_pct']:.2f}%; overall margin: {overall_margin:.2f}%.",
            )

        top_three = products.head(3)
        top_three_share = (
            top_three["gross_profit"].sum() / total_profit * 100
            if total_profit > 0
            else 0
        )

        if top_three_share > 80:
            add(
                "High",
                "Profit concentration",
                "Gross profit is heavily concentrated in the top three products.",
                "Protect stock availability and supplier relationships for leading products while developing additional profitable products.",
                f"Top three products contribute {top_three_share:.2f}% of total gross profit.",
            )

    if not categories.empty:
        categories["revenue_share_pct"] = np.where(
            total_revenue != 0,
            categories["revenue"] / total_revenue * 100,
            0,
        )

        underperforming = categories[
            (categories["gross_margin_pct"] < overall_margin)
            & (categories["revenue_share_pct"] >= 10)
        ]

        for _, category in underperforming.iterrows():
            add(
                "Medium",
                "Category performance",
                f"{category['category']} has a below-average gross margin despite its revenue contribution.",
                "Investigate the products, costs and discount practices within this category.",
                f"Revenue share: {category['revenue_share_pct']:.2f}%; category margin: {category['gross_margin_pct']:.2f}%; overall margin: {overall_margin:.2f}%.",
            )

    if not hypothesis.empty:
        result = hypothesis.iloc[0]

        difference = result["mean_difference_percentage_points"]
        p_value = result["p_value"]

        if pd.notna(difference) and pd.notna(p_value):
            if difference < 0 and p_value < 0.05:
                add(
                    "High",
                    "Discount effectiveness",
                    "Discounted transactions have a statistically lower average gross margin than non-discounted transactions.",
                    "Review discount rules, minimum margin thresholds and promotional performance before extending discounts.",
                    f"Discounted margin: {result['discounted_mean_margin_pct']:.2f}%; non-discounted margin: {result['non_discounted_mean_margin_pct']:.2f}%; difference: {difference:.2f} percentage points; p-value: {p_value:.4g}.",
                )
            elif difference > 0 and p_value < 0.05:
                add(
                    "Medium",
                    "Discount effectiveness",
                    "Discounted transactions have a statistically higher average gross margin in this dataset.",
                    "Investigate whether discounted transactions are associated with different products, quantities or customer purchasing patterns before expanding promotions.",
                    f"Discounted margin: {result['discounted_mean_margin_pct']:.2f}%; non-discounted margin: {result['non_discounted_mean_margin_pct']:.2f}%; difference: {difference:.2f} percentage points; p-value: {p_value:.4g}.",
                )
            else:
                add(
                    "Low",
                    "Discount effectiveness",
                    "The analysis does not establish a statistically significant difference in average gross margin between discounted and non-discounted transactions.",
                    "Continue monitoring promotional performance and compare discounts by product and category.",
                    f"Mean margin difference: {difference:.2f} percentage points; p-value: {p_value:.4g}.",
                )

    if len(monthly) >= 6:
        monthly = monthly.sort_values("month")

        recent = monthly.tail(3)
        previous = monthly.iloc[-6:-3]

        for metric, label in [
            ("revenue", "Revenue"),
            ("gross_profit", "Gross profit"),
        ]:
            recent_average = recent[metric].mean()
            previous_average = previous[metric].mean()

            if previous_average != 0:
                change_pct = (
                    (recent_average - previous_average)
                    / abs(previous_average)
                    * 100
                )

                if change_pct <= -10:
                    add(
                        "High",
                        "Performance trend",
                        f"Average monthly {label.lower()} has declined over the latest three months.",
                        "Investigate changes in sales volume, product mix, pricing, costs and customer demand.",
                        f"Average monthly {label.lower()} changed by {change_pct:.2f}% compared with the preceding three months.",
                    )

    if not recommendations:
        add(
            "Low",
            "Business performance",
            "No major profitability warning was identified by the current screening rules.",
            "Continue monitoring product margins, category performance, discounts and monthly trends.",
            f"Overall gross margin: {overall_margin:.2f}%.",
        )

    priority_order = {
        "High": 1,
        "Medium": 2,
        "Low": 3,
    }

    result = pd.DataFrame(recommendations)

    result["_priority_order"] = result["priority"].map(priority_order)

    result = (
        result.sort_values("_priority_order")
        .drop(columns="_priority_order")
        .reset_index(drop=True)
    )

    return result
