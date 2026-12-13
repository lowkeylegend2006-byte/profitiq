
import numpy as np
import pandas as pd


def generate_insight_narratives(analysis):
    sales = analysis["sales"].copy()
    products = analysis["product_summary"].copy()
    categories = analysis["category_summary"].copy()
    monthly = analysis["monthly_summary"].copy()
    discounts = analysis["discount_summary"].copy()
    recommendations = []

    total_revenue = float(sales["revenue"].sum())
    total_profit = float(sales["gross_profit"].sum())

    overall_margin = (
        total_profit / total_revenue * 100
        if total_revenue != 0
        else 0
    )

    def add(area, headline, narrative, evidence, priority):
        recommendations.append({
            "area": area,
            "headline": headline,
            "narrative": narrative,
            "evidence": evidence,
            "priority": priority,
        })

    if total_revenue > 0:
        add(
            "Revenue performance",
            "Revenue generated during the reporting period",
            (
                f"The business generated KSh {total_revenue:,.2f} "
                f"in revenue across {sales['order_id'].nunique():,} "
                "transactions. Revenue should be assessed alongside "
                "gross profit and margin to understand the quality "
                "of sales performance."
            ),
            f"Total revenue: KSh {total_revenue:,.2f}.",
            "Information",
        )

    if total_revenue > 0:
        add(
            "Profitability",
            "Overall gross profitability",
            (
                f"The business retained KSh {total_profit:,.2f} "
                f"as gross profit, representing a gross margin "
                f"of {overall_margin:.2f}%. This indicates the "
                "proportion of revenue remaining after the cost "
                "of goods sold, before operating expenses and taxes."
            ),
            (
                f"Gross profit: KSh {total_profit:,.2f}; "
                f"gross margin: {overall_margin:.2f}%."
            ),
            "Information",
        )

    if not products.empty:
        best_product = products.sort_values(
            "gross_profit",
            ascending=False,
        ).iloc[0]

        weakest_product = products.sort_values(
            "gross_margin_pct",
            ascending=True,
        ).iloc[0]

        add(
            "Product performance",
            f"{best_product['product']} leads gross profit generation",
            (
                f"{best_product['product']} generated the highest "
                "gross profit among the analysed products. "
                "Maintaining its availability and monitoring "
                "its purchasing costs may help protect this contribution."
            ),
            (
                f"Gross profit: KSh {best_product['gross_profit']:,.2f}; "
                f"revenue: KSh {best_product['revenue']:,.2f}; "
                f"margin: {best_product['gross_margin_pct']:.2f}%."
            ),
            "High",
        )

        add(
            "Product performance",
            f"{weakest_product['product']} has the lowest gross margin",
            (
                f"{weakest_product['product']} recorded the lowest "
                "gross margin in the current product analysis. "
                "Review its supplier costs, selling price and "
                "discount exposure before increasing sales volume."
            ),
            (
                f"Gross margin: {weakest_product['gross_margin_pct']:.2f}%; "
                f"revenue: KSh {weakest_product['revenue']:,.2f}."
            ),
            (
                "High"
                if weakest_product["margin_status"] == "Critical"
                else "Medium"
            ),
        )

        critical_products = products[
            products["margin_status"] == "Critical"
        ]

        if not critical_products.empty:
            names = ", ".join(
                critical_products["product"].head(5).astype(str)
            )

            add(
                "Margin risk",
                "Products with critical gross margins detected",
                (
                    f"The following products have gross margins "
                    f"below the engine's 15% screening threshold: "
                    f"{names}. These products deserve a detailed "
                    "pricing and cost review."
                ),
                (
                    f"Critical products identified: "
                    f"{len(critical_products)}."
                ),
                "High",
            )

    if not categories.empty:
        best_category = categories.sort_values(
            "gross_profit",
            ascending=False,
        ).iloc[0]

        weakest_category = categories.sort_values(
            "gross_margin_pct",
            ascending=True,
        ).iloc[0]

        add(
            "Category performance",
            f"{best_category['category']} contributes the most category gross profit",
            (
                f"{best_category['category']} recorded the highest "
                "gross profit among the analysed categories. "
                "Monitor its product mix and inventory performance."
            ),
            (
                f"Gross profit: KSh {best_category['gross_profit']:,.2f}; "
                f"gross margin: {best_category['gross_margin_pct']:.2f}%."
            ),
            "Information",
        )

        add(
            "Category performance",
            f"{weakest_category['category']} has the lowest category margin",
            (
                f"{weakest_category['category']} recorded the lowest "
                "gross margin among the analysed categories. "
                "Investigate whether its product mix, procurement "
                "costs or discount practices are affecting profitability."
            ),
            (
                f"Gross margin: {weakest_category['gross_margin_pct']:.2f}%; "
                f"gross profit: KSh {weakest_category['gross_profit']:,.2f}."
            ),
            "Medium",
        )

    if len(monthly) >= 6:
        monthly = monthly.sort_values("month")

        recent = monthly.tail(3)
        previous = monthly.iloc[-6:-3]

        for metric, label in [
            ("revenue", "Revenue"),
            ("gross_profit", "Gross profit"),
        ]:
            previous_average = float(previous[metric].mean())
            recent_average = float(recent[metric].mean())

            if previous_average != 0:
                change_pct = (
                    (recent_average - previous_average)
                    / abs(previous_average)
                    * 100
                )

                if change_pct <= -10:
                    add(
                        "Performance trend",
                        f"Monthly {label.lower()} is declining",
                        (
                            f"Average monthly {label.lower()} over "
                            "the latest three months is lower than "
                            "the preceding three-month period. "
                            "Investigate sales volume, product mix, "
                            "pricing and operating conditions."
                        ),
                        (
                            f"Change between the two three-month "
                            f"averages: {change_pct:.2f}%."
                        ),
                        "High",
                    )

                elif change_pct >= 10:
                    add(
                        "Performance trend",
                        f"Monthly {label.lower()} is increasing",
                        (
                            f"Average monthly {label.lower()} over "
                            "the latest three months is higher than "
                            "the preceding three-month period. "
                            "Assess whether this improvement is "
                            "supported by sustainable margins."
                        ),
                        (
                            f"Change between the two three-month "
                            f"averages: +{change_pct:.2f}%."
                        ),
                        "Positive",
                    )

                else:
                    add(
                        "Performance trend",
                        f"Monthly {label.lower()} is relatively stable",
                        (
                            f"The latest three-month average for "
                            f"{label.lower()} has not changed by "
                            "10% or more compared with the preceding "
                            "three-month period."
                        ),
                        (
                            f"Change between the two three-month "
                            f"averages: {change_pct:.2f}%."
                        ),
                        "Information",
                    )

    if not discounts.empty:
        discounted = discounts[
            discounts["discount_pct"] > 0
        ]

        non_discounted = discounts[
            discounts["discount_pct"] == 0
        ]

        if not discounted.empty and not non_discounted.empty:
            discounted_revenue = discounted["revenue"].sum()
            non_discounted_revenue = non_discounted["revenue"].sum()

            discounted_profit = discounted["gross_profit"].sum()
            non_discounted_profit = non_discounted["gross_profit"].sum()

            discounted_margin = (
                discounted_profit / discounted_revenue * 100
                if discounted_revenue > 0
                else 0
            )

            non_discounted_margin = (
                non_discounted_profit / non_discounted_revenue * 100
                if non_discounted_revenue > 0
                else 0
            )

            difference = discounted_margin - non_discounted_margin

            if difference < -2:
                priority = "High"
                headline = "Discounted transactions have lower gross margins"
                narrative = (
                    "Transactions involving discounts recorded "
                    "a lower aggregate gross margin than transactions "
                    "without discounts. This is a descriptive comparison, "
                    "not proof that discounts caused the difference."
                )
            elif difference > 2:
                priority = "Information"
                headline = "Discounted transactions have higher gross margins"
                narrative = (
                    "Transactions involving discounts recorded "
                    "a higher aggregate gross margin in this dataset. "
                    "Differences in product mix and transaction size "
                    "may contribute to this pattern."
                )
            else:
                priority = "Information"
                headline = "Discounted and non-discounted margins are similar"
                narrative = (
                    "The aggregate gross margins of discounted and "
                    "non-discounted transactions are within two "
                    "percentage points of each other."
                )

            add(
                "Discount analysis",
                headline,
                narrative,
                (
                    f"Discounted margin: {discounted_margin:.2f}%; "
                    f"non-discounted margin: {non_discounted_margin:.2f}%; "
                    f"difference: {difference:.2f} percentage points."
                ),
                priority,
            )

    if not recommendations:
        add(
            "Business performance",
            "Insufficient information for automated insights",
            (
                "The current dataset does not contain enough usable "
                "information to generate the standard business insights."
            ),
            "Review the uploaded records and available reporting period.",
            "Information",
        )

    priority_order = {
        "High": 1,
        "Medium": 2,
        "Positive": 3,
        "Information": 4,
    }

    result = pd.DataFrame(recommendations)

    result["_priority_order"] = result["priority"].map(priority_order)

    return (
        result.sort_values("_priority_order")
        .drop(columns="_priority_order")
        .reset_index(drop=True)
    )
