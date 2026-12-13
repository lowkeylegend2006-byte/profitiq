
import pandas as pd


WEIGHTS = {
    "Gross profitability": 25,
    "Revenue trend": 20,
    "Gross-profit trend": 20,
    "Product margin health": 15,
    "Discount effectiveness": 10,
    "Profit concentration": 10,
}


def generate_performance_scorecard(analysis):
    sales = analysis["sales"].copy()
    products = analysis["product_summary"].copy()
    monthly = analysis["monthly_summary"].copy()
    hypothesis = analysis["hypothesis_testing"].copy()

    components = []

    def add_component(name, score, finding, evidence, weight=None):
        components.append({
            "dimension": name,
            "weight_pct": WEIGHTS[name] if weight is None else weight,
            "score": score,
            "finding": finding,
            "evidence": evidence,
        })

    total_revenue = float(sales["revenue"].sum())
    total_profit = float(sales["gross_profit"].sum())

    overall_margin = (
        total_profit / total_revenue * 100
        if total_revenue > 0
        else None
    )

    if overall_margin is not None:
        if overall_margin >= 25:
            score = 100
            finding = "Strong gross profitability"
        elif overall_margin >= 20:
            score = 80
            finding = "Healthy gross profitability"
        elif overall_margin >= 15:
            score = 55
            finding = "Gross profitability needs attention"
        else:
            score = 20
            finding = "Critical gross profitability"

        add_component(
            "Gross profitability",
            score,
            finding,
            f"Overall gross margin: {overall_margin:.2f}%.",
        )

    monthly = monthly.sort_values("month")

    if len(monthly) >= 6:
        recent = monthly.tail(3)
        previous = monthly.iloc[-6:-3]

        for metric, name in [
            ("revenue", "Revenue trend"),
            ("gross_profit", "Gross-profit trend"),
        ]:
            previous_average = float(previous[metric].mean())
            recent_average = float(recent[metric].mean())

            if previous_average != 0:
                change_pct = (
                    (recent_average - previous_average)
                    / abs(previous_average)
                    * 100
                )

                if change_pct >= 10:
                    score = 100
                    finding = "Strong positive trend"
                elif change_pct >= 0:
                    score = 80
                    finding = "Stable to positive trend"
                elif change_pct > -10:
                    score = 60
                    finding = "Moderate decline"
                elif change_pct > -20:
                    score = 35
                    finding = "Significant decline"
                else:
                    score = 10
                    finding = "Severe decline"

                add_component(
                    name,
                    score,
                    finding,
                    f"Latest three-month average changed by {change_pct:+.2f}% "
                    "against the preceding three-month average.",
                )

    if not products.empty and total_revenue > 0:
        healthy_revenue = products.loc[
            products["margin_status"] == "Healthy",
            "revenue",
        ].sum()

        healthy_share = (
            float(healthy_revenue) / total_revenue * 100
        )

        if healthy_share >= 80:
            score = 100
            finding = "Most revenue comes from healthy-margin products"
        elif healthy_share >= 60:
            score = 80
            finding = "Most revenue is reasonably protected"
        elif healthy_share >= 40:
            score = 55
            finding = "A substantial revenue share needs margin attention"
        else:
            score = 25
            finding = "Most revenue comes from weak-margin products"

        add_component(
            "Product margin health",
            score,
            finding,
            f"Products classified as healthy contribute "
            f"{healthy_share:.2f}% of total revenue.",
        )

    if not hypothesis.empty:
        result = hypothesis.iloc[0]

        difference = result.get(
            "mean_difference_percentage_points"
        )
        p_value = result.get("p_value")

        if pd.notna(difference) and pd.notna(p_value):
            if p_value < 0.05:
                if difference > 0:
                    score = 100
                    finding = "Discounted transactions have a higher average margin"
                else:
                    score = 25
                    finding = "Discounted transactions have a lower average margin"
            else:
                score = 70
                finding = "No statistically significant margin difference detected"

            add_component(
                "Discount effectiveness",
                score,
                finding,
                f"Mean margin difference: {difference:+.2f} percentage "
                f"points; p-value: {p_value:.4g}.",
            )

    if total_profit > 0 and not products.empty:
        top_three_profit = products.head(3)["gross_profit"].sum()
        concentration = float(
            top_three_profit / total_profit * 100
        )

        if concentration <= 50:
            score = 100
            finding = "Profit is broadly distributed"
        elif concentration <= 65:
            score = 80
            finding = "Moderate profit concentration"
        elif concentration <= 80:
            score = 55
            finding = "High profit concentration"
        else:
            score = 25
            finding = "Very high profit concentration"

        add_component(
            "Profit concentration",
            score,
            finding,
            f"Top three products contribute "
            f"{concentration:.2f}% of total gross profit.",
        )

    component_df = pd.DataFrame(components)

    if component_df.empty:
        raise ValueError(
            "Insufficient data to calculate a performance scorecard."
        )

    available_weight = float(component_df["weight_pct"].sum())

    overall_score = round(
        (
            component_df["score"] * component_df["weight_pct"]
        ).sum() / available_weight,
        1,
    )

    if overall_score >= 85:
        grade = "Excellent"
    elif overall_score >= 70:
        grade = "Good"
    elif overall_score >= 55:
        grade = "Fair"
    else:
        grade = "At Risk"

    component_df["weighted_contribution"] = (
        component_df["score"]
        * component_df["weight_pct"]
        / available_weight
    ).round(2)

    component_df = component_df.sort_values(
        "weight_pct",
        ascending=False,
    ).reset_index(drop=True)

    return {
        "overall_score": overall_score,
        "grade": grade,
        "available_dimensions": len(component_df),
        "total_dimensions": len(WEIGHTS),
        "weight_coverage_pct": round(available_weight, 1),
        "components": component_df,
    }
