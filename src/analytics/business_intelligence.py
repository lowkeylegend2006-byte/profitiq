
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def analyze_business_data(data):
    required = [
        "order_date",
        "order_id",
        "product",
        "category",
        "quantity",
        "unit_price",
        "unit_cost",
        "revenue",
        "cogs",
        "gross_profit",
        "discount_rate",
    ]

    missing = [column for column in required if column not in data.columns]

    if missing:
        raise ValueError(
            f"Missing analytical fields: {', '.join(missing)}"
        )

    sales = data.copy()

    sales["order_date"] = pd.to_datetime(
        sales["order_date"],
        errors="coerce"
    )

    numeric_columns = [
        "quantity",
        "unit_price",
        "unit_cost",
        "revenue",
        "cogs",
        "gross_profit",
        "discount_rate",
    ]

    for column in numeric_columns:
        sales[column] = pd.to_numeric(
            sales[column],
            errors="coerce"
        )

    sales = sales.dropna(
        subset=[
            "order_date",
            "product",
            "quantity",
            "revenue",
            "cogs",
            "gross_profit",
        ]
    ).copy()

    if sales.empty:
        raise ValueError("No valid transactions are available for analysis.")

    sales["month"] = (
        sales["order_date"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    sales["gross_margin_pct"] = np.where(
        sales["revenue"] != 0,
        sales["gross_profit"] / sales["revenue"] * 100,
        0,
    )

    sales["discount_pct"] = sales["discount_rate"] * 100

    product_summary = (
        sales.groupby("product", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            cogs=("cogs", "sum"),
            gross_profit=("gross_profit", "sum"),
            quantity=("quantity", "sum"),
            transactions=("order_id", "nunique"),
        )
    )

    product_summary["gross_margin_pct"] = np.where(
        product_summary["revenue"] != 0,
        product_summary["gross_profit"]
        / product_summary["revenue"] * 100,
        0,
    )

    product_summary = product_summary.sort_values(
        "gross_profit",
        ascending=False
    ).reset_index(drop=True)

    product_summary["profit_contribution_pct"] = np.where(
        product_summary["gross_profit"].sum() != 0,
        product_summary["gross_profit"]
        / product_summary["gross_profit"].sum() * 100,
        0,
    )

    product_summary["cumulative_profit_pct"] = (
        product_summary["profit_contribution_pct"].cumsum()
    )

    product_summary["pareto_group"] = np.where(
        product_summary["cumulative_profit_pct"]
        - product_summary["profit_contribution_pct"] < 80,
        "Core contributors",
        "Remaining contributors",
    )

    product_summary["margin_status"] = np.select(
        [
            product_summary["gross_margin_pct"] < 15,
            product_summary["gross_margin_pct"] < 20,
        ],
        [
            "Critical",
            "Needs attention",
        ],
        default="Healthy",
    )

    category_summary = (
        sales.groupby("category", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            cogs=("cogs", "sum"),
            gross_profit=("gross_profit", "sum"),
            quantity=("quantity", "sum"),
            transactions=("order_id", "nunique"),
        )
    )

    category_summary["gross_margin_pct"] = np.where(
        category_summary["revenue"] != 0,
        category_summary["gross_profit"]
        / category_summary["revenue"] * 100,
        0,
    )

    category_summary = category_summary.sort_values(
        "gross_profit",
        ascending=False
    )

    monthly_summary = (
        sales.groupby("month", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            cogs=("cogs", "sum"),
            gross_profit=("gross_profit", "sum"),
            transactions=("order_id", "nunique"),
        )
        .sort_values("month")
    )

    monthly_summary["gross_margin_pct"] = np.where(
        monthly_summary["revenue"] != 0,
        monthly_summary["gross_profit"]
        / monthly_summary["revenue"] * 100,
        0,
    )

    monthly_summary["revenue_rolling_3m"] = (
        monthly_summary["revenue"]
        .rolling(3, min_periods=1)
        .mean()
    )

    discount_summary = (
        sales.groupby("discount_pct", as_index=False)
        .agg(
            transactions=("order_id", "nunique"),
            revenue=("revenue", "sum"),
            gross_profit=("gross_profit", "sum"),
        )
        .sort_values("discount_pct")
    )

    discount_summary["gross_margin_pct"] = np.where(
        discount_summary["revenue"] != 0,
        discount_summary["gross_profit"]
        / discount_summary["revenue"] * 100,
        0,
    )

    margin_summary = product_summary[
        [
            "product",
            "revenue",
            "gross_profit",
            "gross_margin_pct",
            "margin_status",
        ]
    ].copy()

    correlation_rows = []

    correlation_variables = [
        "quantity",
        "unit_price",
        "unit_cost",
        "discount_rate",
        "revenue",
        "cogs",
        "gross_profit",
        "gross_margin_pct",
    ]

    for first_index, first in enumerate(correlation_variables):
        for second in correlation_variables[first_index + 1:]:
            pair = sales[[first, second]].dropna()

            if len(pair) < 3:
                continue

            if pair[first].nunique() < 2 or pair[second].nunique() < 2:
                continue

            correlation, p_value = stats.pearsonr(
                pair[first],
                pair[second],
            )

            correlation_rows.append(
                {
                    "variable_1": first,
                    "variable_2": second,
                    "pearson_correlation": correlation,
                    "p_value": p_value,
                    "significant_at_5_pct": p_value < 0.05,
                }
            )

    correlation_analysis = pd.DataFrame(correlation_rows)

    discounted = sales.loc[
        sales["discount_rate"] > 0,
        "gross_margin_pct",
    ].dropna()

    non_discounted = sales.loc[
        sales["discount_rate"] == 0,
        "gross_margin_pct",
    ].dropna()

    hypothesis_rows = []

    if len(discounted) >= 2 and len(non_discounted) >= 2:
        test = stats.ttest_ind(
            discounted,
            non_discounted,
            equal_var=False,
        )

        difference = discounted.mean() - non_discounted.mean()

        variance_discounted = discounted.var(ddof=1) / len(discounted)
        variance_non_discounted = non_discounted.var(ddof=1) / len(non_discounted)

        standard_error = np.sqrt(
            variance_discounted + variance_non_discounted
        )

        numerator = (
            variance_discounted + variance_non_discounted
        ) ** 2

        denominator = (
            variance_discounted ** 2 / (len(discounted) - 1)
            + variance_non_discounted ** 2 / (len(non_discounted) - 1)
        )

        degrees_freedom = (
            numerator / denominator
            if denominator > 0
            else np.nan
        )

        critical_value = stats.t.ppf(
            0.975,
            degrees_freedom,
        )

        hypothesis_rows.append(
            {
                "test": "Welch two-sample t-test",
                "discounted_mean_margin_pct": discounted.mean(),
                "non_discounted_mean_margin_pct": non_discounted.mean(),
                "mean_difference_percentage_points": difference,
                "t_statistic": test.statistic,
                "p_value": test.pvalue,
                "confidence_interval_lower": (
                    difference - critical_value * standard_error
                ),
                "confidence_interval_upper": (
                    difference + critical_value * standard_error
                ),
                "significant_at_5_pct": test.pvalue < 0.05,
                "discounted_sample_size": len(discounted),
                "non_discounted_sample_size": len(non_discounted),
            }
        )

    hypothesis_testing = pd.DataFrame(hypothesis_rows)

    regression_coefficients = pd.DataFrame()
    regression_summary = pd.DataFrame()

    regression_data = sales[
        [
            "revenue",
            "discount_rate",
            "quantity",
            "product",
        ]
    ].dropna().copy()

    if len(regression_data) >= 10:
        product_dummies = pd.get_dummies(
            regression_data["product"],
            prefix="product",
            drop_first=True,
            dtype=float,
        )

        predictors = pd.concat(
            [
                regression_data[
                    [
                        "discount_rate",
                        "quantity",
                    ]
                ].astype(float),
                product_dummies,
            ],
            axis=1,
        )

        predictors = sm.add_constant(
            predictors,
            has_constant="add",
        )

        if len(predictors) > predictors.shape[1] + 2:
            try:
                model = sm.OLS(
                    regression_data["revenue"].astype(float),
                    predictors.astype(float),
                ).fit(cov_type="HC3")

                regression_coefficients = pd.DataFrame(
                    {
                        "variable": model.params.index,
                        "coefficient": model.params.values,
                        "standard_error": model.bse.values,
                        "t_statistic": model.tvalues.values,
                        "p_value": model.pvalues.values,
                        "significant_at_5_pct": (
                            model.pvalues.values < 0.05
                        ),
                    }
                )

                regression_summary = pd.DataFrame(
                    [
                        {
                            "observations": int(model.nobs),
                            "r_squared": model.rsquared,
                            "adjusted_r_squared": model.rsquared_adj,
                            "f_statistic": model.fvalue,
                            "f_p_value": model.f_pvalue,
                        }
                    ]
                )
            except Exception:
                regression_coefficients = pd.DataFrame()
                regression_summary = pd.DataFrame()

    forecast_model_comparison = []
    validated_forecasts = []

    metrics = ["revenue", "gross_profit"]

    for metric in metrics:
        time_series = (
            monthly_summary.set_index("month")[metric]
            .asfreq("MS")
        )

        time_series = time_series.fillna(0)

        if len(time_series) < 6:
            continue

        training = time_series.iloc[:-3]
        testing = time_series.iloc[-3:]

        models = {}

        naive_predictions = pd.Series(
            [training.iloc[-1]] * len(testing),
            index=testing.index,
        )

        models["Naive"] = naive_predictions

        if len(training) >= 4:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    fitted = ExponentialSmoothing(
                        training,
                        trend="add",
                        seasonal=None,
                        initialization_method="estimated",
                    ).fit(optimized=True)

                models["Holt additive trend"] = fitted.forecast(
                    len(testing)
                )
            except Exception:
                pass

        for model_name, predictions in models.items():
            actual = testing.to_numpy(dtype=float)
            predicted = np.asarray(predictions, dtype=float)

            errors = actual - predicted

            nonzero = actual != 0

            mape = (
                np.mean(
                    np.abs(errors[nonzero] / actual[nonzero])
                ) * 100
                if nonzero.any()
                else np.nan
            )

            forecast_model_comparison.append(
                {
                    "metric": metric,
                    "model": model_name,
                    "mae": np.mean(np.abs(errors)),
                    "rmse": np.sqrt(np.mean(errors ** 2)),
                    "mape_pct": mape,
                    "validation_months": len(testing),
                }
            )

        metric_comparison = [
            item for item in forecast_model_comparison
            if item["metric"] == metric
        ]

        best_model = min(
            metric_comparison,
            key=lambda item: item["mae"],
        )["model"]

        future_predictions = None

        if best_model == "Naive":
            future_predictions = np.repeat(
                time_series.iloc[-1],
                3,
            )
        elif best_model == "Holt additive trend":
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    final_model = ExponentialSmoothing(
                        time_series,
                        trend="add",
                        seasonal=None,
                        initialization_method="estimated",
                    ).fit(optimized=True)

                future_predictions = final_model.forecast(3).to_numpy()
            except Exception:
                future_predictions = np.repeat(
                    time_series.iloc[-1],
                    3,
                )

        if future_predictions is not None:
            future_dates = pd.date_range(
                time_series.index[-1] + pd.offsets.MonthBegin(1),
                periods=3,
                freq="MS",
            )

            for forecast_date, forecast_value in zip(
                future_dates,
                future_predictions,
            ):
                validated_forecasts.append(
                    {
                        "date": forecast_date,
                        "metric": metric,
                        "forecast": float(forecast_value),
                        "selected_model": best_model,
                    }
                )

    return {
        "sales": sales,
        "product_summary": product_summary,
        "category_summary": category_summary,
        "monthly_summary": monthly_summary,
        "discount_summary": discount_summary,
        "margin_summary": margin_summary,
        "pareto_analysis": product_summary.copy(),
        "correlation_analysis": correlation_analysis,
        "hypothesis_testing": hypothesis_testing,
        "regression_coefficients": regression_coefficients,
        "regression_summary": regression_summary,
        "forecast_model_comparison": pd.DataFrame(
            forecast_model_comparison
        ),
        "validated_forecasts": pd.DataFrame(
            validated_forecasts
        ),
    }

