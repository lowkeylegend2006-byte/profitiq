
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing


warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "data" / "raw" / "retail_sales.csv"
OUTPUT_DIR = ROOT / "data" / "processed"


def load_data():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE, parse_dates=["order_date"])

    required = [
        "order_id", "order_date", "product", "category",
        "quantity", "unit_price", "discount_rate",
        "unit_cost", "revenue", "cogs", "gross_profit",
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df[required].isna().any().any():
        raise ValueError("Missing values detected.")

    if df["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs detected.")

    if (df["revenue"] <= 0).any() or (df["quantity"] <= 0).any():
        raise ValueError("Invalid revenue or quantity values.")

    return df


def correlation_analysis(df):
    variables = [
        "quantity", "unit_price", "discount_rate",
        "unit_cost", "revenue", "cogs", "gross_profit",
    ]

    rows = []

    for i, first in enumerate(variables):
        for second in variables[i + 1:]:
            correlation, p_value = stats.pearsonr(
                df[first], df[second]
            )

            rows.append({
                "variable_1": first,
                "variable_2": second,
                "pearson_correlation": correlation,
                "p_value": p_value,
                "significant_at_5_pct": p_value < 0.05,
            })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT_DIR / "correlation_analysis.csv",
        index=False,
    )

    return result


def hypothesis_testing(df):
    data = df.copy()

    data["gross_margin_pct"] = (
        data["gross_profit"] / data["revenue"] * 100
    )

    discounted = data.loc[
        data["discount_rate"] > 0, "gross_margin_pct"
    ].dropna()

    non_discounted = data.loc[
        data["discount_rate"] == 0, "gross_margin_pct"
    ].dropna()

    test = stats.ttest_ind(
        discounted,
        non_discounted,
        equal_var=False,
    )

    difference = discounted.mean() - non_discounted.mean()

    variance_a = discounted.var(ddof=1)
    variance_b = non_discounted.var(ddof=1)

    se = np.sqrt(
        variance_a / len(discounted)
        + variance_b / len(non_discounted)
    )

    numerator = (
        variance_a / len(discounted)
        + variance_b / len(non_discounted)
    ) ** 2

    denominator = (
        (variance_a / len(discounted)) ** 2
        / (len(discounted) - 1)
        +
        (variance_b / len(non_discounted)) ** 2
        / (len(non_discounted) - 1)
    )

    degrees_freedom = numerator / denominator
    critical = stats.t.ppf(0.975, degrees_freedom)

    result = pd.DataFrame([{
        "comparison": "Discounted vs non-discounted gross margin",
        "discounted_transactions": len(discounted),
        "non_discounted_transactions": len(non_discounted),
        "discounted_mean_margin_pct": discounted.mean(),
        "non_discounted_mean_margin_pct": non_discounted.mean(),
        "mean_difference_percentage_points": difference,
        "t_statistic": test.statistic,
        "p_value": test.pvalue,
        "confidence_interval_lower": difference - critical * se,
        "confidence_interval_upper": difference + critical * se,
        "significant_at_5_pct": test.pvalue < 0.05,
    }])

    result.to_csv(
        OUTPUT_DIR / "hypothesis_testing.csv",
        index=False,
    )

    return result


def regression_analysis(df):
    model_data = df[
        ["revenue", "discount_rate", "quantity", "product"]
    ].copy()

    model_data = pd.get_dummies(
        model_data,
        columns=["product"],
        drop_first=True,
        dtype=float,
    )

    X = sm.add_constant(
        model_data.drop(columns=["revenue"])
    )

    y = model_data["revenue"]

    model = sm.OLS(y, X).fit(cov_type="HC3")

    intervals = model.conf_int()

    coefficients = pd.DataFrame({
        "variable": model.params.index,
        "coefficient": model.params.values,
        "standard_error": model.bse.values,
        "p_value": model.pvalues.values,
        "confidence_interval_lower": intervals[0].values,
        "confidence_interval_upper": intervals[1].values,
    })

    coefficients.to_csv(
        OUTPUT_DIR / "regression_coefficients.csv",
        index=False,
    )

    summary = pd.DataFrame([{
        "observations": int(model.nobs),
        "r_squared": model.rsquared,
        "adjusted_r_squared": model.rsquared_adj,
        "f_statistic": model.fvalue,
        "f_p_value": model.f_pvalue,
    }])

    summary.to_csv(
        OUTPUT_DIR / "regression_summary.csv",
        index=False,
    )

    return model, summary


def prepare_monthly_data(df):
    monthly = (
        df.set_index("order_date")
        .resample("MS")
        .agg(
            revenue=("revenue", "sum"),
            gross_profit=("gross_profit", "sum"),
        )
        .asfreq("MS", fill_value=0)
    )

    completed = monthly.loc[
        monthly.index < pd.Timestamp("2026-12-01")
    ]

    if len(completed) < 12:
        raise ValueError("At least 12 completed months are required.")

    return completed


def calculate_forecast_metrics(actual, predicted):
    errors = actual - predicted

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    nonzero = actual != 0

    mape = (
        np.abs(errors[nonzero] / actual[nonzero]).mean() * 100
        if nonzero.any()
        else np.nan
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "mape_pct": mape,
    }


def monthly_forecasting(df):
    completed = prepare_monthly_data(df)

    train = completed.iloc[:-3]
    test = completed.iloc[-3:]

    comparison_rows = []
    forecast_rows = []

    for metric in ["revenue", "gross_profit"]:
        actual = test[metric]

        naive_predictions = pd.Series(
            train[metric].iloc[-1],
            index=test.index,
        )

        naive_metrics = calculate_forecast_metrics(
            actual,
            naive_predictions,
        )

        comparison_rows.append({
            "metric": metric,
            "method": "Naive",
            **naive_metrics,
            "test_months": len(test),
        })

        holt_model = ExponentialSmoothing(
            train[metric],
            trend="add",
            seasonal=None,
            initialization_method="estimated",
        ).fit()

        holt_predictions = holt_model.forecast(len(test))

        holt_metrics = calculate_forecast_metrics(
            actual,
            holt_predictions,
        )

        comparison_rows.append({
            "metric": metric,
            "method": "Holt trend",
            **holt_metrics,
            "test_months": len(test),
        })

        if naive_metrics["mae"] <= holt_metrics["mae"]:
            best_method = "Naive"
            future_values = [completed[metric].iloc[-1]] * 3
        else:
            best_method = "Holt trend"

            final_model = ExponentialSmoothing(
                completed[metric],
                trend="add",
                seasonal=None,
                initialization_method="estimated",
            ).fit()

            future_values = final_model.forecast(3).values

        future_dates = pd.date_range(
            start=completed.index[-1] + pd.offsets.MonthBegin(1),
            periods=3,
            freq="MS",
        )

        for date, value in zip(future_dates, future_values):
            forecast_rows.append({
                "metric": metric,
                "selected_method": best_method,
                "date": date,
                "forecast": max(float(value), 0),
            })

    comparison = pd.DataFrame(comparison_rows)
    future = pd.DataFrame(forecast_rows)

    comparison.to_csv(
        OUTPUT_DIR / "forecast_model_comparison.csv",
        index=False,
    )

    future.to_csv(
        OUTPUT_DIR / "validated_forecasts.csv",
        index=False,
    )

    return comparison, future


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 58)
    print("       PROFITIQ STATISTICAL INTELLIGENCE")
    print("=" * 58)

    df = load_data()

    print(f"\nDataset loaded: {len(df):,} transactions")

    print("\n1. CORRELATION ANALYSIS")
    correlations = correlation_analysis(df)

    print(
        correlations.sort_values(
            "pearson_correlation",
            key=lambda x: x.abs(),
            ascending=False,
        ).head(8).to_string(index=False)
    )

    print("\n2. HYPOTHESIS TESTING")
    hypothesis = hypothesis_testing(df)
    print(hypothesis.to_string(index=False))

    print("\n3. REGRESSION ANALYSIS")
    regression, summary = regression_analysis(df)
    print(summary.to_string(index=False))

    print("\nDiscount coefficient:")
    print(regression.params["discount_rate"])

    print("\nDiscount p-value:")
    print(regression.pvalues["discount_rate"])

    print("\n4. FORECAST MODEL COMPARISON")
    comparison, future = monthly_forecasting(df)
    print(comparison.to_string(index=False))

    print("\n5. SELECTED FUTURE FORECASTS")
    print(future.to_string(index=False))

    print("\n" + "=" * 58)
    print("STATISTICAL REPORTS GENERATED SUCCESSFULLY")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 58)


if __name__ == "__main__":
    main()
