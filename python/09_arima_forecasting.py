"""
PHASE 7C: ARIMA TIME-SERIES FORECASTING
Project: Kenya Cost of Living & Inflation Intelligence System
Period: February 2019 - November 2026

Author: By Sir Silvester Ochieng

Purpose:
1. Load and validate historical KNBS CPI data.
2. Reserve the final 12 months as a chronological test set.
3. Compare ARIMA models against naive benchmarks.
4. Evaluate CPI and annual inflation forecasts.
5. Examine residual autocorrelation.
6. Select the best model using holdout RMSE.
7. Refit the selected model on all observations.
8. Forecast the next 12 months with confidence intervals.

IMPORTANT:
These are statistical research forecasts, not official KNBS forecasts.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "cleaned"
    / "historical_overall_cpi_cleaned.csv"
)

TABLE_DIR = PROJECT_DIR / "reports" / "tables"
FIGURE_DIR = PROJECT_DIR / "reports" / "figures"
REPORT_DIR = PROJECT_DIR / "reports"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

HOLDOUT_MONTHS = 12
FORECAST_MONTHS = 12
CONFIDENCE_LEVEL = 0.95

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def find_column(data, possible_names, description):
    """
    Find a column using flexible column-name matching.
    """
    normalized = {
        str(column).strip().lower().replace(" ", "_"): column
        for column in data.columns
    }

    for name in possible_names:
        key = name.strip().lower().replace(" ", "_")
        if key in normalized:
            return normalized[key]

    raise ValueError(
        f"Could not identify the {description} column.\n"
        f"Available columns: {list(data.columns)}"
    )


def calculate_metrics(actual, predicted):
    """
    Calculate forecasting accuracy metrics.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    # CPI index values are positive, so MAPE is appropriate here.
    mape = np.mean(
        np.abs(errors / actual)
    ) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE (%)": mape
    }


def annual_inflation_from_forecast(
    forecast_values,
    forecast_dates,
    historical_series
):
    """
    Calculate forecast annual inflation using the observed CPI
    from exactly 12 months before each forecast month.

    For the 12-month test set, those comparison months should
    belong to the training period.
    """
    results = []

    for date, forecast_cpi in zip(
        forecast_dates,
        forecast_values
    ):
        comparison_date = date - pd.DateOffset(months=12)

        if comparison_date not in historical_series.index:
            results.append(np.nan)
            continue

        previous_cpi = historical_series.loc[comparison_date]

        inflation = (
            (forecast_cpi / previous_cpi) - 1
        ) * 100

        results.append(inflation)

    return np.array(results, dtype=float)


def save_chart(filename):
    """
    Save the current Matplotlib figure.
    """
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


# ============================================================
# 3. LOAD HISTORICAL CPI DATA
# ============================================================

print("\n" + "=" * 70)
print("PHASE 7C: ARIMA TIME-SERIES FORECASTING")
print("=" * 70)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"\nHistorical CPI file not found:\n{INPUT_FILE}\n"
        "Check that Phase 7A and Phase 7B have been completed."
    )

data = pd.read_csv(INPUT_FILE)

print("\nLoaded historical CPI dataset.")
print(f"Rows: {len(data)}")
print(f"Columns: {list(data.columns)}")


# ============================================================
# 4. IDENTIFY DATE AND CPI COLUMNS
# ============================================================

date_column = find_column(
    data,
    [
        "date",
        "period",
        "month",
        "observation_date"
    ],
    "date"
)

cpi_column = find_column(
    data,
    [
        "cpi_index",
        "overall_cpi",
        "cpi",
        "value",
        "index_value"
    ],
    "CPI index"
)

data[date_column] = pd.to_datetime(
    data[date_column],
    errors="coerce"
)

data[cpi_column] = pd.to_numeric(
    data[cpi_column],
    errors="coerce"
)

data = data[[date_column, cpi_column]].copy()

data = data.dropna()

data = data.rename(
    columns={
        date_column: "Date",
        cpi_column: "CPI_Index"
    }
)

data["Date"] = data["Date"].dt.to_period("M").dt.to_timestamp()

data = data.sort_values("Date")

if data["Date"].duplicated().any():
    raise ValueError(
        "Duplicate monthly dates found. Resolve them before modelling."
    )

data = data.set_index("Date")

if (data["CPI_Index"] <= 0).any():
    raise ValueError(
        "CPI index contains zero or negative values."
    )

expected_dates = pd.date_range(
    start=data.index.min(),
    end=data.index.max(),
    freq="MS"
)

if not data.index.equals(expected_dates):
    missing_dates = expected_dates.difference(data.index)

    raise ValueError(
        "The CPI series does not contain a complete monthly sequence.\n"
        f"Missing months: {list(missing_dates)}\n"
        "Do not fill missing CPI values automatically."
    )

cpi = data["CPI_Index"].astype(float)

print("\nDATA VALIDATION")
print("-" * 50)
print(f"Observations: {len(cpi)}")
print(f"First month: {cpi.index.min():%B %Y}")
print(f"Last month: {cpi.index.max():%B %Y}")
print(f"Minimum CPI: {cpi.min():.3f}")
print(f"Maximum CPI: {cpi.max():.3f}")

if len(cpi) <= HOLDOUT_MONTHS + 24:
    raise ValueError(
        "Not enough observations for the selected training and test periods."
    )


# ============================================================
# 5. CHRONOLOGICAL TRAIN-TEST SPLIT
# ============================================================

train = cpi.iloc[:-HOLDOUT_MONTHS]
test = cpi.iloc[-HOLDOUT_MONTHS:]

print("\nCHRONOLOGICAL VALIDATION")
print("-" * 50)
print(f"Training observations: {len(train)}")
print(f"Training period: {train.index.min():%b %Y} "
      f"to {train.index.max():%b %Y}")
print(f"Testing observations: {len(test)}")
print(f"Testing period: {test.index.min():%b %Y} "
      f"to {test.index.max():%b %Y}")

# The test set is kept separate from model fitting.
# All ARIMA models below forecast the entire 12-month test period
# from the same fixed training cutoff.


# ============================================================
# 6. BASELINE FORECASTS
# ============================================================

baseline_forecasts = {}

# Random-walk / last-observation benchmark.
baseline_forecasts["Naive Random Walk"] = np.repeat(
    train.iloc[-1],
    len(test)
)

# Seasonal naive: repeat the last 12 observed monthly CPI values.
baseline_forecasts["Seasonal Naive (12 months)"] = (
    train.iloc[-12:].to_numpy()
)

model_results = []

forecast_records = []

for model_name, predictions in baseline_forecasts.items():

    metrics = calculate_metrics(
        test.to_numpy(),
        predictions
    )

    model_results.append({
        "Model": model_name,
        "Model Type": "Benchmark",
        **metrics
    })

    for date, actual, predicted in zip(
        test.index,
        test.to_numpy(),
        predictions
    ):
        forecast_records.append({
            "Model": model_name,
            "Date": date,
            "Actual_CPI": actual,
            "Forecast_CPI": predicted
        })


# ============================================================
# 7. FIT AND COMPARE ARIMA MODELS
# ============================================================

ARIMA_CANDIDATES = [
    (1, 1, 0),
    (0, 1, 1),
    (1, 1, 1),
    (2, 1, 1)
]

fitted_models = {}
model_errors = []

print("\nFITTING ARIMA MODELS")
print("-" * 50)

for order in ARIMA_CANDIDATES:

    model_name = f"ARIMA{order}"

    print(f"\nFitting {model_name}...")

    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")

            model = ARIMA(
                train,
                order=order,
                enforce_stationarity=False,
                enforce_invertibility=False
            )

            fitted = model.fit()

        predictions = fitted.forecast(
            steps=len(test)
        )

        predictions = np.asarray(
            predictions,
            dtype=float
        )

        if not np.all(np.isfinite(predictions)):
            raise ValueError(
                "The model produced non-finite forecast values."
            )

        metrics = calculate_metrics(
            test.to_numpy(),
            predictions
        )

        fitted_models[model_name] = fitted

        model_results.append({
            "Model": model_name,
            "Model Type": "ARIMA",
            "Order": str(order),
            "AIC": fitted.aic,
            "BIC": fitted.bic,
            **metrics
        })

        for date, actual, predicted in zip(
            test.index,
            test.to_numpy(),
            predictions
        ):
            forecast_records.append({
                "Model": model_name,
                "Date": date,
                "Actual_CPI": actual,
                "Forecast_CPI": predicted
            })

        print(f"RMSE: {metrics['RMSE']:.4f}")
        print(f"MAE: {metrics['MAE']:.4f}")
        print(f"MAPE: {metrics['MAPE (%)']:.4f}%")

        if caught_warnings:
            print(
                f"Warnings recorded: {len(caught_warnings)}"
            )

            for warning in caught_warnings[:3]:
                print(f"  - {warning.message}")

    except Exception as error:
        message = f"{model_name}: {error}"

        model_errors.append(message)

        print(f"Could not fit {model_name}.")
        print(f"Reason: {error}")


if not fitted_models:
    raise RuntimeError(
        "None of the ARIMA models fitted successfully. "
        "Check the data and statsmodels installation."
    )


# ============================================================
# 8. MODEL PERFORMANCE TABLE
# ============================================================

results_df = pd.DataFrame(model_results)

results_df = results_df.sort_values(
    by="RMSE",
    ascending=True
).reset_index(drop=True)

results_df.to_csv(
    TABLE_DIR / "phase7c_model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")
print("-" * 70)
print(results_df.to_string(index=False))


# ============================================================
# 9. SELECT BEST ARIMA MODEL
# ============================================================

arima_results = results_df[
    results_df["Model Type"] == "ARIMA"
].copy()

if arima_results.empty:
    raise RuntimeError("No successful ARIMA model results available.")

best_arima_name = arima_results.iloc[0]["Model"]

best_arima = fitted_models[best_arima_name]

print("\nBEST ARIMA MODEL")
print("-" * 50)
print(f"Selected model: {best_arima_name}")
print(
    "Selection criterion: Lowest 12-month holdout RMSE "
    "among successfully fitted ARIMA candidates."
)

# Also identify the strongest overall benchmark or ARIMA model.
best_overall_name = results_df.iloc[0]["Model"]

print(f"Best overall model, including benchmarks: {best_overall_name}")


# ============================================================
# 10. HOLDOUT ANNUAL INFLATION FORECAST EVALUATION
# ============================================================

actual_annual_inflation = (
    (test / train.reindex(
        test.index - pd.DateOffset(months=12)
    ).to_numpy()) - 1
) * 100

# The prior-year comparison values should all be available
# in the training set for this 12-month holdout.
if actual_annual_inflation.isna().any():
    raise ValueError(
        "Could not calculate annual inflation for every holdout month."
    )

inflation_records = []

for model_name, predictions in baseline_forecasts.items():

    forecast_inflation = annual_inflation_from_forecast(
        predictions,
        test.index,
        cpi
    )

    metrics = calculate_metrics(
        actual_annual_inflation.to_numpy(),
        forecast_inflation
    )

    inflation_records.append({
        "Model": model_name,
        **metrics
    })


for model_name, fitted in fitted_models.items():

    predictions = fitted.forecast(
        steps=len(test)
    )

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    forecast_inflation = annual_inflation_from_forecast(
        predictions,
        test.index,
        cpi
    )

    metrics = calculate_metrics(
        actual_annual_inflation.to_numpy(),
        forecast_inflation
    )

    inflation_records.append({
        "Model": model_name,
        **metrics
    })


inflation_comparison = pd.DataFrame(
    inflation_records
).sort_values(
    "RMSE"
)

inflation_comparison.to_csv(
    TABLE_DIR / "phase7c_annual_inflation_model_comparison.csv",
    index=False
)

print("\nANNUAL INFLATION FORECAST COMPARISON")
print("-" * 70)
print(inflation_comparison.to_string(index=False))


# ============================================================
# 11. RESIDUAL DIAGNOSTICS
# ============================================================

residuals = pd.Series(
    best_arima.resid
).dropna()

print("\nRESIDUAL DIAGNOSTICS")
print("-" * 50)

print(f"Selected model: {best_arima_name}")
print(f"Residual observations: {len(residuals)}")
print(f"Residual mean: {residuals.mean():.6f}")
print(f"Residual standard deviation: {residuals.std():.6f}")

diagnostic_lags = min(
    12,
    max(1, len(residuals) // 5)
)

ljung_box = acorr_ljungbox(
    residuals,
    lags=[diagnostic_lags],
    return_df=True
)

ljung_box = ljung_box.reset_index()

ljung_box.to_csv(
    TABLE_DIR / "phase7c_ljung_box_diagnostic.csv",
    index=False
)

lb_p_value = float(ljung_box["lb_pvalue"].iloc[-1])

print(
    f"Ljung-Box p-value at lag {diagnostic_lags}: "
    f"{lb_p_value:.6f}"
)

if lb_p_value < 0.05:
    residual_interpretation = (
        "Evidence of residual autocorrelation remains. "
        "The model may not capture all time-series structure."
    )
else:
    residual_interpretation = (
        "No statistically significant residual autocorrelation "
        "was detected at the selected Ljung-Box lag."
    )

print(residual_interpretation)


# Residual time plot.
plt.figure(figsize=(12, 5))
plt.plot(residuals.index, residuals.values)
plt.axhline(0, linestyle="--")
plt.title(f"Residuals: {best_arima_name}")
plt.xlabel("Date")
plt.ylabel("Residual")
save_chart("18_arima_residuals.png")


# Residual ACF.
from statsmodels.graphics.tsaplots import plot_acf

plt.figure(figsize=(10, 5))
plot_acf(
    residuals,
    lags=min(24, len(residuals) - 1),
    zero=False
)
plt.title(f"Residual Autocorrelation: {best_arima_name}")
save_chart("19_arima_residual_acf.png")


# ============================================================
# 12. HOLDOUT FORECAST CHART
# ============================================================

best_holdout_forecast = np.asarray(
    best_arima.forecast(steps=len(test)),
    dtype=float
)

plt.figure(figsize=(13, 6))

plt.plot(
    train.index,
    train.values,
    label="Training CPI"
)

plt.plot(
    test.index,
    test.values,
    label="Actual Test CPI",
    linewidth=2
)

plt.plot(
    test.index,
    best_holdout_forecast,
    label=f"{best_arima_name} Forecast",
    linestyle="--",
    linewidth=2
)

plt.title("ARIMA Model: 12-Month Holdout Forecast")
plt.xlabel("Date")
plt.ylabel("CPI Index")
plt.legend()

save_chart("20_arima_holdout_forecast.png")


# ============================================================
# 13. REFIT SELECTED ARIMA MODEL ON FULL DATA
# ============================================================

print("\nREFITTING SELECTED MODEL ON FULL DATA")
print("-" * 50)

best_order = tuple(
    int(value)
    for value in best_arima_name.replace(
        "ARIMA", ""
    ).strip("()").split(",")
)

final_model = ARIMA(
    cpi,
    order=best_order,
    enforce_stationarity=False,
    enforce_invertibility=False
).fit()

future_result = final_model.get_forecast(
    steps=FORECAST_MONTHS
)

future_mean = np.asarray(
    future_result.predicted_mean,
    dtype=float
)

confidence_intervals = np.asarray(
    future_result.conf_int(
        alpha=1 - CONFIDENCE_LEVEL
    ),
    dtype=float
)

future_dates = pd.date_range(
    start=cpi.index[-1] + pd.DateOffset(months=1),
    periods=FORECAST_MONTHS,
    freq="MS"
)


# ============================================================
# 14. CREATE FUTURE FORECAST TABLE
# ============================================================

future_forecast = pd.DataFrame({
    "Date": future_dates,
    "Forecast_CPI": future_mean,
    "Lower_95_CI": confidence_intervals[:, 0],
    "Upper_95_CI": confidence_intervals[:, 1]
})

future_forecast["Forecast_Annual_Inflation (%)"] = (
    (
        future_forecast["Forecast_CPI"].to_numpy()
        /
        cpi.iloc[-12:].to_numpy()
    ) - 1
) * 100

future_forecast["Model"] = best_arima_name

future_forecast.to_csv(
    TABLE_DIR / "phase7c_next_12_months_forecast.csv",
    index=False
)

print("\nNEXT 12 MONTHS FORECAST")
print("-" * 70)
print(future_forecast.to_string(index=False))


# ============================================================
# 15. FUTURE FORECAST CHART
# ============================================================

plt.figure(figsize=(13, 6))

plt.plot(
    cpi.index,
    cpi.values,
    label="Historical CPI"
)

plt.plot(
    future_dates,
    future_mean,
    label="Forecast CPI",
    linestyle="--",
    linewidth=2
)

plt.fill_between(
    future_dates,
    confidence_intervals[:, 0],
    confidence_intervals[:, 1],
    alpha=0.2,
    label="95% Confidence Interval"
)

plt.axvline(
    cpi.index[-1],
    linestyle=":",
    label="Forecast Start"
)

plt.title(
    f"Kenya CPI: Next 12 Months Forecast ({best_arima_name})"
)

plt.xlabel("Date")
plt.ylabel("CPI Index")
plt.legend()

save_chart("21_arima_future_forecast.png")


# Annual inflation forecast chart.
plt.figure(figsize=(13, 6))

plt.plot(
    future_dates,
    future_forecast["Forecast_Annual_Inflation (%)"],
    marker="o",
    label="Forecast Annual Inflation"
)

plt.axhline(0, linestyle="--")

plt.title("Forecast Annual CPI Inflation")
plt.xlabel("Date")
plt.ylabel("Annual Inflation (%)")
plt.legend()

save_chart("22_arima_annual_inflation_forecast.png")


# ============================================================
# 16. SAVE FORECAST ACCURACY AND MODEL DETAILS
# ============================================================

forecast_details = pd.DataFrame({
    "Date": test.index,
    "Actual_CPI": test.to_numpy(),
    "Forecast_CPI": best_holdout_forecast,
    "Forecast_Error": (
        test.to_numpy() - best_holdout_forecast
    )
})

forecast_details["Actual_Annual_Inflation (%)"] = (
    actual_annual_inflation.to_numpy()
)

forecast_details["Forecast_Annual_Inflation (%)"] = (
    annual_inflation_from_forecast(
        best_holdout_forecast,
        test.index,
        cpi
    )
)

forecast_details.to_csv(
    TABLE_DIR / "phase7c_best_model_holdout_results.csv",
    index=False
)


# ============================================================
# 17. WRITE PHASE 7C REPORT
# ============================================================

best_metrics = arima_results[
    arima_results["Model"] == best_arima_name
].iloc[0]

overall_metrics = results_df[
    results_df["Model"] == best_overall_name
].iloc[0]

report_lines = [
    "=" * 75,
    "KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM",
    "PHASE 7C: ARIMA TIME-SERIES FORECASTING REPORT",
    "=" * 75,
    "",
    "Author: By Sir Silvester Ochieng",
    "",
    "1. STUDY PURPOSE",
    "This phase evaluates ARIMA models for forecasting the Kenyan CPI index.",
    "",
    "2. DATA",
    f"Observations: {len(cpi)}",
    f"Start date: {cpi.index.min():%B %Y}",
    f"End date: {cpi.index.max():%B %Y}",
    f"Training observations: {len(train)}",
    f"Testing observations: {len(test)}",
    "",
    "3. VALIDATION APPROACH",
    "The final 12 observations were reserved as a chronological holdout.",
    "Models were fitted using the training period only.",
    "The holdout forecast was generated as a fixed-origin 12-month forecast.",
    "The test data was not used to fit the candidate models.",
    "",
    "4. MODEL COMPARISON",
    results_df.to_string(index=False),
    "",
    "5. SELECTED ARIMA MODEL",
    f"Selected ARIMA: {best_arima_name}",
    "Selection criterion: Lowest holdout RMSE among successful ARIMA models.",
    f"ARIMA holdout MAE: {best_metrics['MAE']:.6f}",
    f"ARIMA holdout RMSE: {best_metrics['RMSE']:.6f}",
    f"ARIMA holdout MAPE: {best_metrics['MAPE (%)']:.6f}%",
    "",
    f"Best overall model: {best_overall_name}",
    f"Best overall RMSE: {overall_metrics['RMSE']:.6f}",
    "",
    "6. ANNUAL INFLATION FORECAST COMPARISON",
    inflation_comparison.to_string(index=False),
    "",
    "7. RESIDUAL DIAGNOSTICS",
    f"Ljung-Box lag: {diagnostic_lags}",
    f"Ljung-Box p-value: {lb_p_value:.6f}",
    residual_interpretation,
    "",
    "8. FUTURE FORECAST",
    f"Forecast horizon: {FORECAST_MONTHS} months",
    f"Selected model: {best_arima_name}",
    f"Confidence interval: {CONFIDENCE_LEVEL * 100:.0f}%",
    future_forecast.to_string(index=False),
    "",
    "9. MODEL LIMITATIONS",
    "- Forecasts depend on the historical CPI series being accurate.",
    "- Historical source values still require KNBS source-level verification.",
    "- ARIMA captures patterns in the CPI series, not every economic cause.",
    "- Unexpected policy, weather, fuel or exchange-rate shocks can alter inflation.",
    "- Confidence intervals do not cover every possible structural change.",
    "- A model with the lowest holdout RMSE is not automatically the best",
    "  economic model or the most reliable long-term forecasting model.",
    "- This analysis is not an official KNBS forecast.",
    "",
    "10. CONCLUSION",
    f"The selected ARIMA candidate was {best_arima_name}.",
    "Its performance should be interpreted alongside the benchmarks,",
    "annual inflation accuracy and residual diagnostics.",
    "",
    "By Sir Silvester Ochieng",
    "=" * 75
]

if model_errors:
    report_lines.extend([
        "",
        "MODEL FITTING ISSUES",
        *model_errors
    ])

report_text = "\n".join(report_lines)

report_file = REPORT_DIR / "arima_forecasting_report.txt"

with open(
    report_file,
    "w",
    encoding="utf-8"
) as file:
    file.write(report_text)


# ============================================================
# 18. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PHASE 7C COMPLETED")
print("=" * 70)

print(f"Best ARIMA model: {best_arima_name}")
print(f"Best overall model: {best_overall_name}")

print("\nFiles saved:")
print(f"1. {TABLE_DIR / 'phase7c_model_comparison.csv'}")
print(f"2. {TABLE_DIR / 'phase7c_annual_inflation_model_comparison.csv'}")
print(f"3. {TABLE_DIR / 'phase7c_best_model_holdout_results.csv'}")
print(f"4. {TABLE_DIR / 'phase7c_next_12_months_forecast.csv'}")
print(f"5. {TABLE_DIR / 'phase7c_ljung_box_diagnostic.csv'}")
print(f"6. {report_file}")

print("\nCharts saved:")
print("18_arima_residuals.png")
print("19_arima_residual_acf.png")
print("20_arima_holdout_forecast.png")
print("21_arima_future_forecast.png")
print("22_arima_annual_inflation_forecast.png")

print("\nBy Sir Silvester Ochieng")