
"""
PHASE 7D: FORECAST ROBUSTNESS AND MODEL VALIDATION

Project:
Kenya Cost of Living & Inflation Intelligence System

Author: By Sir Silvester Ochieng

Objectives:
1. Conduct expanding-window rolling-origin backtesting.
2. Compare ARIMA and seasonal ARIMA candidates.
3. Compare models against naive benchmarks.
4. Evaluate CPI forecast errors across multiple periods.
5. Evaluate annual inflation forecast errors.
6. Investigate possible seasonality.
7. Examine residual autocorrelation.
8. Produce a model validation report.

All forecasts are statistical estimates, not official KNBS forecasts.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf


# ============================================================
# 1. CONFIGURATION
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

INITIAL_TRAIN_SIZE = 58
FORECAST_HORIZON = 12
ROLLING_STEP = 6

ARIMA_ORDERS = [
    (1, 1, 0),
    (0, 1, 1),
    (1, 1, 1),
    (2, 1, 1)
]

SEASONAL_CANDIDATES = [
    {
        "name": "SARIMA(1,1,1)x(0,0,1,12)",
        "order": (1, 1, 1),
        "seasonal_order": (0, 0, 1, 12)
    }
]

CONFIDENCE_LEVEL = 0.95


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def find_column(data, possible_names, description):

    normalized = {
        str(column).strip().lower().replace(" ", "_"): column
        for column in data.columns
    }

    for name in possible_names:

        key = name.strip().lower().replace(" ", "_")

        if key in normalized:
            return normalized[key]

    raise ValueError(
        f"Could not identify {description} column. "
        f"Available columns: {list(data.columns)}"
    )


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "MAPE (%)": float(
            np.mean(np.abs(errors / actual)) * 100
        ),
        "Mean Error (Bias)": float(np.mean(errors))
    }


def calculate_annual_inflation(
    forecast_values,
    forecast_dates,
    historical_cpi
):
    """
    Calculate year-on-year inflation using the CPI value
    observed exactly 12 months before each forecast month.

    In every rolling fold, these comparison observations
    must be available before the forecast origin.
    """

    results = []

    for date, forecast_value in zip(
        forecast_dates,
        forecast_values
    ):

        comparison_date = (
            date - pd.DateOffset(months=12)
        )

        if comparison_date not in historical_cpi.index:
            results.append(np.nan)
            continue

        previous_cpi = historical_cpi.loc[
            comparison_date
        ]

        inflation = (
            (forecast_value / previous_cpi) - 1
        ) * 100

        results.append(inflation)

    return np.asarray(results, dtype=float)


def save_chart(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def fit_and_forecast(
    model_name,
    train,
    horizon
):
    """
    Fit a candidate model and produce a fixed-origin
    multi-step forecast.
    """

    if model_name.startswith("ARIMA"):

        order_text = model_name.replace(
            "ARIMA", ""
        ).strip("()")

        order = tuple(
            int(value)
            for value in order_text.split(",")
        )

        model = ARIMA(
            train,
            order=order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        fitted = model.fit()

    elif model_name == "SARIMA(1,1,1)x(0,0,1,12)":

        model = SARIMAX(
            train,
            order=(1, 1, 1),
            seasonal_order=(0, 0, 1, 12),
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        fitted = model.fit(
            disp=False,
            maxiter=300
        )

    else:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    forecast = np.asarray(
        fitted.forecast(steps=horizon),
        dtype=float
    )

    if not np.all(np.isfinite(forecast)):
        raise ValueError(
            "Model produced non-finite forecast values."
        )

    return fitted, forecast


# ============================================================
# 3. LOAD AND VALIDATE DATA
# ============================================================

print("\n" + "=" * 75)
print("PHASE 7D: FORECAST ROBUSTNESS & MODEL VALIDATION")
print("=" * 75)

if not INPUT_FILE.exists():

    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

data = pd.read_csv(INPUT_FILE)

date_column = find_column(
    data,
    ["date", "period", "month"],
    "date"
)

cpi_column = find_column(
    data,
    [
        "overall_cpi",
        "cpi_index",
        "cpi",
        "value"
    ],
    "CPI"
)

data[date_column] = pd.to_datetime(
    data[date_column],
    errors="coerce"
)

data[cpi_column] = pd.to_numeric(
    data[cpi_column],
    errors="coerce"
)

data = data[[date_column, cpi_column]].dropna()

data = data.rename(
    columns={
        date_column: "Date",
        cpi_column: "CPI_Index"
    }
)

data["Date"] = (
    data["Date"]
    .dt.to_period("M")
    .dt.to_timestamp()
)

data = data.sort_values("Date")

if data["Date"].duplicated().any():
    raise ValueError(
        "Duplicate monthly dates detected."
    )

data = data.set_index("Date")

expected_dates = pd.date_range(
    start=data.index.min(),
    end=data.index.max(),
    freq="MS"
)

if not data.index.equals(expected_dates):

    missing = expected_dates.difference(data.index)

    raise ValueError(
        f"Missing monthly observations: {list(missing)}"
    )

cpi = data["CPI_Index"].astype(float)

if (cpi <= 0).any():
    raise ValueError(
        "CPI values must be positive."
    )

if len(cpi) < INITIAL_TRAIN_SIZE + FORECAST_HORIZON:
    raise ValueError(
        "Not enough observations for the validation design."
    )

print("\nDATA VALIDATION")
print("-" * 55)
print(f"Observations: {len(cpi)}")
print(f"Start: {cpi.index.min():%B %Y}")
print(f"End: {cpi.index.max():%B %Y}")
print(f"CPI minimum: {cpi.min():.3f}")
print(f"CPI maximum: {cpi.max():.3f}")


# ============================================================
# 4. GENERATE ROLLING FORECAST ORIGINS
# ============================================================

origins = list(
    range(
        INITIAL_TRAIN_SIZE,
        len(cpi) - FORECAST_HORIZON + 1,
        ROLLING_STEP
    )
)

if not origins:
    raise ValueError(
        "No valid rolling-origin folds were generated."
    )

print("\nROLLING-ORIGIN DESIGN")
print("-" * 55)
print(f"Initial training size: {INITIAL_TRAIN_SIZE}")
print(f"Forecast horizon: {FORECAST_HORIZON} months")
print(f"Rolling step: {ROLLING_STEP} months")
print(f"Number of folds: {len(origins)}")

fold_information = []

for fold_number, origin in enumerate(origins, start=1):

    train_end = cpi.index[origin - 1]
    test_start = cpi.index[origin]
    test_end = cpi.index[
        origin + FORECAST_HORIZON - 1
    ]

    fold_information.append({
        "Fold": fold_number,
        "Training_Observations": origin,
        "Training_End": train_end,
        "Test_Start": test_start,
        "Test_End": test_end
    })

fold_df = pd.DataFrame(fold_information)

fold_df.to_csv(
    TABLE_DIR / "phase7d_rolling_folds.csv",
    index=False
)

print(fold_df.to_string(index=False))


# ============================================================
# 5. DEFINE ALL MODELS
# ============================================================

model_names = [
    f"ARIMA{order}"
    for order in ARIMA_ORDERS
]

model_names += [
    item["name"]
    for item in SEASONAL_CANDIDATES
]

model_names += [
    "Naive Random Walk",
    "Seasonal Naive (12 months)"
]

print("\nMODELS TO BE EVALUATED")
print("-" * 55)

for name in model_names:
    print(name)


# ============================================================
# 6. ROLLING-ORIGIN BACKTESTING
# ============================================================

all_predictions = []
fold_metrics = []
fit_errors = []

print("\nSTARTING ROLLING-ORIGIN BACKTESTING")
print("=" * 75)

for fold_number, origin in enumerate(origins, start=1):

    train = cpi.iloc[:origin]

    test = cpi.iloc[
        origin:origin + FORECAST_HORIZON
    ]

    print(f"\nFOLD {fold_number}")
    print("-" * 55)
    print(
        f"Training: {train.index.min():%b %Y} "
        f"to {train.index.max():%b %Y}"
    )
    print(
        f"Testing: {test.index.min():%b %Y} "
        f"to {test.index.max():%b %Y}"
    )

    predictions_by_model = {}

    # --------------------------------------------------------
    # Benchmarks
    # --------------------------------------------------------

    predictions_by_model["Naive Random Walk"] = (
        np.repeat(
            train.iloc[-1],
            FORECAST_HORIZON
        )
    )

    predictions_by_model[
        "Seasonal Naive (12 months)"
    ] = train.iloc[-12:].to_numpy()

    # --------------------------------------------------------
    # ARIMA and SARIMA models
    # --------------------------------------------------------

    for model_name in model_names:

        if model_name in predictions_by_model:
            continue

        try:

            with warnings.catch_warnings(record=True) as caught:

                warnings.simplefilter("always")

                fitted, forecast = fit_and_forecast(
                    model_name,
                    train,
                    FORECAST_HORIZON
                )

            predictions_by_model[model_name] = forecast

            if caught:
                print(
                    f"{model_name}: {len(caught)} warning(s)"
                )

        except Exception as error:

            fit_errors.append({
                "Fold": fold_number,
                "Model": model_name,
                "Error": str(error)
            })

            print(
                f"{model_name} failed in fold {fold_number}: "
                f"{error}"
            )

    # --------------------------------------------------------
    # Evaluate each successful model
    # --------------------------------------------------------

    for model_name, forecast in predictions_by_model.items():

        metrics = calculate_metrics(
            test.to_numpy(),
            forecast
        )

        fold_metrics.append({
            "Fold": fold_number,
            "Model": model_name,
            **metrics
        })

        annual_forecast = calculate_annual_inflation(
            forecast,
            test.index,
            cpi
        )

        annual_actual = calculate_annual_inflation(
            test.to_numpy(),
            test.index,
            cpi
        )

        for i, date in enumerate(test.index):

            all_predictions.append({
                "Fold": fold_number,
                "Model": model_name,
                "Date": date,
                "Actual_CPI": test.iloc[i],
                "Forecast_CPI": forecast[i],
                "CPI_Error": (
                    test.iloc[i] - forecast[i]
                ),
                "Actual_Annual_Inflation": annual_actual[i],
                "Forecast_Annual_Inflation": annual_forecast[i]
            })


# ============================================================
# 7. SAVE FOLD-LEVEL RESULTS
# ============================================================

fold_metrics_df = pd.DataFrame(fold_metrics)

predictions_df = pd.DataFrame(all_predictions)

if fold_metrics_df.empty:
    raise RuntimeError(
        "No successful models were evaluated."
    )

fold_metrics_df.to_csv(
    TABLE_DIR / "phase7d_fold_metrics.csv",
    index=False
)

predictions_df.to_csv(
    TABLE_DIR / "phase7d_rolling_predictions.csv",
    index=False
)


# ============================================================
# 8. AGGREGATE MODEL PERFORMANCE
# ============================================================

summary_records = []

for model_name, group in fold_metrics_df.groupby("Model"):

    successful_folds = group["Fold"].nunique()

    prediction_group = predictions_df[
        predictions_df["Model"] == model_name
    ]

    pooled_metrics = calculate_metrics(
        prediction_group["Actual_CPI"],
        prediction_group["Forecast_CPI"]
    )

    summary_records.append({
        "Model": model_name,
        "Successful_Folds": successful_folds,
        "Average_Fold_MAE": group["MAE"].mean(),
        "Average_Fold_RMSE": group["RMSE"].mean(),
        "Average_Fold_MAPE (%)": group["MAPE (%)"].mean(),
        "Average_Fold_Bias": group["Mean Error (Bias)"].mean(),
        "Pooled_MAE": pooled_metrics["MAE"],
        "Pooled_RMSE": pooled_metrics["RMSE"],
        "Pooled_MAPE (%)": pooled_metrics["MAPE (%)"],
        "Pooled_Bias": pooled_metrics["Mean Error (Bias)"]
    })

summary_df = pd.DataFrame(
    summary_records
).sort_values(
    "Average_Fold_RMSE"
).reset_index(drop=True)

summary_df.to_csv(
    TABLE_DIR / "phase7d_model_robustness_comparison.csv",
    index=False
)

print("\nROLLING-ORIGIN MODEL PERFORMANCE")
print("=" * 90)
print(summary_df.to_string(index=False))


# ============================================================
# 9. SELECT BEST MODEL
# ============================================================

# Require a model to succeed in every fold.
eligible = summary_df[
    summary_df["Successful_Folds"] == len(origins)
].copy()

if eligible.empty:
    raise RuntimeError(
        "No model succeeded in every rolling fold. "
        "Inspect the fold metrics and fitting errors."
    )

best_model_name = eligible.iloc[0]["Model"]

best_model_metrics = eligible.iloc[0]

print("\nBEST ROBUSTNESS MODEL")
print("-" * 55)
print(f"Selected model: {best_model_name}")
print(
    "Selection: Lowest average fold RMSE among models "
    "that succeeded in every fold."
)
print(
    f"Average fold RMSE: "
    f"{best_model_metrics['Average_Fold_RMSE']:.4f}"
)


# ============================================================
# 10. ANNUAL INFLATION VALIDATION
# ============================================================

inflation_records = []

for model_name, group in predictions_df.groupby("Model"):

    valid = group.dropna(
        subset=[
            "Actual_Annual_Inflation",
            "Forecast_Annual_Inflation"
        ]
    )

    if valid.empty:
        continue

    metrics = calculate_metrics(
        valid["Actual_Annual_Inflation"],
        valid["Forecast_Annual_Inflation"]
    )

    inflation_records.append({
        "Model": model_name,
        "Observations": len(valid),
        "Annual_Inflation_MAE": metrics["MAE"],
        "Annual_Inflation_RMSE": metrics["RMSE"],
        "Annual_Inflation_MAPE (%)": metrics["MAPE (%)"],
        "Annual_Inflation_Bias": metrics["Mean Error (Bias)"]
    })

inflation_summary = pd.DataFrame(
    inflation_records
).sort_values(
    "Annual_Inflation_RMSE"
)

inflation_summary.to_csv(
    TABLE_DIR / "phase7d_annual_inflation_validation.csv",
    index=False
)

print("\nANNUAL INFLATION VALIDATION")
print("-" * 75)
print(inflation_summary.to_string(index=False))


# ============================================================
# 11. SEASONALITY INVESTIGATION
# ============================================================

first_difference = cpi.diff().dropna()

seasonal_acf = first_difference.autocorr(
    lag=12
)

print("\nSEASONALITY INVESTIGATION")
print("-" * 55)
print(
    f"Autocorrelation of first-differenced CPI at lag 12: "
    f"{seasonal_acf:.4f}"
)

# ACF chart of first differences.
plt.figure(figsize=(11, 5))

plot_acf(
    first_difference,
    lags=min(30, len(first_difference) - 1),
    zero=False
)

plt.title(
    "ACF of First-Differenced CPI: Seasonality Investigation"
)

save_chart("23_phase7d_differenced_cpi_acf.png")


# Compare seasonal and non-seasonal model performance.
seasonal_comparison = summary_df[
    summary_df["Model"].str.startswith(
        ("ARIMA", "SARIMA")
    )
].copy()

seasonal_comparison.to_csv(
    TABLE_DIR / "phase7d_seasonal_model_comparison.csv",
    index=False
)


# ============================================================
# 12. RESIDUAL DIAGNOSTICS FOR THE SELECTED MODEL
# ============================================================

# Fit the selected model using the complete historical series.
with warnings.catch_warnings(record=True) as final_warnings:

    warnings.simplefilter("always")

    final_fitted, _ = fit_and_forecast(
        best_model_name,
        cpi,
        FORECAST_HORIZON
    )

residuals = pd.Series(
    final_fitted.resid,
    index=cpi.index[-len(final_fitted.resid):]
).dropna()

diagnostic_lags = [
    lag
    for lag in [12, 24]
    if lag < len(residuals)
]

if not diagnostic_lags:
    diagnostic_lags = [
        min(10, len(residuals) - 1)
    ]

ljung_box = acorr_ljungbox(
    residuals,
    lags=diagnostic_lags,
    return_df=True
)

ljung_box.to_csv(
    TABLE_DIR / "phase7d_ljung_box_diagnostics.csv"
)

print("\nSELECTED MODEL RESIDUAL DIAGNOSTICS")
print("-" * 65)
print(f"Model: {best_model_name}")
print(f"Residual mean: {residuals.mean():.6f}")
print(f"Residual standard deviation: {residuals.std():.6f}")
print(ljung_box.to_string())

# Residual chart.
plt.figure(figsize=(12, 5))

plt.plot(
    residuals.index,
    residuals.values
)

plt.axhline(
    0,
    linestyle="--"
)

plt.title(
    f"Full-Series Residuals: {best_model_name}"
)

plt.xlabel("Date")
plt.ylabel("Residual")

save_chart("24_phase7d_selected_model_residuals.png")


# Residual ACF.
plt.figure(figsize=(11, 5))

plot_acf(
    residuals,
    lags=min(24, len(residuals) - 1),
    zero=False
)

plt.title(
    f"Residual ACF: {best_model_name}"
)

save_chart("25_phase7d_selected_model_residual_acf.png")


# ============================================================
# 13. VISUALISE ROLLING-ORIGIN PERFORMANCE
# ============================================================

plot_data = summary_df.sort_values(
    "Average_Fold_RMSE"
)

plt.figure(figsize=(12, 6))

plt.barh(
    plot_data["Model"],
    plot_data["Average_Fold_RMSE"]
)

plt.gca().invert_yaxis()

plt.title(
    "Rolling-Origin Forecast Performance"
)

plt.xlabel("Average Fold RMSE")
plt.ylabel("Model")

save_chart("26_phase7d_model_performance.png")


# ============================================================
# 14. VISUALISE BEST MODEL PREDICTIONS
# ============================================================

best_predictions = predictions_df[
    predictions_df["Model"] == best_model_name
].copy()

plt.figure(figsize=(13, 6))

plt.plot(
    cpi.index,
    cpi.values,
    label="Historical CPI",
    linewidth=1.5
)

for fold_number, group in best_predictions.groupby("Fold"):

    plt.plot(
        pd.to_datetime(group["Date"]),
        group["Forecast_CPI"],
        linestyle="--",
        marker="o",
        markersize=3,
        label=f"Fold {fold_number} forecast"
    )

plt.title(
    f"Rolling-Origin Predictions: {best_model_name}"
)

plt.xlabel("Date")
plt.ylabel("CPI Index")
plt.legend(fontsize=8)

save_chart("27_phase7d_rolling_predictions.png")


# ============================================================
# 15. FORECAST THE NEXT 12 MONTHS USING SELECTED MODEL
# ============================================================

future_fitted, future_values = fit_and_forecast(
    best_model_name,
    cpi,
    FORECAST_HORIZON
)

future_dates = pd.date_range(
    start=cpi.index[-1] + pd.DateOffset(months=1),
    periods=FORECAST_HORIZON,
    freq="MS"
)

# Obtain confidence intervals from the fitted model.
future_result = future_fitted.get_forecast(
    steps=FORECAST_HORIZON
)

confidence_intervals = np.asarray(
    future_result.conf_int(
        alpha=1 - CONFIDENCE_LEVEL
    ),
    dtype=float
)

future_annual_inflation = calculate_annual_inflation(
    future_values,
    future_dates,
    cpi
)

future_forecast = pd.DataFrame({
    "Date": future_dates,
    "Forecast_CPI": future_values,
    "Lower_95_CI": confidence_intervals[:, 0],
    "Upper_95_CI": confidence_intervals[:, 1],
    "Forecast_Annual_Inflation (%)": future_annual_inflation,
    "Selected_Model": best_model_name
})

future_forecast.to_csv(
    TABLE_DIR / "phase7d_final_12_month_forecast.csv",
    index=False
)

print("\nFINAL SELECTED MODEL FORECAST")
print("-" * 80)
print(future_forecast.to_string(index=False))


# ============================================================
# 16. FINAL FORECAST CHART
# ============================================================

plt.figure(figsize=(13, 6))

plt.plot(
    cpi.index,
    cpi.values,
    label="Historical CPI"
)

plt.plot(
    future_dates,
    future_values,
    linestyle="--",
    marker="o",
    label="Forecast CPI"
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
    f"Kenya CPI Forecast Using {best_model_name}"
)

plt.xlabel("Date")
plt.ylabel("CPI Index")
plt.legend()

save_chart("28_phase7d_final_forecast.png")


# ============================================================
# 17. RECORD FAILED MODEL FITS
# ============================================================

errors_df = pd.DataFrame(fit_errors)

errors_df.to_csv(
    TABLE_DIR / "phase7d_model_fit_errors.csv",
    index=False
)


# ============================================================
# 18. WRITE FINAL VALIDATION REPORT
# ============================================================

report_lines = [
    "=" * 80,
    "KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM",
    "PHASE 7D: FORECAST ROBUSTNESS & MODEL VALIDATION",
    "=" * 80,
    "",
    "Author: By Sir Silvester Ochieng",
    "",
    "1. DATA DESCRIPTION",
    f"Observations: {len(cpi)}",
    f"Start: {cpi.index.min():%B %Y}",
    f"End: {cpi.index.max():%B %Y}",
    "",
    "2. ROLLING-ORIGIN VALIDATION DESIGN",
    f"Initial training observations: {INITIAL_TRAIN_SIZE}",
    f"Forecast horizon: {FORECAST_HORIZON} months",
    f"Rolling step: {ROLLING_STEP} months",
    f"Number of folds: {len(origins)}",
    "",
    "3. ROLLING-ORIGIN MODEL PERFORMANCE",
    summary_df.to_string(index=False),
    "",
    "4. BEST ROBUSTNESS MODEL",
    f"Selected model: {best_model_name}",
    "Selection criterion: Lowest average fold RMSE among models",
    "that successfully completed every validation fold.",
    f"Average fold RMSE: {best_model_metrics['Average_Fold_RMSE']:.6f}",
    f"Average fold MAE: {best_model_metrics['Average_Fold_MAE']:.6f}",
    f"Average fold MAPE: {best_model_metrics['Average_Fold_MAPE (%)']:.6f}%",
    f"Average fold forecast bias: {best_model_metrics['Average_Fold_Bias']:.6f}",
    "",
    "5. ANNUAL INFLATION VALIDATION",
    inflation_summary.to_string(index=False),
    "",
    "6. SEASONALITY INVESTIGATION",
    f"ACF at lag 12 of first-differenced CPI: {seasonal_acf:.6f}",
    "The lag-12 autocorrelation is descriptive evidence only.",
    "It does not independently establish annual seasonality.",
    "Seasonal model performance must also be assessed out of sample.",
    "",
    "7. RESIDUAL DIAGNOSTICS",
    f"Selected model: {best_model_name}",
    f"Residual mean: {residuals.mean():.6f}",
    f"Residual standard deviation: {residuals.std():.6f}",
    ljung_box.to_string(),
    "",
    "8. NEXT 12 MONTHS FORECAST",
    future_forecast.to_string(index=False),
    "",
    "9. INTERPRETATION AND LIMITATIONS",
    "- Rolling-origin validation is stronger than relying on one holdout.",
    "- Forecast origins overlap, so fold errors are not independent.",
    "- The selected model is the best among the tested candidates.",
    "- A low RMSE does not prove that the model will remain accurate.",
    "- CPI forecasts do not identify the economic causes of inflation.",
    "- Structural changes and economic shocks can affect future accuracy.",
    "- Historical KNBS observations still require source-level verification.",
    "- The model forecasts are not official KNBS forecasts.",
    "",
    "10. CONCLUSION",
    f"The selected model under the stated validation design is {best_model_name}.",
    "Its performance should be judged using the full fold results,",
    "benchmark comparisons, inflation accuracy and residual diagnostics.",
    "",
    "By Sir Silvester Ochieng",
    "=" * 80
]

report_file = REPORT_DIR / "phase7d_validation_report.txt"

with open(
    report_file,
    "w",
    encoding="utf-8"
) as file:

    file.write("\n".join(report_lines))


# ============================================================
# 19. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("PHASE 7D COMPLETED")
print("=" * 75)

print(f"Validation folds: {len(origins)}")
print(f"Selected model: {best_model_name}")

print("\nMAIN OUTPUT FILES")
print("-" * 55)

output_files = [
    TABLE_DIR / "phase7d_rolling_folds.csv",
    TABLE_DIR / "phase7d_fold_metrics.csv",
    TABLE_DIR / "phase7d_rolling_predictions.csv",
    TABLE_DIR / "phase7d_model_robustness_comparison.csv",
    TABLE_DIR / "phase7d_annual_inflation_validation.csv",
    TABLE_DIR / "phase7d_seasonal_model_comparison.csv",
    TABLE_DIR / "phase7d_ljung_box_diagnostics.csv",
    TABLE_DIR / "phase7d_final_12_month_forecast.csv",
    TABLE_DIR / "phase7d_model_fit_errors.csv",
    report_file
]

for file_path in output_files:
    print(file_path)

print("\nCHARTS GENERATED")
print("-" * 55)

print("23_phase7d_differenced_cpi_acf.png")
print("24_phase7d_selected_model_residuals.png")
print("25_phase7d_selected_model_residual_acf.png")
print("26_phase7d_model_performance.png")
print("27_phase7d_rolling_predictions.png")
print("28_phase7d_final_forecast.png")

print("\nBy Sir Silvester Ochieng")
