
"""
KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM
PHASE 7G: FORECAST EVALUATION AND ECONOMIC INTERPRETATION

Author: By Sir Silvester Ochieng

Objectives:
1. Evaluate forecasts against actual CPI observations.
2. Compare selected SARIMA with ARIMA and alternative SARIMA.
3. Evaluate 80% and 95% forecast interval coverage.
4. Identify periods with larger forecast errors.
5. Examine parameter and characteristic-root stability.
6. Evaluate annual inflation forecast errors.
7. Produce an economic interpretation report.

Important:
- All validation is chronological.
- Each fold is fitted using its training data only.
- Validation folds overlap and are not independent.
- No CPI observations are fabricated or removed.
- Forecasts are model estimates, not official KNBS projections.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\silve\Documents\KENYA_INFLATION_INTELLIGENCE_2026"
)

INPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "cleaned"
    / "historical_overall_cpi_cleaned.csv"
)

REPORT_DIR = PROJECT_DIR / "reports"
TABLE_DIR = REPORT_DIR / "tables"
FIGURE_DIR = REPORT_DIR / "figures"

for folder in [REPORT_DIR, TABLE_DIR, FIGURE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

INITIAL_TRAIN_SIZE = 58
FORECAST_HORIZON = 12
ROLLING_STEP = 6
SEASONAL_PERIOD = 12

ALPHA_80 = 0.20
ALPHA_95 = 0.05

MODELS = [
    {
        "name": "Selected SARIMA(1,1,1)(0,0,1,12)",
        "order": (1, 1, 1),
        "seasonal_order": (0, 0, 1, 12),
        "model_df": 3,
    },
    {
        "name": "ARIMA(1,1,1)",
        "order": (1, 1, 1),
        "seasonal_order": (0, 0, 0, 0),
        "model_df": 2,
    },
    {
        "name": "SARIMA(0,1,1)(0,0,1,12)",
        "order": (0, 1, 1),
        "seasonal_order": (0, 0, 1, 12),
        "model_df": 2,
    },
]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def find_column(data, possible_names, description):
    lookup = {
        str(column).strip().lower().replace(" ", "_"): column
        for column in data.columns
    }

    for name in possible_names:
        key = name.strip().lower().replace(" ", "_")
        if key in lookup:
            return lookup[key]

    raise ValueError(
        f"Cannot identify {description} column. "
        f"Available columns: {list(data.columns)}"
    )


def fit_sarimax(series, specification):
    model = SARIMAX(
        series,
        order=specification["order"],
        seasonal_order=specification["seasonal_order"],
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
        simple_differencing=False,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = model.fit(disp=False, maxiter=300)

    messages = [str(item.message) for item in caught]

    converged = fitted.mle_retvals.get("converged", np.nan)

    return fitted, converged, messages


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    error = predicted - actual

    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "MAPE_percent": float(
            np.mean(np.abs(error / actual)) * 100
        ),
        "Bias_Forecast_Minus_Actual": float(np.mean(error)),
    }


def minimum_root_modulus(roots):
    roots = np.asarray(roots)

    if roots.size == 0:
        return np.nan

    return float(np.min(np.abs(roots)))


def extract_parameters(fitted, model_name, fold_label):
    rows = []

    for parameter_name, parameter_value in zip(
        fitted.param_names,
        fitted.params
    ):
        rows.append({
            "Model": model_name,
            "Fit": fold_label,
            "Parameter": parameter_name,
            "Estimate": float(parameter_value),
        })

    return rows


def extract_roots(fitted, model_name, fold_label):
    ar_roots = np.asarray(fitted.arroots)
    ma_roots = np.asarray(fitted.maroots)

    return {
        "Model": model_name,
        "Fit": fold_label,
        "Minimum_AR_Root_Modulus": minimum_root_modulus(ar_roots),
        "Minimum_MA_Root_Modulus": minimum_root_modulus(ma_roots),
        "AR_Roots": "; ".join(
            f"{value:.6g}" for value in ar_roots
        ),
        "MA_Roots": "; ".join(
            f"{value:.6g}" for value in ma_roots
        ),
    }


def calculate_coverage(actual, lower, upper):
    actual = np.asarray(actual, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    covered = (actual >= lower) & (actual <= upper)

    return {
        "Covered_Count": int(covered.sum()),
        "Total_Count": int(len(actual)),
        "Coverage_Percent": float(covered.mean() * 100),
        "Average_Interval_Width": float(
            np.mean(upper - lower)
        ),
    }


# ============================================================
# 3. LOAD HISTORICAL CPI
# ============================================================

print("\nPHASE 7G: FORECAST EVALUATION")
print("=" * 70)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Cannot find historical CPI file:\n{INPUT_FILE}"
    )

raw = pd.read_csv(INPUT_FILE)

date_column = find_column(
    raw,
    ["Date", "Period", "Month", "Observation_Date"],
    "date"
)

cpi_column = find_column(
    raw,
    ["CPI_Index", "CPI", "Value", "Overall_CPI", "Index"],
    "CPI index"
)

raw[date_column] = pd.to_datetime(
    raw[date_column],
    errors="coerce"
)

raw[cpi_column] = pd.to_numeric(
    raw[cpi_column],
    errors="coerce"
)

data = raw[[date_column, cpi_column]].dropna()

data = data.sort_values(date_column)
data = data.drop_duplicates(subset=date_column)

data = data.rename(
    columns={
        date_column: "Date",
        cpi_column: "CPI_Index",
    }
)

data = data.set_index("Date")

data.index = data.index.to_period("M").to_timestamp(how="start")
data = data.asfreq("MS")

if data["CPI_Index"].isna().any():
    raise ValueError(
        "Missing CPI months detected. Resolve missing values "
        "before continuing."
    )

if (data["CPI_Index"] <= 0).any():
    raise ValueError("CPI index values must be positive.")

cpi = data["CPI_Index"].astype(float)

if len(cpi) < INITIAL_TRAIN_SIZE + FORECAST_HORIZON:
    raise ValueError("Insufficient observations for validation.")

print(f"Observations: {len(cpi)}")
print(f"Start: {cpi.index.min():%B %Y}")
print(f"End: {cpi.index.max():%B %Y}")
print(f"Latest CPI: {cpi.iloc[-1]:.3f}")


# ============================================================
# 4. ROLLING-ORIGIN FORECAST EVALUATION
# ============================================================

print("\nSTEP 1: ROLLING-ORIGIN FORECAST EVALUATION")
print("-" * 70)

forecast_rows = []
fold_metric_rows = []
parameter_rows = []
root_rows = []
fit_warning_rows = []

fold_number = 0

for train_end in range(
    INITIAL_TRAIN_SIZE,
    len(cpi) - FORECAST_HORIZON + 1,
    ROLLING_STEP,
):
    fold_number += 1

    train = cpi.iloc[:train_end]
    test = cpi.iloc[
        train_end:train_end + FORECAST_HORIZON
    ]

    fold_label = f"Fold {fold_number}"

    print(
        f"\n{fold_label}: "
        f"Training through {train.index[-1]:%Y-%m}; "
        f"testing {test.index[0]:%Y-%m} to {test.index[-1]:%Y-%m}"
    )

    for specification in MODELS:
        model_name = specification["name"]

        try:
            fitted, converged, warning_messages = fit_sarimax(
                train,
                specification
            )

            prediction = fitted.get_forecast(
                steps=len(test)
            )

            mean_forecast = np.asarray(
                prediction.predicted_mean,
                dtype=float
            )

            ci80 = np.asarray(
                prediction.conf_int(alpha=ALPHA_80),
                dtype=float
            )

            ci95 = np.asarray(
                prediction.conf_int(alpha=ALPHA_95),
                dtype=float
            )

            # Previous 12 months are known at the forecast origin.
            # They provide the denominator for forecast year-on-year
            # inflation for this 12-month forecast horizon.
            previous_year_cpi = cpi.reindex(
                test.index - pd.DateOffset(months=12)
            ).to_numpy(dtype=float)

            if np.isnan(previous_year_cpi).any():
                raise ValueError(
                    "Missing previous-year CPI values for "
                    "annual inflation calculation."
                )

            actual_annual_inflation = (
                test.to_numpy(dtype=float) / previous_year_cpi - 1
            ) * 100

            forecast_annual_inflation = (
                mean_forecast / previous_year_cpi - 1
            ) * 100

            metrics = calculate_metrics(
                test.to_numpy(),
                mean_forecast
            )

            annual_metrics = calculate_metrics(
                actual_annual_inflation,
                forecast_annual_inflation
            )

            coverage80 = calculate_coverage(
                test.to_numpy(),
                ci80[:, 0],
                ci80[:, 1]
            )

            coverage95 = calculate_coverage(
                test.to_numpy(),
                ci95[:, 0],
                ci95[:, 1]
            )

            fold_metric_rows.append({
                "Fold": fold_number,
                "Model": model_name,
                "Train_End": train.index[-1],
                "Test_Start": test.index[0],
                "Test_End": test.index[-1],
                "Converged": converged,
                **metrics,
                "Annual_Inflation_MAE_pp": annual_metrics["MAE"],
                "Annual_Inflation_RMSE_pp": annual_metrics["RMSE"],
                "Annual_Inflation_MAPE_percent": (
                    annual_metrics["MAPE_percent"]
                ),
                "Annual_Inflation_Bias_pp": (
                    annual_metrics["Bias_Forecast_Minus_Actual"]
                ),
                "Coverage_80_percent": coverage80["Coverage_Percent"],
                "Coverage_95_percent": coverage95["Coverage_Percent"],
                "Average_80_Interval_Width": (
                    coverage80["Average_Interval_Width"]
                ),
                "Average_95_Interval_Width": (
                    coverage95["Average_Interval_Width"]
                ),
                "Warning_Count": len(warning_messages),
            })

            for i, date in enumerate(test.index):
                actual_cpi = float(test.iloc[i])
                forecast_cpi = float(mean_forecast[i])
                error = forecast_cpi - actual_cpi

                forecast_rows.append({
                    "Fold": fold_number,
                    "Model": model_name,
                    "Date": date,
                    "Actual_CPI": actual_cpi,
                    "Forecast_CPI": forecast_cpi,
                    "Forecast_Error": error,
                    "Absolute_Error": abs(error),
                    "Squared_Error": error ** 2,
                    "Lower_80_CI": ci80[i, 0],
                    "Upper_80_CI": ci80[i, 1],
                    "Lower_95_CI": ci95[i, 0],
                    "Upper_95_CI": ci95[i, 1],
                    "Covered_80_CI": (
                        ci80[i, 0] <= actual_cpi <= ci80[i, 1]
                    ),
                    "Covered_95_CI": (
                        ci95[i, 0] <= actual_cpi <= ci95[i, 1]
                    ),
                    "Actual_Annual_Inflation_percent": (
                        actual_annual_inflation[i]
                    ),
                    "Forecast_Annual_Inflation_percent": (
                        forecast_annual_inflation[i]
                    ),
                    "Annual_Inflation_Error_pp": (
                        forecast_annual_inflation[i]
                        - actual_annual_inflation[i]
                    ),
                })

            parameter_rows.extend(
                extract_parameters(
                    fitted, model_name, fold_label
                )
            )

            root_rows.append(
                extract_roots(
                    fitted, model_name, fold_label
                )
            )

            for message in warning_messages:
                fit_warning_rows.append({
                    "Fold": fold_number,
                    "Model": model_name,
                    "Warning": message,
                })

            print(
                f"  {model_name}: "
                f"RMSE={metrics['RMSE']:.4f}, "
                f"MAE={metrics['MAE']:.4f}, "
                f"80% coverage={coverage80['Coverage_Percent']:.1f}%, "
                f"95% coverage={coverage95['Coverage_Percent']:.1f}%"
            )

        except Exception as error:
            print(f"  FAILED: {model_name}: {error}")

            fit_warning_rows.append({
                "Fold": fold_number,
                "Model": model_name,
                "Warning": f"FIT FAILURE: {error}",
            })


# ============================================================
# 5. SAVE VALIDATION RESULTS
# ============================================================

forecast_table = pd.DataFrame(forecast_rows)
fold_metrics = pd.DataFrame(fold_metric_rows)
parameter_table = pd.DataFrame(parameter_rows)
root_table = pd.DataFrame(root_rows)
warning_table = pd.DataFrame(fit_warning_rows)

if forecast_table.empty or fold_metrics.empty:
    raise RuntimeError(
        "No successful forecasts were generated. "
        "Review the errors printed above."
    )

forecast_table.to_csv(
    TABLE_DIR / "phase7g_actual_vs_forecast.csv",
    index=False
)

fold_metrics.to_csv(
    TABLE_DIR / "phase7g_fold_performance.csv",
    index=False
)

parameter_table.to_csv(
    TABLE_DIR / "phase7g_parameter_estimates_by_fold.csv",
    index=False
)

root_table.to_csv(
    TABLE_DIR / "phase7g_characteristic_root_stability.csv",
    index=False
)

warning_table.to_csv(
    TABLE_DIR / "phase7g_model_warnings.csv",
    index=False
)


# ============================================================
# 6. AGGREGATE PERFORMANCE COMPARISON
# ============================================================

print("\nSTEP 2: AGGREGATE MODEL PERFORMANCE")
print("-" * 70)

performance_summary = (
    fold_metrics.groupby("Model")
    .agg(
        Successful_Folds=("RMSE", "count"),
        Average_Fold_MAE=("MAE", "mean"),
        Average_Fold_RMSE=("RMSE", "mean"),
        Average_Fold_MAPE=("MAPE_percent", "mean"),
        Average_CPI_Bias=("Bias_Forecast_Minus_Actual", "mean"),
        Average_Annual_Inflation_MAE_pp=(
            "Annual_Inflation_MAE_pp", "mean"
        ),
        Average_Annual_Inflation_RMSE_pp=(
            "Annual_Inflation_RMSE_pp", "mean"
        ),
        Average_80_Coverage=("Coverage_80_percent", "mean"),
        Average_95_Coverage=("Coverage_95_percent", "mean"),
        Average_80_Width=("Average_80_Interval_Width", "mean"),
        Average_95_Width=("Average_95_Interval_Width", "mean"),
    )
    .reset_index()
)

performance_summary = performance_summary.sort_values(
    "Average_Fold_RMSE"
)

performance_summary.to_csv(
    TABLE_DIR / "phase7g_model_performance_summary.csv",
    index=False
)

print(performance_summary.to_string(index=False))


# ============================================================
# 7. POOLED ERROR SUMMARY
# ============================================================

pooled_rows = []

for model_name, group in forecast_table.groupby("Model"):
    metrics = calculate_metrics(
        group["Actual_CPI"],
        group["Forecast_CPI"]
    )

    annual_metrics = calculate_metrics(
        group["Actual_Annual_Inflation_percent"],
        group["Forecast_Annual_Inflation_percent"]
    )

    pooled_rows.append({
        "Model": model_name,
        "Pooled_Forecast_Count": len(group),
        **metrics,
        "Annual_Inflation_MAE_pp": annual_metrics["MAE"],
        "Annual_Inflation_RMSE_pp": annual_metrics["RMSE"],
        "Annual_Inflation_Bias_pp": (
            annual_metrics["Bias_Forecast_Minus_Actual"]
        ),
        "Coverage_80_percent": (
            group["Covered_80_CI"].mean() * 100
        ),
        "Coverage_95_percent": (
            group["Covered_95_CI"].mean() * 100
        ),
        "Mean_80_Interval_Width": (
            group["Upper_80_CI"] - group["Lower_80_CI"]
        ).mean(),
        "Mean_95_Interval_Width": (
            group["Upper_95_CI"] - group["Lower_95_CI"]
        ).mean(),
    })

pooled_summary = pd.DataFrame(pooled_rows)

pooled_summary.to_csv(
    TABLE_DIR / "phase7g_pooled_forecast_performance.csv",
    index=False
)


# ============================================================
# 8. FORECAST ERROR INVESTIGATION
# ============================================================

print("\nSTEP 3: FORECAST ERROR INVESTIGATION")
print("-" * 70)

selected_name = MODELS[0]["name"]

selected_forecasts = forecast_table[
    forecast_table["Model"] == selected_name
].copy()

selected_forecasts["Large_Error_Flag"] = (
    selected_forecasts["Absolute_Error"] > 2.0
)

selected_forecasts = selected_forecasts.sort_values(
    "Absolute_Error",
    ascending=False
)

selected_forecasts.to_csv(
    TABLE_DIR / "phase7g_selected_model_error_investigation.csv",
    index=False
)

print("Largest selected-model forecast errors:")
print(
    selected_forecasts[
        [
            "Fold",
            "Date",
            "Actual_CPI",
            "Forecast_CPI",
            "Forecast_Error",
            "Absolute_Error",
            "Large_Error_Flag",
        ]
    ].head(15).to_string(index=False)
)


# ============================================================
# 9. PARAMETER STABILITY INCLUDING FULL SAMPLE
# ============================================================

print("\nSTEP 4: PARAMETER AND ROOT STABILITY")
print("-" * 70)

full_parameter_rows = []
full_root_rows = []

for specification in MODELS:
    fitted, converged, messages = fit_sarimax(
        cpi,
        specification
    )

    full_parameter_rows.extend(
        extract_parameters(
            fitted,
            specification["name"],
            "Full Sample"
        )
    )

    full_root_rows.append(
        extract_roots(
            fitted,
            specification["name"],
            "Full Sample"
        )
    )

    for message in messages:
        fit_warning_rows.append({
            "Fold": "Full Sample",
            "Model": specification["name"],
            "Warning": message,
        })

full_parameter_table = pd.DataFrame(full_parameter_rows)
full_root_table = pd.DataFrame(full_root_rows)

all_parameter_estimates = pd.concat(
    [parameter_table, full_parameter_table],
    ignore_index=True
)

all_root_estimates = pd.concat(
    [root_table, full_root_table],
    ignore_index=True
)

all_parameter_estimates.to_csv(
    TABLE_DIR / "phase7g_all_parameter_estimates.csv",
    index=False
)

all_root_estimates.to_csv(
    TABLE_DIR / "phase7g_all_root_estimates.csv",
    index=False
)

stability_summary = (
    parameter_table.groupby(["Model", "Parameter"])
    .agg(
        Fold_Mean=("Estimate", "mean"),
        Fold_Standard_Deviation=("Estimate", "std"),
        Fold_Minimum=("Estimate", "min"),
        Fold_Maximum=("Estimate", "max"),
        Fold_Count=("Estimate", "count"),
    )
    .reset_index()
)

full_values = full_parameter_table.rename(
    columns={
        "Fit": "Full_Sample_Fit",
        "Estimate": "Full_Sample_Estimate",
    }
)[["Model", "Parameter", "Full_Sample_Estimate"]]

stability_summary = stability_summary.merge(
    full_values,
    on=["Model", "Parameter"],
    how="left"
)

stability_summary["Full_Sample_Outside_Fold_Range"] = (
    (stability_summary["Full_Sample_Estimate"]
     < stability_summary["Fold_Minimum"])
    |
    (stability_summary["Full_Sample_Estimate"]
     > stability_summary["Fold_Maximum"])
)

stability_summary.to_csv(
    TABLE_DIR / "phase7g_parameter_stability_summary.csv",
    index=False
)

print(stability_summary.to_string(index=False))


# ============================================================
# 10. ROOT STABILITY SUMMARY
# ============================================================

root_stability_summary = (
    root_table.groupby("Model")
    .agg(
        AR_Root_Mean=("Minimum_AR_Root_Modulus", "mean"),
        AR_Root_Min=("Minimum_AR_Root_Modulus", "min"),
        AR_Root_Max=("Minimum_AR_Root_Modulus", "max"),
        MA_Root_Mean=("Minimum_MA_Root_Modulus", "mean"),
        MA_Root_Min=("Minimum_MA_Root_Modulus", "min"),
        MA_Root_Max=("Minimum_MA_Root_Modulus", "max"),
        Successful_Fits=("Fit", "count"),
    )
    .reset_index()
)

root_full_values = full_root_table.rename(
    columns={
        "Minimum_AR_Root_Modulus": "Full_Sample_Min_AR_Root",
        "Minimum_MA_Root_Modulus": "Full_Sample_Min_MA_Root",
    }
)[[
    "Model",
    "Full_Sample_Min_AR_Root",
    "Full_Sample_Min_MA_Root",
]]

root_stability_summary = root_stability_summary.merge(
    root_full_values,
    on="Model",
    how="left"
)

root_stability_summary.to_csv(
    TABLE_DIR / "phase7g_root_stability_summary.csv",
    index=False
)

print("\nCharacteristic root stability:")
print(root_stability_summary.to_string(index=False))


# ============================================================
# 11. FINAL MODEL FORECAST FROM FULL HISTORICAL SERIES
# ============================================================

print("\nSTEP 5: UPDATED 12-MONTH FORECAST")
print("-" * 70)

selected_specification = MODELS[0]

final_model, final_converged, final_warnings = fit_sarimax(
    cpi,
    selected_specification
)

final_forecast = final_model.get_forecast(
    steps=FORECAST_HORIZON
)

final_mean = np.asarray(
    final_forecast.predicted_mean,
    dtype=float
)

final_ci95 = np.asarray(
    final_forecast.conf_int(alpha=ALPHA_95),
    dtype=float
)

future_dates = pd.date_range(
    start=cpi.index[-1] + pd.offsets.MonthBegin(1),
    periods=FORECAST_HORIZON,
    freq="MS"
)

previous_year_values = cpi.reindex(
    future_dates - pd.DateOffset(months=12)
).to_numpy(dtype=float)

if np.isnan(previous_year_values).any():
    raise ValueError(
        "Unable to derive forecast annual inflation because "
        "previous-year CPI values are missing."
    )

future_annual_inflation = (
    final_mean / previous_year_values - 1
) * 100

final_forecast_table = pd.DataFrame({
    "Date": future_dates,
    "Forecast_CPI": final_mean,
    "Lower_95_CI": final_ci95[:, 0],
    "Upper_95_CI": final_ci95[:, 1],
    "Forecast_Annual_Inflation_percent": future_annual_inflation,
})

final_forecast_table.to_csv(
    TABLE_DIR / "phase7g_final_12_month_forecast.csv",
    index=False
)

print(f"Full-sample convergence: {final_converged}")
print(final_forecast_table.to_string(index=False))


# ============================================================
# 12. ECONOMIC INTERPRETATION CALCULATIONS
# ============================================================

latest_cpi = float(cpi.iloc[-1])
last_historical_date = cpi.index[-1]

latest_annual_inflation = np.nan

if len(cpi) > 12:
    latest_annual_inflation = (
        cpi.iloc[-1] / cpi.iloc[-13] - 1
    ) * 100

forecast_end_cpi = float(final_mean[-1])

forecast_cumulative_index_change = (
    forecast_end_cpi / latest_cpi - 1
) * 100

average_forecast_annual_inflation = float(
    np.mean(future_annual_inflation)
)

highest_forecast_inflation = float(
    np.max(future_annual_inflation)
)

lowest_forecast_inflation = float(
    np.min(future_annual_inflation)
)

highest_forecast_month = future_dates[
    int(np.argmax(future_annual_inflation))
]

lowest_forecast_month = future_dates[
    int(np.argmin(future_annual_inflation))
]


# ============================================================
# 13. VISUALISATIONS
# ============================================================

print("\nSTEP 6: GENERATING VISUALISATIONS")
print("-" * 70)

# Chart 39: Actual versus forecast, selected model
plt.figure(figsize=(14, 7))

plt.plot(
    cpi.index,
    cpi.values,
    label="Historical CPI",
    linewidth=2
)

plt.plot(
    future_dates,
    final_mean,
    linestyle="--",
    marker="o",
    label="Next 12-month forecast"
)

plt.fill_between(
    future_dates,
    final_ci95[:, 0],
    final_ci95[:, 1],
    alpha=0.2,
    label="95% forecast interval"
)

plt.xlabel("Month")
plt.ylabel("CPI Index")
plt.title(
    "Kenya CPI: Historical Data and Updated Forecast\n"
    "By Sir Silvester Ochieng"
)
plt.legend()
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "39_phase7g_actual_and_forecast.png",
    dpi=300
)
plt.close()


# Chart 40: Forecast errors by model
plt.figure(figsize=(13, 7))

for model_name, group in forecast_table.groupby("Model"):
    plt.scatter(
        group["Date"],
        group["Forecast_Error"],
        label=model_name,
        alpha=0.7
    )

plt.axhline(0, linestyle="--")
plt.xlabel("Actual Observation Month")
plt.ylabel("Forecast Error (Forecast - Actual)")
plt.title(
    "Phase 7G: Historical CPI Forecast Errors\n"
    "By Sir Silvester Ochieng"
)
plt.legend()
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "40_phase7g_forecast_errors.png",
    dpi=300
)
plt.close()


# Chart 41: Prediction interval coverage
coverage_plot = performance_summary.set_index("Model")[
    ["Average_80_Coverage", "Average_95_Coverage"]
]

coverage_plot.plot(
    kind="bar",
    figsize=(12, 7)
)

plt.axhline(80, linestyle="--", label="80% nominal coverage")
plt.axhline(95, linestyle=":", label="95% nominal coverage")
plt.ylabel("Average Fold Coverage (%)")
plt.xlabel("Model")
plt.title(
    "Phase 7G: Forecast Interval Coverage\n"
    "By Sir Silvester Ochieng"
)
plt.xticks(rotation=25, ha="right")
plt.legend()
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "41_phase7g_interval_coverage.png",
    dpi=300
)
plt.close()


# Chart 42: Parameter stability
selected_parameters = stability_summary[
    stability_summary["Model"] == selected_name
]

if not selected_parameters.empty:
    plt.figure(figsize=(12, 7))

    positions = np.arange(len(selected_parameters))

    plt.errorbar(
        positions,
        selected_parameters["Fold_Mean"],
        yerr=selected_parameters["Fold_Standard_Deviation"],
        fmt="o",
        capsize=5,
        label="Fold mean ± standard deviation"
    )

    plt.scatter(
        positions,
        selected_parameters["Full_Sample_Estimate"],
        marker="x",
        s=90,
        label="Full-sample estimate"
    )

    plt.xticks(
        positions,
        selected_parameters["Parameter"],
        rotation=30,
        ha="right"
    )

    plt.ylabel("Parameter Estimate")
    plt.title(
        "Phase 7G: Selected SARIMA Parameter Stability\n"
        "By Sir Silvester Ochieng"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "42_phase7g_parameter_stability.png",
        dpi=300
    )
    plt.close()


# Chart 43: Annual inflation forecast
plt.figure(figsize=(12, 6))

plt.plot(
    future_dates,
    future_annual_inflation,
    marker="o"
)

plt.xlabel("Month")
plt.ylabel("Annual Inflation (%)")
plt.title(
    "Phase 7G: Forecast Annual Inflation\n"
    "By Sir Silvester Ochieng"
)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "43_phase7g_annual_inflation_forecast.png",
    dpi=300
)
plt.close()


# ============================================================
# 14. FINAL REPORT
# ============================================================

report_path = (
    REPORT_DIR / "phase7g_forecast_evaluation_report.txt"
)

with open(report_path, "w", encoding="utf-8") as report:
    report.write(
        "KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM\n"
    )
    report.write(
        "PHASE 7G: FORECAST EVALUATION AND ECONOMIC INTERPRETATION\n"
    )
    report.write("By Sir Silvester Ochieng\n")
    report.write("=" * 78 + "\n\n")

    report.write("1. DATA DESCRIPTION\n")
    report.write(f"Observations: {len(cpi)}\n")
    report.write(f"Start: {cpi.index.min():%B %Y}\n")
    report.write(f"End: {cpi.index.max():%B %Y}\n")
    report.write(f"Latest CPI index: {latest_cpi:.4f}\n")
    report.write(
        f"Latest calculated annual CPI change: "
        f"{latest_annual_inflation:.4f}%\n\n"
    )

    report.write("2. VALIDATION DESIGN\n")
    report.write(f"Initial training size: {INITIAL_TRAIN_SIZE}\n")
    report.write(f"Forecast horizon: {FORECAST_HORIZON} months\n")
    report.write(f"Rolling step: {ROLLING_STEP} months\n")
    report.write(f"Number of planned folds: {fold_number}\n")
    report.write(
        "Each fold fits its model only on observations available "
        "at that forecast origin.\n"
    )
    report.write(
        "Validation windows overlap; pooled forecasts are therefore "
        "not independent observations.\n\n"
    )

    report.write("3. MODEL PERFORMANCE SUMMARY\n")
    report.write(performance_summary.to_string(index=False))
    report.write("\n\n")

    report.write("4. POOLED FORECAST PERFORMANCE\n")
    report.write(pooled_summary.to_string(index=False))
    report.write("\n\n")

    report.write("5. SELECTED MODEL FORECAST ERROR INVESTIGATION\n")
    report.write(
        selected_forecasts[
            [
                "Fold",
                "Date",
                "Actual_CPI",
                "Forecast_CPI",
                "Forecast_Error",
                "Absolute_Error",
            ]
        ].head(15).to_string(index=False)
    )
    report.write("\n\n")

    report.write("6. PARAMETER STABILITY\n")
    report.write(stability_summary.to_string(index=False))
    report.write("\n\n")

    report.write("7. CHARACTERISTIC ROOT STABILITY\n")
    report.write(root_stability_summary.to_string(index=False))
    report.write("\n\n")

    report.write("8. ECONOMIC INTERPRETATION\n")
    report.write(
        f"Latest observed CPI index: {latest_cpi:.4f}\n"
    )
    report.write(
        f"Forecast CPI index at {future_dates[-1]:%B %Y}: "
        f"{forecast_end_cpi:.4f}\n"
    )
    report.write(
        f"Cumulative change in CPI index from latest observation "
        f"to forecast endpoint: "
        f"{forecast_cumulative_index_change:.4f}%\n"
    )
    report.write(
        f"Average forecast annual inflation across the next 12 months: "
        f"{average_forecast_annual_inflation:.4f}%\n"
    )
    report.write(
        f"Highest forecast annual inflation: "
        f"{highest_forecast_inflation:.4f}% "
        f"({highest_forecast_month:%B %Y})\n"
    )
    report.write(
        f"Lowest forecast annual inflation: "
        f"{lowest_forecast_inflation:.4f}% "
        f"({lowest_forecast_month:%B %Y})\n\n"
    )

    report.write("9. INTERPRETATION LIMITATIONS\n")
    report.write(
        "- The CPI index measures changes in the weighted consumer "
        "basket, not the exact expenses of every household.\n"
        "- Annual inflation is a percentage change relative to the "
        "corresponding month one year earlier.\n"
        "- A rising CPI index can coexist with a falling annual "
        "inflation rate.\n"
        "- Forecast errors from overlapping folds are not independent.\n"
        "- Interval coverage estimates are descriptive and based on "
        "a limited number of overlapping forecasts.\n"
        "- Parameter variation can reflect sample changes and "
        "estimation uncertainty.\n"
        "- Characteristic roots close to the unit circle indicate "
        "potential boundary sensitivity.\n"
        "- Historical source values and CPI methodology should be "
        "verified against original KNBS releases.\n"
        "- These are statistical model forecasts, not official KNBS "
        "forecasts or causal estimates.\n"
    )

    report.write("\nBy Sir Silvester Ochieng\n")

warning_table = pd.DataFrame(fit_warning_rows)

warning_table.to_csv(
    TABLE_DIR / "phase7g_model_warnings.csv",
    index=False
)

print("\nPHASE 7G COMPLETED SUCCESSFULLY")
print("=" * 70)
print(f"Report: {report_path}")
print(f"Tables: {TABLE_DIR}")
print(f"Figures: {FIGURE_DIR}")
print("\nBy Sir Silvester Ochieng")
