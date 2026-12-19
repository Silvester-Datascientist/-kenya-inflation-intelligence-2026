
"""
PHASE 7I: EXPANDING-WINDOW VS ROLLING-WINDOW FORECASTING

Project:
KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM

Author: By Sir Silvester Ochieng

Models:
1. SARIMA(1,1,1)(0,0,1,12)
2. ARIMA(1,1,1)

Validation:
- Five common rolling-origin forecast dates.
- Twelve-month forecast horizon.
- Expanding training window.
- Fixed 58-month rolling training window.

The comparison is descriptive and uses chronological validation.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "cleaned"
    / "historical_overall_cpi_cleaned.csv"
)

TABLE_DIR = BASE_DIR / "reports" / "tables"
FIGURE_DIR = BASE_DIR / "reports" / "figures"
REPORT_DIR = BASE_DIR / "reports"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = REPORT_DIR / "phase7i_window_comparison_report.txt"

INITIAL_TRAIN_SIZE = 58
ROLLING_WINDOW_SIZE = 58
FORECAST_HORIZON = 12
ROLLING_STEP = 6

plt.style.use("ggplot")
plt.rcParams["figure.figsize"] = (12, 6)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = predicted - actual

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    mape = np.mean(
        np.abs(errors / actual)
    ) * 100

    bias = np.mean(errors)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_percent": mape,
        "Bias_Forecast_minus_Actual": bias
    }


def fit_model(model_name, training_data):

    if model_name == "Selected SARIMA":

        model = SARIMAX(
            training_data,
            order=(1, 1, 1),
            seasonal_order=(0, 0, 1, 12),
            trend="n",
            enforce_stationarity=False,
            enforce_invertibility=False
        )

    elif model_name == "ARIMA(1,1,1)":

        model = SARIMAX(
            training_data,
            order=(1, 1, 1),
            seasonal_order=(0, 0, 0, 0),
            trend="n",
            enforce_stationarity=False,
            enforce_invertibility=False
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        fitted = model.fit(
            disp=False,
            maxiter=1000
        )

    converged = fitted.mle_retvals.get(
        "converged",
        None
    )

    warning_messages = [
        str(w.message) for w in caught
    ]

    return fitted, converged, warning_messages


def annual_inflation_from_forecast(
    forecast_index,
    forecast_values,
    historical_cpi
):
    """
    Annual inflation for each forecast month:
    forecast CPI / actual CPI from 12 months earlier - 1.

    All comparison dates have a known 12-month baseline
    in the historical training information.
    """

    result = []

    for date, forecast_value in zip(
        forecast_index,
        forecast_values
    ):

        comparison_date = date - pd.DateOffset(months=12)

        baseline = historical_cpi.get(
            comparison_date,
            np.nan
        )

        if pd.isna(baseline) or baseline == 0:
            result.append(np.nan)
        else:
            result.append(
                (forecast_value / baseline - 1) * 100
            )

    return np.asarray(result, dtype=float)


# ============================================================
# 3. LOAD DATA
# ============================================================

print("=" * 70)
print("PHASE 7I: EXPANDING VS ROLLING WINDOW FORECASTING")
print("=" * 70)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Historical CPI file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

required_columns = ["date", "overall_cpi"]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

df["overall_cpi"] = pd.to_numeric(
    df["overall_cpi"],
    errors="coerce"
)

df = (
    df.dropna(subset=["date", "overall_cpi"])
    .sort_values("date")
    .drop_duplicates(subset=["date"])
    .set_index("date")
)

df = df.asfreq("MS")

if df["overall_cpi"].isna().any():
    raise ValueError(
        "Missing monthly CPI observations detected."
    )

cpi = df["overall_cpi"].astype(float)
cpi.name = "CPI_Index"

if len(cpi) < INITIAL_TRAIN_SIZE + FORECAST_HORIZON:
    raise ValueError(
        "Not enough observations for the validation design."
    )

print(f"Observations: {len(cpi)}")
print(f"Start: {cpi.index.min():%B %Y}")
print(f"End: {cpi.index.max():%B %Y}")
print(f"Latest CPI: {cpi.iloc[-1]:.3f}")


# ============================================================
# 4. GENERATE COMMON FORECAST ORIGINS
# ============================================================

print("\nSTEP 1: VALIDATION DESIGN")
print("-" * 70)

origins = list(
    range(
        INITIAL_TRAIN_SIZE,
        len(cpi) - FORECAST_HORIZON + 1,
        ROLLING_STEP
    )
)

if len(origins) != 5:
    print(
        f"Notice: The available dataset produces "
        f"{len(origins)} validation folds."
    )

print(f"Initial training size: {INITIAL_TRAIN_SIZE}")
print(f"Rolling window size: {ROLLING_WINDOW_SIZE}")
print(f"Forecast horizon: {FORECAST_HORIZON} months")
print(f"Number of forecast origins: {len(origins)}")

fold_rows = []
forecast_rows = []
warning_rows = []

models = [
    "Selected SARIMA",
    "ARIMA(1,1,1)"
]

window_types = [
    "Expanding",
    "Rolling"
]


# ============================================================
# 5. ROLLING-ORIGIN VALIDATION
# ============================================================

print("\nSTEP 2: MODEL VALIDATION")
print("-" * 70)

for fold_number, end_position in enumerate(
    origins,
    start=1
):

    test_start = end_position
    test_end = test_start + FORECAST_HORIZON

    test = cpi.iloc[test_start:test_end]

    print(
        f"\nFold {fold_number}: "
        f"Training origin {cpi.index[end_position - 1]:%Y-%m}; "
        f"Testing {test.index[0]:%Y-%m} "
        f"to {test.index[-1]:%Y-%m}"
    )

    for window_type in window_types:

        if window_type == "Expanding":

            training = cpi.iloc[:end_position]

        else:

            rolling_start = (
                end_position - ROLLING_WINDOW_SIZE
            )

            training = cpi.iloc[
                rolling_start:end_position
            ]

        if len(training) != (
            end_position
            if window_type == "Expanding"
            else ROLLING_WINDOW_SIZE
        ):
            raise RuntimeError(
                "Unexpected training window length."
            )

        for model_name in models:

            try:

                fitted, converged, fit_warnings = fit_model(
                    model_name,
                    training
                )

                prediction = fitted.get_forecast(
                    steps=FORECAST_HORIZON
                )

                forecast_mean = np.asarray(
                    prediction.predicted_mean,
                    dtype=float
                )

                confidence = np.asarray(
                    prediction.conf_int(alpha=0.05),
                    dtype=float
                )

                forecast_index = test.index

                metrics = calculate_metrics(
                    test.values,
                    forecast_mean
                )

                # Annual inflation predictions.
                annual_actual = (
                    test.values
                    / cpi.reindex(
                        test.index - pd.DateOffset(months=12)
                    ).values
                    - 1
                ) * 100

                annual_predicted = (
                    annual_inflation_from_forecast(
                        forecast_index,
                        forecast_mean,
                        cpi
                    )
                )

                annual_metrics = calculate_metrics(
                    annual_actual,
                    annual_predicted
                )

                interval_coverage = np.mean(
                    (
                        test.values >= confidence[:, 0]
                    )
                    & (
                        test.values <= confidence[:, 1]
                    )
                ) * 100

                average_interval_width = np.mean(
                    confidence[:, 1] - confidence[:, 0]
                )

                fold_rows.append({
                    "Fold": fold_number,
                    "Window": window_type,
                    "Model": model_name,
                    "Training_Observations": len(training),
                    "Training_Start": training.index.min(),
                    "Training_End": training.index.max(),
                    "Testing_Start": test.index.min(),
                    "Testing_End": test.index.max(),
                    **metrics,
                    "Annual_Inflation_MAE_pp": (
                        annual_metrics["MAE"]
                    ),
                    "Annual_Inflation_RMSE_pp": (
                        annual_metrics["RMSE"]
                    ),
                    "Annual_Inflation_Bias_pp": (
                        annual_metrics[
                            "Bias_Forecast_minus_Actual"
                        ]
                    ),
                    "95_CI_Coverage_percent": (
                        interval_coverage
                    ),
                    "Average_95_CI_Width": (
                        average_interval_width
                    ),
                    "Converged": converged
                })

                for i, date in enumerate(forecast_index):

                    forecast_rows.append({
                        "Fold": fold_number,
                        "Window": window_type,
                        "Model": model_name,
                        "Date": date,
                        "Actual_CPI": test.iloc[i],
                        "Forecast_CPI": forecast_mean[i],
                        "Lower_95_CI": confidence[i, 0],
                        "Upper_95_CI": confidence[i, 1],
                        "Forecast_Error": (
                            forecast_mean[i] - test.iloc[i]
                        ),
                        "Absolute_Error": abs(
                            forecast_mean[i] - test.iloc[i]
                        ),
                        "Converged": converged
                    })

                for message in fit_warnings:

                    warning_rows.append({
                        "Fold": fold_number,
                        "Window": window_type,
                        "Model": model_name,
                        "Warning": message
                    })

                print(
                    f"  {window_type} | {model_name}: "
                    f"RMSE={metrics['RMSE']:.4f}, "
                    f"MAE={metrics['MAE']:.4f}, "
                    f"95% coverage={interval_coverage:.1f}%"
                )

            except Exception as error:

                print(
                    f"  FAILED: {window_type} | "
                    f"{model_name}: {error}"
                )

                fold_rows.append({
                    "Fold": fold_number,
                    "Window": window_type,
                    "Model": model_name,
                    "Training_Observations": len(training),
                    "Training_Start": training.index.min(),
                    "Training_End": training.index.max(),
                    "Testing_Start": test.index.min(),
                    "Testing_End": test.index.max(),
                    "MAE": np.nan,
                    "RMSE": np.nan,
                    "MAPE_percent": np.nan,
                    "Bias_Forecast_minus_Actual": np.nan,
                    "Annual_Inflation_MAE_pp": np.nan,
                    "Annual_Inflation_RMSE_pp": np.nan,
                    "Annual_Inflation_Bias_pp": np.nan,
                    "95_CI_Coverage_percent": np.nan,
                    "Average_95_CI_Width": np.nan,
                    "Converged": False,
                    "Error": str(error)
                })


# ============================================================
# 6. SAVE FOLD RESULTS
# ============================================================

fold_results = pd.DataFrame(fold_rows)
forecast_results = pd.DataFrame(forecast_rows)
warning_results = pd.DataFrame(warning_rows)

fold_results.to_csv(
    TABLE_DIR / "phase7i_fold_performance.csv",
    index=False
)

forecast_results.to_csv(
    TABLE_DIR / "phase7i_actual_vs_forecast.csv",
    index=False
)

warning_results.to_csv(
    TABLE_DIR / "phase7i_model_warnings.csv",
    index=False
)

print("\nSTEP 3: AGGREGATE PERFORMANCE")
print("-" * 70)

valid = fold_results.dropna(
    subset=["RMSE", "MAE"]
).copy()

summary = (
    valid.groupby(
        ["Window", "Model"],
        as_index=False
    )
    .agg(
        Successful_Folds=("Fold", "nunique"),
        Average_Fold_MAE=("MAE", "mean"),
        Average_Fold_RMSE=("RMSE", "mean"),
        Average_Fold_MAPE=("MAPE_percent", "mean"),
        Average_CPI_Bias=("Bias_Forecast_minus_Actual", "mean"),
        Average_Annual_Inflation_MAE_pp=(
            "Annual_Inflation_MAE_pp",
            "mean"
        ),
        Average_Annual_Inflation_RMSE_pp=(
            "Annual_Inflation_RMSE_pp",
            "mean"
        ),
        Average_95_Coverage=(
            "95_CI_Coverage_percent",
            "mean"
        ),
        Average_95_Interval_Width=(
            "Average_95_CI_Width",
            "mean"
        )
    )
)

summary.to_csv(
    TABLE_DIR / "phase7i_window_performance_summary.csv",
    index=False
)

print(summary.to_string(index=False))


# ============================================================
# 7. POOLED PERFORMANCE
# ============================================================

print("\nSTEP 4: POOLED FORECAST PERFORMANCE")
print("-" * 70)

pooled_rows = []

for (window, model_name), group in forecast_results.groupby(
    ["Window", "Model"]
):

    actual = group["Actual_CPI"].values
    predicted = group["Forecast_CPI"].values

    metrics = calculate_metrics(
        actual,
        predicted
    )

    coverage = np.mean(
        (
            actual >= group["Lower_95_CI"].values
        )
        & (
            actual <= group["Upper_95_CI"].values
        )
    ) * 100

    pooled_rows.append({
        "Window": window,
        "Model": model_name,
        "Forecast_Count": len(group),
        **metrics,
        "Pooled_95_CI_Coverage_percent": coverage
    })

pooled = pd.DataFrame(pooled_rows)

pooled.to_csv(
    TABLE_DIR / "phase7i_pooled_performance.csv",
    index=False
)

print(pooled.to_string(index=False))


# ============================================================
# 8. COMPARE EXPANDING AND ROLLING WINDOWS
# ============================================================

print("\nSTEP 5: WINDOW COMPARISON")
print("-" * 70)

comparison_rows = []

for model_name in models:

    model_summary = summary[
        summary["Model"] == model_name
    ]

    expanding = model_summary[
        model_summary["Window"] == "Expanding"
    ]

    rolling = model_summary[
        model_summary["Window"] == "Rolling"
    ]

    if len(expanding) == 1 and len(rolling) == 1:

        expanding_rmse = expanding[
            "Average_Fold_RMSE"
        ].iloc[0]

        rolling_rmse = rolling[
            "Average_Fold_RMSE"
        ].iloc[0]

        improvement = (
            (expanding_rmse - rolling_rmse)
            / expanding_rmse
        ) * 100

        comparison_rows.append({
            "Model": model_name,
            "Expanding_Average_RMSE": expanding_rmse,
            "Rolling_Average_RMSE": rolling_rmse,
            "Rolling_RMSE_Improvement_percent": improvement,
            "Preferred_Window": (
                "Rolling"
                if rolling_rmse < expanding_rmse
                else "Expanding"
            )
        })

comparison = pd.DataFrame(comparison_rows)

comparison.to_csv(
    TABLE_DIR / "phase7i_window_comparison.csv",
    index=False
)

print(comparison.to_string(index=False))


# ============================================================
# 9. LATEST 12-MONTH FORECASTS
# ============================================================

print("\nSTEP 6: LATEST 12-MONTH FORECASTS")
print("-" * 70)

final_forecast_rows = []

for window_type in window_types:

    if window_type == "Expanding":

        final_training = cpi.copy()

    else:

        final_training = cpi.iloc[
            -ROLLING_WINDOW_SIZE:
        ].copy()

    for model_name in models:

        fitted, converged, fit_warnings = fit_model(
            model_name,
            final_training
        )

        prediction = fitted.get_forecast(
            steps=FORECAST_HORIZON
        )

        mean = np.asarray(
            prediction.predicted_mean,
            dtype=float
        )

        intervals = np.asarray(
            prediction.conf_int(alpha=0.05),
            dtype=float
        )

        future_dates = pd.date_range(
            start=cpi.index[-1] + pd.offsets.MonthBegin(1),
            periods=FORECAST_HORIZON,
            freq="MS"
        )

        annual_forecast = annual_inflation_from_forecast(
            future_dates,
            mean,
            cpi
        )

        for i, date in enumerate(future_dates):

            final_forecast_rows.append({
                "Window": window_type,
                "Model": model_name,
                "Date": date,
                "Forecast_CPI": mean[i],
                "Lower_95_CI": intervals[i, 0],
                "Upper_95_CI": intervals[i, 1],
                "Forecast_Annual_Inflation_percent": (
                    annual_forecast[i]
                ),
                "Converged": converged
            })

        for message in fit_warnings:

            warning_results = pd.concat([
                warning_results,
                pd.DataFrame([{
                    "Fold": "Final full sample",
                    "Window": window_type,
                    "Model": model_name,
                    "Warning": message
                }])
            ], ignore_index=True)

final_forecasts = pd.DataFrame(final_forecast_rows)

final_forecasts.to_csv(
    TABLE_DIR / "phase7i_final_forecasts.csv",
    index=False
)

warning_results.to_csv(
    TABLE_DIR / "phase7i_model_warnings.csv",
    index=False
)

print(
    final_forecasts.to_string(
        index=False,
        formatters={
            "Forecast_CPI": "{:.3f}".format,
            "Lower_95_CI": "{:.3f}".format,
            "Upper_95_CI": "{:.3f}".format,
            "Forecast_Annual_Inflation_percent": "{:.3f}".format
        }
    )
)


# ============================================================
# 10. CHART: AVERAGE RMSE
# ============================================================

plt.figure()

plot_data = summary.copy()

plot_data["Label"] = (
    plot_data["Window"]
    + " - "
    + plot_data["Model"]
)

plt.bar(
    plot_data["Label"],
    plot_data["Average_Fold_RMSE"]
)

plt.title("Expanding vs Rolling: Average Fold RMSE")
plt.xlabel("Window and model")
plt.ylabel("Average RMSE (CPI index points)")
plt.xticks(rotation=25, ha="right")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "48_phase7i_window_rmse_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 11. CHART: FORECAST BIAS
# ============================================================

plt.figure()

plt.bar(
    plot_data["Label"],
    plot_data["Average_CPI_Bias"]
)

plt.axhline(0, linestyle="--")

plt.title("Forecast Bias: Expanding vs Rolling Windows")
plt.xlabel("Window and model")
plt.ylabel("Average bias (Forecast - Actual)")
plt.xticks(rotation=25, ha="right")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "49_phase7i_forecast_bias_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 12. CHART: FINAL 12-MONTH FORECASTS
# ============================================================

plt.figure()

for (window, model_name), group in final_forecasts.groupby(
    ["Window", "Model"]
):

    label = f"{window} - {model_name}"

    plt.plot(
        pd.to_datetime(group["Date"]),
        group["Forecast_CPI"],
        marker="o",
        label=label
    )

plt.title("Final 12-Month CPI Forecasts by Training Window")
plt.xlabel("Forecast month")
plt.ylabel("CPI index")
plt.legend()
plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "50_phase7i_final_forecast_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 13. GENERATE REPORT
# ============================================================

print("\nSTEP 7: GENERATING REPORT")
print("-" * 70)

with open(REPORT_FILE, "w", encoding="utf-8") as report:

    report.write("=" * 75 + "\n")
    report.write("PHASE 7I: EXPANDING VS ROLLING WINDOW REPORT\n")
    report.write("=" * 75 + "\n\n")

    report.write(
        "PROJECT: KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM\n"
    )

    report.write("AUTHOR: By Sir Silvester Ochieng\n\n")

    report.write("1. VALIDATION DESIGN\n")
    report.write("-" * 75 + "\n")

    report.write(f"Observations: {len(cpi)}\n")
    report.write(f"Forecast origins: {len(origins)}\n")
    report.write(f"Forecast horizon: {FORECAST_HORIZON} months\n")
    report.write(
        f"Expanding initial training size: "
        f"{INITIAL_TRAIN_SIZE} months\n"
    )
    report.write(
        f"Rolling window size: "
        f"{ROLLING_WINDOW_SIZE} months\n\n"
    )

    report.write("2. AVERAGE FOLD PERFORMANCE\n")
    report.write("-" * 75 + "\n")
    report.write(summary.to_string(index=False))
    report.write("\n\n")

    report.write("3. POOLED PERFORMANCE\n")
    report.write("-" * 75 + "\n")
    report.write(pooled.to_string(index=False))
    report.write("\n\n")

    report.write("4. WINDOW COMPARISON\n")
    report.write("-" * 75 + "\n")
    report.write(comparison.to_string(index=False))
    report.write("\n\n")

    report.write("5. INTERPRETATION\n")
    report.write("-" * 75 + "\n")

    if not comparison.empty:

        for _, row in comparison.iterrows():

            report.write(
                f"For {row['Model']}, the preferred window by "
                f"average fold RMSE is {row['Preferred_Window']}. "
                f"Rolling-window RMSE improvement relative to "
                f"expanding-window RMSE is "
                f"{row['Rolling_RMSE_Improvement_percent']:.2f}%.\n"
            )

    report.write(
        "\nA positive rolling RMSE improvement means rolling "
        "performed better. A negative value means expanding "
        "performed better.\n\n"
    )

    report.write("6. IMPORTANT LIMITATIONS\n")
    report.write("-" * 75 + "\n")

    report.write(
        "- The rolling window length is fixed at 58 months.\n"
        "- Only two model specifications are compared.\n"
        "- Five validation folds provide limited evidence.\n"
        "- The forecast folds overlap, so pooled forecast errors "
        "are not independent observations.\n"
        "- A lower validation error does not guarantee better "
        "future performance.\n"
        "- The rolling approach discards older observations, "
        "while the expanding approach retains them.\n"
        "- Annual inflation uses the known CPI from twelve months "
        "earlier as its comparison baseline.\n"
        "- The results do not establish that a structural break "
        "has occurred.\n\n"
    )

    report.write("7. RECOMMENDATION\n")
    report.write("-" * 75 + "\n")

    report.write(
        "Select a preferred training-window strategy only after "
        "considering average and pooled errors, forecast bias, "
        "prediction interval coverage, convergence and "
        "performance consistency across folds.\n\n"
    )

    report.write("By Sir Silvester Ochieng\n")


# ============================================================
# 14. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("PHASE 7I COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"Report: {REPORT_FILE}")
print(f"Tables: {TABLE_DIR}")
print(f"Figures: {FIGURE_DIR}")

print("\nBy Sir Silvester Ochieng")
