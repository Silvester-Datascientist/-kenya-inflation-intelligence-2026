
"""
PHASE 7E — CORRECTED ADVANCED MODEL DIAGNOSTICS

Project:
KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM

Author: By Sir Silvester Ochieng

Corrections:
1. Exclude likelihood burn-in residuals from residual diagnostics.
2. Separate SARIMA and ARIMA parameter stability.
3. Standardise forecast bias as Forecast - Actual.
4. Capture fitting and diagnostic warnings.
5. Retain rolling-origin validation and prediction intervals.
6. Save corrected reports, tables and figures.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import (
    acorr_ljungbox,
    het_arch
)
from statsmodels.stats.stattools import jarque_bera
from statsmodels.graphics.tsaplots import plot_acf

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed" / "cleaned"
    / "historical_overall_cpi_cleaned.csv"
)

TABLE_DIR = BASE_DIR / "reports" / "tables"
FIGURE_DIR = BASE_DIR / "reports" / "figures"
REPORT_DIR = BASE_DIR / "reports"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = (
    REPORT_DIR / "phase7e_corrected_diagnostics_report.txt"
)

SARIMA_ORDER = (1, 1, 1)
SARIMA_SEASONAL_ORDER = (0, 0, 1, 12)

ARIMA_ORDER = (1, 1, 1)
ARIMA_SEASONAL_ORDER = (0, 0, 0, 0)

INITIAL_TRAIN_SIZE = 58
FORECAST_HORIZON = 12
ROLLING_STEP = 6

MINIMUM_OBSERVATIONS = 60

MODEL_DEFINITIONS = {
    "SARIMA_1_1_1_01112": {
        "order": SARIMA_ORDER,
        "seasonal_order": SARIMA_SEASONAL_ORDER
    },
    "ARIMA_1_1_1": {
        "order": ARIMA_ORDER,
        "seasonal_order": ARIMA_SEASONAL_ORDER
    }
}

# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def find_column(data, possible_names, description):

    lookup = {
        str(column).strip().lower().replace(" ", "_"): column
        for column in data.columns
    }

    for candidate in possible_names:

        key = candidate.strip().lower().replace(" ", "_")

        if key in lookup:
            return lookup[key]

    raise ValueError(
        f"Could not identify {description} column.\n"
        f"Available columns: {list(data.columns)}"
    )

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    # Consistent convention:
    # Positive bias = overforecasting.
    # Negative bias = underforecasting.
    error = predicted - actual

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))

    nonzero = np.abs(actual) > 1e-10

    if nonzero.any():

        mape = np.mean(
            np.abs(error[nonzero] / actual[nonzero])
        ) * 100

    else:
        mape = np.nan

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_percent": mape,
        "Forecast_bias": np.mean(error)
    }

def fit_model(series, order, seasonal_order):

    """
    Fit SARIMAX and capture all fitting warnings.

    Returns:
    fitted result, warning messages, convergence flag.
    """

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always")

        model = SARIMAX(
            series,
            order=order,
            seasonal_order=seasonal_order,
            trend="n",
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        result = model.fit(
            disp=False,
            maxiter=500
        )

    warning_messages = [
        str(item.message) for item in caught
    ]

    convergence = None

    if hasattr(result, "mle_retvals"):

        convergence = result.mle_retvals.get(
            "converged",
            None
        )

    return result, warning_messages, convergence

def add_warning(
    warning_rows,
    stage,
    model_name,
    message,
    fold="FULL_SAMPLE"
):

    warning_rows.append({
        "stage": stage,
        "fold": fold,
        "model": model_name,
        "warning": str(message)
    })

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

def safe_float(value):

    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan

# ============================================================
# 3. LOAD AND VALIDATE DATA
# ============================================================

print("\n" + "=" * 72)
print("PHASE 7E — CORRECTED ADVANCED MODEL DIAGNOSTICS")
print("=" * 72)

if not INPUT_FILE.exists():

    raise FileNotFoundError(
        f"Historical CPI file not found:\n{INPUT_FILE}"
    )

data = pd.read_csv(INPUT_FILE)

date_column = find_column(
    data,
    ["Period", "Date", "Month", "observation_date"],
    "date"
)

cpi_column = find_column(
    data,
    [
        "CPI_Index",
        "CPI Index",
        "Overall_CPI",
        "Overall CPI",
        "Value",
        "CPI",
        "Index"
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

data = data.dropna(
    subset=[date_column, cpi_column]
).copy()

data = data.sort_values(date_column)

data[date_column] = (
    data[date_column]
    .dt.to_period("M")
    .dt.to_timestamp()
)

if data[date_column].duplicated().any():

    raise ValueError(
        "Duplicate monthly observations detected."
    )

data = data.set_index(date_column)

expected_index = pd.date_range(
    start=data.index.min(),
    end=data.index.max(),
    freq="MS"
)

data = data.reindex(expected_index)
data.index.name = "Date"

if data[cpi_column].isna().any():

    raise ValueError(
        "Missing CPI observations detected after monthly alignment."
    )

cpi = data[cpi_column].astype(float)
cpi.name = "CPI"

if len(cpi) < MINIMUM_OBSERVATIONS:

    raise ValueError(
        f"Insufficient observations: {len(cpi)}"
    )

if (cpi <= 0).any():

    raise ValueError("CPI values must be positive.")

print(f"Observations: {len(cpi)}")
print(f"Start: {cpi.index.min():%B %Y}")
print(f"End: {cpi.index.max():%B %Y}")
print(f"Latest CPI: {cpi.iloc[-1]:.3f}")

# ============================================================
# 4. ROLLING-ORIGIN VALIDATION
# ============================================================

print("\nSTEP 1: ROLLING-ORIGIN VALIDATION")

folds = []

start = INITIAL_TRAIN_SIZE

while start + FORECAST_HORIZON <= len(cpi):

    folds.append({
        "fold": len(folds) + 1,
        "train_end": start,
        "test_start": start,
        "test_end": start + FORECAST_HORIZON
    })

    start += ROLLING_STEP

if not folds:

    raise ValueError("No rolling validation folds available.")

fold_metric_rows = []
prediction_rows = []
interval_rows = []
warning_rows = []
convergence_rows = []

# Store stability estimates separately by model.
sarima_parameter_rows = []
arima_parameter_rows = []

for fold in folds:

    fold_number = fold["fold"]

    train_end = fold["train_end"]
    test_start = fold["test_start"]
    test_end = fold["test_end"]

    train = cpi.iloc[:train_end]
    test = cpi.iloc[test_start:test_end]

    print(
        f"\nFold {fold_number}: "
        f"Train {train.index.min():%b %Y} to "
        f"{train.index.max():%b %Y}; "
        f"Test {test.index.min():%b %Y} to "
        f"{test.index.max():%b %Y}"
    )

    for model_name, definition in MODEL_DEFINITIONS.items():

        try:

            result, fit_warnings, converged = fit_model(
                train,
                definition["order"],
                definition["seasonal_order"]
            )

            for message in fit_warnings:

                add_warning(
                    warning_rows,
                    "MODEL_FIT",
                    model_name,
                    message,
                    fold_number
                )

            convergence_rows.append({
                "fold": fold_number,
                "model": model_name,
                "converged": converged,
                "warning_count": len(fit_warnings)
            })

            forecast_result = result.get_forecast(
                steps=FORECAST_HORIZON
            )

            predicted = np.asarray(
                forecast_result.predicted_mean,
                dtype=float
            )

            metrics = calculate_metrics(
                test.values,
                predicted
            )

            fold_metric_rows.append({
                "fold": fold_number,
                "model": model_name,
                "training_observations": len(train),
                "testing_observations": len(test),
                **metrics
            })

            for date, actual, prediction in zip(
                test.index,
                test.values,
                predicted
            ):

                prediction_rows.append({
                    "fold": fold_number,
                    "model": model_name,
                    "Date": date,
                    "Actual_CPI": actual,
                    "Forecast_CPI": prediction,
                    "Error_Forecast_minus_Actual": (
                        prediction - actual
                    )
                })

            # Prediction intervals for SARIMA.
            if model_name == "SARIMA_1_1_1_01112":

                for alpha, label in [
                    (0.20, "80%"),
                    (0.05, "95%")
                ]:

                    confidence = forecast_result.conf_int(
                        alpha=alpha
                    )

                    lower = confidence.iloc[:, 0].to_numpy()
                    upper = confidence.iloc[:, 1].to_numpy()

                    for date, actual, low, high in zip(
                        test.index,
                        test.values,
                        lower,
                        upper
                    ):

                        interval_rows.append({
                            "fold": fold_number,
                            "Date": date,
                            "confidence_level": label,
                            "Actual_CPI": actual,
                            "Lower_bound": low,
                            "Upper_bound": high,
                            "Interval_width": high - low,
                            "Covered": low <= actual <= high
                        })

            # Keep parameter estimates separate.
            parameter_target = (
                sarima_parameter_rows
                if model_name == "SARIMA_1_1_1_01112"
                else arima_parameter_rows
            )

            for parameter, estimate in result.params.items():

                parameter_target.append({
                    "fold": fold_number,
                    "parameter": parameter,
                    "estimate": safe_float(estimate)
                })

            print(
                f"  {model_name}: "
                f"RMSE={metrics['RMSE']:.4f}, "
                f"MAE={metrics['MAE']:.4f}, "
                f"Bias={metrics['Forecast_bias']:.4f}, "
                f"Converged={converged}"
            )

        except Exception as error:

            add_warning(
                warning_rows,
                "MODEL_FIT_ERROR",
                model_name,
                error,
                fold_number
            )

            convergence_rows.append({
                "fold": fold_number,
                "model": model_name,
                "converged": False,
                "warning_count": np.nan
            })

            print(
                f"  ERROR fitting {model_name}: {error}"
            )

# Convert results to dataframes.
fold_metrics = pd.DataFrame(fold_metric_rows)
predictions = pd.DataFrame(prediction_rows)
intervals = pd.DataFrame(interval_rows)

convergence_table = pd.DataFrame(convergence_rows)

if fold_metrics.empty:

    raise RuntimeError(
        "No models fitted successfully."
    )

# ============================================================
# 5. MODEL PERFORMANCE SUMMARY
# ============================================================

print("\nSTEP 2: MODEL PERFORMANCE SUMMARY")

summary_rows = []

for model_name, group in fold_metrics.groupby("model"):

    summary_rows.append({
        "model": model_name,
        "successful_folds": len(group),
        "average_fold_MAE": group["MAE"].mean(),
        "average_fold_RMSE": group["RMSE"].mean(),
        "average_fold_MAPE_percent": (
            group["MAPE_percent"].mean()
        ),
        "average_fold_bias": group["Forecast_bias"].mean(),
        "fold_RMSE_standard_deviation": group["RMSE"].std()
    })

performance_summary = pd.DataFrame(
    summary_rows
).sort_values("average_fold_RMSE")

print(performance_summary.to_string(index=False))

fold_winners = (
    fold_metrics.loc[
        fold_metrics.groupby("fold")["RMSE"].idxmin()
    ][["fold", "model", "RMSE"]]
    .rename(columns={"model": "best_model"})
)

print("\nFold winners:")
print(fold_winners.to_string(index=False))

# ============================================================
# 6. PREDICTION INTERVAL COVERAGE
# ============================================================

print("\nSTEP 3: PREDICTION INTERVAL COVERAGE")

coverage_rows = []

if not intervals.empty:

    for label, group in intervals.groupby(
        "confidence_level"
    ):

        coverage_rows.append({
            "confidence_level": label,
            "number_of_forecasts": len(group),
            "empirical_coverage_percent": (
                group["Covered"].mean() * 100
            ),
            "average_interval_width": (
                group["Interval_width"].mean()
            ),
            "minimum_interval_width": (
                group["Interval_width"].min()
            ),
            "maximum_interval_width": (
                group["Interval_width"].max()
            )
        })

coverage_summary = pd.DataFrame(coverage_rows)

if not coverage_summary.empty:

    print(coverage_summary.to_string(index=False))

# ============================================================
# 7. FINAL FULL-SAMPLE SARIMA FIT
# ============================================================

print("\nSTEP 4: FINAL FULL-SAMPLE SARIMA MODEL")

final_model, final_warnings, final_converged = fit_model(
    cpi,
    SARIMA_ORDER,
    SARIMA_SEASONAL_ORDER
)

for message in final_warnings:

    add_warning(
        warning_rows,
        "FINAL_MODEL_FIT",
        "SARIMA_1_1_1_01112",
        message
    )

print(f"Final model converged: {final_converged}")

if final_warnings:

    for message in final_warnings:
        print("WARNING:", message)

else:
    print("No fitting warnings captured.")

final_confidence = final_model.conf_int()

final_parameters = pd.DataFrame({
    "parameter": final_model.params.index,
    "estimate": final_model.params.values,
    "standard_error": final_model.bse.values,
    "confidence_lower": final_confidence.iloc[:, 0].values,
    "confidence_upper": final_confidence.iloc[:, 1].values,
    "p_value": final_model.pvalues.values
})

print("\nFinal SARIMA parameters:")
print(final_parameters.to_string(index=False))

# ============================================================
# 8. CORRECTED RESIDUAL BURN-IN HANDLING
# ============================================================

print("\nSTEP 5: RESIDUAL DIAGNOSTICS")

raw_residuals = pd.Series(
    np.asarray(final_model.resid, dtype=float),
    index=cpi.index,
    name="Residual"
)

# statsmodels records the number of observations excluded
# from the likelihood because of model initialisation.
burn_in = int(
    getattr(final_model, "loglikelihood_burn", 0)
)

if burn_in < 0 or burn_in >= len(raw_residuals):

    raise ValueError(
        f"Invalid likelihood burn-in value: {burn_in}"
    )

# Exclude likelihood burn-in observations.
residuals = raw_residuals.iloc[burn_in:].copy()

# Remove any non-finite residuals.
residuals = residuals.replace(
    [np.inf, -np.inf],
    np.nan
).dropna()

if len(residuals) < 30:

    raise ValueError(
        "Too few usable residuals after burn-in removal."
    )

print(f"Raw residual observations: {len(raw_residuals)}")
print(f"Likelihood burn-in excluded: {burn_in}")
print(f"Usable residual observations: {len(residuals)}")

residual_mean = residuals.mean()
residual_std = residuals.std(ddof=1)

standardized_residuals = (
    residuals - residual_mean
) / residual_std

residual_skewness = stats.skew(
    residuals,
    bias=False
)

residual_kurtosis = stats.kurtosis(
    residuals,
    fisher=False,
    bias=False
)

# Capture diagnostic warnings separately.
diagnostic_warnings = []

with warnings.catch_warnings(record=True) as caught:

    warnings.simplefilter("always")

    ljung_box = acorr_ljungbox(
        residuals,
        lags=[12, 24],
        return_df=True
    )

    jb_stat, jb_pvalue, _, _ = jarque_bera(
        residuals
    )

    arch_lags = min(
        12,
        max(1, len(residuals) // 5)
    )

    arch_stat, arch_pvalue, _, _ = het_arch(
        residuals,
        nlags=arch_lags
    )

for item in caught:

    diagnostic_warnings.append(str(item.message))

    add_warning(
        warning_rows,
        "RESIDUAL_DIAGNOSTIC",
        "SARIMA_1_1_1_01112",
        item.message
    )

ljung_box = ljung_box.reset_index().rename(
    columns={"index": "lag"}
)

residual_summary = pd.DataFrame([{
    "raw_residual_count": len(raw_residuals),
    "likelihood_burn_in_excluded": burn_in,
    "usable_residual_count": len(residuals),
    "residual_mean": residual_mean,
    "residual_standard_deviation": residual_std,
    "skewness": residual_skewness,
    "kurtosis_pearson": residual_kurtosis
}])

diagnostics = pd.DataFrame([
    {
        "test": "Jarque-Bera normality",
        "statistic": jb_stat,
        "p_value": jb_pvalue,
        "interpretation_at_5_percent": (
            "Reject normality"
            if jb_pvalue < 0.05
            else "Do not reject normality"
        )
    },
    {
        "test": "ARCH LM",
        "statistic": arch_stat,
        "p_value": arch_pvalue,
        "interpretation_at_5_percent": (
            "Evidence of ARCH effects"
            if arch_pvalue < 0.05
            else "No evidence detected at 5%"
        )
    }
])

print("\nResidual summary:")
print(residual_summary.to_string(index=False))

print("\nLjung-Box:")
print(ljung_box.to_string(index=False))

print("\nNormality and variance tests:")
print(diagnostics.to_string(index=False))

# ============================================================
# 9. RESIDUAL DIAGNOSTIC FIGURES
# ============================================================

print("\nSTEP 6: RESIDUAL FIGURES")

plt.figure(figsize=(12, 5))
plt.plot(residuals.index, residuals.values)
plt.axhline(0, linestyle="--")
plt.title("Corrected SARIMA Residuals Over Time")
plt.xlabel("Date")
plt.ylabel("Residual")
save_figure("29_phase7e_corrected_residuals.png")

plt.figure(figsize=(9, 5))

plt.hist(
    standardized_residuals,
    bins=15,
    density=True,
    alpha=0.7
)

x_values = np.linspace(
    standardized_residuals.min(),
    standardized_residuals.max(),
    200
)

plt.plot(
    x_values,
    stats.norm.pdf(x_values),
    linewidth=2
)

plt.title("Corrected Standardized Residual Distribution")
plt.xlabel("Standardized residual")
plt.ylabel("Density")
save_figure("30_phase7e_corrected_residual_distribution.png")

plt.figure(figsize=(7, 7))

stats.probplot(
    standardized_residuals,
    dist="norm",
    plot=plt
)

plt.title("Corrected SARIMA Residual Q-Q Plot")
save_figure("31_phase7e_corrected_residual_qq.png")

plt.figure(figsize=(10, 5))

plot_acf(
    residuals,
    lags=min(24, len(residuals) // 2),
    zero=False
)

plt.title("Corrected SARIMA Residual ACF")
save_figure("32_phase7e_corrected_residual_acf.png")

# ============================================================
# 10. SEPARATE PARAMETER STABILITY
# ============================================================

print("\nSTEP 7: PARAMETER STABILITY")

sarima_parameter_table = pd.DataFrame(
    sarima_parameter_rows
)

arima_parameter_table = pd.DataFrame(
    arima_parameter_rows
)

# SARIMA stability summary uses SARIMA only.
if not sarima_parameter_table.empty:

    sarima_stability = (
        sarima_parameter_table
        .groupby("parameter")["estimate"]
        .agg(["count", "mean", "std", "min", "max"])
        .reset_index()
    )

else:

    sarima_stability = pd.DataFrame()

# ARIMA stability summary uses ARIMA only.
if not arima_parameter_table.empty:

    arima_stability = (
        arima_parameter_table
        .groupby("parameter")["estimate"]
        .agg(["count", "mean", "std", "min", "max"])
        .reset_index()
    )

else:

    arima_stability = pd.DataFrame()

# Add full-sample SARIMA estimates to a separate table.
full_sample_sarima_parameters = final_parameters[
    ["parameter", "estimate"]
].copy()

full_sample_sarima_parameters["sample"] = "Full_sample"

if not sarima_parameter_table.empty:

    sarima_plot_data = sarima_parameter_table.copy()

    sarima_plot_data["sample"] = (
        "Fold_" + sarima_plot_data["fold"].astype(str)
    )

    sarima_plot_data = pd.concat(
        [
            sarima_plot_data[
                ["parameter", "estimate", "sample"]
            ],
            full_sample_sarima_parameters
        ],
        ignore_index=True
    )

    plt.figure(figsize=(12, 6))

    for parameter in sarima_plot_data["parameter"].unique():

        subset = sarima_plot_data[
            sarima_plot_data["parameter"] == parameter
        ]

        plt.plot(
            range(len(subset)),
            subset["estimate"],
            marker="o",
            label=parameter
        )

    plt.title("SARIMA Parameter Stability Across Training Samples")
    plt.xlabel("Expanding training sample")
    plt.ylabel("Parameter estimate")
    plt.legend()
    save_figure("33_phase7e_corrected_sarima_parameter_stability.png")

print("\nSARIMA-only parameter stability:")
print(sarima_stability.to_string(index=False))

print("\nARIMA-only parameter stability:")
print(arima_stability.to_string(index=False))

# ============================================================
# 11. ROLLING FOLD PERFORMANCE FIGURE
# ============================================================

print("\nSTEP 8: FOLD PERFORMANCE FIGURE")

plt.figure(figsize=(11, 6))

for model_name, group in fold_metrics.groupby("model"):

    plt.plot(
        group["fold"],
        group["RMSE"],
        marker="o",
        label=model_name
    )

plt.title("RMSE Across Rolling Validation Folds")
plt.xlabel("Validation fold")
plt.ylabel("RMSE")
plt.xticks(sorted(fold_metrics["fold"].unique()))
plt.legend()
save_figure("34_phase7e_corrected_fold_rmse.png")

# ============================================================
# 12. SAVE TABLES
# ============================================================

print("\nSTEP 9: SAVING CORRECTED TABLES")

tables = {
    "phase7e_corrected_fold_metrics.csv": fold_metrics,
    "phase7e_corrected_performance_summary.csv": performance_summary,
    "phase7e_corrected_fold_winners.csv": fold_winners,
    "phase7e_corrected_rolling_predictions.csv": predictions,
    "phase7e_corrected_prediction_intervals.csv": intervals,
    "phase7e_corrected_interval_coverage.csv": coverage_summary,
    "phase7e_corrected_convergence_checks.csv": convergence_table,
    "phase7e_corrected_final_parameters.csv": final_parameters,
    "phase7e_corrected_residual_summary.csv": residual_summary,
    "phase7e_corrected_residual_diagnostics.csv": diagnostics,
    "phase7e_corrected_ljung_box.csv": ljung_box,
    "phase7e_corrected_sarima_parameters_by_fold.csv": sarima_parameter_table,
    "phase7e_corrected_arima_parameters_by_fold.csv": arima_parameter_table,
    "phase7e_corrected_sarima_stability.csv": sarima_stability,
    "phase7e_corrected_arima_stability.csv": arima_stability,
    "phase7e_corrected_model_warnings.csv": pd.DataFrame(warning_rows)
}

for filename, table in tables.items():

    table.to_csv(
        TABLE_DIR / filename,
        index=False
    )

    print(f"Saved: {filename}")

# ============================================================
# 13. WRITE CORRECTED REPORT
# ============================================================

print("\nSTEP 10: WRITING CORRECTED REPORT")

best_model = performance_summary.iloc[0]

sarima_row = performance_summary[
    performance_summary["model"] == "SARIMA_1_1_1_01112"
]

if not sarima_row.empty:

    sarima_mae = sarima_row.iloc[0]["average_fold_MAE"]
    sarima_rmse = sarima_row.iloc[0]["average_fold_RMSE"]
    sarima_bias = sarima_row.iloc[0]["average_fold_bias"]

else:

    sarima_mae = np.nan
    sarima_rmse = np.nan
    sarima_bias = np.nan

report = []

report.append("=" * 75)
report.append("KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM")
report.append("PHASE 7E — CORRECTED ADVANCED MODEL DIAGNOSTICS")
report.append("By Sir Silvester Ochieng")
report.append("=" * 75)

report.append("")
report.append("1. DATA")
report.append(f"Observations: {len(cpi)}")
report.append(f"Start: {cpi.index.min():%B %Y}")
report.append(f"End: {cpi.index.max():%B %Y}")
report.append("Frequency: Monthly")

report.append("")
report.append("2. MODEL")
report.append("SARIMA(1,1,1)(0,0,1,12)")
report.append(f"Final convergence: {final_converged}")

report.append("")
report.append("3. ROLLING VALIDATION")
report.append(f"SARIMA average fold MAE: {sarima_mae:.6f}")
report.append(f"SARIMA average fold RMSE: {sarima_rmse:.6f}")
report.append(f"SARIMA average fold bias: {sarima_bias:.6f}")
report.append(f"Best average-RMSE model: {best_model['model']}")
report.append("")
report.append(fold_metrics.to_string(index=False))

report.append("")
report.append("4. PREDICTION INTERVAL COVERAGE")
report.append(
    "Coverage is based on overlapping rolling-origin forecasts."
)

if not coverage_summary.empty:
    report.append(coverage_summary.to_string(index=False))

report.append("")
report.append("5. RESIDUAL BURN-IN")
report.append(f"Raw residual count: {len(raw_residuals)}")
report.append(f"Likelihood burn-in excluded: {burn_in}")
report.append(f"Usable residual count: {len(residuals)}")
report.append(
    "Residual tests below use the post-burn-in residual sample."
)

report.append("")
report.append("6. RESIDUAL SUMMARY")
report.append(residual_summary.to_string(index=False))

report.append("")
report.append("7. RESIDUAL DIAGNOSTICS")
report.append(diagnostics.to_string(index=False))
report.append("")
report.append(ljung_box.to_string(index=False))

report.append("")
report.append("8. FINAL MODEL PARAMETERS")
report.append(final_parameters.to_string(index=False))

report.append("")
report.append("9. SARIMA PARAMETER STABILITY — SARIMA ONLY")
report.append(sarima_stability.to_string(index=False))

report.append("")
report.append("10. ARIMA PARAMETER STABILITY — ARIMA ONLY")
report.append(arima_stability.to_string(index=False))

report.append("")
report.append("11. WARNINGS")
report.append(
    f"Total captured warning/error messages: {len(warning_rows)}"
)

if warning_rows:
    report.append(pd.DataFrame(warning_rows).to_string(index=False))
else:
    report.append("No warnings or fit errors were captured.")

report.append("")
report.append("12. METHODOLOGICAL LIMITATIONS")
report.append(
    "- Burn-in exclusion addresses initialisation residuals but does "
    "not guarantee normally distributed residuals."
)
report.append(
    "- Non-significant tests do not prove that model assumptions hold."
)
report.append(
    "- Five rolling folds overlap, so repeated test months are not "
    "independent observations."
)
report.append(
    "- Interval coverage is based on a limited validation design."
)
report.append(
    "- Parameter variation across training samples is descriptive."
)
report.append(
    "- A near-unit AR coefficient requires further investigation."
)
report.append(
    "- Historical forecasting accuracy does not guarantee future accuracy."
)
report.append(
    "- CPI forecasting does not establish the causes of inflation."
)
report.append(
    "- Historical KNBS source values and methodological continuity "
    "must be verified independently."
)

report.append("")
report.append("13. CONCLUSION")
report.append(
    "The selected SARIMA model remains a candidate supported by "
    "rolling validation. Its final assessment must consider residual "
    "diagnostics, interval coverage, parameter stability, convergence "
    "and comparison with simpler benchmark models."
)

report.append("")
report.append("END OF CORRECTED PHASE 7E")
report.append("=" * 75)

REPORT_FILE.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print(f"Report saved: {REPORT_FILE}")

# ============================================================
# 14. COMPLETION
# ============================================================

print("\n" + "=" * 72)
print("CORRECTED PHASE 7E COMPLETED")
print("=" * 72)

print(f"Report: {REPORT_FILE}")
print(f"Tables: {TABLE_DIR}")
print(f"Figures: {FIGURE_DIR}")

print("\nBias convention:")
print("Forecast - Actual")
print("Positive = overforecasting")
print("Negative = underforecasting")

print("\nResidual diagnostics:")
print(f"Burn-in excluded: {burn_in}")
print(f"Residuals analysed: {len(residuals)}")

print("\nBy Sir Silvester Ochieng")