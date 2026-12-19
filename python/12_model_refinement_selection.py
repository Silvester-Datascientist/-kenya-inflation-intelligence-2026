
"""
KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM
PHASE 7F: MODEL REFINEMENT AND SELECTION

Author: By Sir Silvester Ochieng
Purpose:
- Compare selected ARIMA and SARIMA specifications.
- Evaluate models using expanding-window chronological validation.
- Compare AIC and BIC.
- Examine AR and MA roots.
- Perform degrees-of-freedom-adjusted Ljung-Box tests.
- Select a model using rolling-origin validation.
- Produce a 12-month CPI and annual inflation forecast.

Important:
- No observations are fabricated or automatically removed.
- Forecast validation is chronological.
- Overlapping validation folds are not independent.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox

# ============================================================
# 1. PROJECT PATHS AND SETTINGS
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

ALPHA = 0.05

# ============================================================
# 2. CANDIDATE MODELS
# ============================================================

# Each candidate has:
# name, non-seasonal order, seasonal order, model_df

CANDIDATES = [
    {
        "name": "ARIMA(0,1,1)",
        "order": (0, 1, 1),
        "seasonal_order": (0, 0, 0, 0),
        "model_df": 1,
    },
    {
        "name": "ARIMA(1,1,0)",
        "order": (1, 1, 0),
        "seasonal_order": (0, 0, 0, 0),
        "model_df": 1,
    },
    {
        "name": "ARIMA(1,1,1)",
        "order": (1, 1, 1),
        "seasonal_order": (0, 0, 0, 0),
        "model_df": 2,
    },
    {
        "name": "ARIMA(2,1,0)",
        "order": (2, 1, 0),
        "seasonal_order": (0, 0, 0, 0),
        "model_df": 2,
    },
    {
        "name": "ARIMA(2,1,1)",
        "order": (2, 1, 1),
        "seasonal_order": (0, 0, 0, 0),
        "model_df": 3,
    },
    {
        "name": "SARIMA(0,1,1)(0,0,1,12)",
        "order": (0, 1, 1),
        "seasonal_order": (0, 0, 1, 12),
        "model_df": 2,
    },
    {
        "name": "SARIMA(1,1,0)(0,0,1,12)",
        "order": (1, 1, 0),
        "seasonal_order": (0, 0, 1, 12),
        "model_df": 2,
    },
    {
        "name": "SARIMA(1,1,1)(0,0,1,12)",
        "order": (1, 1, 1),
        "seasonal_order": (0, 0, 1, 12),
        "model_df": 3,
    },
]

# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def find_column(data, possible_names, description):
    """Find a column using a list of possible column names."""

    lookup = {
        str(column).strip().lower().replace(" ", "_"): column
        for column in data.columns
    }

    for name in possible_names:
        key = name.strip().lower().replace(" ", "_")
        if key in lookup:
            return lookup[key]

    raise ValueError(
        f"Could not identify the {description} column.\n"
        f"Available columns: {list(data.columns)}"
    )

def calculate_metrics(actual, predicted):
    """Calculate forecast accuracy measures."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = predicted - actual

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    nonzero = actual != 0
    if nonzero.any():
        mape = np.mean(
            np.abs(errors[nonzero] / actual[nonzero])
        ) * 100
    else:
        mape = np.nan

    bias = np.mean(errors)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_percent": mape,
        "Bias_forecast_minus_actual": bias,
    }

def fit_model(series, candidate):
    """Fit one ARIMA/SARIMA model."""

    model = SARIMAX(
        series,
        order=candidate["order"],
        seasonal_order=candidate["seasonal_order"],
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
        simple_differencing=False,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = model.fit(disp=False, maxiter=300)

    warning_messages = [
        str(item.message) for item in caught
    ]

    converged = result.mle_retvals.get("converged", np.nan)

    return result, converged, warning_messages

def safe_root_summary(roots):
    """Summarise characteristic roots without hiding missing values."""

    roots = np.asarray(roots)

    if roots.size == 0:
        return {
            "Minimum_root_modulus": np.nan,
            "Maximum_inverse_root_modulus": np.nan,
        }

    moduli = np.abs(roots)

    return {
        "Minimum_root_modulus": float(np.min(moduli)),
        "Maximum_inverse_root_modulus": float(
            np.max(1 / moduli)
        ) if np.all(moduli != 0) else np.nan,
    }

# ============================================================
# 4. LOAD AND PREPARE THE HISTORICAL DATA
# ============================================================

print("\nPHASE 7F: MODEL REFINEMENT AND SELECTION")
print("=" * 65)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Historical CPI file not found:\n{INPUT_FILE}"
    )

data = pd.read_csv(INPUT_FILE)

date_column = find_column(
    data,
    ["Date", "Period", "Month", "Observation_Date"],
    "date"
)

cpi_column = find_column(
    data,
    ["CPI_Index", "CPI", "Value", "Overall_CPI", "Index"],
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

data = data[[date_column, cpi_column]].dropna()

data = data.sort_values(date_column)
data = data.drop_duplicates(subset=date_column)

data = data.rename(
    columns={
        date_column: "Date",
        cpi_column: "CPI_Index",
    }
)

data = data.set_index("Date")

# Standardise dates to monthly-start frequency.
data.index = data.index.to_period("M").to_timestamp(how="start")
data = data.asfreq("MS")

if data["CPI_Index"].isna().any():
    missing = data[data["CPI_Index"].isna()]
    raise ValueError(
        "Missing monthly CPI observations detected. "
        "Resolve them before modelling.\n"
        f"{missing}"
    )

if (data["CPI_Index"] <= 0).any():
    raise ValueError("CPI values must be positive.")

cpi = data["CPI_Index"].astype(float)

if len(cpi) < INITIAL_TRAIN_SIZE + FORECAST_HORIZON:
    raise ValueError(
        "Not enough observations for the selected validation design."
    )

print(f"Observations: {len(cpi)}")
print(f"First month: {cpi.index.min():%B %Y}")
print(f"Last month:  {cpi.index.max():%B %Y}")
print(f"Latest CPI:  {cpi.iloc[-1]:.3f}")

# ============================================================
# 5. EXPANDING-WINDOW ROLLING-ORIGIN VALIDATION
# ============================================================

print("\nSTEP 1: CHRONOLOGICAL MODEL VALIDATION")
print("-" * 65)

fold_results = []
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

    print(
        f"\nFold {fold_number}: "
        f"Train {train.index.min():%Y-%m} to "
        f"{train.index.max():%Y-%m}; "
        f"Test {test.index.min():%Y-%m} to "
        f"{test.index.max():%Y-%m}"
    )

    for candidate in CANDIDATES:
        try:
            fitted, converged, warning_messages = fit_model(
                train, candidate
            )

            forecast = fitted.get_forecast(
                steps=len(test)
            ).predicted_mean

            forecast = np.asarray(forecast, dtype=float)
            metrics = calculate_metrics(test.values, forecast)

            fold_results.append({
                "Fold": fold_number,
                "Model": candidate["name"],
                "Train_Start": train.index.min(),
                "Train_End": train.index.max(),
                "Test_Start": test.index.min(),
                "Test_End": test.index.max(),
                "Converged": converged,
                "Warning_Count": len(warning_messages),
                "Warning_Messages": " | ".join(warning_messages),
                **metrics,
            })

            print(
                f"  {candidate['name']}: "
                f"RMSE={metrics['RMSE']:.4f}, "
                f"MAE={metrics['MAE']:.4f}, "
                f"Converged={converged}"
            )

        except Exception as error:
            fold_results.append({
                "Fold": fold_number,
                "Model": candidate["name"],
                "Train_Start": train.index.min(),
                "Train_End": train.index.max(),
                "Test_Start": test.index.min(),
                "Test_End": test.index.max(),
                "Converged": False,
                "Warning_Count": np.nan,
                "Warning_Messages": str(error),
                "MAE": np.nan,
                "RMSE": np.nan,
                "MAPE_percent": np.nan,
                "Bias_forecast_minus_actual": np.nan,
            })

            print(
                f"  {candidate['name']}: FAILED - {error}"
            )

fold_table = pd.DataFrame(fold_results)

fold_table.to_csv(
    TABLE_DIR / "phase7f_rolling_validation_results.csv",
    index=False
)

# ============================================================
# 6. SUMMARISE ROLLING VALIDATION
# ============================================================

print("\nSTEP 2: ROLLING VALIDATION SUMMARY")
print("-" * 65)

summary = (
    fold_table
    .groupby("Model")
    .agg(
        Successful_Folds=("RMSE", "count"),
        Average_MAE=("MAE", "mean"),
        Average_RMSE=("RMSE", "mean"),
        RMSE_Standard_Deviation=("RMSE", "std"),
        Average_MAPE_percent=("MAPE_percent", "mean"),
        Average_Bias=("Bias_forecast_minus_actual", "mean"),
    )
    .reset_index()
)

summary = summary.sort_values(
    "Average_RMSE",
    ascending=True
)

summary.to_csv(
    TABLE_DIR / "phase7f_rolling_validation_summary.csv",
    index=False
)

print(summary.to_string(index=False))

# ============================================================
# 7. FULL-SAMPLE AIC AND BIC COMPARISON
# ============================================================

print("\nSTEP 3: FULL-SAMPLE AIC AND BIC")
print("-" * 65)

information_results = []
full_sample_fits = {}

for candidate in CANDIDATES:
    try:
        fitted, converged, warning_messages = fit_model(
            cpi, candidate
        )

        full_sample_fits[candidate["name"]] = fitted

        information_results.append({
            "Model": candidate["name"],
            "AIC": fitted.aic,
            "BIC": fitted.bic,
            "Log_Likelihood": fitted.llf,
            "Converged": converged,
            "Warning_Count": len(warning_messages),
            "Warning_Messages": " | ".join(warning_messages),
        })

    except Exception as error:
        information_results.append({
            "Model": candidate["name"],
            "AIC": np.nan,
            "BIC": np.nan,
            "Log_Likelihood": np.nan,
            "Converged": False,
            "Warning_Count": np.nan,
            "Warning_Messages": str(error),
        })

information_table = pd.DataFrame(information_results)

information_table = information_table.sort_values("AIC")

information_table.to_csv(
    TABLE_DIR / "phase7f_aic_bic_comparison.csv",
    index=False
)

print(information_table.to_string(index=False))

# ============================================================
# 8. SELECT MODEL USING ROLLING VALIDATION
# ============================================================

print("\nSTEP 4: MODEL SELECTION")
print("-" * 65)

eligible = summary[
    (summary["Successful_Folds"] == fold_number)
    & summary["Average_RMSE"].notna()
].copy()

if eligible.empty:
    raise RuntimeError(
        "No candidate completed every rolling validation fold."
    )

selected_name = eligible.iloc[0]["Model"]

selected_candidate = next(
    candidate for candidate in CANDIDATES
    if candidate["name"] == selected_name
)

print(f"Selected model: {selected_name}")
print(
    "Selection basis: lowest average RMSE among models "
    "that completed every validation fold."
)

selected_full_model = full_sample_fits.get(selected_name)

if selected_full_model is None:
    selected_full_model, final_converged, final_warnings = fit_model(
        cpi, selected_candidate
    )
else:
    final_converged = selected_full_model.mle_retvals.get(
        "converged", np.nan
    )
    final_warnings = []

print(f"Full-sample model converged: {final_converged}")

# ============================================================
# 9. ROOT ANALYSIS
# ============================================================

print("\nSTEP 5: AR AND MA ROOT ANALYSIS")
print("-" * 65)

root_rows = []

for model_name, fitted in full_sample_fits.items():
    try:
        ar_roots = np.asarray(fitted.arroots)
        ma_roots = np.asarray(fitted.maroots)

        ar_min = (
            float(np.min(np.abs(ar_roots)))
            if ar_roots.size else np.nan
        )

        ma_min = (
            float(np.min(np.abs(ma_roots)))
            if ma_roots.size else np.nan
        )

        root_rows.append({
            "Model": model_name,
            "Minimum_AR_Root_Modulus": ar_min,
            "Minimum_MA_Root_Modulus": ma_min,
            "AR_Roots": "; ".join(
                f"{root:.6g}" for root in ar_roots
            ),
            "MA_Roots": "; ".join(
                f"{root:.6g}" for root in ma_roots
            ),
            "AR_Root_Near_Unit_Boundary": (
                bool(ar_min <= 1.05) if pd.notna(ar_min) else np.nan
            ),
            "MA_Root_Near_Unit_Boundary": (
                bool(ma_min <= 1.05) if pd.notna(ma_min) else np.nan
            ),
        })

    except Exception as error:
        root_rows.append({
            "Model": model_name,
            "Minimum_AR_Root_Modulus": np.nan,
            "Minimum_MA_Root_Modulus": np.nan,
            "AR_Roots": "",
            "MA_Roots": "",
            "AR_Root_Near_Unit_Boundary": np.nan,
            "MA_Root_Near_Unit_Boundary": np.nan,
            "Error": str(error),
        })

root_table = pd.DataFrame(root_rows)

root_table.to_csv(
    TABLE_DIR / "phase7f_characteristic_root_analysis.csv",
    index=False
)

print(root_table.to_string(index=False))

# ============================================================
# 10. ADJUSTED LJUNG-BOX TESTS
# ============================================================

print("\nSTEP 6: ADJUSTED RESIDUAL AUTOCORRELATION TESTS")
print("-" * 65)

burn = int(
    getattr(selected_full_model, "loglikelihood_burn", 0)
)

raw_residuals = np.asarray(
    selected_full_model.resid,
    dtype=float
)

usable_residuals = raw_residuals[burn:]
usable_residuals = usable_residuals[
    np.isfinite(usable_residuals)
]

model_df = selected_candidate["model_df"]

ljung_box_rows = []

for lag in [12, 24]:
    if lag >= len(usable_residuals):
        continue

    # The adjusted test subtracts the model's estimated
    # AR and MA parameters from the test degrees of freedom.
    if lag <= model_df:
        continue

    result = acorr_ljungbox(
        usable_residuals,
        lags=[lag],
        model_df=model_df,
        return_df=True,
    )

    statistic = float(result["lb_stat"].iloc[0])
    p_value = float(result["lb_pvalue"].iloc[0])

    ljung_box_rows.append({
        "Model": selected_name,
        "Lag": lag,
        "Model_DF_Adjustment": model_df,
        "Ljung_Box_Statistic": statistic,
        "P_Value": p_value,
        "Decision_At_5_Percent": (
            "Reject no-autocorrelation"
            if p_value < ALPHA
            else "Do not reject no-autocorrelation"
        ),
    })

ljung_table = pd.DataFrame(ljung_box_rows)

ljung_table.to_csv(
    TABLE_DIR / "phase7f_adjusted_ljung_box.csv",
    index=False
)

print(f"Raw residual observations: {len(raw_residuals)}")
print(f"Burn-in observations excluded: {burn}")
print(f"Usable residual observations: {len(usable_residuals)}")
print(f"Model degrees-of-freedom adjustment: {model_df}")

if not ljung_table.empty:
    print(ljung_table.to_string(index=False))
else:
    print("No eligible Ljung-Box test lags were available.")

# ============================================================
# 11. FINAL 12-MONTH FORECAST
# ============================================================

print("\nSTEP 7: FINAL 12-MONTH CPI FORECAST")
print("-" * 65)

forecast_result = selected_full_model.get_forecast(
    steps=FORECAST_HORIZON
)

forecast_mean = np.asarray(
    forecast_result.predicted_mean,
    dtype=float
)

forecast_ci = np.asarray(
    forecast_result.conf_int(alpha=0.05),
    dtype=float
)

future_dates = pd.date_range(
    start=cpi.index[-1] + pd.offsets.MonthBegin(1),
    periods=FORECAST_HORIZON,
    freq="MS"
)

forecast_table = pd.DataFrame({
    "Date": future_dates,
    "Forecast_CPI": forecast_mean,
    "Lower_95_CI": forecast_ci[:, 0],
    "Upper_95_CI": forecast_ci[:, 1],
})

# Derive year-on-year inflation using the matching month
# from the historical or forecast CPI series.
combined_cpi = pd.concat([
    cpi,
    pd.Series(
        forecast_mean,
        index=future_dates,
        name="CPI_Index"
    )
])

annual_inflation = (
    combined_cpi / combined_cpi.shift(12) - 1
) * 100

forecast_table["Forecast_Annual_Inflation_percent"] = [
    annual_inflation.loc[date]
    for date in future_dates
]

forecast_table.to_csv(
    TABLE_DIR / "phase7f_selected_model_forecast.csv",
    index=False
)

print(forecast_table.to_string(index=False))

# ============================================================
# 12. VISUALISATIONS
# ============================================================

print("\nSTEP 8: GENERATING CHARTS")
print("-" * 65)

# Chart 1: Average rolling validation RMSE
plot_summary = summary.sort_values(
    "Average_RMSE",
    ascending=True
)

plt.figure(figsize=(12, 7))
plt.barh(
    plot_summary["Model"],
    plot_summary["Average_RMSE"]
)
plt.xlabel("Average Rolling-Origin RMSE")
plt.ylabel("Model")
plt.title(
    "Phase 7F: ARIMA and SARIMA Model Comparison\n"
    "By Sir Silvester Ochieng"
)
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "35_phase7f_model_validation_rmse.png",
    dpi=300
)
plt.close()

# Chart 2: Historical CPI and selected-model forecast
plt.figure(figsize=(13, 7))
plt.plot(
    cpi.index,
    cpi.values,
    label="Historical CPI"
)
plt.plot(
    future_dates,
    forecast_mean,
    label=f"Forecast: {selected_name}",
    linestyle="--"
)
plt.fill_between(
    future_dates,
    forecast_ci[:, 0],
    forecast_ci[:, 1],
    alpha=0.2,
    label="95% Forecast Interval"
)
plt.xlabel("Month")
plt.ylabel("CPI Index")
plt.title(
    "Kenya CPI: Historical Series and Phase 7F Forecast\n"
    "By Sir Silvester Ochieng"
)
plt.legend()
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "36_phase7f_selected_model_forecast.png",
    dpi=300
)
plt.close()

# Chart 3: Forecast annual inflation
plt.figure(figsize=(13, 6))
plt.plot(
    forecast_table["Date"],
    forecast_table["Forecast_Annual_Inflation_percent"],
    marker="o"
)
plt.xlabel("Month")
plt.ylabel("Annual Inflation (%)")
plt.title(
    "Phase 7F: Forecast Annual Inflation\n"
    "By Sir Silvester Ochieng"
)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "37_phase7f_forecast_annual_inflation.png",
    dpi=300
)
plt.close()

# Chart 4: Characteristic root moduli
if not root_table.empty:
    root_plot = root_table.melt(
        id_vars="Model",
        value_vars=[
            "Minimum_AR_Root_Modulus",
            "Minimum_MA_Root_Modulus",
        ],
        var_name="Root_Type",
        value_name="Minimum_Root_Modulus",
    )

    plt.figure(figsize=(13, 7))

    for root_type, group in root_plot.groupby("Root_Type"):
        plt.plot(
            group["Model"],
            group["Minimum_Root_Modulus"],
            marker="o",
            label=root_type
        )

    plt.axhline(
        1.0,
        linestyle="--",
        label="Unit-root boundary"
    )
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Minimum Root Modulus")
    plt.title(
        "Phase 7F: Characteristic Root Comparison\n"
        "By Sir Silvester Ochieng"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "38_phase7f_characteristic_roots.png",
        dpi=300
    )
    plt.close()

# ============================================================
# 13. WRITE THE PHASE REPORT
# ============================================================

report_path = REPORT_DIR / "phase7f_model_refinement_report.txt"

best_row = eligible.iloc[0]

aic_best = (
    information_table.dropna(subset=["AIC"])
    .sort_values("AIC")
    .iloc[0]
    if information_table["AIC"].notna().any()
    else None
)

bic_best = (
    information_table.dropna(subset=["BIC"])
    .sort_values("BIC")
    .iloc[0]
    if information_table["BIC"].notna().any()
    else None
)

with open(report_path, "w", encoding="utf-8") as report:
    report.write(
        "KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM\n"
    )
    report.write("PHASE 7F: MODEL REFINEMENT AND SELECTION\n")
    report.write("By Sir Silvester Ochieng\n")
    report.write("=" * 72 + "\n\n")

    report.write("1. DATA DESCRIPTION\n")
    report.write(f"Observations: {len(cpi)}\n")
    report.write(f"Start: {cpi.index.min():%B %Y}\n")
    report.write(f"End: {cpi.index.max():%B %Y}\n")
    report.write(f"Latest CPI: {cpi.iloc[-1]:.4f}\n\n")

    report.write("2. VALIDATION DESIGN\n")
    report.write(f"Initial training size: {INITIAL_TRAIN_SIZE}\n")
    report.write(f"Forecast horizon: {FORECAST_HORIZON} months\n")
    report.write(f"Rolling step: {ROLLING_STEP} months\n")
    report.write(f"Number of folds: {fold_number}\n")
    report.write(
        "The expanding-window design preserves chronological order. "
        "Validation windows overlap, so their errors are not independent.\n\n"
    )

    report.write("3. ROLLING VALIDATION SUMMARY\n")
    report.write(summary.to_string(index=False))
    report.write("\n\n")

    report.write("4. SELECTED MODEL\n")
    report.write(f"Selected model: {selected_name}\n")
    report.write(
        f"Average validation RMSE: {best_row['Average_RMSE']:.6f}\n"
    )
    report.write(
        f"Average validation MAE: {best_row['Average_MAE']:.6f}\n"
    )
    report.write(
        f"Average validation MAPE: "
        f"{best_row['Average_MAPE_percent']:.6f}%\n"
    )
    report.write(
        "Selection was based on the lowest average rolling-origin RMSE "
        "among candidates completing every fold.\n\n"
    )

    report.write("5. INFORMATION CRITERIA\n")
    if aic_best is not None:
        report.write(
            f"Lowest AIC: {aic_best['Model']} "
            f"({aic_best['AIC']:.4f})\n"
        )
    if bic_best is not None:
        report.write(
            f"Lowest BIC: {bic_best['Model']} "
            f"({bic_best['BIC']:.4f})\n"
        )
    report.write(
        "AIC and BIC are in-sample fit criteria and are not substitutes "
        "for chronological out-of-sample validation.\n\n"
    )

    report.write("6. CHARACTERISTIC ROOTS\n")
    report.write(root_table.to_string(index=False))
    report.write(
        "\n\nRoot moduli near one indicate proximity to a boundary. "
        "Interpret AR and MA roots according to the model's characteristic "
        "polynomials; do not treat a threshold alone as a formal test.\n\n"
    )

    report.write("7. ADJUSTED LJUNG-BOX TESTS\n")
    report.write(
        f"Residual burn-in excluded: {burn}\n"
        f"Usable residual observations: {len(usable_residuals)}\n"
        f"Model degrees-of-freedom adjustment: {model_df}\n"
    )
    if not ljung_table.empty:
        report.write(ljung_table.to_string(index=False))
    else:
        report.write("No eligible test lags were available.")
    report.write(
        "\n\nA large p-value means the test does not reject the "
        "no-autocorrelation null at the tested lag; it does not prove "
        "that residuals are independent.\n\n"
    )

    report.write("8. 12-MONTH FORECAST\n")
    report.write(forecast_table.to_string(index=False))
    report.write(
        "\n\nForecast intervals represent model-based uncertainty "
        "conditional on the selected specification and data. They do not "
        "include every possible source of economic or structural uncertainty.\n\n"
    )

    report.write("9. IMPORTANT LIMITATIONS\n")
    report.write(
        "- Historical values should be verified against original KNBS "
        "publications and metadata.\n"
        "- The sample contains fewer than 100 monthly observations.\n"
        "- Rolling validation folds overlap.\n"
        "- Model selection uncertainty is not fully represented by "
        "a single selected model.\n"
        "- CPI forecasts are not direct forecasts of every household's "
        "personal cost of living.\n"
        "- CPI index forecasts and annual inflation rates are different "
        "quantities.\n"
        "- Forecasts are not causal explanations of price changes.\n"
    )

print("\nPHASE 7F COMPLETED")
print("=" * 65)
print(f"Selected model: {selected_name}")
print(f"Report: {report_path}")
print(f"Tables: {TABLE_DIR}")
print(f"Charts: {FIGURE_DIR}")
print("\nBy Sir Silvester Ochieng")