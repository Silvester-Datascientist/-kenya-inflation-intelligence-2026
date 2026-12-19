
"""
PHASE 7J: FORECAST SENSITIVITY, UNCERTAINTY AND SCENARIO ANALYSIS

Project:
KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM

Preferred model:
SARIMA(1,1,1)(0,0,1,12)

Training strategy:
Expanding window

Author: Sir Silvester Ochieng
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX

# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "cleaned"
    / "historical_overall_cpi_cleaned.csv"
)

REPORT_DIR = BASE_DIR / "reports"
TABLE_DIR = REPORT_DIR / "tables"
FIGURE_DIR = REPORT_DIR / "figures"

for directory in [REPORT_DIR, TABLE_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = (1, 1, 1)
SEASONAL_ORDER = (0, 0, 1, 12)

FORECAST_HORIZON = 12

# Hypothetical monthly inflation adjustments, in percentage points.
SCENARIOS = {
    "Stronger cooling": -0.25,
    "Mild cooling": -0.10,
    "Baseline": 0.00,
    "Mild price pressure": 0.10,
    "Stronger price pressure": 0.25,
}

CONFIDENCE_LEVELS = [0.80, 0.95]

AUTHOR = "By Sir Silvester Ochieng"

# ============================================================
# 2. LOAD AND VALIDATE HISTORICAL DATA
# ============================================================

print("\n" + "=" * 70)
print("PHASE 7J: FORECAST SENSITIVITY AND SCENARIO ANALYSIS")
print("=" * 70)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Historical CPI dataset not found:\n{INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

required_columns = ["date", "overall_cpi"]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["overall_cpi"] = pd.to_numeric(
    df["overall_cpi"], errors="coerce"
)

df = df.dropna(subset=["date", "overall_cpi"])
df = df.sort_values("date").drop_duplicates("date")

df = df.set_index("date")

# Explicit monthly-start frequency.
df.index = pd.DatetimeIndex(df.index).to_period("M").to_timestamp()

if df.index.has_duplicates:
    raise ValueError("Duplicate monthly dates found.")

df = df.asfreq("MS")

if df["overall_cpi"].isna().any():
    raise ValueError(
        "Missing CPI observations detected. Resolve missing months "
        "before modelling."
    )

cpi = df["overall_cpi"].astype(float)

if len(cpi) < 58:
    raise ValueError(
        "Insufficient historical observations for the selected model."
    )

if (cpi <= 0).any():
    raise ValueError("CPI values must be positive.")

print(f"Observations: {len(cpi)}")
print(f"Historical start: {cpi.index.min():%B %Y}")
print(f"Historical end: {cpi.index.max():%B %Y}")
print(f"Latest CPI: {cpi.iloc[-1]:.3f}")

# ============================================================
# 3. FIT THE PREFERRED EXPANDING-WINDOW SARIMA MODEL
# ============================================================

print("\nFitting preferred SARIMA model...")

warnings_list = []

with warnings.catch_warnings(record=True) as caught_warnings:
    warnings.simplefilter("always")

    model = SARIMAX(
        cpi,
        order=MODEL_ORDER,
        seasonal_order=SEASONAL_ORDER,
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    fitted_model = model.fit(
        disp=False,
        maxiter=1000
    )

    for warning_item in caught_warnings:
        warnings_list.append({
            "Warning_Category": warning_item.category.__name__,
            "Warning_Message": str(warning_item.message),
        })

converged = fitted_model.mle_retvals.get(
    "converged", None
)

print(f"Model convergence: {converged}")

if converged is False:
    raise RuntimeError(
        "The final SARIMA model did not converge. "
        "Do not proceed with unreliable forecasts."
    )

# ============================================================
# 4. GENERATE BASELINE FORECAST AND CONFIDENCE INTERVALS
# ============================================================

print("\nGenerating 12-month baseline forecast...")

forecast_result = fitted_model.get_forecast(
    steps=FORECAST_HORIZON
)

forecast_mean = np.asarray(
    forecast_result.predicted_mean,
    dtype=float
)

forecast_index = pd.date_range(
    start=cpi.index[-1] + pd.offsets.MonthBegin(1),
    periods=FORECAST_HORIZON,
    freq="MS"
)

# Get prediction intervals.
ci_80 = np.asarray(
    forecast_result.conf_int(alpha=0.20),
    dtype=float
)

ci_95 = np.asarray(
    forecast_result.conf_int(alpha=0.05),
    dtype=float
)

baseline = pd.DataFrame(
    {
        "Baseline_CPI_Forecast": forecast_mean,
        "Lower_80": ci_80[:, 0],
        "Upper_80": ci_80[:, 1],
        "Lower_95": ci_95[:, 0],
        "Upper_95": ci_95[:, 1],
    },
    index=forecast_index
)

baseline.index.name = "Date"

# Annual inflation compares each forecast month with the
# corresponding month 12 months earlier.
historical_comparison = cpi.reindex(
    forecast_index - pd.DateOffset(months=12)
).to_numpy(dtype=float)

if np.isnan(historical_comparison).any():
    raise ValueError(
        "A 12-month historical CPI comparison value is missing."
    )

baseline["Annual_Inflation_Forecast_pct"] = (
    (baseline["Baseline_CPI_Forecast"].to_numpy()
     / historical_comparison) - 1
) * 100

baseline["Annual_Inflation_Lower_95_pct"] = (
    (baseline["Lower_95"].to_numpy()
     / historical_comparison) - 1
) * 100

baseline["Annual_Inflation_Upper_95_pct"] = (
    (baseline["Upper_95"].to_numpy()
     / historical_comparison) - 1
) * 100

# ============================================================
# 5. CREATE HYPOTHETICAL SCENARIO FORECASTS
# ============================================================

print("\nBuilding alternative economic scenarios...")

scenario_records = []

last_actual_cpi = float(cpi.iloc[-1])

for scenario_name, monthly_adjustment_pp in SCENARIOS.items():

    # Convert percentage-point adjustment into a proportional
    # monthly CPI growth multiplier.
    #
    # Example:
    # +0.10 percentage points means a monthly multiplier of 1.001.
    monthly_multiplier = 1 + (monthly_adjustment_pp / 100)

    for step, date in enumerate(forecast_index, start=1):

        cumulative_multiplier = monthly_multiplier ** step

        baseline_cpi = float(
            baseline.loc[date, "Baseline_CPI_Forecast"]
        )

        scenario_cpi = baseline_cpi * cumulative_multiplier

        lower_80 = (
            float(baseline.loc[date, "Lower_80"])
            * cumulative_multiplier
        )

        upper_80 = (
            float(baseline.loc[date, "Upper_80"])
            * cumulative_multiplier
        )

        lower_95 = (
            float(baseline.loc[date, "Lower_95"])
            * cumulative_multiplier
        )

        upper_95 = (
            float(baseline.loc[date, "Upper_95"])
            * cumulative_multiplier
        )

        annual_inflation = (
            (scenario_cpi / historical_comparison[step - 1]) - 1
        ) * 100

        annual_lower_95 = (
            (lower_95 / historical_comparison[step - 1]) - 1
        ) * 100

        annual_upper_95 = (
            (upper_95 / historical_comparison[step - 1]) - 1
        ) * 100

        scenario_records.append({
            "Date": date,
            "Scenario": scenario_name,
            "Monthly_Growth_Adjustment_pp": monthly_adjustment_pp,
            "Forecast_Horizon_Month": step,
            "CPI_Forecast": scenario_cpi,
            "Lower_80": lower_80,
            "Upper_80": upper_80,
            "Lower_95": lower_95,
            "Upper_95": upper_95,
            "Annual_Inflation_pct": annual_inflation,
            "Annual_Inflation_Lower_95_pct": annual_lower_95,
            "Annual_Inflation_Upper_95_pct": annual_upper_95,
        })

scenario_df = pd.DataFrame(scenario_records)

# ============================================================
# 6. CREATE FORECAST UNCERTAINTY TABLE
# ============================================================

uncertainty_df = baseline.reset_index().copy()

uncertainty_df["80_Interval_Width"] = (
    uncertainty_df["Upper_80"] - uncertainty_df["Lower_80"]
)

uncertainty_df["95_Interval_Width"] = (
    uncertainty_df["Upper_95"] - uncertainty_df["Lower_95"]
)

uncertainty_df["95_Interval_Width_pct_of_CPI"] = (
    uncertainty_df["95_Interval_Width"]
    / uncertainty_df["Baseline_CPI_Forecast"]
) * 100

uncertainty_df["Forecast_Horizon_Month"] = np.arange(
    1, FORECAST_HORIZON + 1
)

# ============================================================
# 7. CREATE SCENARIO SENSITIVITY SUMMARY
# ============================================================

print("\nCalculating scenario sensitivity...")

summary_records = []

for scenario_name, scenario_group in scenario_df.groupby("Scenario"):

    scenario_group = scenario_group.sort_values("Date")

    first_row = scenario_group.iloc[0]
    final_row = scenario_group.iloc[-1]

    baseline_final = float(
        baseline["Baseline_CPI_Forecast"].iloc[-1]
    )

    summary_records.append({
        "Scenario": scenario_name,
        "Monthly_Growth_Adjustment_pp":
            first_row["Monthly_Growth_Adjustment_pp"],
        "December_2026_CPI":
            float(scenario_group["CPI_Forecast"].iloc[0]),
        "November_2027_CPI":
            float(final_row["CPI_Forecast"]),
        "November_2027_Annual_Inflation_pct":
            float(final_row["Annual_Inflation_pct"]),
        "Difference_from_Baseline_CPI":
            float(final_row["CPI_Forecast"] - baseline_final),
        "Difference_from_Baseline_CPI_pct":
            (
                float(final_row["CPI_Forecast"] / baseline_final) - 1
            ) * 100,
    })

scenario_summary = pd.DataFrame(summary_records)

scenario_summary = scenario_summary.sort_values(
    "Monthly_Growth_Adjustment_pp"
)

# ============================================================
# 8. CREATE MONTHLY CPI GROWTH SENSITIVITY TABLE
# ============================================================

sensitivity_records = []

sensitivity_adjustments = [
    -0.25, -0.10, -0.05, 0.00, 0.05, 0.10, 0.25
]

for adjustment in sensitivity_adjustments:

    multiplier = 1 + (adjustment / 100)

    final_cpi = (
        float(baseline["Baseline_CPI_Forecast"].iloc[-1])
        * multiplier ** FORECAST_HORIZON
    )

    final_annual_inflation = (
        (final_cpi / historical_comparison[-1]) - 1
    ) * 100

    sensitivity_records.append({
        "Monthly_Growth_Adjustment_pp": adjustment,
        "Final_CPI_November_2027": final_cpi,
        "Final_Annual_Inflation_pct":
            final_annual_inflation,
        "Change_from_Baseline_CPI":
            final_cpi - float(
                baseline["Baseline_CPI_Forecast"].iloc[-1]
            ),
    })

sensitivity_df = pd.DataFrame(sensitivity_records)

# ============================================================
# 9. SAVE TABLES
# ============================================================

print("\nSaving tables...")

baseline.reset_index().to_csv(
    TABLE_DIR / "phase7j_baseline_forecast.csv",
    index=False
)

scenario_df.to_csv(
    TABLE_DIR / "phase7j_scenario_forecasts.csv",
    index=False
)

scenario_summary.to_csv(
    TABLE_DIR / "phase7j_scenario_summary.csv",
    index=False
)

uncertainty_df.to_csv(
    TABLE_DIR / "phase7j_forecast_uncertainty.csv",
    index=False
)

sensitivity_df.to_csv(
    TABLE_DIR / "phase7j_sensitivity_analysis.csv",
    index=False
)

pd.DataFrame(warnings_list).to_csv(
    TABLE_DIR / "phase7j_model_warnings.csv",
    index=False
)

# ============================================================
# 10. FIGURE 1: HISTORICAL AND BASELINE FORECAST
# ============================================================

print("\nGenerating charts...")

plt.figure(figsize=(13, 6))

plt.plot(
    cpi.index,
    cpi.values,
    label="Historical CPI",
    linewidth=2
)

plt.plot(
    baseline.index,
    baseline["Baseline_CPI_Forecast"],
    label="Baseline SARIMA forecast",
    linewidth=2,
    linestyle="--"
)

plt.fill_between(
    baseline.index,
    baseline["Lower_95"],
    baseline["Upper_95"],
    alpha=0.18,
    label="95% prediction interval"
)

plt.axvline(
    cpi.index[-1],
    linestyle=":",
    linewidth=1.5,
    label="Forecast origin"
)

plt.title("Kenya CPI: Historical Series and Baseline Forecast")
plt.xlabel("Date")
plt.ylabel("Consumer Price Index")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "51_phase7j_baseline_forecast_uncertainty.png",
    dpi=300
)
plt.close()

# ============================================================
# 11. FIGURE 2: FIVE SCENARIO CPI PATHS
# ============================================================

plt.figure(figsize=(13, 6))

for scenario_name in SCENARIOS:

    subset = scenario_df[
        scenario_df["Scenario"] == scenario_name
    ].sort_values("Date")

    plt.plot(
        subset["Date"],
        subset["CPI_Forecast"],
        linewidth=2,
        label=scenario_name
    )

plt.plot(
    cpi.index[-12:],
    cpi.iloc[-12:],
    color="black",
    linewidth=1.5,
    linestyle=":",
    label="Recent historical CPI"
)

plt.title("Kenya CPI: Alternative Hypothetical Scenarios")
plt.xlabel("Date")
plt.ylabel("Consumer Price Index")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "52_phase7j_scenario_comparison.png",
    dpi=300
)
plt.close()

# ============================================================
# 12. FIGURE 3: ANNUAL INFLATION UNDER EACH SCENARIO
# ============================================================

plt.figure(figsize=(13, 6))

for scenario_name in SCENARIOS:

    subset = scenario_df[
        scenario_df["Scenario"] == scenario_name
    ].sort_values("Date")

    plt.plot(
        subset["Date"],
        subset["Annual_Inflation_pct"],
        linewidth=2,
        label=scenario_name
    )

plt.title("Annual Inflation: Alternative Scenario Paths")
plt.xlabel("Date")
plt.ylabel("Annual Inflation (%)")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "53_phase7j_annual_inflation_scenarios.png",
    dpi=300
)
plt.close()

# ============================================================
# 13. FIGURE 4: FORECAST UNCERTAINTY OVER TIME
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    uncertainty_df["Date"],
    uncertainty_df["80_Interval_Width"],
    marker="o",
    label="80% interval width"
)

plt.plot(
    uncertainty_df["Date"],
    uncertainty_df["95_Interval_Width"],
    marker="o",
    label="95% interval width"
)

plt.title("Growth of Forecast Uncertainty over 12 Months")
plt.xlabel("Forecast Date")
plt.ylabel("Prediction Interval Width (CPI points)")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "54_phase7j_uncertainty_growth.png",
    dpi=300
)
plt.close()

# ============================================================
# 14. FIGURE 5: FINAL CPI SENSITIVITY
# ============================================================

plt.figure(figsize=(11, 6))

plt.plot(
    sensitivity_df["Monthly_Growth_Adjustment_pp"],
    sensitivity_df["Final_CPI_November_2027"],
    marker="o",
    linewidth=2
)

plt.axvline(
    0,
    linestyle=":",
    linewidth=1.5
)

plt.title("November 2027 CPI Sensitivity to Monthly Growth Assumptions")
plt.xlabel("Monthly Growth Adjustment (percentage points)")
plt.ylabel("November 2027 CPI")
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "55_phase7j_cpi_sensitivity.png",
    dpi=300
)
plt.close()

# ============================================================
# 15. GENERATE STATISTICAL REPORT
# ============================================================

print("\nGenerating Phase 7J report...")

report_lines = []

report_lines.append("=" * 75)
report_lines.append(
    "KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM"
)
report_lines.append(
    "PHASE 7J: FORECAST SENSITIVITY, UNCERTAINTY AND SCENARIO ANALYSIS"
)
report_lines.append("=" * 75)

report_lines.append("")
report_lines.append("1. DATA AND MODEL")
report_lines.append("-" * 75)
report_lines.append(f"Observations: {len(cpi)}")
report_lines.append(f"Historical start: {cpi.index.min():%B %Y}")
report_lines.append(f"Historical end: {cpi.index.max():%B %Y}")
report_lines.append(f"Latest observed CPI: {cpi.iloc[-1]:.4f}")
report_lines.append(f"Model order: {MODEL_ORDER}")
report_lines.append(f"Seasonal order: {SEASONAL_ORDER}")
report_lines.append("Training strategy: Expanding window")
report_lines.append(f"Model converged: {converged}")

report_lines.append("")
report_lines.append("2. BASELINE FORECAST")
report_lines.append("-" * 75)

for date, row in baseline.iterrows():

    report_lines.append(
        f"{date:%B %Y}: "
        f"CPI={row['Baseline_CPI_Forecast']:.4f}, "
        f"Annual inflation={row['Annual_Inflation_Forecast_pct']:.3f}%, "
        f"95% CPI interval="
        f"[{row['Lower_95']:.4f}, {row['Upper_95']:.4f}]"
    )

report_lines.append("")
report_lines.append("3. SCENARIO ASSUMPTIONS")
report_lines.append("-" * 75)
report_lines.append(
    "Scenario adjustments are hypothetical additions to the "
    "baseline monthly CPI growth rate."
)

for name, adjustment in SCENARIOS.items():
    report_lines.append(
        f"{name}: {adjustment:+.2f} percentage points per month"
    )

report_lines.append("")
report_lines.append("4. SCENARIO SUMMARY")
report_lines.append("-" * 75)

for _, row in scenario_summary.iterrows():

    report_lines.append(
        f"{row['Scenario']}: "
        f"November 2027 CPI={row['November_2027_CPI']:.4f}; "
        f"annual inflation="
        f"{row['November_2027_Annual_Inflation_pct']:.3f}%; "
        f"difference from baseline CPI="
        f"{row['Difference_from_Baseline_CPI']:+.4f}"
    )

report_lines.append("")
report_lines.append("5. FORECAST UNCERTAINTY")
report_lines.append("-" * 75)

first_uncertainty = uncertainty_df.iloc[0]
last_uncertainty = uncertainty_df.iloc[-1]

report_lines.append(
    f"December 2026 95% interval width: "
    f"{first_uncertainty['95_Interval_Width']:.4f}"
)

report_lines.append(
    f"November 2027 95% interval width: "
    f"{last_uncertainty['95_Interval_Width']:.4f}"
)

report_lines.append("")
report_lines.append("6. METHODOLOGICAL LIMITATIONS")
report_lines.append("-" * 75)
report_lines.append(
    "- Scenario adjustments are hypothetical, not observed economic shocks."
)
report_lines.append(
    "- The scenarios do not model separate food, fuel, housing or transport components."
)
report_lines.append(
    "- The same historical comparison CPI is used for each scenario's annual inflation calculation."
)
report_lines.append(
    "- Scenario confidence intervals are baseline model intervals shifted by the scenario multiplier."
)
report_lines.append(
    "- These shifted intervals are sensitivity illustrations, not independently calibrated scenario-specific prediction intervals."
)
report_lines.append(
    "- Forecast uncertainty may be understated if future economic conditions differ substantially from the historical data."
)
report_lines.append(
    "- The model does not establish causation or identify the causes of future price changes."
)
report_lines.append(
    "- The selected model remains conditional on the available data and previous validation results."
)

report_lines.append("")
report_lines.append("7. CONCLUSION")
report_lines.append("-" * 75)
report_lines.append(
    "The scenario analysis demonstrates how alternative hypothetical "
    "monthly CPI growth assumptions can change the projected CPI path "
    "and annual inflation rate."
)
report_lines.append(
    "The baseline SARIMA forecast remains the statistical reference "
    "forecast, while the alternative scenarios are sensitivity exercises."
)

report_lines.append("")
report_lines.append(AUTHOR)
report_lines.append("=" * 75)

REPORT_FILE = REPORT_DIR / "phase7j_scenario_analysis_report.txt"

REPORT_FILE.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

# ============================================================
# 16. FINAL CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PHASE 7J COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"Model converged: {converged}")
print(f"Forecast horizon: {FORECAST_HORIZON} months")

print("\nBASELINE FINAL FORECAST")
print(
    f"November 2027 CPI: "
    f"{baseline['Baseline_CPI_Forecast'].iloc[-1]:.4f}"
)

print(
    f"November 2027 annual inflation: "
    f"{baseline['Annual_Inflation_Forecast_pct'].iloc[-1]:.3f}%"
)

print("\nSCENARIO SUMMARY")
print(
    scenario_summary[
        [
            "Scenario",
            "November_2027_CPI",
            "November_2027_Annual_Inflation_pct",
        ]
    ].to_string(index=False)
)

print("\nREPORT:")
print(REPORT_FILE)

print("\nTABLES:")
print(TABLE_DIR)

print("\nFIGURES:")
print(FIGURE_DIR)

print("\n" + AUTHOR)