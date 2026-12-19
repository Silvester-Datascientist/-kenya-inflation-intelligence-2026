
"""
PHASE 7J - CORRECTED SCENARIO ANALYSIS

Method:
1. Fit the selected expanding-window SARIMA model.
2. Generate the baseline 12-month CPI forecast.
3. Calculate baseline monthly CPI growth rates.
4. Add fixed percentage-point adjustments to those rates.
5. Recursively calculate scenario CPI levels.
6. Calculate annual inflation against the observed CPI from 12 months earlier.

Author: Sir Silvester Ochieng
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed" / "cleaned"
    / "historical_overall_cpi_cleaned.csv"
)

REPORT_DIR = BASE_DIR / "reports"
TABLE_DIR = REPORT_DIR / "tables"
FIGURE_DIR = REPORT_DIR / "figures"

for folder in [REPORT_DIR, TABLE_DIR, FIGURE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = (1, 1, 1)
SEASONAL_ORDER = (0, 0, 1, 12)
HORIZON = 12

# Fixed adjustments to baseline monthly CPI growth rates.
# Values are percentage points, not proportions.
SCENARIOS = {
    "Stronger cooling": -0.25,
    "Mild cooling": -0.10,
    "Baseline": 0.00,
    "Mild price pressure": 0.10,
    "Stronger price pressure": 0.25,
}

AUTHOR = "By Sir Silvester Ochieng"


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

print("\n" + "=" * 70)
print("PHASE 7J - CORRECTED SCENARIO ANALYSIS")
print("=" * 70)

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

required = ["date", "overall_cpi"]
missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["overall_cpi"] = pd.to_numeric(
    df["overall_cpi"], errors="coerce"
)

df = (
    df.dropna(subset=required)
      .sort_values("date")
      .drop_duplicates("date")
      .set_index("date")
)

df.index = df.index.to_period("M").to_timestamp()
df = df.asfreq("MS")

if df["overall_cpi"].isna().any():
    raise ValueError(
        "Missing monthly CPI observations. Resolve these before modelling."
    )

cpi = df["overall_cpi"].astype(float)

if len(cpi) < 58 or (cpi <= 0).any():
    raise ValueError("Insufficient observations or invalid CPI values.")

print(f"Observations: {len(cpi)}")
print(f"Start: {cpi.index.min():%B %Y}")
print(f"End: {cpi.index.max():%B %Y}")
print(f"Latest CPI: {cpi.iloc[-1]:.3f}")


# ============================================================
# 3. FIT PREFERRED SARIMA MODEL
# ============================================================

print("\nFitting expanding-window SARIMA model...")

captured_warnings = []

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")

    model = SARIMAX(
        cpi,
        order=MODEL_ORDER,
        seasonal_order=SEASONAL_ORDER,
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    fitted = model.fit(disp=False, maxiter=1000)

    for item in caught:
        captured_warnings.append({
            "Warning_Category": item.category.__name__,
            "Warning_Message": str(item.message),
        })

converged = fitted.mle_retvals.get("converged", None)

print(f"Model converged: {converged}")

if converged is False:
    raise RuntimeError("SARIMA model did not converge.")


# ============================================================
# 4. GENERATE BASELINE FORECAST
# ============================================================

print("\nGenerating baseline forecast...")

prediction = fitted.get_forecast(steps=HORIZON)

forecast_dates = pd.date_range(
    start=cpi.index[-1] + pd.offsets.MonthBegin(1),
    periods=HORIZON,
    freq="MS",
)

baseline_mean = np.asarray(
    prediction.predicted_mean, dtype=float
)

ci80 = np.asarray(
    prediction.conf_int(alpha=0.20), dtype=float
)

ci95 = np.asarray(
    prediction.conf_int(alpha=0.05), dtype=float
)

baseline = pd.DataFrame(
    {
        "Baseline_CPI": baseline_mean,
        "Lower_80": ci80[:, 0],
        "Upper_80": ci80[:, 1],
        "Lower_95": ci95[:, 0],
        "Upper_95": ci95[:, 1],
    },
    index=forecast_dates,
)

baseline.index.name = "Date"


# ============================================================
# 5. CALCULATE BASELINE MONTHLY CPI GROWTH
# ============================================================

# The first forecast month compares with the latest observed CPI.
# Each later month compares with the preceding baseline forecast.

previous_baseline_cpi = np.concatenate(
    ([float(cpi.iloc[-1])], baseline_mean[:-1])
)

baseline_monthly_growth_pct = (
    baseline_mean / previous_baseline_cpi - 1
) * 100

baseline["Baseline_Monthly_Growth_pct"] = (
    baseline_monthly_growth_pct
)

print("\nBaseline monthly growth rates:")
print(
    baseline[
        ["Baseline_CPI", "Baseline_Monthly_Growth_pct"]
    ].round(4).to_string()
)


# ============================================================
# 6. CALCULATE SCENARIOS RECURSIVELY
# ============================================================

print("\nCalculating corrected scenario paths...")

# Historical CPI from the corresponding month 12 months earlier.
annual_comparison_dates = (
    forecast_dates - pd.DateOffset(months=12)
)

annual_comparison_cpi = cpi.reindex(
    annual_comparison_dates
).to_numpy(dtype=float)

if np.isnan(annual_comparison_cpi).any():
    raise ValueError(
        "Missing historical CPI values for annual inflation comparisons."
    )

scenario_records = []

for scenario_name, adjustment_pp in SCENARIOS.items():

    previous_scenario_cpi = float(cpi.iloc[-1])

    for i, date in enumerate(forecast_dates):

        adjusted_monthly_growth_pct = (
            baseline_monthly_growth_pct[i] + adjustment_pp
        )

        if adjusted_monthly_growth_pct <= -100:
            raise ValueError(
                "Scenario implies an invalid monthly CPI growth rate."
            )

        scenario_cpi = previous_scenario_cpi * (
            1 + adjusted_monthly_growth_pct / 100
        )

        # Ratio of scenario CPI to baseline CPI at this horizon.
        # This ratio is used only to illustrate shifted baseline bands.
        scenario_factor = scenario_cpi / baseline_mean[i]

        lower80 = baseline["Lower_80"].iloc[i] * scenario_factor
        upper80 = baseline["Upper_80"].iloc[i] * scenario_factor
        lower95 = baseline["Lower_95"].iloc[i] * scenario_factor
        upper95 = baseline["Upper_95"].iloc[i] * scenario_factor

        annual_inflation = (
            scenario_cpi / annual_comparison_cpi[i] - 1
        ) * 100

        scenario_records.append({
            "Date": date,
            "Scenario": scenario_name,
            "Monthly_Growth_Adjustment_pp": adjustment_pp,
            "Baseline_Monthly_Growth_pct":
                baseline_monthly_growth_pct[i],
            "Adjusted_Monthly_Growth_pct":
                adjusted_monthly_growth_pct,
            "CPI_Forecast": scenario_cpi,
            "Lower_80_Illustrative": lower80,
            "Upper_80_Illustrative": upper80,
            "Lower_95_Illustrative": lower95,
            "Upper_95_Illustrative": upper95,
            "Annual_Inflation_pct": annual_inflation,
        })

        previous_scenario_cpi = scenario_cpi

scenario_df = pd.DataFrame(scenario_records)


# ============================================================
# 7. ANNUAL INFLATION FOR BASELINE
# ============================================================

baseline["Annual_Inflation_pct"] = (
    baseline["Baseline_CPI"].to_numpy()
    / annual_comparison_cpi - 1
) * 100

baseline["Annual_Inflation_Lower_95_pct"] = (
    baseline["Lower_95"].to_numpy()
    / annual_comparison_cpi - 1
) * 100

baseline["Annual_Inflation_Upper_95_pct"] = (
    baseline["Upper_95"].to_numpy()
    / annual_comparison_cpi - 1
) * 100


# ============================================================
# 8. SCENARIO SUMMARY
# ============================================================

summary_records = []

baseline_final = float(baseline["Baseline_CPI"].iloc[-1])

for scenario_name, group in scenario_df.groupby("Scenario"):

    group = group.sort_values("Date")
    final = group.iloc[-1]

    summary_records.append({
        "Scenario": scenario_name,
        "Monthly_Growth_Adjustment_pp":
            float(final["Monthly_Growth_Adjustment_pp"]),
        "November_2027_CPI": float(final["CPI_Forecast"]),
        "November_2027_Annual_Inflation_pct":
            float(final["Annual_Inflation_pct"]),
        "Difference_from_Baseline_CPI":
            float(final["CPI_Forecast"] - baseline_final),
        "Difference_from_Baseline_CPI_pct":
            (
                float(final["CPI_Forecast"] / baseline_final) - 1
            ) * 100,
    })

scenario_summary = pd.DataFrame(summary_records).sort_values(
    "Monthly_Growth_Adjustment_pp"
)


# ============================================================
# 9. SENSITIVITY TABLE
# ============================================================

sensitivity_records = []

for adjustment in [-0.25, -0.10, -0.05, 0.00, 0.05, 0.10, 0.25]:

    previous = float(cpi.iloc[-1])

    for growth in baseline_monthly_growth_pct:
        adjusted_growth = growth + adjustment
        previous = previous * (1 + adjusted_growth / 100)

    final_cpi = previous

    final_inflation = (
        final_cpi / annual_comparison_cpi[-1] - 1
    ) * 100

    sensitivity_records.append({
        "Monthly_Growth_Adjustment_pp": adjustment,
        "Final_CPI_November_2027": final_cpi,
        "Final_Annual_Inflation_pct": final_inflation,
        "Difference_from_Baseline_CPI":
            final_cpi - baseline_final,
    })

sensitivity_df = pd.DataFrame(sensitivity_records)


# ============================================================
# 10. UNCERTAINTY TABLE
# ============================================================

uncertainty = baseline.reset_index().copy()

uncertainty["80_Interval_Width"] = (
    uncertainty["Upper_80"] - uncertainty["Lower_80"]
)

uncertainty["95_Interval_Width"] = (
    uncertainty["Upper_95"] - uncertainty["Lower_95"]
)

uncertainty["Forecast_Horizon_Month"] = np.arange(1, HORIZON + 1)


# ============================================================
# 11. SAVE TABLES
# ============================================================

print("\nSaving corrected Phase 7J tables...")

baseline.reset_index().to_csv(
    TABLE_DIR / "phase7j_corrected_baseline_forecast.csv",
    index=False
)

scenario_df.to_csv(
    TABLE_DIR / "phase7j_corrected_scenario_forecasts.csv",
    index=False
)

scenario_summary.to_csv(
    TABLE_DIR / "phase7j_corrected_scenario_summary.csv",
    index=False
)

sensitivity_df.to_csv(
    TABLE_DIR / "phase7j_corrected_sensitivity_analysis.csv",
    index=False
)

uncertainty.to_csv(
    TABLE_DIR / "phase7j_corrected_forecast_uncertainty.csv",
    index=False
)

pd.DataFrame(captured_warnings).to_csv(
    TABLE_DIR / "phase7j_corrected_model_warnings.csv",
    index=False
)


# ============================================================
# 12. CHART 1: BASELINE FORECAST
# ============================================================

plt.figure(figsize=(13, 6))

plt.plot(
    cpi.index, cpi.values,
    label="Historical CPI", linewidth=2
)

plt.plot(
    baseline.index, baseline["Baseline_CPI"],
    label="Baseline SARIMA forecast",
    linestyle="--", linewidth=2
)

plt.fill_between(
    baseline.index,
    baseline["Lower_95"],
    baseline["Upper_95"],
    alpha=0.18,
    label="95% prediction interval",
)

plt.axvline(
    cpi.index[-1], linestyle=":", color="black",
    label="Forecast origin"
)

plt.title("Kenya CPI: Baseline Forecast and 95% Interval")
plt.xlabel("Date")
plt.ylabel("CPI")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "56_phase7j_corrected_baseline.png",
    dpi=300
)
plt.close()


# ============================================================
# 13. CHART 2: SCENARIO CPI PATHS
# ============================================================

plt.figure(figsize=(13, 6))

for name in SCENARIOS:
    subset = scenario_df[scenario_df["Scenario"] == name]

    plt.plot(
        subset["Date"],
        subset["CPI_Forecast"],
        linewidth=2,
        label=name,
    )

plt.title("Corrected CPI Scenario Paths")
plt.xlabel("Date")
plt.ylabel("CPI")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "57_phase7j_corrected_scenarios.png",
    dpi=300
)
plt.close()


# ============================================================
# 14. CHART 3: ANNUAL INFLATION SCENARIOS
# ============================================================

plt.figure(figsize=(13, 6))

for name in SCENARIOS:
    subset = scenario_df[scenario_df["Scenario"] == name]

    plt.plot(
        subset["Date"],
        subset["Annual_Inflation_pct"],
        linewidth=2,
        label=name,
    )

plt.title("Corrected Annual Inflation Scenario Paths")
plt.xlabel("Date")
plt.ylabel("Annual inflation (%)")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "58_phase7j_corrected_inflation_scenarios.png",
    dpi=300
)
plt.close()


# ============================================================
# 15. CHART 4: UNCERTAINTY
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    uncertainty["Date"],
    uncertainty["80_Interval_Width"],
    marker="o",
    label="80% interval width",
)

plt.plot(
    uncertainty["Date"],
    uncertainty["95_Interval_Width"],
    marker="o",
    label="95% interval width",
)

plt.title("Baseline Forecast Uncertainty")
plt.xlabel("Date")
plt.ylabel("CPI interval width")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "59_phase7j_corrected_uncertainty.png",
    dpi=300
)
plt.close()


# ============================================================
# 16. CHART 5: SENSITIVITY
# ============================================================

plt.figure(figsize=(11, 6))

plt.plot(
    sensitivity_df["Monthly_Growth_Adjustment_pp"],
    sensitivity_df["Final_CPI_November_2027"],
    marker="o",
    linewidth=2,
)

plt.axvline(0, linestyle=":", color="black")

plt.title("November 2027 CPI Sensitivity")
plt.xlabel("Monthly growth adjustment (percentage points)")
plt.ylabel("November 2027 CPI")
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "60_phase7j_corrected_sensitivity.png",
    dpi=300
)
plt.close()


# ============================================================
# 17. GENERATE REPORT
# ============================================================

lines = []

lines.extend([
    "=" * 75,
    "KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM",
    "PHASE 7J - CORRECTED FORECAST SCENARIO ANALYSIS",
    "=" * 75,
    "",
    "1. DATA AND MODEL",
    "-" * 75,
    f"Observations: {len(cpi)}",
    f"Historical start: {cpi.index.min():%B %Y}",
    f"Historical end: {cpi.index.max():%B %Y}",
    f"Latest CPI: {cpi.iloc[-1]:.4f}",
    f"Model order: {MODEL_ORDER}",
    f"Seasonal order: {SEASONAL_ORDER}",
    "Training strategy: Expanding window",
    f"Model converged: {converged}",
    "",
    "2. SCENARIO METHOD",
    "-" * 75,
    "Each scenario adds a fixed percentage-point adjustment to",
    "the baseline monthly CPI growth rate.",
    "Scenario CPI is calculated recursively from the previous",
    "scenario month's CPI.",
    "",
    "Formula:",
    "Scenario CPI(t) = Scenario CPI(t-1) *",
    "[1 + (Baseline monthly growth(t) + adjustment)/100]",
    "",
    "3. BASELINE FORECAST",
    "-" * 75,
])

for date, row in baseline.iterrows():
    lines.append(
        f"{date:%B %Y}: CPI={row['Baseline_CPI']:.4f}; "
        f"monthly growth={row['Baseline_Monthly_Growth_pct']:.4f}%; "
        f"annual inflation={row['Annual_Inflation_pct']:.3f}%; "
        f"95% CPI interval=[{row['Lower_95']:.4f}, "
        f"{row['Upper_95']:.4f}]"
    )

lines.extend([
    "",
    "4. SCENARIO ASSUMPTIONS AND RESULTS",
    "-" * 75,
])

for _, row in scenario_summary.iterrows():
    lines.append(
        f"{row['Scenario']}: adjustment="
        f"{row['Monthly_Growth_Adjustment_pp']:+.2f} pp; "
        f"November 2027 CPI={row['November_2027_CPI']:.4f}; "
        f"annual inflation="
        f"{row['November_2027_Annual_Inflation_pct']:.3f}%; "
        f"CPI difference from baseline="
        f"{row['Difference_from_Baseline_CPI']:+.4f}"
    )

lines.extend([
    "",
    "5. FORECAST UNCERTAINTY",
    "-" * 75,
    f"December 2026 95% interval width: "
    f"{uncertainty['95_Interval_Width'].iloc[0]:.4f}",
    f"November 2027 95% interval width: "
    f"{uncertainty['95_Interval_Width'].iloc[-1]:.4f}",
    "",
    "6. METHODOLOGICAL LIMITATIONS",
    "-" * 75,
    "- Scenarios are hypothetical sensitivity assumptions.",
    "- They are not independent economic forecasts.",
    "- They do not identify the causes of inflation.",
    "- The same historical CPI comparison values are used",
    "  to calculate annual inflation for each scenario.",
    "- Scenario interval bands are baseline intervals rescaled",
    "  by the scenario-to-baseline CPI ratio.",
    "- These are illustrative bands, not independently calibrated",
    "  scenario-specific prediction intervals.",
    "- The scenarios do not separately model food, fuel, housing",
    "  or transport components.",
    "- Results depend on the selected SARIMA specification and",
    "  the historical data available through November 2026.",
    "",
    "7. CONCLUSION",
    "-" * 75,
    "The corrected analysis applies fixed percentage-point changes",
    "to baseline monthly CPI growth and compounds the resulting",
    "rates recursively to produce alternative CPI paths.",
    "The baseline SARIMA forecast remains the statistical reference.",
    "",
    AUTHOR,
    "=" * 75,
])

report_path = REPORT_DIR / "phase7j_corrected_scenario_report.txt"

report_path.write_text(
    "\n".join(lines),
    encoding="utf-8"
)


# ============================================================
# 18. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("CORRECTED PHASE 7J COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"Model converged: {converged}")
print(f"Forecast observations: {HORIZON}")

print("\nCORRECTED SCENARIO SUMMARY")
print(
    scenario_summary.to_string(index=False)
)

print("\nREPORT:")
print(report_path)

print("\nTABLES:")
print(TABLE_DIR)

print("\nFIGURES:")
print(FIGURE_DIR)

print("\n" + AUTHOR)
