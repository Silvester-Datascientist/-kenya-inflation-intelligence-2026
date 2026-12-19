
"""
PHASE 7M: INTEGRATED ANALYTICAL DATASET DEVELOPMENT

Project:
KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM

Author: By Sir Silvester Ochieng
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
CLEANED_DIR = PROCESSED_DIR / "cleaned"
INTEGRATED_DIR = PROCESSED_DIR / "integrated"

TABLES_DIR = PROJECT_DIR / "reports" / "tables"
FIGURES_DIR = PROJECT_DIR / "reports" / "figures"
REPORTS_DIR = PROJECT_DIR / "reports"

for folder in [
    INTEGRATED_DIR,
    TABLES_DIR,
    FIGURES_DIR,
    REPORTS_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

AUTHOR = "By Sir Silvester Ochieng"

SEARCH_DIRS = [
    CLEANED_DIR,
    PROCESSED_DIR,
    RAW_DIR
]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def locate_file(filename, directories):
    for directory in directories:
        path = directory / filename

        if path.exists():
            return path

    raise FileNotFoundError(
        f"Required file not found: {filename}"
    )


def locate_optional_file(filename, directories):
    for directory in directories:
        path = directory / filename

        if path.exists():
            return path

    return None


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def save_chart(filename):
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


# ============================================================
# 3. START
# ============================================================

print("\n" + "=" * 78)
print("PHASE 7M: INTEGRATED ANALYTICAL DATASET DEVELOPMENT")
print("=" * 78)


# ============================================================
# 4. HISTORICAL CPI DATA
# ============================================================

historical_file = locate_file(
    "historical_overall_cpi_cleaned.csv",
    SEARCH_DIRS
)

historical = pd.read_csv(historical_file)

required_historical = {
    "date",
    "overall_cpi"
}

missing = required_historical - set(historical.columns)

if missing:
    raise ValueError(
        f"Historical dataset missing columns: {missing}"
    )

historical["date"] = pd.to_datetime(
    historical["date"],
    errors="coerce"
)

historical["overall_cpi"] = numeric(
    historical["overall_cpi"]
)

historical = historical.dropna(
    subset=["date", "overall_cpi"]
).copy()

historical["date"] = (
    historical["date"].dt.to_period("M").dt.to_timestamp()
)

historical = historical.sort_values("date")

if historical["date"].duplicated().any():
    raise ValueError("Duplicate historical CPI dates detected.")

historical = historical.set_index("date").asfreq("MS")

if historical["overall_cpi"].isna().any():
    raise ValueError("Missing historical monthly CPI observations.")

historical["monthly_cpi_change"] = (
    historical["overall_cpi"].diff()
)

historical["monthly_inflation_pct"] = (
    historical["overall_cpi"].pct_change() * 100
)

historical["annual_inflation_pct"] = (
    historical["overall_cpi"].pct_change(12) * 100
)

historical["year"] = historical.index.year
historical["month"] = historical.index.month
historical["quarter"] = historical.index.quarter

historical["period"] = historical.index.strftime("%Y-%m")

historical = historical.reset_index()

historical["source_period"] = "Historical observed data"

print("\nHISTORICAL CPI")
print("-" * 78)
print(f"Observations: {len(historical)}")
print(f"Start: {historical['date'].min():%B %Y}")
print(f"End: {historical['date'].max():%B %Y}")
print(f"Latest CPI: {historical['overall_cpi'].iloc[-1]:.3f}")


# ============================================================
# 5. CORE AND NON-CORE DATA
# ============================================================

core_file = locate_file(
    "core_noncore_cleaned.csv",
    SEARCH_DIRS
)

core = pd.read_csv(core_file)

required_core = {
    "date",
    "core_inflation_yoy_pct",
    "non_core_inflation_yoy_pct"
}

missing = required_core - set(core.columns)

if missing:
    raise ValueError(
        f"Core/non-core dataset missing columns: {missing}"
    )

core["date"] = pd.to_datetime(
    core["date"],
    errors="coerce"
)

core["core_inflation_yoy_pct"] = numeric(
    core["core_inflation_yoy_pct"]
)

core["non_core_inflation_yoy_pct"] = numeric(
    core["non_core_inflation_yoy_pct"]
)

core = core.dropna(subset=["date"]).copy()

core["date"] = (
    core["date"].dt.to_period("M").dt.to_timestamp()
)

if core["date"].duplicated().any():
    raise ValueError("Duplicate core/non-core dates detected.")

core = core[
    [
        "date",
        "core_inflation_yoy_pct",
        "non_core_inflation_yoy_pct"
    ]
]

historical = historical.merge(
    core,
    on="date",
    how="left",
    validate="one_to_one"
)

historical["core_noncore_gap_pp"] = (
    historical["non_core_inflation_yoy_pct"]
    - historical["core_inflation_yoy_pct"]
)

historical = historical.sort_values("date").reset_index(drop=True)


# ============================================================
# 6. DIVISION DATA
# ============================================================

division_file = locate_file(
    "divisions_cleaned.csv",
    SEARCH_DIRS
)

divisions = pd.read_csv(division_file)

required_divisions = {
    "division",
    "weight_pct",
    "cpi_change_yoy_pct"
}

missing = required_divisions - set(divisions.columns)

if missing:
    raise ValueError(
        f"Division dataset missing columns: {missing}"
    )

divisions["weight_pct"] = numeric(
    divisions["weight_pct"]
)

divisions["cpi_change_yoy_pct"] = numeric(
    divisions["cpi_change_yoy_pct"]
)

divisions["weighted_pressure_proxy_pp"] = (
    divisions["weight_pct"]
    * divisions["cpi_change_yoy_pct"]
    / 100
)

divisions["reference_period"] = "November 2026"

division_output = (
    INTEGRATED_DIR / "kenya_division_inflation_dataset.csv"
)

divisions.to_csv(division_output, index=False)


# ============================================================
# 7. COMMODITY DATA
# ============================================================

commodity_file = locate_file(
    "commodities_cleaned.csv",
    SEARCH_DIRS
)

commodities = pd.read_csv(commodity_file)

required_commodities = {
    "commodity",
    "average_price_nov2025_ksh",
    "average_price_nov2026_ksh",
    "price_change_yoy_pct"
}

missing = required_commodities - set(commodities.columns)

if missing:
    raise ValueError(
        f"Commodity dataset missing columns: {missing}"
    )

for column in [
    "average_price_nov2025_ksh",
    "average_price_nov2026_ksh",
    "price_change_yoy_pct"
]:
    commodities[column] = numeric(commodities[column])

commodity_output = (
    INTEGRATED_DIR / "kenya_commodity_price_dataset.csv"
)

commodities.to_csv(commodity_output, index=False)


# ============================================================
# 8. PHASE 7J FORECAST — CORRECTED COLUMN MAPPING
# ============================================================

forecast_file = locate_file(
    "phase7j_corrected_baseline_forecast.csv",
    [TABLES_DIR, PROCESSED_DIR]
)

forecast_raw = pd.read_csv(forecast_file)

required_forecast = {
    "Date",
    "Baseline_CPI",
    "Lower_80",
    "Upper_80",
    "Lower_95",
    "Upper_95",
    "Baseline_Monthly_Growth_pct",
    "Annual_Inflation_pct",
    "Annual_Inflation_Lower_95_pct",
    "Annual_Inflation_Upper_95_pct"
}

missing = required_forecast - set(forecast_raw.columns)

if missing:
    raise ValueError(
        f"Forecast dataset missing columns: {missing}"
    )

forecast = forecast_raw.rename(
    columns={
        "Date": "date",
        "Baseline_CPI": "forecast_cpi",
        "Lower_80": "cpi_lower_80",
        "Upper_80": "cpi_upper_80",
        "Lower_95": "cpi_lower_95",
        "Upper_95": "cpi_upper_95",
        "Baseline_Monthly_Growth_pct": "forecast_monthly_growth_pct",
        "Annual_Inflation_pct": "forecast_annual_inflation_pct",
        "Annual_Inflation_Lower_95_pct": "inflation_lower_95",
        "Annual_Inflation_Upper_95_pct": "inflation_upper_95"
    }
)

forecast["date"] = pd.to_datetime(
    forecast["date"],
    errors="coerce"
)

forecast_columns = [
    "forecast_cpi",
    "cpi_lower_80",
    "cpi_upper_80",
    "cpi_lower_95",
    "cpi_upper_95",
    "forecast_monthly_growth_pct",
    "forecast_annual_inflation_pct",
    "inflation_lower_95",
    "inflation_upper_95"
]

for column in forecast_columns:
    forecast[column] = numeric(forecast[column])

forecast = forecast.dropna(
    subset=["date", "forecast_cpi"]
).copy()

forecast["date"] = (
    forecast["date"].dt.to_period("M").dt.to_timestamp()
)

forecast = forecast.sort_values("date").reset_index(drop=True)

if forecast["date"].duplicated().any():
    raise ValueError("Duplicate forecast dates detected.")

forecast["year"] = forecast["date"].dt.year
forecast["month"] = forecast["date"].dt.month
forecast["quarter"] = forecast["date"].dt.quarter

forecast["period"] = forecast["date"].dt.strftime("%Y-%m")

forecast["source_period"] = "Model forecast – Phase 7J"

last_historical_date = historical["date"].max()

if (forecast["date"] <= last_historical_date).any():
    raise ValueError(
        "Forecast dates overlap with or precede the historical period."
    )

forecast_output = (
    INTEGRATED_DIR / "kenya_forecast_dataset.csv"
)

forecast.to_csv(forecast_output, index=False)

print("\nFORECAST DATA")
print("-" * 78)
print(f"Forecast observations: {len(forecast)}")
print(f"Forecast starts: {forecast['date'].min():%B %Y}")
print(f"Forecast ends: {forecast['date'].max():%B %Y}")
print(f"Forecast source: {forecast_file.name}")


# ============================================================
# 9. MASTER HISTORICAL DATASET
# ============================================================

master_columns = [
    "date",
    "period",
    "year",
    "month",
    "quarter",
    "overall_cpi",
    "monthly_cpi_change",
    "monthly_inflation_pct",
    "annual_inflation_pct",
    "core_inflation_yoy_pct",
    "non_core_inflation_yoy_pct",
    "core_noncore_gap_pp",
    "source_period"
]

master = historical[
    [c for c in master_columns if c in historical.columns]
].copy()

master_output = (
    INTEGRATED_DIR / "kenya_master_monthly_dataset.csv"
)

master.to_csv(master_output, index=False)


# ============================================================
# 10. COMBINED HISTORICAL AND FORECAST TIMELINE
# ============================================================

observed_timeline = pd.DataFrame({
    "date": historical["date"],
    "period": historical["period"],
    "year": historical["year"],
    "month": historical["month"],
    "quarter": historical["quarter"],
    "cpi": historical["overall_cpi"],
    "monthly_inflation_pct": historical["monthly_inflation_pct"],
    "annual_inflation_pct": historical["annual_inflation_pct"],
    "cpi_lower_80": np.nan,
    "cpi_upper_80": np.nan,
    "cpi_lower_95": np.nan,
    "cpi_upper_95": np.nan,
    "inflation_lower_95": np.nan,
    "inflation_upper_95": np.nan,
    "data_type": "Observed"
})

forecast_timeline = pd.DataFrame({
    "date": forecast["date"],
    "period": forecast["period"],
    "year": forecast["year"],
    "month": forecast["month"],
    "quarter": forecast["quarter"],
    "cpi": forecast["forecast_cpi"],
    "monthly_inflation_pct": forecast["forecast_monthly_growth_pct"],
    "annual_inflation_pct": forecast["forecast_annual_inflation_pct"],
    "cpi_lower_80": forecast["cpi_lower_80"],
    "cpi_upper_80": forecast["cpi_upper_80"],
    "cpi_lower_95": forecast["cpi_lower_95"],
    "cpi_upper_95": forecast["cpi_upper_95"],
    "inflation_lower_95": forecast["inflation_lower_95"],
    "inflation_upper_95": forecast["inflation_upper_95"],
    "data_type": "Forecast"
})

timeline = pd.concat(
    [observed_timeline, forecast_timeline],
    ignore_index=True
).sort_values("date").reset_index(drop=True)

timeline_output = (
    INTEGRATED_DIR / "kenya_observed_and_forecast_timeline.csv"
)

timeline.to_csv(timeline_output, index=False)


# ============================================================
# 11. SUMMARY STATISTICS
# ============================================================

summary_columns = [
    "overall_cpi",
    "monthly_inflation_pct",
    "annual_inflation_pct",
    "core_inflation_yoy_pct",
    "non_core_inflation_yoy_pct",
    "core_noncore_gap_pp"
]

summary = master[summary_columns].describe().T

summary_output = (
    TABLES_DIR / "phase7m_master_dataset_summary.csv"
)

summary.to_csv(summary_output)


# ============================================================
# 12. DATA QUALITY AUDIT
# ============================================================

audit = []


def add_check(name, passed, details):
    audit.append({
        "Check": name,
        "Passed": bool(passed),
        "Details": str(details)
    })


expected_dates = pd.date_range(
    master["date"].min(),
    master["date"].max(),
    freq="MS"
)

add_check(
    "Historical CPI dataset contains observations",
    len(master) > 0,
    f"Rows: {len(master)}"
)

add_check(
    "Historical CPI dates are unique",
    master["date"].is_unique,
    f"Unique dates: {master['date'].nunique()}"
)

add_check(
    "Historical CPI values are positive",
    (master["overall_cpi"] > 0).all(),
    f"Minimum CPI: {master['overall_cpi'].min():.3f}"
)

add_check(
    "Historical dates are continuous monthly observations",
    pd.DatetimeIndex(master["date"]).equals(expected_dates),
    f"Monthly observations: {len(master)}"
)

add_check(
    "Historical CPI has no missing observations",
    master["overall_cpi"].notna().all(),
    f"Missing CPI: {master['overall_cpi'].isna().sum()}"
)

add_check(
    "Division weights approximately total 100%",
    np.isclose(
        divisions["weight_pct"].sum(),
        100,
        atol=0.1
    ),
    f"Weight total: {divisions['weight_pct'].sum():.4f}%"
)

add_check(
    "Commodity dataset contains records",
    len(commodities) > 0,
    f"Commodity records: {len(commodities)}"
)

add_check(
    "Commodity prices are positive",
    (
        (commodities["average_price_nov2025_ksh"] > 0)
        & (commodities["average_price_nov2026_ksh"] > 0)
    ).all(),
    "Checked November 2025 and November 2026 prices."
)

add_check(
    "Core and non-core data integrated",
    master[
        [
            "core_inflation_yoy_pct",
            "non_core_inflation_yoy_pct"
        ]
    ].notna().any().all(),
    "Core and non-core values joined to historical data."
)

add_check(
    "Forecast contains 12 monthly observations",
    len(forecast) == 12,
    f"Forecast observations: {len(forecast)}"
)

add_check(
    "Forecast dates are unique and monthly",
    (
        forecast["date"].is_unique
        and pd.DatetimeIndex(forecast["date"]).equals(
            pd.date_range(
                forecast["date"].min(),
                periods=len(forecast),
                freq="MS"
            )
        )
    ),
    f"Forecast period: {forecast['date'].min()} to {forecast['date'].max()}"
)

add_check(
    "Forecast follows historical data",
    (forecast["date"].min() > master["date"].max()),
    (
        f"Historical ends {master['date'].max():%Y-%m}; "
        f"forecast starts {forecast['date'].min():%Y-%m}"
    )
)

add_check(
    "Forecast confidence intervals are correctly ordered",
    (
        (forecast["cpi_lower_80"] <= forecast["forecast_cpi"]).all()
        and
        (forecast["forecast_cpi"] <= forecast["cpi_upper_80"]).all()
        and
        (forecast["cpi_lower_95"] <= forecast["cpi_lower_80"]).all()
        and
        (forecast["cpi_upper_95"] >= forecast["cpi_upper_80"]).all()
    ),
    "Checked forecast CPI and 80%/95% interval ordering."
)

add_check(
    "Combined timeline contains observed and forecast records",
    (
        (timeline["data_type"] == "Observed").sum() == len(master)
        and
        (timeline["data_type"] == "Forecast").sum() == len(forecast)
    ),
    f"Combined records: {len(timeline)}"
)

audit_df = pd.DataFrame(audit)

audit_output = (
    TABLES_DIR / "phase7m_integrated_data_quality_audit.csv"
)

audit_df.to_csv(audit_output, index=False)


# ============================================================
# 13. CHART 69: HISTORICAL CPI
# ============================================================

plt.figure(figsize=(13, 6))

plt.plot(
    master["date"],
    master["overall_cpi"],
    label="Historical CPI",
    linewidth=2
)

plt.title("Kenya Overall Consumer Price Index, 2019–2026")
plt.xlabel("Month")
plt.ylabel("CPI index")
plt.legend()
plt.grid(alpha=0.25)

save_chart("69_phase7m_integrated_cpi_trend.png")


# ============================================================
# 14. CHART 70: HISTORICAL AND FORECAST CPI
# ============================================================

plt.figure(figsize=(14, 7))

plt.plot(
    master["date"],
    master["overall_cpi"],
    label="Observed CPI",
    linewidth=2
)

plt.plot(
    forecast["date"],
    forecast["forecast_cpi"],
    label="Forecast CPI",
    linewidth=2,
    linestyle="--"
)

plt.fill_between(
    forecast["date"],
    forecast["cpi_lower_95"],
    forecast["cpi_upper_95"],
    alpha=0.15,
    label="95% forecast interval"
)

plt.axvline(
    master["date"].max(),
    linestyle=":",
    linewidth=1.5,
    label="Forecast origin"
)

plt.title("Kenya CPI: Historical Observations and 12-Month Forecast")
plt.xlabel("Month")
plt.ylabel("CPI index")
plt.legend()
plt.grid(alpha=0.25)

save_chart("70_phase7m_observed_forecast_cpi.png")


# ============================================================
# 15. CHART 71: ANNUAL INFLATION
# ============================================================

plt.figure(figsize=(13, 6))

plt.plot(
    master["date"],
    master["annual_inflation_pct"],
    label="Historical annual inflation"
)

plt.title("Kenya Historical Annual Headline Inflation")
plt.xlabel("Month")
plt.ylabel("Annual inflation (%)")
plt.legend()
plt.grid(alpha=0.25)

save_chart("71_phase7m_historical_annual_inflation.png")


# ============================================================
# 16. CHART 72: CORE AND NON-CORE
# ============================================================

plt.figure(figsize=(13, 6))

plt.plot(
    master["date"],
    master["core_inflation_yoy_pct"],
    label="Core inflation"
)

plt.plot(
    master["date"],
    master["non_core_inflation_yoy_pct"],
    label="Non-core inflation"
)

plt.title("Kenya Core and Non-Core Annual Inflation")
plt.xlabel("Month")
plt.ylabel("Annual inflation (%)")
plt.legend()
plt.grid(alpha=0.25)

save_chart("72_phase7m_core_noncore_inflation.png")


# ============================================================
# 17. CHART 73: DIVISION PRESSURE
# ============================================================

division_plot = divisions.sort_values(
    "weighted_pressure_proxy_pp",
    ascending=True
)

plt.figure(figsize=(12, 8))

plt.barh(
    division_plot["division"],
    division_plot["weighted_pressure_proxy_pp"]
)

plt.title("Simplified Weighted Inflation Pressure by Division")
plt.xlabel("Weighted-rate proxy (percentage points)")

save_chart("73_phase7m_division_pressure.png")


# ============================================================
# 18. CHART 74: FORECAST ANNUAL INFLATION
# ============================================================

plt.figure(figsize=(13, 6))

plt.plot(
    forecast["date"],
    forecast["forecast_annual_inflation_pct"],
    marker="o",
    label="Forecast annual inflation"
)

plt.fill_between(
    forecast["date"],
    forecast["inflation_lower_95"],
    forecast["inflation_upper_95"],
    alpha=0.2,
    label="95% inflation interval"
)

plt.title("Kenya Forecast Annual Inflation: December 2026–November 2027")
plt.xlabel("Month")
plt.ylabel("Annual inflation (%)")
plt.legend()
plt.grid(alpha=0.25)

save_chart("74_phase7m_forecast_annual_inflation.png")


# ============================================================
# 19. FINAL REPORT
# ============================================================

latest = master.iloc[-1]
last_forecast = forecast.iloc[-1]

passed = int(audit_df["Passed"].sum())
total = len(audit_df)

report_lines = [
    "=" * 78,
    "PHASE 7M: INTEGRATED ANALYTICAL DATASET REPORT",
    "KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM",
    "=" * 78,
    "",
    AUTHOR,
    "",
    "1. HISTORICAL DATA",
    "-" * 78,
    f"Observations: {len(master)}",
    f"Start: {master['date'].min():%B %Y}",
    f"End: {master['date'].max():%B %Y}",
    f"Latest CPI: {latest['overall_cpi']:.3f}",
    f"Latest annual inflation: {latest['annual_inflation_pct']:.3f}%",
    "",
    "2. CORE AND NON-CORE",
    "-" * 78,
    f"Latest available core inflation: {latest['core_inflation_yoy_pct']:.2f}%",
    f"Latest available non-core inflation: {latest['non_core_inflation_yoy_pct']:.2f}%",
    f"Core/non-core gap: {latest['core_noncore_gap_pp']:.2f} pp",
    "",
    "3. SUPPORTING DATASETS",
    "-" * 78,
    f"Division records: {len(divisions)}",
    f"Commodity records: {len(commodities)}",
    "",
    "4. FORECAST DATA",
    "-" * 78,
    f"Forecast observations: {len(forecast)}",
    f"Forecast starts: {forecast['date'].min():%B %Y}",
    f"Forecast ends: {forecast['date'].max():%B %Y}",
    f"Final forecast CPI: {last_forecast['forecast_cpi']:.3f}",
    f"Final forecast annual inflation: {last_forecast['forecast_annual_inflation_pct']:.3f}%",
    "",
    "5. COMBINED TIMELINE",
    "-" * 78,
    f"Observed records: {len(master)}",
    f"Forecast records: {len(forecast)}",
    f"Total records: {len(timeline)}",
    "",
    "6. DATA QUALITY AUDIT",
    "-" * 78,
    audit_df.to_string(index=False),
    "",
    f"Checks passed: {passed}/{total}",
    "",
    "7. METHODOLOGICAL NOTES",
    "-" * 78,
    "- CPI index levels and inflation rates are different measures.",
    "- Historical values are observations; future values are model forecasts.",
    "- Forecast intervals express model uncertainty.",
    "- Core/non-core observations are only available for their supplied months.",
    "- Division and commodity data refer to November 2026.",
    "- Weighted division pressure is not an official KNBS contribution.",
    "- Forecast results are conditional estimates, not guaranteed outcomes.",
    "",
    "8. OUTPUT FILES",
    "-" * 78,
    str(master_output),
    str(forecast_output),
    str(timeline_output),
    str(division_output),
    str(commodity_output),
    str(summary_output),
    str(audit_output),
    "",
    AUTHOR,
    "=" * 78
]

report_file = (
    REPORTS_DIR / "phase7m_integrated_dataset_report.txt"
)

report_file.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)


# ============================================================
# 20. FINAL OUTPUT
# ============================================================

print("\nDATA QUALITY AUDIT")
print("-" * 78)
print(audit_df.to_string(index=False))

print("\n" + "=" * 78)
print("PHASE 7M COMPLETED SUCCESSFULLY")
print("=" * 78)

print(f"Historical observations: {len(master)}")
print(f"Forecast observations: {len(forecast)}")
print(f"Combined timeline: {len(timeline)}")
print(f"Division records: {len(divisions)}")
print(f"Commodity records: {len(commodities)}")
print(f"Audit checks passed: {passed}/{total}")

print("\nFINAL FORECAST")
print(
    f"November 2027 CPI: "
    f"{last_forecast['forecast_cpi']:.3f}"
)
print(
    f"November 2027 annual inflation: "
    f"{last_forecast['forecast_annual_inflation_pct']:.3f}%"
)

print("\nMASTER DATASET:")
print(master_output)

print("\nFORECAST DATASET:")
print(forecast_output)

print("\nCOMBINED TIMELINE:")
print(timeline_output)

print("\nINTEGRATED DATA FOLDER:")
print(INTEGRATED_DIR)

print("\nREPORT:")
print(report_file)

print("\nBy Sir Silvester Ochieng")
