
"""
KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM
PHASE 7B: HISTORICAL TREND AND STATIONARITY ANALYSIS

Author: By Sir Silvester Ochieng
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.seasonal import seasonal_decompose

warnings.filterwarnings("ignore")

# =========================================================
# 1. PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "data" / "processed" / "cleaned"
    / "historical_overall_cpi_cleaned.csv"
)

REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
TABLE_DIR = REPORT_DIR / "tables"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = REPORT_DIR / "historical_trend_stationarity_report.txt"

print("=" * 70)
print("KENYA INFLATION INTELLIGENCE SYSTEM")
print("PHASE 7B: HISTORICAL TREND AND STATIONARITY ANALYSIS")
print("=" * 70)

# =========================================================
# 2. LOAD HISTORICAL DATA
# =========================================================

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Historical cleaned dataset not found: {DATA_FILE}"
    )

df = pd.read_csv(DATA_FILE, parse_dates=["date"])
df = df.sort_values("date").set_index("date")

if not df.index.is_unique:
    raise ValueError("Duplicate dates detected.")

if df["overall_cpi"].isna().any():
    raise ValueError("Missing CPI index values detected.")

if not df.index.to_series().diff().dropna().eq(
    pd.Timedelta(days=1)
).all():
    # Monthly dates do not have equal day gaps, so validate
    # monthly periods separately below.
    periods = df.index.to_period("M")
    expected = pd.period_range(
        periods.min(), periods.max(), freq="M"
    )
    if not periods.equals(expected):
        raise ValueError("Monthly date sequence is incomplete.")

cpi = df["overall_cpi"].astype(float)

annual_inflation = (
    df["annual_inflation_yoy_pct"].astype(float).dropna()
)

monthly_inflation = (
    df["monthly_change_pct"].astype(float).dropna()
)

print("\n[1] DATASET INFORMATION")
print(f"Observations: {len(df)}")
print(f"Start date: {df.index.min().date()}")
print(f"End date: {df.index.max().date()}")
print(f"Annual inflation observations: {len(annual_inflation)}")

# =========================================================
# 3. HISTORICAL SUMMARY
# =========================================================

print("\n[2] HISTORICAL SUMMARY")

summary = pd.DataFrame({
    "CPI Index": cpi.describe(),
    "Annual Inflation (%)": annual_inflation.describe(),
    "Monthly Inflation (%)": monthly_inflation.describe()
})

print(summary.round(3).to_string())

summary.to_csv(
    TABLE_DIR / "phase7b_historical_summary.csv"
)

# =========================================================
# 4. AUGMENTED DICKEY-FULLER TEST
# =========================================================

print("\n[3] AUGMENTED DICKEY-FULLER STATIONARITY TEST")

def run_adf(series, name):
    series = series.dropna()

    result = adfuller(
        series,
        autolag="AIC"
    )

    statistic = result[0]
    p_value = result[1]
    lags = result[2]
    observations = result[3]
    critical_values = result[4]

    if p_value < 0.05:
        conclusion = "Reject unit-root null: evidence of stationarity."
    else:
        conclusion = "Fail to reject unit-root null: non-stationarity remains plausible."

    return {
        "Series": name,
        "ADF Statistic": statistic,
        "P-value": p_value,
        "Lags Used": lags,
        "Observations": observations,
        "Critical Value 1%": critical_values["1%"],
        "Critical Value 5%": critical_values["5%"],
        "Critical Value 10%": critical_values["10%"],
        "Conclusion": conclusion
    }

adf_results = []

adf_results.append(
    run_adf(cpi, "CPI Index Level")
)

adf_results.append(
    run_adf(cpi.diff(), "First Difference of CPI")
)

adf_results.append(
    run_adf(annual_inflation, "Annual Inflation")
)

adf_results.append(
    run_adf(monthly_inflation, "Monthly Inflation")
)

adf_table = pd.DataFrame(adf_results)

print(adf_table.to_string(index=False))

adf_table.to_csv(
    TABLE_DIR / "phase7b_adf_stationarity_results.csv",
    index=False
)

# =========================================================
# 5. KPSS STATIONARITY TEST
# =========================================================

print("\n[4] KPSS STATIONARITY TEST")

def run_kpss(series, name):
    series = series.dropna()

    statistic, p_value, lags, critical_values = kpss(
        series,
        regression="c",
        nlags="auto"
    )

    if p_value < 0.05:
        conclusion = "Reject stationarity null: evidence of non-stationarity."
    else:
        conclusion = "Fail to reject stationarity null."

    return {
        "Series": name,
        "KPSS Statistic": statistic,
        "P-value": p_value,
        "Lags Used": lags,
        "Critical Value 5%": critical_values["5%"],
        "Conclusion": conclusion
    }

kpss_results = []

for series, name in [
    (cpi, "CPI Index Level"),
    (cpi.diff(), "First Difference of CPI"),
    (annual_inflation, "Annual Inflation"),
    (monthly_inflation, "Monthly Inflation")
]:
    try:
        kpss_results.append(run_kpss(series, name))
    except Exception as error:
        print(f"KPSS could not be calculated for {name}: {error}")

kpss_table = pd.DataFrame(kpss_results)

print(kpss_table.to_string(index=False))

kpss_table.to_csv(
    TABLE_DIR / "phase7b_kpss_stationarity_results.csv",
    index=False
)

# =========================================================
# 6. HISTORICAL CPI TREND CHART
# =========================================================

print("\n[5] GENERATING HISTORICAL CHARTS")

plt.figure(figsize=(13, 6))

plt.plot(
    cpi.index,
    cpi,
    linewidth=2,
    label="Overall CPI"
)

plt.title("Kenya Overall Consumer Price Index (2019–2026)")
plt.xlabel("Year")
plt.ylabel("CPI Index")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "13_historical_cpi_trend.png",
    dpi=300
)
plt.close()

# =========================================================
# 7. ANNUAL INFLATION TREND
# =========================================================

plt.figure(figsize=(13, 6))

plt.plot(
    annual_inflation.index,
    annual_inflation,
    marker="o",
    linewidth=2
)

plt.title("Kenya Annual CPI Inflation (2019–2026)")
plt.xlabel("Year")
plt.ylabel("Annual Inflation (%)")
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "14_historical_annual_inflation.png",
    dpi=300
)
plt.close()

# =========================================================
# 8. MONTHLY INFLATION TREND
# =========================================================

plt.figure(figsize=(13, 6))

plt.plot(
    monthly_inflation.index,
    monthly_inflation,
    linewidth=1.5
)

plt.axhline(
    monthly_inflation.mean(),
    linestyle="--",
    label=f"Mean: {monthly_inflation.mean():.3f}%"
)

plt.title("Kenya Monthly CPI Change (2019–2026)")
plt.xlabel("Year")
plt.ylabel("Monthly CPI Change (%)")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "15_historical_monthly_inflation.png",
    dpi=300
)
plt.close()

# =========================================================
# 9. SEASONAL DECOMPOSITION
# =========================================================

print("\n[6] SEASONAL DECOMPOSITION")

# CPI index level is decomposed descriptively.
# Monthly frequency with a 12-month seasonal period.

decomposition = seasonal_decompose(
    cpi,
    model="additive",
    period=12,
    extrapolate_trend="freq"
)

fig = decomposition.plot()
fig.set_size_inches(13, 9)
fig.suptitle(
    "Seasonal Decomposition of Kenya CPI Index",
    y=1.02
)
fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "16_cpi_seasonal_decomposition.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

decomposition_table = pd.DataFrame({
    "Observed": decomposition.observed,
    "Trend": decomposition.trend,
    "Seasonal": decomposition.seasonal,
    "Residual": decomposition.resid
})

decomposition_table.to_csv(
    TABLE_DIR / "phase7b_cpi_decomposition.csv"
)

# =========================================================
# 10. FIRST DIFFERENCE VISUALISATION
# =========================================================

first_difference = cpi.diff().dropna()

plt.figure(figsize=(13, 6))

plt.plot(
    first_difference.index,
    first_difference,
    label="First difference of CPI"
)

plt.axhline(
    first_difference.mean(),
    linestyle="--",
    label=f"Mean change: {first_difference.mean():.3f}"
)

plt.title("First Difference of Kenya CPI Index")
plt.xlabel("Year")
plt.ylabel("Change in CPI Index Points")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "17_cpi_first_difference.png",
    dpi=300
)

plt.close()

# =========================================================
# 11. SAVE RESEARCH INTERPRETATION
# =========================================================

print("\n[7] GENERATING REPORT")

with open(REPORT_FILE, "w", encoding="utf-8") as report:

    report.write(
        "KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM\n"
    )
    report.write(
        "PHASE 7B: HISTORICAL TREND AND STATIONARITY ANALYSIS\n"
    )
    report.write("=" * 70 + "\n\n")

    report.write("DATA COVERAGE\n")
    report.write(f"Observations: {len(df)}\n")
    report.write(f"Start: {df.index.min().date()}\n")
    report.write(f"End: {df.index.max().date()}\n\n")

    report.write("DESCRIPTIVE STATISTICS\n")
    report.write(summary.round(4).to_string())

    report.write("\n\nAUGMENTED DICKEY-FULLER RESULTS\n")
    report.write(adf_table.to_string(index=False))

    report.write("\n\nKPSS RESULTS\n")
    report.write(kpss_table.to_string(index=False))

    report.write(
        "\n\nINTERPRETATION GUIDANCE\n"
        "The ADF test has a unit-root null hypothesis. "
        "A p-value below 0.05 provides evidence against a unit root.\n"
        "The KPSS test has a stationarity null hypothesis. "
        "A p-value below 0.05 provides evidence against stationarity.\n\n"
        "Comparing both tests gives a more balanced assessment.\n"
        "Seasonal decomposition is descriptive and does not by itself "
        "prove that a seasonal pattern is statistically significant.\n\n"
        "The annual inflation series is calculated from CPI values "
        "12 months apart. It is not an independent source of data.\n\n"
        "The CPI index level, monthly CPI change and annual inflation "
        "measure different things and must not be treated as interchangeable.\n\n"
        "Stationarity results depend on test specification and sample size. "
        "They should be interpreted alongside plots and economic context.\n\n"
        "A forecasting model must be evaluated using chronological "
        "training and testing periods, not only in-sample fit.\n"
    )

    report.write("\nBy Sir Silvester Ochieng\n")

# =========================================================
# 12. COMPLETION
# =========================================================

print("\n" + "=" * 70)
print("PHASE 7B COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nGenerated charts:")
print("13_historical_cpi_trend.png")
print("14_historical_annual_inflation.png")
print("15_historical_monthly_inflation.png")
print("16_cpi_seasonal_decomposition.png")
print("17_cpi_first_difference.png")

print("\nStatistical tables saved in:")
print(TABLE_DIR)

print("\nReport saved in:")
print(REPORT_FILE)

print("\nBy Sir Silvester Ochieng")
