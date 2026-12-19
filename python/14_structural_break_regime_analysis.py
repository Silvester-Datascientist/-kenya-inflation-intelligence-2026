
"""
PHASE 7H: STRUCTURAL BREAK DETECTION AND INFLATION REGIME ANALYSIS

Project:
KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM

Author: By Sir Silvester Ochieng

Purpose:
1. Detect possible changes in the mean monthly CPI inflation rate.
2. Identify statistically distinct inflation regimes.
3. Apply a CUSUM parameter stability test.
4. Apply the Zivot-Andrews unit-root test with one possible break.
5. Compare ADF and KPSS results.
6. Generate tables, charts and an interpretation report.

Important:
- Structural breaks are statistical evidence, not proof of economic causes.
- The detected breaks depend on the chosen model and minimum regime length.
- This script does not modify the original data.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.api import OLS, add_constant
from statsmodels.tsa.stattools import adfuller, kpss, zivot_andrews
from statsmodels.stats.diagnostic import breaks_cusumolsresid


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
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

REPORT_FILE = REPORT_DIR / "phase7h_structural_break_report.txt"

MIN_REGIME_LENGTH = 12
MAX_BREAKS = 3

plt.style.use("ggplot")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["axes.titlesize"] = 13


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def log(message=""):
    print(message)


def save_table(dataframe, filename):
    path = TABLE_DIR / filename
    dataframe.to_csv(path, index=False)
    log(f"Saved table: {path.name}")


def save_figure(filename):
    path = FIGURE_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    log(f"Saved figure: {path.name}")


def calculate_segment_sse(values):
    """
    Sum of squared deviations from the segment mean.
    """
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return np.inf

    return float(np.sum((values - np.mean(values)) ** 2))


def detect_mean_breaks(series, min_length=12, max_breaks=3):
    """
    Exact dynamic-programming segmentation for changes
    in the mean of a univariate series.

    The number of segments is selected using BIC.

    This is a mean-shift model, not a general Bai-Perron
    regression with changing slopes and variances.
    """

    values = series.to_numpy(dtype=float)
    dates = series.index
    n = len(values)

    # Prefix sums allow rapid SSE calculation.
    cumulative_sum = np.concatenate([[0], np.cumsum(values)])
    cumulative_sq = np.concatenate([[0], np.cumsum(values ** 2)])

    def segment_sse(start, end):
        count = end - start

        if count <= 0:
            return np.inf

        total = cumulative_sum[end] - cumulative_sum[start]
        total_sq = cumulative_sq[end] - cumulative_sq[start]

        return max(0.0, total_sq - (total ** 2 / count))

    max_segments = min(max_breaks + 1, n // min_length)

    if max_segments < 1:
        raise ValueError("Not enough observations for segmentation.")

    # dp[s, end] = minimum SSE using s segments up to end.
    dp = np.full((max_segments + 1, n + 1), np.inf)
    previous = np.full(
        (max_segments + 1, n + 1),
        -1,
        dtype=int
    )

    dp[0, 0] = 0.0

    for segments in range(1, max_segments + 1):

        for end in range(segments * min_length, n + 1):

            earliest_start = (segments - 1) * min_length

            latest_start = end - min_length

            for start in range(earliest_start, latest_start + 1):

                if not np.isfinite(dp[segments - 1, start]):
                    continue

                candidate = (
                    dp[segments - 1, start]
                    + segment_sse(start, end)
                )

                if candidate < dp[segments, end]:
                    dp[segments, end] = candidate
                    previous[segments, end] = start

    results = []

    for segments in range(1, max_segments + 1):

        sse = dp[segments, n]

        if not np.isfinite(sse):
            continue

        # Number of estimated segment means plus break locations.
        parameter_count = segments + (segments - 1)

        # Numerical safeguard for an almost perfect fit.
        sse_for_bic = max(sse, 1e-12)

        bic = (
            n * np.log(sse_for_bic / n)
            + parameter_count * np.log(n)
        )

        results.append({
            "Segments": segments,
            "Breaks": segments - 1,
            "SSE": sse,
            "BIC": bic
        })

    comparison = pd.DataFrame(results)

    if comparison.empty:
        raise ValueError("No valid segmentation solution was found.")

    best_segments = int(
        comparison.loc[comparison["BIC"].idxmin(), "Segments"]
    )

    # Reconstruct the selected segment boundaries.
    boundaries = [n]
    end = n

    for segments in range(best_segments, 0, -1):
        start = previous[segments, end]

        if start < 0:
            raise RuntimeError("Could not reconstruct break positions.")

        boundaries.append(start)
        end = start

    boundaries = sorted(boundaries)

    regimes = []

    for i in range(len(boundaries) - 1):

        start = boundaries[i]
        end = boundaries[i + 1]

        segment = values[start:end]

        regimes.append({
            "Regime": i + 1,
            "Start_Date": dates[start],
            "End_Date": dates[end - 1],
            "Observations": len(segment),
            "Mean_Monthly_Inflation_percent": np.mean(segment),
            "Median_Monthly_Inflation_percent": np.median(segment),
            "Standard_Deviation_percent": (
                np.std(segment, ddof=1)
                if len(segment) > 1 else np.nan
            ),
            "Minimum_percent": np.min(segment),
            "Maximum_percent": np.max(segment),
            "SSE": segment_sse(start, end)
        })

    regime_table = pd.DataFrame(regimes)

    break_rows = []

    for i in range(1, len(boundaries) - 1):

        break_position = boundaries[i]

        break_rows.append({
            "Break_Number": i,
            "Break_Date": dates[break_position],
            "Previous_Observation_Date": dates[break_position - 1],
            "Previous_Regime_Mean_percent": (
                regime_table.iloc[i - 1][
                    "Mean_Monthly_Inflation_percent"
                ]
            ),
            "New_Regime_Mean_percent": (
                regime_table.iloc[i][
                    "Mean_Monthly_Inflation_percent"
                ]
            )
        })

    break_table = pd.DataFrame(break_rows)

    return comparison, regime_table, break_table, boundaries



# ============================================================
# 3. LOAD AND PREPARE HISTORICAL DATA
# ============================================================

log("=" * 70)
log("PHASE 7H: STRUCTURAL BREAK DETECTION")
log("=" * 70)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Historical CPI file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

# Actual column names in the Phase 7A cleaned dataset.
required_columns = ["date", "overall_cpi"]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Standardise the column names for the rest of Phase 7H.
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

df.index.name = "Date"

# Ensure monthly frequency.
df = df.asfreq("MS")

if df["overall_cpi"].isna().any():
    raise ValueError(
        "Missing CPI observations detected. "
        "Resolve missing months before analysis."
    )

if len(df) < 48:
    raise ValueError(
        "At least 48 monthly observations are required."
    )

# Rename to the standard internal name used by this script.
df = df.rename(
    columns={"overall_cpi": "CPI_Index"}
)

# Calculate inflation from the CPI index.
df["Monthly_Inflation_percent"] = (
    df["CPI_Index"].pct_change() * 100
)

df["Annual_Inflation_percent"] = (
    df["CPI_Index"].pct_change(12) * 100
)

monthly = df["Monthly_Inflation_percent"].dropna()
annual = df["Annual_Inflation_percent"].dropna()

log(f"Observations: {len(df)}")
log(f"Start: {df.index.min():%B %Y}")
log(f"End: {df.index.max():%B %Y}")
log(f"Monthly inflation observations: {len(monthly)}")
log(f"Annual inflation observations: {len(annual)}")

# ============================================================
# 4. STRUCTURAL BREAK DETECTION
# ============================================================

log("\nSTEP 1: STRUCTURAL BREAK DETECTION")
log("-" * 70)

bic_table, regime_table, break_table, boundaries = (
    detect_mean_breaks(
        monthly,
        min_length=MIN_REGIME_LENGTH,
        max_breaks=MAX_BREAKS
    )
)

save_table(
    bic_table,
    "phase7h_segmentation_bic_comparison.csv"
)

save_table(
    regime_table,
    "phase7h_inflation_regimes.csv"
)

save_table(
    break_table,
    "phase7h_detected_break_dates.csv"
)

log("\nBIC comparison:")
log(bic_table.to_string(index=False))

log("\nSelected inflation regimes:")
log(regime_table.to_string(index=False))

if break_table.empty:
    log("\nNo break was selected by the BIC procedure.")
else:
    log("\nDetected break dates:")
    log(break_table.to_string(index=False))


# ============================================================
# 5. CUSUM PARAMETER STABILITY TEST
# ============================================================

log("\nSTEP 2: CUSUM PARAMETER STABILITY TEST")
log("-" * 70)

time_index = np.arange(len(monthly))

X = pd.DataFrame({
    "Time": time_index
}, index=monthly.index)

X = add_constant(X)

trend_model = OLS(monthly, X).fit()

cusum_stat, cusum_pvalue, cusum_critical = (
    breaks_cusumolsresid(
        trend_model.resid,
        ddof=int(trend_model.df_model) + 1
    )
)

cusum_result = pd.DataFrame([{
    "Test": "CUSUM of OLS residuals",
    "CUSUM_Statistic": cusum_stat,
    "P_Value": cusum_pvalue,
    "Critical_1_percent": cusum_critical[0],
    "Critical_5_percent": cusum_critical[1],
    "Critical_10_percent": cusum_critical[2],
    "Decision_5_percent": (
        "Evidence of parameter instability"
        if cusum_pvalue < 0.05
        else "No significant instability detected"
    )
}])

save_table(
    cusum_result,
    "phase7h_cusum_stability_test.csv"
)

log(cusum_result.to_string(index=False))


# ============================================================
# 6. ZIVOT-ANDREWS UNIT-ROOT TEST
# ============================================================

log("\nSTEP 3: ZIVOT-ANDREWS UNIT-ROOT TEST")
log("-" * 70)

with warnings.catch_warnings(record=True) as za_warnings:
    warnings.simplefilter("always")

    za_result = zivot_andrews(
        df["CPI_Index"],
        regression="ct",
        autolag="AIC"
    )

za_statistic = za_result[0]
za_pvalue = za_result[1]
za_critical = za_result[2]
za_lags = za_result[3]
za_break_index = za_result[4]

za_break_date = df.index[int(za_break_index)]

za_table = pd.DataFrame([{
    "Test": "Zivot-Andrews",
    "Series": "CPI Index",
    "Regression": "Constant and trend with one break",
    "Test_Statistic": za_statistic,
    "P_Value": za_pvalue,
    "Selected_Lags": za_lags,
    "Estimated_Break_Date": za_break_date,
    "Critical_1_percent": za_critical["1%"],
    "Critical_5_percent": za_critical["5%"],
    "Critical_10_percent": za_critical["10%"],
    "Decision_5_percent": (
        "Reject unit root with one-break alternative"
        if za_pvalue < 0.05
        else "Fail to reject unit root"
    )
}])

save_table(
    za_table,
    "phase7h_zivot_andrews_test.csv"
)

log(za_table.to_string(index=False))


# ============================================================
# 7. ADF AND KPSS COMPARISON
# ============================================================

log("\nSTEP 4: ADF AND KPSS COMPARISON")
log("-" * 70)

test_series = {
    "CPI Level": df["CPI_Index"],
    "Monthly Inflation": monthly,
    "Annual Inflation": annual
}

unit_root_rows = []

for series_name, series in test_series.items():

    series = series.dropna()

    adf_result = adfuller(
        series,
        autolag="AIC"
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        kpss_result = kpss(
            series,
            regression="c",
            nlags="auto"
        )

    unit_root_rows.append({
        "Series": series_name,
        "ADF_Statistic": adf_result[0],
        "ADF_P_Value": adf_result[1],
        "ADF_Lags": adf_result[2],
        "KPSS_Statistic": kpss_result[0],
        "KPSS_P_Value": kpss_result[1],
        "KPSS_Lags": kpss_result[2],
        "ADF_Reject_Unit_Root_5pct": adf_result[1] < 0.05,
        "KPSS_Reject_Stationarity_5pct": kpss_result[1] < 0.05
    })

unit_root_table = pd.DataFrame(unit_root_rows)

save_table(
    unit_root_table,
    "phase7h_adf_kpss_comparison.csv"
)

log(unit_root_table.to_string(index=False))


# ============================================================
# 8. REGIME-LEVEL ANNUAL INFLATION SUMMARY
# ============================================================

log("\nSTEP 5: ANNUAL INFLATION BY DETECTED REGIME")
log("-" * 70)

annual_regime_rows = []

for _, regime in regime_table.iterrows():

    start_date = regime["Start_Date"]
    end_date = regime["End_Date"]

    annual_segment = annual.loc[
        (annual.index >= start_date)
        & (annual.index <= end_date)
    ]

    annual_regime_rows.append({
        "Regime": regime["Regime"],
        "Start_Date": start_date,
        "End_Date": end_date,
        "Annual_Inflation_Observations": len(annual_segment),
        "Mean_Annual_Inflation_percent": (
            annual_segment.mean()
            if len(annual_segment) else np.nan
        ),
        "Median_Annual_Inflation_percent": (
            annual_segment.median()
            if len(annual_segment) else np.nan
        ),
        "Minimum_Annual_Inflation_percent": (
            annual_segment.min()
            if len(annual_segment) else np.nan
        ),
        "Maximum_Annual_Inflation_percent": (
            annual_segment.max()
            if len(annual_segment) else np.nan
        )
    })

annual_regime_table = pd.DataFrame(annual_regime_rows)

save_table(
    annual_regime_table,
    "phase7h_annual_inflation_by_regime.csv"
)

log(annual_regime_table.to_string(index=False))


# ============================================================
# 9. CHART 1: MONTHLY INFLATION AND DETECTED BREAKS
# ============================================================

plt.figure()

plt.plot(
    monthly.index,
    monthly.values,
    label="Monthly CPI inflation",
    linewidth=1.5
)

for _, regime in regime_table.iterrows():

    regime_mean = regime[
        "Mean_Monthly_Inflation_percent"
    ]

    start_date = regime["Start_Date"]
    end_date = regime["End_Date"]

    plt.hlines(
        regime_mean,
        start_date,
        end_date,
        colors="black",
        linestyles="dashed",
        linewidth=2,
        label=(
            "Regime mean"
            if regime["Regime"] == 1
            else None
        )
    )

for _, row in break_table.iterrows():

    plt.axvline(
        row["Break_Date"],
        linestyle=":",
        linewidth=1.5,
        label=(
            "Detected break"
            if row["Break_Number"] == 1
            else None
        )
    )

plt.title("Monthly CPI Inflation and Detected Structural Breaks")
plt.xlabel("Date")
plt.ylabel("Monthly inflation (%)")
plt.legend()
save_figure("44_phase7h_monthly_inflation_structural_breaks.png")


# ============================================================
# 10. CHART 2: ANNUAL INFLATION
# ============================================================

plt.figure()

plt.plot(
    annual.index,
    annual.values,
    label="Annual CPI inflation",
    linewidth=1.8
)

plt.axhline(
    annual.mean(),
    linestyle="--",
    label=f"Historical mean: {annual.mean():.2f}%"
)

plt.title("Historical Annual CPI Inflation")
plt.xlabel("Date")
plt.ylabel("Annual inflation (%)")
plt.legend()
save_figure("45_phase7h_annual_inflation_history.png")


# ============================================================
# 11. CHART 3: CUSUM RESIDUAL STABILITY
# ============================================================

standardized_residuals = (
    trend_model.resid
    / trend_model.resid.std(ddof=1)
)

cusum_path = np.cumsum(standardized_residuals) / np.sqrt(
    len(standardized_residuals)
)

plt.figure()

plt.plot(
    monthly.index,
    cusum_path,
    label="Cumulative standardized residuals"
)

plt.axhline(0, linestyle="--", linewidth=1)

plt.title("CUSUM Residual Stability Plot")
plt.xlabel("Date")
plt.ylabel("Cumulative residual statistic")
plt.legend()
save_figure("46_phase7h_cusum_residual_plot.png")


# ============================================================
# 12. CHART 4: INFLATION REGIME MEANS
# ============================================================

plt.figure()

labels = [
    f"Regime {int(row.Regime)}\n"
    f"{row.Start_Date:%Y-%m} to {row.End_Date:%Y-%m}"
    for row in regime_table.itertuples()
]

means = regime_table[
    "Mean_Monthly_Inflation_percent"
].values

plt.bar(labels, means)

plt.title("Average Monthly Inflation by Detected Regime")
plt.xlabel("Detected regime")
plt.ylabel("Mean monthly inflation (%)")
plt.xticks(rotation=20, ha="right")
save_figure("47_phase7h_inflation_regime_comparison.png")


# ============================================================
# 13. AUTOMATED INTERPRETATION REPORT
# ============================================================

log("\nSTEP 6: GENERATING INTERPRETATION REPORT")
log("-" * 70)

best_row = bic_table.loc[bic_table["BIC"].idxmin()]

number_of_breaks = int(best_row["Breaks"])

cusum_interpretation = (
    "The CUSUM test rejects parameter stability at the 5% level."
    if cusum_pvalue < 0.05
    else "The CUSUM test does not reject parameter stability at the 5% level."
)

za_interpretation = (
    "The Zivot-Andrews test rejects the unit-root null at the 5% level "
    "when one structural break is allowed."
    if za_pvalue < 0.05
    else "The Zivot-Andrews test does not reject the unit-root null "
    "at the 5% level."
)

with open(REPORT_FILE, "w", encoding="utf-8") as report:

    report.write("=" * 75 + "\n")
    report.write("PHASE 7H: STRUCTURAL BREAK AND INFLATION REGIME REPORT\n")
    report.write("=" * 75 + "\n\n")

    report.write("PROJECT: KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM\n")
    report.write("AUTHOR: By Sir Silvester Ochieng\n\n")

    report.write("1. DATA OVERVIEW\n")
    report.write("-" * 75 + "\n")
    report.write(f"Observations: {len(df)}\n")
    report.write(f"Start date: {df.index.min():%B %Y}\n")
    report.write(f"End date: {df.index.max():%B %Y}\n")
    report.write(f"Latest CPI: {df['CPI_Index'].iloc[-1]:.3f}\n")
    report.write(
        f"Mean monthly inflation: {monthly.mean():.4f}%\n\n"
    )

    report.write("2. STRUCTURAL BREAK SEGMENTATION\n")
    report.write("-" * 75 + "\n")
    report.write(
        "Method: Dynamic-programming segmentation of monthly "
        "inflation into constant-mean regimes.\n"
    )
    report.write(
        f"Minimum regime length: {MIN_REGIME_LENGTH} months.\n"
    )
    report.write(
        f"Maximum candidate breaks: {MAX_BREAKS}.\n"
    )
    report.write(
        f"BIC-selected number of breaks: {number_of_breaks}.\n\n"
    )

    report.write(
        "Important: These are estimated mean-shift break dates. "
        "They are conditional on the segmentation method, "
        "minimum segment length and candidate break limit. "
        "They are not automatically statistically significant "
        "causal events.\n\n"
    )

    report.write("SELECTED REGIMES\n")

    for _, row in regime_table.iterrows():

        report.write(
            f"Regime {int(row['Regime'])}: "
            f"{row['Start_Date']:%B %Y} to "
            f"{row['End_Date']:%B %Y}; "
            f"observations={int(row['Observations'])}; "
            f"mean monthly inflation="
            f"{row['Mean_Monthly_Inflation_percent']:.4f}%.\n"
        )

    report.write("\n3. CUSUM PARAMETER STABILITY\n")
    report.write("-" * 75 + "\n")
    report.write(f"CUSUM statistic: {cusum_stat:.6f}\n")
    report.write(f"P-value: {cusum_pvalue:.6f}\n")
    report.write(cusum_interpretation + "\n\n")

    report.write(
        "The CUSUM test was applied to residuals from a linear "
        "trend model of monthly inflation. It assesses parameter "
        "stability in that specified model; it does not identify "
        "the cause or exact date of a change.\n\n"
    )

    report.write("4. ZIVOT-ANDREWS TEST\n")
    report.write("-" * 75 + "\n")
    report.write(f"Test statistic: {za_statistic:.6f}\n")
    report.write(f"P-value: {za_pvalue:.6f}\n")
    report.write(f"Estimated break date: {za_break_date:%B %Y}\n")
    report.write(f"Selected lags: {za_lags}\n")
    report.write(za_interpretation + "\n\n")

    report.write(
        "The Zivot-Andrews test allows one endogenous break "
        "under its alternative hypothesis. Its estimated date "
        "is not necessarily the same as the multiple mean-shift "
        "break dates identified by segmentation.\n\n"
    )

    report.write("5. ADF AND KPSS COMPARISON\n")
    report.write("-" * 75 + "\n")

    for _, row in unit_root_table.iterrows():

        report.write(
            f"{row['Series']}: "
            f"ADF p-value={row['ADF_P_Value']:.6f}; "
            f"KPSS p-value={row['KPSS_P_Value']:.6f}.\n"
        )

    report.write(
        "\nADF and KPSS have different null hypotheses. "
        "Interpret them together and avoid treating one test "
        "as conclusive evidence on its own.\n\n"
    )

    report.write("6. ECONOMIC INTERPRETATION\n")
    report.write("-" * 75 + "\n")

    if len(regime_table) > 1:

        highest = regime_table.loc[
            regime_table[
                "Mean_Monthly_Inflation_percent"
            ].idxmax()
        ]

        lowest = regime_table.loc[
            regime_table[
                "Mean_Monthly_Inflation_percent"
            ].idxmin()
        ]

        report.write(
            f"The highest estimated average monthly inflation "
            f"occurred in Regime {int(highest['Regime'])}, "
            f"with a mean of "
            f"{highest['Mean_Monthly_Inflation_percent']:.4f}%.\n"
        )

        report.write(
            f"The lowest estimated average monthly inflation "
            f"occurred in Regime {int(lowest['Regime'])}, "
            f"with a mean of "
            f"{lowest['Mean_Monthly_Inflation_percent']:.4f}%.\n\n"
        )

    else:
        report.write(
            "The BIC procedure selected one regime. "
            "The selected mean-shift model did not identify "
            "an additional break under the tested settings.\n\n"
        )

    report.write(
        "These results describe statistical patterns in the "
        "historical CPI series. They do not establish that a "
        "specific policy, event or commodity caused the changes.\n\n"
    )

    report.write("7. LIMITATIONS\n")
    report.write("-" * 75 + "\n")
    report.write(
        "- Mean-shift segmentation assumes a constant mean within "
        "each estimated regime.\n"
        "- Break dates depend on minimum segment length and maximum "
        "candidate breaks.\n"
        "- BIC selects a preferred segmentation; it is not a "
        "formal confidence interval for break dates.\n"
        "- CUSUM results depend on the chosen linear trend model.\n"
        "- Zivot-Andrews allows one break, not multiple breaks.\n"
        "- Monthly CPI inflation is not identical to annual "
        "headline inflation.\n"
        "- Structural breaks do not prove economic causation.\n"
        "- Historical source values should remain subject to "
        "verification against original KNBS publications.\n\n"
    )

    report.write("8. RECOMMENDED NEXT STEP\n")
    report.write("-" * 75 + "\n")
    report.write(
        "Compare expanding-window and rolling-window forecasting "
        "models. Investigate whether forecasting performance "
        "changes across the detected historical regimes. Consider "
        "a regime-aware or intervention model only if supported "
        "by additional evidence.\n\n"
    )

    report.write("By Sir Silvester Ochieng\n")

log(f"Report saved: {REPORT_FILE}")


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 70)
log("PHASE 7H COMPLETED SUCCESSFULLY")
log("=" * 70)

log(f"Detected breaks: {number_of_breaks}")
log(f"Identified regimes: {len(regime_table)}")
log(f"CUSUM p-value: {cusum_pvalue:.6f}")
log(f"Zivot-Andrews p-value: {za_pvalue:.6f}")
log(f"Report: {REPORT_FILE}")
log(f"Tables: {TABLE_DIR}")
log(f"Figures: {FIGURE_DIR}")

log("\nBy Sir Silvester Ochieng")
