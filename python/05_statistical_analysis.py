
"""
KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM
PHASE 5: STATISTICAL ANALYSIS

By Sir Silvester Ochieng

Purpose:
1. Descriptive statistical analysis
2. Pearson and Spearman correlation
3. Hypothesis testing
4. Confidence interval estimation
5. Monthly CPI changes
6. Export statistical results and report

Note:
The current dataset contains 13 monthly observations.
Interpret inferential results cautiously.
"""

from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed" / "cleaned"
REPORT_DIR = BASE_DIR / "reports"
TABLE_DIR = REPORT_DIR / "tables"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD CLEANED DATASETS
# --------------------------------------------------

print("\n" + "=" * 65)
print("KENYA INFLATION INTELLIGENCE SYSTEM")
print("PHASE 5: STATISTICAL ANALYSIS")
print("=" * 65)

overall = pd.read_csv(
    DATA_DIR / "overall_cpi_cleaned.csv",
    parse_dates=["date"]
)

divisions = pd.read_csv(
    DATA_DIR / "divisions_cleaned.csv"
)

core_noncore = pd.read_csv(
    DATA_DIR / "core_noncore_cleaned.csv",
    parse_dates=["date"]
)

commodities = pd.read_csv(
    DATA_DIR / "commodities_cleaned.csv"
)

print("\nAll four cleaned datasets loaded successfully.")

# --------------------------------------------------
# 3. CHECK REQUIRED COLUMNS
# --------------------------------------------------

required_columns = {
    "overall": [
        "date",
        "overall_cpi",
        "headline_inflation_yoy_pct"
    ],
    "divisions": [
        "division",
        "cpi_change_mom_pct",
        "cpi_change_yoy_pct"
    ],
    "core_noncore": [
        "date",
        "core_index",
        "core_inflation_yoy_pct",
        "non_core_index",
        "non_core_inflation_yoy_pct"
    ],
    "commodities": [
        "commodity",
        "price_change_mom_pct",
        "price_change_yoy_pct"
    ]
}

datasets = {
    "overall": overall,
    "divisions": divisions,
    "core_noncore": core_noncore,
    "commodities": commodities
}

for name, columns in required_columns.items():
    missing = [
        column for column in columns
        if column not in datasets[name].columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {name}: {missing}"
        )

# Sort monthly datasets chronologically.
overall = overall.sort_values("date").reset_index(drop=True)
core_noncore = core_noncore.sort_values("date").reset_index(drop=True)

# Convert analysis columns to numeric.
numeric_columns = {
    "overall": ["overall_cpi", "headline_inflation_yoy_pct"],
    "divisions": ["cpi_change_mom_pct", "cpi_change_yoy_pct"],
    "core_noncore": [
        "core_index",
        "core_inflation_yoy_pct",
        "non_core_index",
        "non_core_inflation_yoy_pct"
    ],
    "commodities": ["price_change_mom_pct", "price_change_yoy_pct"]
}

for name, columns in numeric_columns.items():
    for column in columns:
        datasets[name][column] = pd.to_numeric(
            datasets[name][column],
            errors="coerce"
        )

print("Required columns checked.")

# --------------------------------------------------
# 4. DESCRIPTIVE STATISTICS
# --------------------------------------------------

print("\n[1] DESCRIPTIVE STATISTICS")

descriptive = overall[
    ["overall_cpi", "headline_inflation_yoy_pct"]
].describe().T

descriptive.to_csv(
    TABLE_DIR / "01_descriptive_statistics.csv"
)

print(descriptive.round(3))

division_summary = divisions[
    ["cpi_change_mom_pct", "cpi_change_yoy_pct"]
].describe().T

division_summary.to_csv(
    TABLE_DIR / "02_division_descriptive_statistics.csv"
)

# --------------------------------------------------
# 5. CORRELATION ANALYSIS
# --------------------------------------------------

print("\n[2] CORRELATION ANALYSIS")

core = core_noncore[
    "core_inflation_yoy_pct"
]

noncore = core_noncore[
    "non_core_inflation_yoy_pct"
]

valid = pd.concat(
    [core, noncore],
    axis=1
).dropna()

pearson_result = stats.pearsonr(
    valid.iloc[:, 0],
    valid.iloc[:, 1]
)

spearman_result = stats.spearmanr(
    valid.iloc[:, 0],
    valid.iloc[:, 1]
)

correlation_results = pd.DataFrame([
    {
        "method": "Pearson",
        "correlation": pearson_result.statistic,
        "p_value": pearson_result.pvalue,
        "observations": len(valid)
    },
    {
        "method": "Spearman",
        "correlation": spearman_result.statistic,
        "p_value": spearman_result.pvalue,
        "observations": len(valid)
    }
])

correlation_results.to_csv(
    TABLE_DIR / "03_correlation_results.csv",
    index=False
)

print(correlation_results.round(4).to_string(index=False))

# --------------------------------------------------
# 6. HYPOTHESIS TESTING
# --------------------------------------------------

print("\n[3] HYPOTHESIS TESTING")

print("\nResearch question:")
print(
    "Is there a statistically significant association "
    "between core and non-core inflation?"
)

print("\nNull hypothesis (H0):")
print(
    "There is no linear association between core "
    "and non-core inflation."
)

print("\nAlternative hypothesis (H1):")
print(
    "There is a linear association between core "
    "and non-core inflation."
)

alpha = 0.05
p_value = pearson_result.pvalue

if p_value < alpha:
    decision = "Reject the null hypothesis (H0)."
    interpretation = (
        "The observed linear association is statistically "
        "significant at the 5% level."
    )
else:
    decision = "Fail to reject the null hypothesis (H0)."
    interpretation = (
        "There is insufficient evidence of a statistically "
        "significant linear association at the 5% level."
    )

print("\nPearson correlation:", round(pearson_result.statistic, 4))
print("P-value:", round(p_value, 6))
print("Significance level:", alpha)
print("Decision:", decision)
print("Interpretation:", interpretation)

# --------------------------------------------------
# 7. CONFIDENCE INTERVAL FOR MEAN INFLATION
# --------------------------------------------------

print("\n[4] 95% CONFIDENCE INTERVAL")

headline = overall[
    "headline_inflation_yoy_pct"
].dropna()

n = len(headline)
mean_inflation = headline.mean()
std_inflation = headline.std(ddof=1)

if n > 1:
    standard_error = stats.sem(headline)

    confidence = stats.t.interval(
        confidence=0.95,
        df=n - 1,
        loc=mean_inflation,
        scale=standard_error
    )

    print("Mean headline inflation:", round(mean_inflation, 3), "%")
    print("Lower confidence limit:", round(confidence[0], 3), "%")
    print("Upper confidence limit:", round(confidence[1], 3), "%")

    confidence_results = pd.DataFrame([{
        "observations": n,
        "mean_headline_inflation_pct": mean_inflation,
        "standard_deviation": std_inflation,
        "confidence_level": 0.95,
        "lower_limit": confidence[0],
        "upper_limit": confidence[1]
    }])

    confidence_results.to_csv(
        TABLE_DIR / "04_confidence_interval.csv",
        index=False
    )

# --------------------------------------------------
# 8. MONTH-TO-MONTH CPI CHANGES
# --------------------------------------------------

print("\n[5] MONTHLY CPI CHANGES")

overall["cpi_change_points"] = (
    overall["overall_cpi"].diff()
)

overall["cpi_change_pct"] = (
    overall["overall_cpi"].pct_change() * 100
)

monthly_changes = overall[
    [
        "date",
        "overall_cpi",
        "cpi_change_points",
        "cpi_change_pct"
    ]
].copy()

monthly_changes.to_csv(
    TABLE_DIR / "05_monthly_cpi_changes.csv",
    index=False
)

print(monthly_changes.round(3).to_string(index=False))

# --------------------------------------------------
# 9. DIVISION AND COMMODITY RANKINGS
# --------------------------------------------------

print("\n[6] INFLATION RANKINGS")

division_ranking = divisions.sort_values(
    "cpi_change_yoy_pct",
    ascending=False
)

division_ranking.to_csv(
    TABLE_DIR / "06_division_inflation_ranking.csv",
    index=False
)

commodity_ranking = commodities.sort_values(
    "price_change_yoy_pct",
    ascending=False
)

commodity_ranking.to_csv(
    TABLE_DIR / "07_commodity_inflation_ranking.csv",
    index=False
)

print("\nHighest annual division inflation:")
print(
    division_ranking[
        ["division", "cpi_change_yoy_pct"]
    ].head(5).to_string(index=False)
)

print("\nHighest annual commodity price increases:")
print(
    commodity_ranking[
        ["commodity", "price_change_yoy_pct"]
    ].head(5).to_string(index=False)
)

# --------------------------------------------------
# 10. GENERATE STATISTICAL REPORT
# --------------------------------------------------

report_path = REPORT_DIR / "statistical_analysis_report.txt"

start_cpi = overall["overall_cpi"].iloc[0]
end_cpi = overall["overall_cpi"].iloc[-1]

cpi_change = end_cpi - start_cpi

relative_cpi_change = (
    (end_cpi - start_cpi) / start_cpi
) * 100

start_date = overall["date"].iloc[0].strftime("%B %Y")
end_date = overall["date"].iloc[-1].strftime("%B %Y")

highest_division = division_ranking.iloc[0]
highest_commodity = commodity_ranking.iloc[0]

report = f"""
KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM
STATISTICAL ANALYSIS REPORT

By Sir Silvester Ochieng

====================================================
1. DATA COVERAGE
====================================================

Period: {start_date} to {end_date}
Monthly observations: {len(overall)}

This analysis uses the currently available cleaned
datasets. It does not represent a complete historical
Kenya inflation series.

====================================================
2. DESCRIPTIVE STATISTICS
====================================================

Mean headline inflation:
{mean_inflation:.3f}%

Standard deviation:
{std_inflation:.3f}

Minimum headline inflation:
{headline.min():.3f}%

Maximum headline inflation:
{headline.max():.3f}%

====================================================
3. OVERALL CPI MOVEMENT
====================================================

Starting CPI:
{start_cpi:.2f}

Ending CPI:
{end_cpi:.2f}

Absolute change:
{cpi_change:.2f} index points

Relative change:
{relative_cpi_change:.2f}%

====================================================
4. CORRELATION ANALYSIS
====================================================

Pearson correlation:
{pearson_result.statistic:.4f}

Pearson p-value:
{pearson_result.pvalue:.6f}

Spearman correlation:
{spearman_result.statistic:.4f}

Spearman p-value:
{spearman_result.pvalue:.6f}

====================================================
5. HYPOTHESIS TESTING
====================================================

H0: No linear association between core and
non-core inflation.

H1: A linear association exists between core and
non-core inflation.

Significance level:
{alpha}

Decision:
{decision}

Interpretation:
{interpretation}

====================================================
6. CONFIDENCE INTERVAL
====================================================

Mean headline inflation:
{mean_inflation:.3f}%

95% confidence interval:
{confidence[0]:.3f}% to {confidence[1]:.3f}%

====================================================
7. INFLATION RANKINGS
====================================================

Highest annual division inflation:
{highest_division['division']}:
{highest_division['cpi_change_yoy_pct']:.2f}%

Highest annual commodity price increase:
{highest_commodity['commodity']}:
{highest_commodity['price_change_yoy_pct']:.2f}%

====================================================
8. LIMITATIONS
====================================================

1. The analysis currently uses only 13 monthly
   observations.

2. A short time series limits statistical power.

3. Inflation series can exhibit trends and
   serial dependence.

4. Correlation does not establish causation.

5. The confidence interval describes uncertainty
   around the sample mean under its assumptions.
   It is not a forecast interval.

6. The current analysis should not be interpreted
   as a long-term assessment of Kenya's economy.

7. Full historical monthly data must be collected
   and verified before time-series forecasting.

====================================================
END OF REPORT

By Sir Silvester Ochieng
"""

with open(report_path, "w", encoding="utf-8") as file:
    file.write(report)

# --------------------------------------------------
# 11. FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 65)
print("PHASE 5 COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nStatistical tables saved in:")
print(TABLE_DIR)

print("\nStatistical report saved in:")
print(report_path)

print("\nBy Sir Silvester Ochieng")
