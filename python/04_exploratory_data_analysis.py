
# ============================================================
# PROJECT: KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM
# TASK: EXPLORATORY DATA ANALYSIS (EDA)
# AUTHOR: Sir Silvester Ochieng Opondo
# INSTITUTION: The Cooperative University of Kenya
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ------------------------------------------------------------
# 1. PROJECT DIRECTORIES
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data" / "processed" / "cleaned"

FIGURE_DIR = PROJECT_DIR / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. VISUAL SETTINGS
# ------------------------------------------------------------

sns.set_theme(style="whitegrid", context="notebook")

plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["axes.titlesize"] = 15
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["font.family"] = "DejaVu Sans"

# ------------------------------------------------------------
# 3. LOAD CLEANED DATASETS
# ------------------------------------------------------------

overall = pd.read_csv(
    DATA_DIR / "overall_cpi_cleaned.csv"
)

divisions = pd.read_csv(
    DATA_DIR / "divisions_cleaned.csv"
)

core = pd.read_csv(
    DATA_DIR / "core_noncore_cleaned.csv"
)

commodities = pd.read_csv(
    DATA_DIR / "commodities_cleaned.csv"
)

overall["date"] = pd.to_datetime(overall["date"])

core["date"] = pd.to_datetime(core["date"])

print("=" * 70)
print("KENYA INFLATION INTELLIGENCE SYSTEM")
print("EXPLORATORY DATA ANALYSIS")
print("By Sir Silvester Ochieng Opondo")
print("=" * 70)

# ------------------------------------------------------------
# 4. DESCRIPTIVE STATISTICS
# ------------------------------------------------------------

print("\n1. OVERALL CPI DESCRIPTIVE STATISTICS")

print(
    overall[
        ["overall_cpi", "headline_inflation_yoy_pct"]
    ].describe()
)

print("\n2. CPI DIVISION DESCRIPTIVE STATISTICS")

print(
    divisions[
        ["weight_pct", "cpi_change_mom_pct", "cpi_change_yoy_pct"]
    ].describe()
)

print("\n3. CORE AND NON-CORE DESCRIPTIVE STATISTICS")

print(
    core[
        [
            "core_index",
            "core_inflation_yoy_pct",
            "non_core_index",
            "non_core_inflation_yoy_pct"
        ]
    ].describe()
)

# ------------------------------------------------------------
# 5. CHART 1: OVERALL CPI TREND
# ------------------------------------------------------------

plt.figure()

sns.lineplot(
    data=overall,
    x="date",
    y="overall_cpi",
    marker="o",
    linewidth=2.5
)

plt.title("Kenya Overall Consumer Price Index (CPI)")
plt.xlabel("Month")
plt.ylabel("CPI Index")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "01_overall_cpi_trend.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 6. CHART 2: HEADLINE INFLATION TREND
# ------------------------------------------------------------

plt.figure()

sns.lineplot(
    data=overall,
    x="date",
    y="headline_inflation_yoy_pct",
    marker="o",
    linewidth=2.5
)

plt.title("Kenya Headline Inflation Trend")
plt.xlabel("Month")
plt.ylabel("Annual Inflation (%)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "02_headline_inflation_trend.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 7. CHART 3: INFLATION BY CPI DIVISION
# ------------------------------------------------------------

division_plot = divisions.sort_values(
    "cpi_change_yoy_pct",
    ascending=True
)

plt.figure(figsize=(12, 8))

sns.barplot(
    data=division_plot,
    x="cpi_change_yoy_pct",
    y="division"
)

plt.title("Annual Inflation by CPI Division - November 2026")
plt.xlabel("Annual Inflation (%)")
plt.ylabel("CPI Division")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "03_inflation_by_division.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 8. CHART 4: CORE VS NON-CORE INFLATION
# ------------------------------------------------------------

core_long = core.melt(
    id_vars="date",
    value_vars=[
        "core_inflation_yoy_pct",
        "non_core_inflation_yoy_pct"
    ],
    var_name="inflation_type",
    value_name="inflation_rate"
)

core_long["inflation_type"] = core_long[
    "inflation_type"
].map({
    "core_inflation_yoy_pct": "Core Inflation",
    "non_core_inflation_yoy_pct": "Non-Core Inflation"
})

plt.figure()

sns.lineplot(
    data=core_long,
    x="date",
    y="inflation_rate",
    hue="inflation_type",
    marker="o",
    linewidth=2.5
)

plt.title("Kenya Core vs Non-Core Inflation")
plt.xlabel("Month")
plt.ylabel("Annual Inflation (%)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "04_core_vs_noncore_inflation.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 9. CHART 5: SELECTED COMMODITY PRICE COMPARISON
# ------------------------------------------------------------

commodity_plot = commodities.sort_values(
    "price_change_yoy_pct",
    ascending=False
)

plt.figure(figsize=(12, 9))

sns.barplot(
    data=commodity_plot,
    x="price_change_yoy_pct",
    y="commodity"
)

plt.title("Year-on-Year Price Changes of Selected Commodities")
plt.xlabel("Price Change (%)")
plt.ylabel("Commodity")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "05_commodity_price_changes.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 10. CHART 6: NOVEMBER 2026 COMMODITY PRICES
# ------------------------------------------------------------

price_plot = commodities.sort_values(
    "average_price_nov2026_ksh",
    ascending=False
)

plt.figure(figsize=(12, 9))

sns.barplot(
    data=price_plot,
    x="average_price_nov2026_ksh",
    y="commodity"
)

plt.title("Selected Commodity Prices - November 2026")
plt.xlabel("Average Price (KSh)")
plt.ylabel("Commodity")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "06_commodity_prices_november_2026.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 11. CORRELATION ANALYSIS
# ------------------------------------------------------------

correlation_data = core[
    [
        "core_index",
        "core_inflation_yoy_pct",
        "non_core_index",
        "non_core_inflation_yoy_pct"
    ]
]

correlation_matrix = correlation_data.corr()

print("\n4. CORRELATION MATRIX")

print(correlation_matrix.round(3))

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Matrix: Core and Non-Core Indicators")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "07_correlation_matrix.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 12. AUTOMATIC SUMMARY
# ------------------------------------------------------------

print("\n5. KEY FINDINGS")

print(
    "Starting overall CPI:",
    overall.iloc[0]["overall_cpi"]
)

print(
    "Ending overall CPI:",
    overall.iloc[-1]["overall_cpi"]
)

print(
    "Starting headline inflation:",
    overall.iloc[0]["headline_inflation_yoy_pct"],
    "%"
)

print(
    "Ending headline inflation:",
    overall.iloc[-1]["headline_inflation_yoy_pct"],
    "%"
)

highest_division = divisions.loc[
    divisions["cpi_change_yoy_pct"].idxmax()
]

print(
    "\nHighest inflation division:",
    highest_division["division"]
)

print(
    "Annual inflation:",
    highest_division["cpi_change_yoy_pct"],
    "%"
)

highest_commodity = commodities.loc[
    commodities["price_change_yoy_pct"].idxmax()
]

print(
    "\nCommodity with highest annual price increase:",
    highest_commodity["commodity"]
)

print(
    "Annual price change:",
    highest_commodity["price_change_yoy_pct"],
    "%"
)

# ------------------------------------------------------------
# 13. SAVE ANALYSIS SUMMARY
# ------------------------------------------------------------

summary_path = (
    PROJECT_DIR / "reports" / "eda_summary.txt"
)

with open(summary_path, "w", encoding="utf-8") as file:

    file.write(
        "KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM\n"
    )

    file.write("EXPLORATORY DATA ANALYSIS SUMMARY\n")
    file.write("By Sir Silvester Ochieng Opondo\n\n")

    file.write(
        f"Starting CPI: {overall.iloc[0]['overall_cpi']}\n"
    )

    file.write(
        f"Ending CPI: {overall.iloc[-1]['overall_cpi']}\n"
    )

    file.write(
        f"Starting headline inflation: "
        f"{overall.iloc[0]['headline_inflation_yoy_pct']}%\n"
    )

    file.write(
        f"Ending headline inflation: "
        f"{overall.iloc[-1]['headline_inflation_yoy_pct']}%\n"
    )

    file.write(
        f"Highest inflation division: "
        f"{highest_division['division']}\n"
    )

    file.write(
        f"Highest division inflation: "
        f"{highest_division['cpi_change_yoy_pct']}%\n"
    )

    file.write(
        f"Highest commodity price increase: "
        f"{highest_commodity['commodity']}\n"
    )

    file.write(
        f"Commodity price change: "
        f"{highest_commodity['price_change_yoy_pct']}%\n"
    )

# ------------------------------------------------------------
# 14. FINAL OUTPUT
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("EXPLORATORY DATA ANALYSIS COMPLETED")
print("=" * 70)

print("Charts saved in:", FIGURE_DIR)
print("Summary saved in:", summary_path)

print("\nNumber of observations in overall CPI:", len(overall))
print("Number of CPI divisions:", len(divisions))
print("Number of commodities:", len(commodities))

print("\nBy Sir Silvester Ochieng Opondo")
print("=" * 70)
