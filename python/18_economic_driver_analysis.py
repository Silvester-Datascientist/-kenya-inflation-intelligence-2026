
"""
KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM
PHASE 7K: ECONOMIC DRIVER ANALYSIS

Analyses:
1. CPI divisions, expenditure weights and inflation rates.
2. Indicative weighted inflation-pressure proxies.
3. Selected commodity price movements.
4. Core and non-core inflation trends.
5. Descriptive comparison of inflation components.

Important:
The weighted pressure proxy is an approximation, not an official
KNBS contribution calculation.

Author: Sir Silvester Ochieng
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "processed" / "cleaned"
REPORT_DIR = BASE_DIR / "reports"
TABLE_DIR = REPORT_DIR / "tables"
FIGURE_DIR = REPORT_DIR / "figures"

for folder in [REPORT_DIR, TABLE_DIR, FIGURE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

DIVISIONS_FILE = DATA_DIR / "divisions_cleaned.csv"
COMMODITIES_FILE = DATA_DIR / "commodities_cleaned.csv"
CORE_FILE = DATA_DIR / "core_noncore_cleaned.csv"

AUTHOR = "By Sir Silvester Ochieng"

print("\n" + "=" * 75)
print("PHASE 7K: ECONOMIC DRIVER ANALYSIS")
print("=" * 75)


# ============================================================
# 2. LOAD DATASETS
# ============================================================

for file in [DIVISIONS_FILE, COMMODITIES_FILE, CORE_FILE]:
    if not file.exists():
        raise FileNotFoundError(f"Required file not found: {file}")

divisions = pd.read_csv(DIVISIONS_FILE)
commodities = pd.read_csv(COMMODITIES_FILE)
core = pd.read_csv(CORE_FILE)

print("\nDATASET SIZES")
print("-" * 75)
print(f"CPI divisions: {len(divisions)} rows")
print(f"Commodities: {len(commodities)} rows")
print(f"Core/non-core: {len(core)} rows")


# ============================================================
# 3. VALIDATE EXPECTED COLUMNS
# ============================================================

required_divisions = [
    "division",
    "weight_pct",
    "cpi_change_mom_pct",
    "cpi_change_yoy_pct",
]

required_commodities = [
    "commodity",
    "quantity",
    "unit",
    "average_price_nov2025_ksh",
    "average_price_oct2026_ksh",
    "average_price_nov2026_ksh",
    "price_change_mom_pct",
    "price_change_yoy_pct",
]

required_core = [
    "date",
    "core_index",
    "core_inflation_yoy_pct",
    "non_core_index",
    "non_core_inflation_yoy_pct",
]


def validate_columns(data, required, dataset_name):
    missing = [column for column in required if column not in data.columns]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing columns: {missing}"
        )


validate_columns(divisions, required_divisions, "Divisions")
validate_columns(commodities, required_commodities, "Commodities")
validate_columns(core, required_core, "Core/non-core")


# ============================================================
# 4. CLEAN NUMERIC COLUMNS
# ============================================================

division_numeric = [
    "weight_pct",
    "cpi_change_mom_pct",
    "cpi_change_yoy_pct",
]

commodity_numeric = [
    "quantity",
    "average_price_nov2025_ksh",
    "average_price_oct2026_ksh",
    "average_price_nov2026_ksh",
    "price_change_mom_pct",
    "price_change_yoy_pct",
]

core_numeric = [
    "core_index",
    "core_inflation_yoy_pct",
    "non_core_index",
    "non_core_inflation_yoy_pct",
]

for col in division_numeric:
    divisions[col] = pd.to_numeric(divisions[col], errors="coerce")

for col in commodity_numeric:
    commodities[col] = pd.to_numeric(commodities[col], errors="coerce")

for col in core_numeric:
    core[col] = pd.to_numeric(core[col], errors="coerce")

divisions = divisions.dropna(
    subset=["division", "weight_pct", "cpi_change_yoy_pct"]
).copy()

commodities = commodities.dropna(
    subset=[
        "commodity",
        "quantity",
        "unit",
        "average_price_nov2025_ksh",
        "average_price_oct2026_ksh",
        "average_price_nov2026_ksh",
    ]
).copy()

core["date"] = pd.to_datetime(
    core["date"].astype(str),
    format="%Y-%m",
    errors="coerce",
)

core = (
    core.dropna(subset=["date"])
        .sort_values("date")
        .drop_duplicates(subset=["date"])
        .reset_index(drop=True)
)


# ============================================================
# 5. DIVISION ANALYSIS
# ============================================================

print("\n" + "=" * 75)
print("DIVISION-LEVEL INFLATION ANALYSIS")
print("=" * 75)

weight_total = divisions["weight_pct"].sum()

divisions["weighted_inflation_pressure_proxy_pp"] = (
    divisions["weight_pct"]
    * divisions["cpi_change_yoy_pct"]
    / 100
)

divisions["weighted_monthly_pressure_proxy_pp"] = (
    divisions["weight_pct"]
    * divisions["cpi_change_mom_pct"]
    / 100
)

divisions = divisions.sort_values(
    "cpi_change_yoy_pct",
    ascending=False
).reset_index(drop=True)

divisions["annual_inflation_rank"] = (
    divisions["cpi_change_yoy_pct"]
    .rank(method="min", ascending=False)
    .astype(int)
)

divisions["weighted_pressure_rank"] = (
    divisions["weighted_inflation_pressure_proxy_pp"]
    .rank(method="min", ascending=False)
    .astype(int)
)

divisions["weight_rank"] = (
    divisions["weight_pct"]
    .rank(method="min", ascending=False)
    .astype(int)
)

print(f"\nTotal division weights: {weight_total:.4f}%")

if not np.isclose(weight_total, 100, atol=0.1):
    print(
        "WARNING: Division weights do not sum to approximately 100%. "
        "Check the source data before interpreting weighted proxies."
    )
else:
    print("Weight total is approximately 100%.")

print("\nHighest annual inflation divisions:")
print(
    divisions[
        [
            "division",
            "weight_pct",
            "cpi_change_yoy_pct",
            "weighted_inflation_pressure_proxy_pp",
        ]
    ].head(10).round(4).to_string(index=False)
)

print("\nLargest indicative weighted pressure proxies:")
print(
    divisions.sort_values(
        "weighted_inflation_pressure_proxy_pp",
        ascending=False
    )[
        [
            "division",
            "weight_pct",
            "cpi_change_yoy_pct",
            "weighted_inflation_pressure_proxy_pp",
        ]
    ].head(10).round(4).to_string(index=False)
)

division_proxy_total = (
    divisions["weighted_inflation_pressure_proxy_pp"].sum()
)


# ============================================================
# 6. COMMODITY PRICE ANALYSIS
# ============================================================

print("\n" + "=" * 75)
print("SELECTED COMMODITY PRICE ANALYSIS")
print("=" * 75)

commodities["recalculated_yoy_pct"] = (
    (
        commodities["average_price_nov2026_ksh"]
        / commodities["average_price_nov2025_ksh"]
    ) - 1
) * 100

commodities["recalculated_mom_pct"] = (
    (
        commodities["average_price_nov2026_ksh"]
        / commodities["average_price_oct2026_ksh"]
    ) - 1
) * 100

commodities["yoy_difference_from_source_pp"] = (
    commodities["recalculated_yoy_pct"]
    - commodities["price_change_yoy_pct"]
)

commodities["mom_difference_from_source_pp"] = (
    commodities["recalculated_mom_pct"]
    - commodities["price_change_mom_pct"]
)

commodities["absolute_yoy_change_ksh"] = (
    commodities["average_price_nov2026_ksh"]
    - commodities["average_price_nov2025_ksh"]
)

commodities["absolute_mom_change_ksh"] = (
    commodities["average_price_nov2026_ksh"]
    - commodities["average_price_oct2026_ksh"]
)

commodities["yoy_direction"] = np.select(
    [
        commodities["recalculated_yoy_pct"] > 0,
        commodities["recalculated_yoy_pct"] < 0,
    ],
    [
        "Price increased",
        "Price decreased",
    ],
    default="No change",
)

commodities = commodities.sort_values(
    "recalculated_yoy_pct",
    ascending=False
).reset_index(drop=True)

commodities["annual_price_change_rank"] = (
    commodities["recalculated_yoy_pct"]
    .rank(method="min", ascending=False)
    .astype(int)
)

print("\nLargest annual commodity price increases:")
print(
    commodities[
        [
            "commodity",
            "quantity",
            "unit",
            "average_price_nov2025_ksh",
            "average_price_nov2026_ksh",
            "recalculated_yoy_pct",
        ]
    ].head(10).round(3).to_string(index=False)
)

print("\nLargest annual commodity price decreases:")
print(
    commodities.sort_values(
        "recalculated_yoy_pct"
    )[
        [
            "commodity",
            "quantity",
            "unit",
            "average_price_nov2025_ksh",
            "average_price_nov2026_ksh",
            "recalculated_yoy_pct",
        ]
    ].head(10).round(3).to_string(index=False)
)

yoy_match_count = (
    commodities["yoy_difference_from_source_pp"].abs() <= 0.15
).sum()

mom_match_count = (
    commodities["mom_difference_from_source_pp"].abs() <= 0.15
).sum()

print(
    f"\nCommodity annual percentage changes matching source "
    f"within 0.15 pp: {yoy_match_count}/{len(commodities)}"
)

print(
    f"Commodity monthly percentage changes matching source "
    f"within 0.15 pp: {mom_match_count}/{len(commodities)}"
)


# ============================================================
# 7. CORE AND NON-CORE INFLATION ANALYSIS
# ============================================================

print("\n" + "=" * 75)
print("CORE AND NON-CORE INFLATION ANALYSIS")
print("=" * 75)

core["inflation_gap_pp"] = (
    core["non_core_inflation_yoy_pct"]
    - core["core_inflation_yoy_pct"]
)

core["core_monthly_index_change_pct"] = (
    core["core_index"].pct_change() * 100
)

core["non_core_monthly_index_change_pct"] = (
    core["non_core_index"].pct_change() * 100
)

core_latest = core.iloc[-1]

core_noncore_correlation = core[
    [
        "core_inflation_yoy_pct",
        "non_core_inflation_yoy_pct",
    ]
].corr().iloc[0, 1]

print(f"\nLatest reference month: {core_latest['date']:%B %Y}")
print(
    f"Core annual inflation: "
    f"{core_latest['core_inflation_yoy_pct']:.2f}%"
)
print(
    f"Non-core annual inflation: "
    f"{core_latest['non_core_inflation_yoy_pct']:.2f}%"
)
print(
    f"Non-core minus core inflation gap: "
    f"{core_latest['inflation_gap_pp']:.2f} percentage points"
)
print(
    f"Descriptive correlation between core and non-core inflation: "
    f"{core_noncore_correlation:.4f}"
)

print("\nCore/non-core monthly observations:")
print(
    core[
        [
            "date",
            "core_inflation_yoy_pct",
            "non_core_inflation_yoy_pct",
            "inflation_gap_pp",
        ]
    ].round(3).to_string(index=False)
)


# ============================================================
# 8. SUMMARY INDICATORS
# ============================================================

summary = pd.DataFrame([
    {
        "Indicator": "Number of CPI divisions",
        "Value": len(divisions),
        "Unit": "divisions",
    },
    {
        "Indicator": "Total division weights",
        "Value": weight_total,
        "Unit": "%",
    },
    {
        "Indicator": "Sum of weighted inflation pressure proxies",
        "Value": division_proxy_total,
        "Unit": "approximate percentage points",
    },
    {
        "Indicator": "Number of commodities",
        "Value": len(commodities),
        "Unit": "commodities",
    },
    {
        "Indicator": "Latest core inflation",
        "Value": core_latest["core_inflation_yoy_pct"],
        "Unit": "%",
    },
    {
        "Indicator": "Latest non-core inflation",
        "Value": core_latest["non_core_inflation_yoy_pct"],
        "Unit": "%",
    },
    {
        "Indicator": "Latest non-core/core inflation gap",
        "Value": core_latest["inflation_gap_pp"],
        "Unit": "percentage points",
    },
    {
        "Indicator": "Core/non-core inflation correlation",
        "Value": core_noncore_correlation,
        "Unit": "correlation coefficient",
    },
])


# ============================================================
# 9. DATA QUALITY CHECKS
# ============================================================

checks = []

def add_check(name, passed, details):
    checks.append({
        "Check": name,
        "Passed": bool(passed),
        "Details": str(details),
    })


add_check(
    "Division weights are positive",
    (divisions["weight_pct"] > 0).all(),
    f"Minimum weight: {divisions['weight_pct'].min():.4f}",
)

add_check(
    "Division weights sum approximately to 100%",
    np.isclose(weight_total, 100, atol=0.1),
    f"Observed total: {weight_total:.4f}%",
)

add_check(
    "Division inflation values are numeric",
    divisions["cpi_change_yoy_pct"].notna().all(),
    f"Rows: {len(divisions)}",
)

add_check(
    "Commodity prices are positive",
    (
        commodities[
            [
                "average_price_nov2025_ksh",
                "average_price_oct2026_ksh",
                "average_price_nov2026_ksh",
            ]
        ] > 0
    ).all().all(),
    "Checked all three reported price columns.",
)

add_check(
    "Core and non-core indexes are positive",
    (
        (core["core_index"] > 0)
        & (core["non_core_index"] > 0)
    ).all(),
    f"Rows: {len(core)}",
)

add_check(
    "Core/non-core dates are unique",
    core["date"].is_unique,
    f"Rows: {len(core)}",
)

add_check(
    "Commodity annual recalculations are finite",
    np.isfinite(commodities["recalculated_yoy_pct"]).all(),
    "Calculated from reported average prices.",
)

checks_df = pd.DataFrame(checks)

print("\nDATA QUALITY CHECKS")
print("-" * 75)
print(checks_df.to_string(index=False))

passed_checks = int(checks_df["Passed"].sum())
total_checks = len(checks_df)


# ============================================================
# 10. SAVE ANALYTICAL TABLES
# ============================================================

divisions.to_csv(
    TABLE_DIR / "phase7k_division_inflation_analysis.csv",
    index=False,
)

commodities.to_csv(
    TABLE_DIR / "phase7k_commodity_price_analysis.csv",
    index=False,
)

core.to_csv(
    TABLE_DIR / "phase7k_core_noncore_analysis.csv",
    index=False,
)

summary.to_csv(
    TABLE_DIR / "phase7k_economic_driver_summary.csv",
    index=False,
)

checks_df.to_csv(
    TABLE_DIR / "phase7k_data_quality_checks.csv",
    index=False,
)


# ============================================================
# 11. CHART: ANNUAL INFLATION BY DIVISION
# ============================================================

plot_divisions = divisions.sort_values(
    "cpi_change_yoy_pct",
    ascending=True
)

plt.figure(figsize=(12, 8))

plt.barh(
    plot_divisions["division"],
    plot_divisions["cpi_change_yoy_pct"],
)

plt.axvline(0, linestyle="--", linewidth=1)

plt.title("Kenya: Annual Inflation by CPI Division")
plt.xlabel("Annual CPI change (%)")
plt.ylabel("CPI division")
plt.grid(axis="x", alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "61_phase7k_division_annual_inflation.png",
    dpi=300,
)
plt.close()


# ============================================================
# 12. CHART: WEIGHTED PRESSURE PROXY
# ============================================================

plot_pressure = divisions.sort_values(
    "weighted_inflation_pressure_proxy_pp",
    ascending=True
)

plt.figure(figsize=(12, 8))

plt.barh(
    plot_pressure["division"],
    plot_pressure["weighted_inflation_pressure_proxy_pp"],
)

plt.axvline(0, linestyle="--", linewidth=1)

plt.title("Indicative Weighted Inflation-Pressure Proxy by Division")
plt.xlabel("Weight × annual inflation / 100 (approx. pp)")
plt.ylabel("CPI division")
plt.grid(axis="x", alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "62_phase7k_weighted_pressure_proxy.png",
    dpi=300,
)
plt.close()


# ============================================================
# 13. CHART: COMMODITY PRICE MOVEMENTS
# ============================================================

top_commodities = commodities.reindex(
    commodities["recalculated_yoy_pct"]
    .abs()
    .sort_values(ascending=False)
    .index
).head(12).sort_values("recalculated_yoy_pct")

plt.figure(figsize=(12, 7))

plt.barh(
    top_commodities["commodity"],
    top_commodities["recalculated_yoy_pct"],
)

plt.axvline(0, linestyle="--", linewidth=1)

plt.title("Largest Annual Commodity Price Movements")
plt.xlabel("Annual price change (%)")
plt.ylabel("Commodity")
plt.grid(axis="x", alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "63_phase7k_commodity_price_movements.png",
    dpi=300,
)
plt.close()


# ============================================================
# 14. CHART: CORE VS NON-CORE INFLATION
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    core["date"],
    core["core_inflation_yoy_pct"],
    marker="o",
    label="Core inflation",
)

plt.plot(
    core["date"],
    core["non_core_inflation_yoy_pct"],
    marker="o",
    label="Non-core inflation",
)

plt.title("Kenya: Core and Non-Core Annual Inflation")
plt.xlabel("Month")
plt.ylabel("Annual inflation (%)")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "64_phase7k_core_noncore_inflation.png",
    dpi=300,
)
plt.close()


# ============================================================
# 15. CHART: CORE/NON-CORE INFLATION GAP
# ============================================================

plt.figure(figsize=(12, 5))

plt.plot(
    core["date"],
    core["inflation_gap_pp"],
    marker="o",
)

plt.axhline(0, linestyle="--", linewidth=1)

plt.title("Non-Core Minus Core Annual Inflation Gap")
plt.xlabel("Month")
plt.ylabel("Percentage-point gap")
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "65_phase7k_core_noncore_gap.png",
    dpi=300,
)
plt.close()


# ============================================================
# 16. GENERATE REPORT
# ============================================================

lines = []

lines.extend([
    "=" * 80,
    "KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM",
    "PHASE 7K: ECONOMIC DRIVER ANALYSIS",
    "=" * 80,
    "",
    "1. DATA OVERVIEW",
    "-" * 80,
    f"Number of CPI divisions: {len(divisions)}",
    f"Number of selected commodities: {len(commodities)}",
    f"Core/non-core monthly observations: {len(core)}",
    f"Division expenditure weight total: {weight_total:.4f}%",
    "",
    "2. DIVISION-LEVEL INFLATION",
    "-" * 80,
])

for _, row in divisions.sort_values(
    "cpi_change_yoy_pct", ascending=False
).iterrows():
    lines.append(
        f"{row['division']}: "
        f"weight={row['weight_pct']:.4f}%; "
        f"annual inflation={row['cpi_change_yoy_pct']:.2f}%; "
        f"monthly inflation={row['cpi_change_mom_pct']:.2f}%; "
        f"weighted pressure proxy="
        f"{row['weighted_inflation_pressure_proxy_pp']:.4f} pp"
    )

lines.extend([
    "",
    f"Sum of division weighted pressure proxies: "
    f"{division_proxy_total:.4f} approximate percentage points.",
    "",
    "IMPORTANT: This is a simple weighted-rate approximation.",
    "It is not presented as the official KNBS contribution to headline",
    "inflation. Exact contributions require verification of the official",
    "aggregation methodology and compatible index and weight data.",
    "",
    "3. COMMODITY PRICE MOVEMENTS",
    "-" * 80,
])

for _, row in commodities.sort_values(
    "recalculated_yoy_pct", ascending=False
).iterrows():
    lines.append(
        f"{row['commodity']} ({row['quantity']} {row['unit']}): "
        f"Nov 2025 KSh {row['average_price_nov2025_ksh']:.2f}; "
        f"Nov 2026 KSh {row['average_price_nov2026_ksh']:.2f}; "
        f"annual change={row['recalculated_yoy_pct']:.2f}%"
    )

lines.extend([
    "",
    "4. CORE AND NON-CORE INFLATION",
    "-" * 80,
    f"Latest reference month: {core_latest['date']:%B %Y}",
    f"Core annual inflation: "
    f"{core_latest['core_inflation_yoy_pct']:.2f}%",
    f"Non-core annual inflation: "
    f"{core_latest['non_core_inflation_yoy_pct']:.2f}%",
    f"Non-core minus core gap: "
    f"{core_latest['inflation_gap_pp']:.2f} percentage points",
    f"Descriptive correlation: {core_noncore_correlation:.4f}",
    "",
    "5. DATA QUALITY",
    "-" * 80,
    f"Checks passed: {passed_checks}/{total_checks}",
])

for _, row in checks_df.iterrows():
    lines.append(
        f"{'PASS' if row['Passed'] else 'REVIEW'}: "
        f"{row['Check']} - {row['Details']}"
    )

lines.extend([
    "",
    "6. INTERPRETATION AND LIMITATIONS",
    "-" * 80,
    "- Division inflation rates describe price movements within divisions.",
    "- Division weights indicate relative importance in the CPI basket.",
    "- Weighted pressure proxies are approximate, not official contributions.",
    "- Selected commodity prices are not themselves CPI division weights.",
    "- Commodity price movements do not establish causation.",
    "- Core/non-core correlation is descriptive, not causal.",
    "- The divisions and commodity datasets describe November 2026.",
    "- The core/non-core dataset provides a monthly time series.",
    "- Results depend on the accuracy and coverage of the supplied KNBS data.",
    "",
    "7. CONCLUSION",
    "-" * 80,
    "This phase examines how inflation differs across CPI divisions,",
    "selected commodities, and core/non-core components.",
    "It distinguishes the rate of price change from the relative",
    "importance of a division in the CPI basket.",
    "",
    AUTHOR,
    "=" * 80,
])

report_path = REPORT_DIR / "phase7k_economic_driver_analysis_report.txt"

report_path.write_text(
    "\n".join(lines),
    encoding="utf-8",
)


# ============================================================
# 17. FINAL RESULTS
# ============================================================

print("\n" + "=" * 75)
print("PHASE 7K COMPLETED SUCCESSFULLY")
print("=" * 75)

print(f"Division weights total: {weight_total:.4f}%")
print(
    f"Weighted pressure proxy total: "
    f"{division_proxy_total:.4f} approximate pp"
)
print(
    f"Core inflation, latest month: "
    f"{core_latest['core_inflation_yoy_pct']:.2f}%"
)
print(
    f"Non-core inflation, latest month: "
    f"{core_latest['non_core_inflation_yoy_pct']:.2f}%"
)
print(
    f"Core/non-core inflation gap: "
    f"{core_latest['inflation_gap_pp']:.2f} pp"
)
print(f"Data quality checks: {passed_checks}/{total_checks}")

print("\nREPORT:")
print(report_path)

print("\nTABLES:")
print(TABLE_DIR)

print("\nFIGURES:")
print(FIGURE_DIR)

print("\n" + AUTHOR)
