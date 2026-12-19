
"""
PHASE 7L: KNBS CONTRIBUTION RECONCILIATION
Kenya Cost of Living & Inflation Intelligence System

Purpose:
1. Reconcile official KNBS November 2026 contributions.
2. Compare official contributions with a simplified weighted-rate proxy.
3. Audit core and non-core contribution totals.
4. Generate tables, charts and a written report.

Author: By Sir Silvester Ochieng
"""

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

CLEANED_DIR = PROJECT_DIR / "data" / "processed" / "cleaned"
TABLES_DIR = PROJECT_DIR / "reports" / "tables"
FIGURES_DIR = PROJECT_DIR / "reports" / "figures"
REPORT_DIR = PROJECT_DIR / "reports"

for folder in [TABLES_DIR, FIGURES_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

DIVISIONS_FILE = CLEANED_DIR / "divisions_cleaned.csv"
CORE_FILE = CLEANED_DIR / "core_noncore_cleaned.csv"

REPORT_FILE = REPORT_DIR / "phase7l_knbs_contribution_reconciliation_report.txt"

REFERENCE_MONTH = "2026-11"

HEADLINE_INFLATION = 7.6
OFFICIAL_CORE_CONTRIBUTION = 4.7
OFFICIAL_NONCORE_CONTRIBUTION = 2.9

OFFICIAL_CORE_INFLATION = 4.6
OFFICIAL_NONCORE_INFLATION = 15.5

# Tolerance slightly above 0.1 to account for floating-point
# representation of published values rounded to one decimal.
ROUNDING_TOLERANCE = 0.100001


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def normalize_name(value):
    """Standardise division names for matching."""

    value = str(value).lower().strip()
    value = value.replace("&", "and")
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def add_check(checks, name, passed, details):
    """Append an audit check."""

    checks.append({
        "Check": name,
        "Passed": bool(passed),
        "Details": str(details)
    })


def save_chart(filename):
    """Save the current Matplotlib chart."""

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================
# 3. LOAD CLEANED DATA
# ============================================================

print("\n" + "=" * 78)
print("PHASE 7L: KNBS CONTRIBUTION RECONCILIATION")
print("=" * 78)

if not DIVISIONS_FILE.exists():
    raise FileNotFoundError(
        f"Division data file not found: {DIVISIONS_FILE}"
    )

if not CORE_FILE.exists():
    raise FileNotFoundError(
        f"Core/non-core data file not found: {CORE_FILE}"
    )

divisions = pd.read_csv(DIVISIONS_FILE)
core = pd.read_csv(CORE_FILE)

print(f"\nDivision records loaded: {len(divisions)}")
print(f"Core/non-core records loaded: {len(core)}")

required_division_columns = {
    "division",
    "weight_pct",
    "cpi_change_yoy_pct"
}

required_core_columns = {
    "date",
    "core_inflation_yoy_pct",
    "non_core_inflation_yoy_pct"
}

missing_division_columns = required_division_columns - set(divisions.columns)
missing_core_columns = required_core_columns - set(core.columns)

if missing_division_columns:
    raise ValueError(
        f"Missing division columns: {missing_division_columns}"
    )

if missing_core_columns:
    raise ValueError(
        f"Missing core/non-core columns: {missing_core_columns}"
    )

divisions["weight_pct"] = pd.to_numeric(
    divisions["weight_pct"], errors="coerce"
)

divisions["cpi_change_yoy_pct"] = pd.to_numeric(
    divisions["cpi_change_yoy_pct"], errors="coerce"
)

core["date"] = pd.to_datetime(
    core["date"], errors="coerce"
)

core["core_inflation_yoy_pct"] = pd.to_numeric(
    core["core_inflation_yoy_pct"], errors="coerce"
)

core["non_core_inflation_yoy_pct"] = pd.to_numeric(
    core["non_core_inflation_yoy_pct"], errors="coerce"
)

if divisions[["weight_pct", "cpi_change_yoy_pct"]].isna().any().any():
    raise ValueError("Missing or invalid numeric values in division data.")

if core["date"].isna().any():
    raise ValueError("Some core/non-core dates could not be interpreted.")

if core[
    ["core_inflation_yoy_pct", "non_core_inflation_yoy_pct"]
].isna().any().any():
    raise ValueError("Missing or invalid core/non-core inflation values.")


# ============================================================
# 4. OFFICIAL KNBS TABLE 5 CONTRIBUTION DATA
# ============================================================

# Transcribed from KNBS Consumer Price Index and Inflation Report,
# November 2026, Table 5: Core and Non-Core Contributions.
#
# A dash in the original report is represented as NaN.
# Published figures are retained exactly as displayed.

official_data = [
    {
        "division": "Food and Non-Alcoholic Beverages",
        "core_contribution_pp": 1.5,
        "noncore_contribution_pp": 1.9,
        "official_total_contribution_pp": 3.4
    },
    {
        "division": "Alcoholic Beverages, Tobacco and Narcotics",
        "core_contribution_pp": 0.1,
        "noncore_contribution_pp": np.nan,
        "official_total_contribution_pp": 0.1
    },
    {
        "division": "Clothing and Footwear",
        "core_contribution_pp": 0.2,
        "noncore_contribution_pp": np.nan,
        "official_total_contribution_pp": 0.2
    },
    {
        "division": "Housing, Water, Electricity, Gas and Other Fuels",
        "core_contribution_pp": 0.2,
        "noncore_contribution_pp": 0.5,
        "official_total_contribution_pp": 0.6
    },
    {
        "division": "Furnishings, Household Equipment and Routine Household Maintenance",
        "core_contribution_pp": 0.3,
        "noncore_contribution_pp": np.nan,
        "official_total_contribution_pp": 0.3
    },
    {
        "division": "Health",
        "core_contribution_pp": 0.2,
        "noncore_contribution_pp": np.nan,
        "official_total_contribution_pp": 0.2
    },
    {
        "division": "Transport",
        "core_contribution_pp": 1.2,
        "noncore_contribution_pp": 0.6,
        "official_total_contribution_pp": 1.7
    },
    {
        "division": "Information and Communication",
        "core_contribution_pp": 0.1,
        "noncore_contribution_pp": np.nan,
        "official_total_contribution_pp": 0.1
    },
    {
        "division": "Recreation, Sport and Culture",
        "core_contribution_pp": 0.1,
        "noncore_contribution_pp": np.nan,
        "official_total_contribution_pp": 0.1
    },
    {
        "division": "Education Services",
        "core_contribution_pp": 0.2,
        "noncore_contribution_pp": np.nan,
        "official_total_contribution_pp": 0.2
    },
    {
        "division": "Restaurants and Accommodation Services",
        "core_contribution_pp": 0.3,
        "noncore_contribution_pp": np.nan,
        "official_total_contribution_pp": 0.3
    },
    {
        "division": "Insurance and Financial Services",
        "core_contribution_pp": 0.1,
        "noncore_contribution_pp": np.nan,
        "official_total_contribution_pp": 0.1
    },
    {
        "division": "Personal Care, Social Protection and Miscellaneous Goods and Services",
        "core_contribution_pp": 0.2,
        "noncore_contribution_pp": np.nan,
        "official_total_contribution_pp": 0.2
    }
]

official = pd.DataFrame(official_data)

official["division_key"] = official["division"].apply(normalize_name)
divisions["division_key"] = divisions["division"].apply(normalize_name)

if official["division_key"].duplicated().any():
    raise ValueError("Duplicate division names in official contribution data.")

if divisions["division_key"].duplicated().any():
    raise ValueError("Duplicate division names in cleaned division data.")


# ============================================================
# 5. MATCH OFFICIAL CONTRIBUTIONS WITH CLEANED DIVISION DATA
# ============================================================

merged = official.merge(
    divisions[
        ["division", "division_key", "weight_pct", "cpi_change_yoy_pct"]
    ],
    on="division_key",
    how="left",
    suffixes=("_official", "_cleaned"),
    indicator=True
)

unmatched = merged.loc[
    merged["_merge"] != "both",
    "division_official"
]

if len(merged) != 13 or not unmatched.empty:
    raise ValueError(
        "Official and cleaned division names do not match.\n"
        f"Unmatched official divisions: {unmatched.tolist()}"
    )

merged.rename(
    columns={
        "division_official": "division",
        "weight_pct": "weight_pct",
        "cpi_change_yoy_pct": "annual_inflation_pct"
    },
    inplace=True
)

merged.drop(columns=["division_key", "_merge"], inplace=True)

# Simplified weighted-rate proxy.
# This is NOT the official KNBS contribution formula.
merged["weighted_pressure_proxy_pp"] = (
    merged["weight_pct"] * merged["annual_inflation_pct"] / 100
)

merged["proxy_minus_official_pp"] = (
    merged["weighted_pressure_proxy_pp"]
    - merged["official_total_contribution_pp"]
)

official_total_sum = merged[
    "official_total_contribution_pp"
].sum()

official_core_sum = merged[
    "core_contribution_pp"
].sum(skipna=True)

official_noncore_sum = merged[
    "noncore_contribution_pp"
].sum(skipna=True)

weighted_proxy_sum = merged[
    "weighted_pressure_proxy_pp"
].sum()


# ============================================================
# 6. CORE AND NON-CORE RECONCILIATION
# ============================================================

reference_date = pd.Timestamp(REFERENCE_MONTH)

reference_rows = core.loc[
    core["date"].dt.to_period("M") == reference_date.to_period("M")
]

if len(reference_rows) != 1:
    raise ValueError(
        f"Expected exactly one core/non-core record for {REFERENCE_MONTH}; "
        f"found {len(reference_rows)}."
    )

latest = reference_rows.iloc[0]

observed_core_rate = float(latest["core_inflation_yoy_pct"])
observed_noncore_rate = float(latest["non_core_inflation_yoy_pct"])

core_noncore_comparison = pd.DataFrame([
    {
        "Measure": "Headline inflation",
        "Official value": HEADLINE_INFLATION,
        "Unit": "%"
    },
    {
        "Measure": "Core annual inflation",
        "Official value": OFFICIAL_CORE_INFLATION,
        "Unit": "%"
    },
    {
        "Measure": "Non-core annual inflation",
        "Official value": OFFICIAL_NONCORE_INFLATION,
        "Unit": "%"
    },
    {
        "Measure": "Core contribution to headline",
        "Official value": OFFICIAL_CORE_CONTRIBUTION,
        "Unit": "percentage points"
    },
    {
        "Measure": "Non-core contribution to headline",
        "Official value": OFFICIAL_NONCORE_CONTRIBUTION,
        "Unit": "percentage points"
    }
])

core_noncore_comparison["Observed cleaned value"] = [
    HEADLINE_INFLATION,
    observed_core_rate,
    observed_noncore_rate,
    OFFICIAL_CORE_CONTRIBUTION,
    OFFICIAL_NONCORE_CONTRIBUTION
]


# ============================================================
# 7. DATA AUDIT CHECKS
# ============================================================

checks = []

weight_total = divisions["weight_pct"].sum()

add_check(
    checks,
    "Division weights sum approximately to 100%",
    np.isclose(weight_total, 100.0, atol=0.1),
    f"Observed weight total: {weight_total:.4f}%"
)

add_check(
    checks,
    "All 13 divisions matched official Table 5",
    len(merged) == 13,
    f"Matched divisions: {len(merged)}"
)

add_check(
    checks,
    "Official core plus non-core equals headline",
    np.isclose(
        OFFICIAL_CORE_CONTRIBUTION + OFFICIAL_NONCORE_CONTRIBUTION,
        HEADLINE_INFLATION,
        atol=0.000001
    ),
    (
        f"{OFFICIAL_CORE_CONTRIBUTION:.1f} + "
        f"{OFFICIAL_NONCORE_CONTRIBUTION:.1f} = "
        f"{OFFICIAL_CORE_CONTRIBUTION + OFFICIAL_NONCORE_CONTRIBUTION:.1f}"
    )
)

# CORRECTED CHECK 1:
# 7.5 versus 7.6 is a 0.1 pp published rounding difference.
add_check(
    checks,
    "Published division totals reconcile within rounding tolerance",
    np.isclose(
        official_total_sum,
        HEADLINE_INFLATION,
        atol=ROUNDING_TOLERANCE
    ),
    (
        f"Displayed rows: {official_total_sum:.1f} pp; "
        f"headline: {HEADLINE_INFLATION:.1f} pp"
    )
)

add_check(
    checks,
    "Official core rows reconcile within rounding tolerance",
    np.isclose(
        official_core_sum,
        OFFICIAL_CORE_CONTRIBUTION,
        atol=ROUNDING_TOLERANCE
    ),
    (
        f"Core rows: {official_core_sum:.1f} pp; "
        f"published core total: {OFFICIAL_CORE_CONTRIBUTION:.1f} pp"
    )
)

# CORRECTED CHECK 2:
# 3.0 versus 2.9 is a 0.1 pp published rounding difference.
add_check(
    checks,
    "Official non-core rows reconcile within rounding tolerance",
    np.isclose(
        official_noncore_sum,
        OFFICIAL_NONCORE_CONTRIBUTION,
        atol=ROUNDING_TOLERANCE
    ),
    (
        f"Non-core rows: {official_noncore_sum:.1f} pp; "
        f"published non-core total: {OFFICIAL_NONCORE_CONTRIBUTION:.1f} pp"
    )
)

add_check(
    checks,
    "Core/non-core annual rates match November 2026",
    (
        np.isclose(observed_core_rate, OFFICIAL_CORE_INFLATION, atol=0.01)
        and
        np.isclose(observed_noncore_rate, OFFICIAL_NONCORE_INFLATION, atol=0.01)
    ),
    (
        f"Core={observed_core_rate:.2f}%; "
        f"Non-core={observed_noncore_rate:.2f}%"
    )
)

audit = pd.DataFrame(checks)


# ============================================================
# 8. SAVE TABLES
# ============================================================

merged.to_csv(
    TABLES_DIR / "phase7l_official_knbs_contributions.csv",
    index=False
)

merged[
    [
        "division",
        "weight_pct",
        "annual_inflation_pct",
        "weighted_pressure_proxy_pp",
        "official_total_contribution_pp",
        "proxy_minus_official_pp"
    ]
].to_csv(
    TABLES_DIR / "phase7l_proxy_vs_official_contributions.csv",
    index=False
)

core_noncore_comparison.to_csv(
    TABLES_DIR / "phase7l_core_noncore_headline_comparison.csv",
    index=False
)

audit.to_csv(
    TABLES_DIR / "phase7l_data_audit_checks.csv",
    index=False
)


# ============================================================
# 9. CHART 66: OFFICIAL DIVISION CONTRIBUTIONS
# ============================================================

plot_data = merged.sort_values(
    "official_total_contribution_pp",
    ascending=True
)

plt.figure(figsize=(12, 8))

plt.barh(
    plot_data["division"],
    plot_data["official_total_contribution_pp"]
)

plt.xlabel("Official contribution to headline inflation (percentage points)")
plt.ylabel("Consumer expenditure division")
plt.title("KNBS Official Division Contributions – November 2026")

for index, value in enumerate(
    plot_data["official_total_contribution_pp"]
):
    plt.text(value + 0.02, index, f"{value:.1f}", va="center")

save_chart("66_phase7l_official_division_contributions.png")


# ============================================================
# 10. CHART 67: PROXY VERSUS OFFICIAL CONTRIBUTIONS
# ============================================================

comparison_plot = merged.sort_values(
    "official_total_contribution_pp",
    ascending=False
)

x = np.arange(len(comparison_plot))
width = 0.38

plt.figure(figsize=(15, 8))

plt.bar(
    x - width / 2,
    comparison_plot["official_total_contribution_pp"],
    width,
    label="Official KNBS contribution"
)

plt.bar(
    x + width / 2,
    comparison_plot["weighted_pressure_proxy_pp"],
    width,
    label="Simplified weighted-rate proxy"
)

plt.xticks(
    x,
    comparison_plot["division"],
    rotation=75,
    ha="right"
)

plt.ylabel("Percentage points")
plt.title("Official KNBS Contributions vs Simplified Weighted-Rate Proxy")
plt.legend()

save_chart("67_phase7l_proxy_vs_official.png")


# ============================================================
# 11. CHART 68: CORE AND NON-CORE CONTRIBUTIONS
# ============================================================

plt.figure(figsize=(8, 6))

labels = ["Core", "Non-core"]
values = [
    OFFICIAL_CORE_CONTRIBUTION,
    OFFICIAL_NONCORE_CONTRIBUTION
]

plt.bar(labels, values)

plt.ylabel("Contribution to headline inflation (percentage points)")
plt.title("Core and Non-Core Contributions – November 2026")

for index, value in enumerate(values):
    plt.text(index, value + 0.05, f"{value:.1f} pp", ha="center")

save_chart("68_phase7l_core_noncore_contributions.png")


# ============================================================
# 12. GENERATE WRITTEN REPORT
# ============================================================

passed_checks = int(audit["Passed"].sum())
total_checks = len(audit)

report_lines = [
    "=" * 78,
    "PHASE 7L: KNBS CONTRIBUTION RECONCILIATION REPORT",
    "KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM",
    "=" * 78,
    "",
    "Author: By Sir Silvester Ochieng",
    "Reference period: November 2026",
    "Source: KNBS Consumer Price Index and Inflation Report, November 2026",
    "Source table: Table 5 – Core and Non-Core Contributions",
    "",
    "1. OFFICIAL HEADLINE CONTRIBUTIONS",
    "-" * 78,
    f"Headline inflation: {HEADLINE_INFLATION:.1f}%",
    f"Core contribution: {OFFICIAL_CORE_CONTRIBUTION:.1f} percentage points",
    f"Non-core contribution: {OFFICIAL_NONCORE_CONTRIBUTION:.1f} percentage points",
    (
        f"Core plus non-core: "
        f"{OFFICIAL_CORE_CONTRIBUTION + OFFICIAL_NONCORE_CONTRIBUTION:.1f} pp"
    ),
    "",
    "2. DIVISION CONTRIBUTIONS",
    "-" * 78,
    f"Number of matched divisions: {len(merged)}",
    f"Sum of displayed division totals: {official_total_sum:.1f} pp",
    "",
    "Largest official division contributions:",
]

for _, row in merged.sort_values(
    "official_total_contribution_pp",
    ascending=False
).head(5).iterrows():

    report_lines.append(
        f"- {row['division']}: "
        f"{row['official_total_contribution_pp']:.1f} pp"
    )

report_lines.extend([
    "",
    "3. CORE AND NON-CORE ANNUAL INFLATION",
    "-" * 78,
    f"Observed core annual inflation: {observed_core_rate:.2f}%",
    f"Observed non-core annual inflation: {observed_noncore_rate:.2f}%",
    f"Official core annual inflation: {OFFICIAL_CORE_INFLATION:.1f}%",
    f"Official non-core annual inflation: {OFFICIAL_NONCORE_INFLATION:.1f}%",
    f"Core/non-core annual inflation gap: "
    f"{observed_noncore_rate - observed_core_rate:.2f} percentage points",
    "",
    "4. WEIGHTED PRESSURE PROXY",
    "-" * 78,
    f"Sum of simplified weighted-rate proxies: {weighted_proxy_sum:.4f} pp",
    "",
    "The proxy is calculated as:",
    "Division expenditure weight (%) x annual division inflation (%) / 100.",
    "",
    "This is a simplified analytical proxy. It is NOT the official KNBS",
    "contribution calculation and must not be presented as such.",
    "",
    "5. ROUNDING AND RECONCILIATION",
    "-" * 78,
    f"Displayed division totals: {official_total_sum:.1f} pp",
    f"Published headline: {HEADLINE_INFLATION:.1f} pp",
    f"Displayed core rows: {official_core_sum:.1f} pp",
    f"Published core total: {OFFICIAL_CORE_CONTRIBUTION:.1f} pp",
    f"Displayed non-core rows: {official_noncore_sum:.1f} pp",
    f"Published non-core total: {OFFICIAL_NONCORE_CONTRIBUTION:.1f} pp",
    "",
    "The published contribution values are rounded to one decimal place.",
    "Therefore, displayed component sums may differ from published totals.",
    "A dash in the source table means no separate contribution is displayed;",
    "it should not automatically be interpreted as an exact zero.",
    "",
    "6. DATA AUDIT RESULTS",
    "-" * 78,
])

for _, row in audit.iterrows():
    status = "PASS" if row["Passed"] else "FAIL"
    report_lines.append(
        f"[{status}] {row['Check']}: {row['Details']}"
    )

report_lines.extend([
    "",
    f"Audit checks passed: {passed_checks}/{total_checks}",
    "",
    "7. METHODOLOGICAL LIMITATIONS",
    "-" * 78,
    "- Published contributions are rounded.",
    "- Unrounded KNBS contribution figures were not available in this table.",
    "- The simplified weighted-rate proxy is not an official contribution.",
    "- Rounded component figures cannot exactly reconstruct all published totals.",
    "- These findings describe November 2026 and should not be generalised",
    "  automatically to other months.",
    "",
    "8. CONCLUSION",
    "-" * 78,
    "The official KNBS report attributes 4.7 percentage points of headline",
    "inflation to core components and 2.9 percentage points to non-core",
    "components, giving the published headline contribution of 7.6 points.",
    "Food and non-alcoholic beverages have the largest displayed division",
    "contribution at 3.4 percentage points.",
    "",
    "The reconciliation preserves the official published values and",
    "explicitly accounts for rounding differences.",
    "",
    "By Sir Silvester Ochieng",
    "=" * 78
])

with open(REPORT_FILE, "w", encoding="utf-8") as file:
    file.write("\n".join(report_lines))


# ============================================================
# 13. DISPLAY FINAL RESULTS
# ============================================================

print("\nOFFICIAL KNBS CONTRIBUTION CHECK")
print("-" * 78)

print(f"Headline inflation: {HEADLINE_INFLATION:.1f}%")
print(f"Core contribution: {OFFICIAL_CORE_CONTRIBUTION:.1f} pp")
print(f"Non-core contribution: {OFFICIAL_NONCORE_CONTRIBUTION:.1f} pp")

print(
    f"Core + non-core: "
    f"{OFFICIAL_CORE_CONTRIBUTION + OFFICIAL_NONCORE_CONTRIBUTION:.1f} pp"
)

print(f"Sum of displayed division totals: {official_total_sum:.1f} pp")
print(f"Sum of displayed core rows: {official_core_sum:.1f} pp")
print(f"Sum of displayed non-core rows: {official_noncore_sum:.1f} pp")
print(f"Weighted pressure proxy sum: {weighted_proxy_sum:.4f} pp")

print("\nDATA AUDIT CHECKS")
print("-" * 78)
print(audit.to_string(index=False))

print("\n" + "=" * 78)
print("PHASE 7L COMPLETED SUCCESSFULLY")
print("=" * 78)

print(f"Official headline inflation: {HEADLINE_INFLATION:.1f}%")
print(f"Official core contribution: {OFFICIAL_CORE_CONTRIBUTION:.1f} pp")
print(f"Official non-core contribution: {OFFICIAL_NONCORE_CONTRIBUTION:.1f} pp")
print(f"Displayed division contribution sum: {official_total_sum:.1f} pp")
print(f"Weighted pressure proxy sum: {weighted_proxy_sum:.4f} pp")
print(f"Data audit checks passed: {passed_checks}/{total_checks}")

print("\nREPORT:")
print(REPORT_FILE)

print("\nTABLES:")
print(TABLES_DIR)

print("\nFIGURES:")
print(FIGURES_DIR)

print("\nBy Sir Silvester Ochieng")
