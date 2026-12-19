
# ============================================================
# PROJECT: KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM
# TASK: DATA VALIDATION AND QUALITY ASSURANCE
# AUTHOR: Sir Silvester Ochieng Opondo
# INSTITUTION: The Cooperative University of Kenya
# ============================================================

import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "processed"

# ------------------------------------------------------------
# 1. LOAD DATASETS
# ------------------------------------------------------------

overall = pd.read_csv(
    DATA_DIR / "kenya_overall_cpi_nov2025_nov2026.csv"
)

divisions = pd.read_csv(
    DATA_DIR / "kenya_cpi_divisions_november_2026.csv"
)

core = pd.read_csv(
    DATA_DIR / "kenya_core_noncore_nov2025_nov2026.csv"
)

commodities = pd.read_csv(
    DATA_DIR / "kenya_selected_commodity_prices_nov2026.csv"
)

passed = 0
failed = 0


# ------------------------------------------------------------
# 2. VALIDATION FUNCTIONS
# ------------------------------------------------------------

def check(description, condition):
    global passed, failed

    if condition:
        print(f"PASS: {description}")
        passed += 1
    else:
        print(f"FAIL: {description}")
        failed += 1


def close(actual, expected, tolerance=0.01):
    return abs(float(actual) - expected) <= tolerance


# ------------------------------------------------------------
# 3. PROJECT HEADER
# ------------------------------------------------------------

print("=" * 65)
print("KENYA INFLATION INTELLIGENCE SYSTEM")
print("DATA VALIDATION AND QUALITY ASSURANCE")
print("By Sir Silvester Ochieng Opondo")
print("=" * 65)


# ------------------------------------------------------------
# 4. OVERALL CPI VALIDATION
# ------------------------------------------------------------

print("\n1. OVERALL CPI DATASET")

check(
    "November 2026 record exists",
    (overall["date"] == "2026-11").any()
)

nov = overall[overall["date"] == "2026-11"]

if not nov.empty:
    row = nov.iloc[0]

    check(
        "November 2026 overall CPI = 158.30",
        close(row["overall_cpi"], 158.30)
    )

    check(
        "November 2026 headline inflation = 7.6%",
        close(row["headline_inflation_yoy_pct"], 7.6)
    )

check(
    "Overall CPI dates are unique",
    not overall["date"].duplicated().any()
)

check(
    "Overall CPI dates are ordered",
    overall["date"].is_monotonic_increasing
)


# ------------------------------------------------------------
# 5. CPI DIVISIONS VALIDATION
# ------------------------------------------------------------

print("\n2. CPI DIVISIONS DATASET")

expected_divisions = {
    "Food and Non-Alcoholic Beverages": 10.8,
    "Transport": 16.9,
    "Housing, Water, Electricity, Gas and Other Fuels": 4.0
}

for division_name, expected_value in expected_divisions.items():

    match = divisions[
        divisions["division"].str.strip().str.lower()
        == division_name.lower()
    ]

    if match.empty:
        check(f"{division_name} record exists", False)

    else:
        actual = match.iloc[0]["cpi_change_yoy_pct"]

        check(
            f"{division_name} annual inflation = {expected_value}%",
            close(actual, expected_value)
        )

check(
    "Division names are unique",
    not divisions["division"].duplicated().any()
)


# ------------------------------------------------------------
# 6. CORE AND NON-CORE VALIDATION
# ------------------------------------------------------------

print("\n3. CORE AND NON-CORE DATASET")

nov_core = core[core["date"] == "2026-11"]

check(
    "November 2026 core record exists",
    not nov_core.empty
)

if not nov_core.empty:

    row = nov_core.iloc[0]

    check(
        "Core index = 135.65",
        close(row["core_index"], 135.65)
    )

    check(
        "Core inflation = 4.6%",
        close(row["core_inflation_yoy_pct"], 4.6)
    )

    check(
        "Non-core index = 251.37",
        close(row["non_core_index"], 251.37)
    )

    check(
        "Non-core inflation = 15.5%",
        close(row["non_core_inflation_yoy_pct"], 15.5)
    )

check(
    "Core dataset dates are unique",
    not core["date"].duplicated().any()
)


# ------------------------------------------------------------
# 7. COMMODITY PRICE VALIDATION
# ------------------------------------------------------------

print("\n4. COMMODITY PRICE DATASET")

expected_prices = {
    "Sugar": 162.74,
    "Tomatoes": 110.58,
    "Beans": 190.45
}

for commodity_name, expected_price in expected_prices.items():

    match = commodities[
        commodities["commodity"].str.strip().str.lower()
        == commodity_name.lower()
    ]

    if match.empty:
        check(f"{commodity_name} record exists", False)

    else:
        actual = match.iloc[0]["average_price_nov2026_ksh"]

        check(
            f"{commodity_name} November price = KSh {expected_price}",
            close(actual, expected_price)
        )


# IMPORTANT:
# Some commodities may appear more than once because they have
# different quantities or measurement units.
# Therefore, validate the combination of commodity, quantity
# and unit instead of commodity names alone.

commodity_keys = ["commodity", "quantity", "unit"]

check(
    "Commodity, quantity and unit combinations are unique",
    not commodities.duplicated(subset=commodity_keys).any()
)


# ------------------------------------------------------------
# 8. GENERAL DATA QUALITY
# ------------------------------------------------------------

print("\n5. GENERAL DATA QUALITY")

datasets = {
    "Overall CPI": overall,
    "CPI Divisions": divisions,
    "Core and Non-Core": core,
    "Commodity Prices": commodities
}

for name, df in datasets.items():

    check(
        f"{name} has no missing values",
        not df.isnull().any().any()
    )

    check(
        f"{name} has no completely duplicated rows",
        not df.duplicated().any()
    )


# ------------------------------------------------------------
# 9. FINAL VALIDATION REPORT
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("VALIDATION SUMMARY")
print("=" * 65)

print("Checks passed:", passed)
print("Checks failed:", failed)

if failed == 0:

    print("\nALL CHECKS PASSED.")
    print("Datasets passed these validation checks.")

else:

    print("\nVALIDATION ISSUES DETECTED.")
    print("Investigate failures before proceeding to modelling.")

print("\nBy Sir Silvester Ochieng Opondo")
print("=" * 65)
