
from pathlib import Path
import pandas as pd
import numpy as np

# =========================================================
# KENYA INFLATION INTELLIGENCE SYSTEM
# PHASE 7A: HISTORICAL DATA PREPARATION
# By Sir Silvester Ochieng
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CLEANED_DIR = PROCESSED_DIR / "cleaned"
REPORT_DIR = BASE_DIR / "reports"
TABLE_DIR = REPORT_DIR / "tables"

for folder in [CLEANED_DIR, REPORT_DIR, TABLE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

INPUT_FILE = (
    RAW_DIR /
    "kenya_cpi_cpi_values_2019-02-01_to_2026-11-01.csv"
)

OUTPUT_FILE = (
    CLEANED_DIR /
    "historical_overall_cpi_cleaned.csv"
)

REPORT_FILE = (
    REPORT_DIR /
    "historical_data_validation_report.txt"
)

EXPECTED_START = pd.Timestamp("2019-02-01")
EXPECTED_END = pd.Timestamp("2026-11-01")

print("=" * 70)
print("KENYA INFLATION INTELLIGENCE SYSTEM")
print("PHASE 7A: HISTORICAL DATA PREPARATION")
print("=" * 70)

# ---------------------------------------------------------
# 1. LOAD ORIGINAL DATA
# ---------------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Historical CSV not found: {INPUT_FILE}\n"
        "Place the original downloaded CSV in data/raw."
    )

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "Period",
    "Series",
    "Value",
    "Monthly Change (%)",
    "Annual Change (%)",
    "Category",
    "Region",
    "Data Type"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# ---------------------------------------------------------
# 2. CLEAN DATA TYPES
# ---------------------------------------------------------

df["Period"] = pd.to_datetime(
    df["Period"], errors="coerce"
)

numeric_columns = [
    "Value",
    "Monthly Change (%)",
    "Annual Change (%)"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    )

text_columns = [
    "Series",
    "Category",
    "Region",
    "Data Type"
]

for col in text_columns:
    df[col] = df[col].astype("string").str.strip()

df = df.sort_values("Period").reset_index(drop=True)

# ---------------------------------------------------------
# 3. BASIC VALIDATION
# ---------------------------------------------------------

checks = []

def record_check(name, passed, detail):
    checks.append({
        "Check": name,
        "Status": "PASS" if passed else "FAIL",
        "Details": detail
    })

expected_dates = pd.date_range(
    EXPECTED_START,
    EXPECTED_END,
    freq="MS"
)

actual_dates = pd.DatetimeIndex(
    df["Period"].dropna().sort_values().unique()
)

missing_dates = expected_dates.difference(actual_dates)
extra_dates = actual_dates.difference(expected_dates)

record_check(
    "Expected observation count",
    len(df) == len(expected_dates),
    f"Found {len(df)} rows; expected {len(expected_dates)}."
)

record_check(
    "Monthly date continuity",
    len(missing_dates) == 0 and len(extra_dates) == 0,
    f"Missing months: {len(missing_dates)}; "
    f"unexpected months: {len(extra_dates)}."
)

record_check(
    "No duplicate dates",
    not df["Period"].duplicated().any(),
    f"Duplicate dates: {df['Period'].duplicated().sum()}."
)

record_check(
    "No missing dates",
    df["Period"].notna().all(),
    f"Missing date values: {df['Period'].isna().sum()}."
)

record_check(
    "No missing CPI index values",
    df["Value"].notna().all(),
    f"Missing CPI values: {df['Value'].isna().sum()}."
)

record_check(
    "Positive CPI index values",
    (df["Value"].dropna() > 0).all(),
    "CPI index values must be positive."
)

record_check(
    "Single national overall CPI series",
    (
        df["Series"].nunique() == 1
        and df["Category"].nunique() == 1
        and df["Region"].nunique() == 1
    ),
    "Checks consistency of series, category and region."
)

# ---------------------------------------------------------
# 4. RECALCULATE INFLATION RATES
# ---------------------------------------------------------

df["Monthly Change Recalculated (%)"] = (
    df["Value"].pct_change() * 100
)

df["Annual Change Recalculated (%)"] = (
    df["Value"].pct_change(12) * 100
)

# Compare downloaded values with recalculated values.
monthly_difference = (
    df["Monthly Change (%)"]
    - df["Monthly Change Recalculated (%)"]
).abs()

annual_difference = (
    df["Annual Change (%)"]
    - df["Annual Change Recalculated (%)"]
).abs()

monthly_valid = (
    monthly_difference.dropna().le(0.000001).all()
)

annual_valid = (
    annual_difference.dropna().le(0.000001).all()
)

record_check(
    "Monthly inflation calculation",
    monthly_valid,
    "Downloaded monthly changes compared with "
    "percentage changes calculated from CPI."
)

record_check(
    "Annual inflation calculation",
    annual_valid,
    "Downloaded annual changes compared with "
    "12-month percentage changes calculated from CPI."
)

# ---------------------------------------------------------
# 5. CREATE FINAL CLEAN DATASET
# ---------------------------------------------------------

cleaned = df[
    [
        "Period",
        "Value",
        "Monthly Change Recalculated (%)",
        "Annual Change Recalculated (%)",
        "Series",
        "Category",
        "Region",
        "Data Type"
    ]
].copy()

cleaned = cleaned.rename(columns={
    "Period": "date",
    "Value": "overall_cpi",
    "Monthly Change Recalculated (%)": "monthly_change_pct",
    "Annual Change Recalculated (%)": "annual_inflation_yoy_pct",
    "Series": "series",
    "Category": "category",
    "Region": "region",
    "Data Type": "data_type"
})

cleaned.to_csv(OUTPUT_FILE, index=False)

# ---------------------------------------------------------
# 6. SUMMARY STATISTICS
# ---------------------------------------------------------

summary = cleaned[
    [
        "overall_cpi",
        "monthly_change_pct",
        "annual_inflation_yoy_pct"
    ]
].describe()

summary.to_csv(
    TABLE_DIR / "historical_cpi_descriptive_statistics.csv"
)

# Save all validation checks.
checks_df = pd.DataFrame(checks)

checks_df.to_csv(
    TABLE_DIR / "historical_data_validation_checks.csv",
    index=False
)

# ---------------------------------------------------------
# 7. GENERATE REPORT
# ---------------------------------------------------------

passed = sum(
    check["Status"] == "PASS"
    for check in checks
)

failed = len(checks) - passed

with open(REPORT_FILE, "w", encoding="utf-8") as report:

    report.write(
        "KENYA INFLATION INTELLIGENCE SYSTEM\n"
    )
    report.write(
        "PHASE 7A: HISTORICAL DATA PREPARATION\n"
    )
    report.write("=" * 65 + "\n\n")

    report.write(
        f"Total observations: {len(cleaned)}\n"
    )
    report.write(
        f"Start date: {cleaned['date'].min().date()}\n"
    )
    report.write(
        f"End date: {cleaned['date'].max().date()}\n"
    )

    report.write(
        f"Validation checks passed: {passed}\n"
    )
    report.write(
        f"Validation checks failed: {failed}\n\n"
    )

    report.write("VALIDATION RESULTS\n")
    report.write(checks_df.to_string(index=False))

    report.write("\n\nDESCRIPTIVE STATISTICS\n")
    report.write(summary.to_string())

    report.write(
        "\n\nIMPORTANT DATA LIMITATION\n"
        "Structural and arithmetic checks do not independently "
        "verify the historical figures against every original "
        "KNBS publication. Source-level verification is still "
        "required before final research conclusions.\n"
    )

    report.write(
        "\nBy Sir Silvester Ochieng\n"
    )

# ---------------------------------------------------------
# 8. FINAL RESULTS
# ---------------------------------------------------------

print("\nVALIDATION RESULTS")
print(checks_df.to_string(index=False))

print("\nDESCRIPTIVE STATISTICS")
print(summary.round(3).to_string())

print("\n" + "=" * 70)

if failed == 0:
    print("PHASE 7A COMPLETED SUCCESSFULLY")
else:
    print("PHASE 7A COMPLETED WITH VALIDATION FAILURES")
    print("Review the validation report before modelling.")

print("=" * 70)

print(f"\nClean dataset: {OUTPUT_FILE}")
print(f"Validation report: {REPORT_FILE}")
print(f"Validation tables: {TABLE_DIR}")

print("\nBy Sir Silvester Ochieng")
