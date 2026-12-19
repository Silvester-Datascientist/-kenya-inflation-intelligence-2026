
# ============================================================
# PROJECT: KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM
# TASK: DATA CLEANING AND PREPARATION
# AUTHOR: Sir Silvester Ochieng Opondo
# INSTITUTION: The Cooperative University of Kenya
# ============================================================

import pandas as pd
from pathlib import Path

# ------------------------------------------------------------
# 1. PROJECT DIRECTORIES
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data" / "processed"

CLEAN_DIR = DATA_DIR / "cleaned"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)

REPORT_DIR = PROJECT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. DATASET FILES
# ------------------------------------------------------------

files = {
    "overall_cpi": "kenya_overall_cpi_nov2025_nov2026.csv",
    "divisions": "kenya_cpi_divisions_november_2026.csv",
    "core_noncore": "kenya_core_noncore_nov2025_nov2026.csv",
    "commodities": "kenya_selected_commodity_prices_nov2026.csv"
}

# Numerical columns for each dataset
numeric_columns = {
    "overall_cpi": [
        "overall_cpi",
        "headline_inflation_yoy_pct"
    ],

    "divisions": [
        "weight_pct",
        "cpi_change_mom_pct",
        "cpi_change_yoy_pct"
    ],

    "core_noncore": [
        "core_index",
        "core_inflation_yoy_pct",
        "non_core_index",
        "non_core_inflation_yoy_pct"
    ],

    "commodities": [
        "average_price_nov2025_ksh",
        "average_price_oct2026_ksh",
        "average_price_nov2026_ksh",
        "price_change_mom_pct",
        "price_change_yoy_pct"
    ]
}

# Date columns
date_columns = {
    "overall_cpi": ["date"],
    "divisions": ["reference_month"],
    "core_noncore": ["date"],
    "commodities": []
}

# ------------------------------------------------------------
# 3. INITIALISE CLEANING REPORT
# ------------------------------------------------------------

report = []

print("=" * 70)
print("KENYA INFLATION INTELLIGENCE SYSTEM")
print("DATA CLEANING AND PREPARATION")
print("By Sir Silvester Ochieng Opondo")
print("=" * 70)

# ------------------------------------------------------------
# 4. CLEAN EACH DATASET
# ------------------------------------------------------------

for dataset_name, filename in files.items():

    print(f"\nPROCESSING DATASET: {dataset_name.upper()}")
    print("-" * 60)

    file_path = DATA_DIR / filename

    if not file_path.exists():
        print(f"ERROR: File not found: {filename}")
        report.append(
            f"{dataset_name}: FILE NOT FOUND - {filename}"
        )
        continue

    # Load original data
    df = pd.read_csv(file_path)

    original_rows = len(df)
    original_columns = len(df.columns)

    print("Original shape:", df.shape)

    # --------------------------------------------------------
    # A. STANDARDISE TEXT COLUMNS
    # --------------------------------------------------------

    text_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in text_columns:

        df[column] = df[column].astype("string").str.strip()

    print("Text columns standardised.")

    # --------------------------------------------------------
    # B. CONVERT NUMERICAL COLUMNS
    # --------------------------------------------------------

    for column in numeric_columns[dataset_name]:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    print("Numerical columns converted.")

    # --------------------------------------------------------
    # C. CONVERT DATE COLUMNS
    # --------------------------------------------------------

    for column in date_columns[dataset_name]:

        if column in df.columns:

            parsed_dates = pd.to_datetime(
                df[column],
                format="%Y-%m",
                errors="coerce"
            )

            df[column] = parsed_dates.dt.strftime("%Y-%m")

    print("Date columns checked and standardised.")

    # --------------------------------------------------------
    # D. CHECK MISSING VALUES
    # --------------------------------------------------------

    missing_values = int(df.isnull().sum().sum())

    print("Missing values after conversion:", missing_values)

    # --------------------------------------------------------
    # E. CHECK DUPLICATED ROWS
    # --------------------------------------------------------

    duplicate_rows = int(df.duplicated().sum())

    print("Completely duplicated rows:", duplicate_rows)

    # We report duplicates but do not automatically delete them.

    # --------------------------------------------------------
    # F. IDENTIFY POTENTIAL OUTLIERS
    # --------------------------------------------------------

    outlier_report = []

    for column in numeric_columns[dataset_name]:

        if column not in df.columns:
            continue

        values = df[column].dropna()

        if len(values) < 4:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower_limit = q1 - (1.5 * iqr)
        upper_limit = q3 + (1.5 * iqr)

        outliers = (
            (values < lower_limit) |
            (values > upper_limit)
        ).sum()

        outlier_report.append(
            f"{column}: {int(outliers)} potential outliers"
        )

    print("Potential outlier checks completed.")

    # --------------------------------------------------------
    # G. SAVE CLEANED DATASET
    # --------------------------------------------------------

    output_filename = f"{dataset_name}_cleaned.csv"

    output_path = CLEAN_DIR / output_filename

    df.to_csv(output_path, index=False)

    print("Cleaned dataset saved:", output_path)
    print("Final shape:", df.shape)

    # --------------------------------------------------------
    # H. ADD RESULTS TO REPORT
    # --------------------------------------------------------

    report.append(f"\nDATASET: {dataset_name.upper()}")
    report.append(f"Original rows: {original_rows}")
    report.append(f"Original columns: {original_columns}")
    report.append(f"Final rows: {len(df)}")
    report.append(f"Final columns: {len(df.columns)}")
    report.append(f"Missing values: {missing_values}")
    report.append(f"Completely duplicated rows: {duplicate_rows}")

    if outlier_report:

        report.append("Potential outliers:")

        for item in outlier_report:
            report.append(f"  - {item}")

    else:
        report.append("Potential outliers: Not assessed")

# ------------------------------------------------------------
# 5. GENERATE CLEANING REPORT
# ------------------------------------------------------------

report_path = REPORT_DIR / "data_cleaning_report.txt"

with open(report_path, "w", encoding="utf-8") as file:

    file.write(
        "KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM\n"
    )

    file.write("DATA CLEANING REPORT\n")
    file.write("By Sir Silvester Ochieng Opondo\n")
    file.write(
        "The Cooperative University of Kenya\n"
    )

    file.write("\n" + "=" * 60 + "\n")

    for item in report:
        file.write(item + "\n")

    file.write("\n" + "=" * 60 + "\n")
    file.write("END OF REPORT\n")

# ------------------------------------------------------------
# 6. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DATA CLEANING COMPLETED")
print("=" * 70)

print("Cleaned datasets directory:")
print(CLEAN_DIR)

print("\nCleaning report:")
print(report_path)

print("\nOriginal datasets were preserved.")
print("Potential outliers were identified, not deleted.")
print("\nBy Sir Silvester Ochieng Opondo")
print("=" * 70)
