
# ============================================================
# PROJECT: KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM
# TASK: DATA IMPORTATION AND INITIAL INSPECTION
# AUTHOR: Sir Silvester Ochieng Opondo
# INSTITUTION: The Cooperative University of Kenya
# ============================================================

import pandas as pd
from pathlib import Path

# 1. Locate the project and dataset folders
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "processed"

# 2. Define our four datasets
files = {
    "Overall CPI": "kenya_overall_cpi_nov2025_nov2026.csv",
    "CPI Divisions": "kenya_cpi_divisions_november_2026.csv",
    "Core and Non-Core": "kenya_core_noncore_nov2025_nov2026.csv",
    "Commodity Prices": "kenya_selected_commodity_prices_nov2026.csv"
}

# 3. Create an empty dictionary to store datasets
datasets = {}

print("=" * 65)
print("KENYA INFLATION INTELLIGENCE SYSTEM")
print("DATA IMPORTATION AND INSPECTION")
print("By Sir Silvester Ochieng Opondo")
print("=" * 65)

# 4. Load each CSV file
for name, filename in files.items():

    file_path = DATA_DIR / filename

    if not file_path.exists():
        print(f"\nERROR: Could not find {filename}")
        continue

    df = pd.read_csv(file_path)

    datasets[name] = df

    print(f"\nDATASET: {name}")
    print("-" * 50)

    # Display number of rows and columns
    print("Dataset shape:", df.shape)

    # Display column names
    print("\nColumn names:")
    print(df.columns.tolist())

    # Display first five records
    print("\nFirst five records:")
    print(df.head())

    # Check missing values
    print("\nMissing values:")
    print(df.isnull().sum())

    # Check data types
    print("\nData types:")
    print(df.dtypes)

print("\n" + "=" * 65)
print("DATA IMPORTATION COMPLETED")
print("By Sir Silvester Ochieng Opondo")
print("=" * 65)
