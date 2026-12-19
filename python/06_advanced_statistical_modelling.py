
"""
KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM
PHASE 6: ADVANCED STATISTICAL MODELLING

Research model:
Headline Inflation = β0 + β1(Core Inflation)
                   + β2(Non-core Inflation) + error

Author: By Sir Silvester Ochieng
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

from statsmodels.stats.diagnostic import (
    het_breuschpagan,
    acorr_breusch_godfrey
)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson
from scipy.stats import shapiro

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed" / "cleaned"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
TABLE_DIR = REPORT_DIR / "tables"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

HEADLINE_FILE = DATA_DIR / "overall_cpi_cleaned.csv"
CORE_FILE = DATA_DIR / "core_noncore_cleaned.csv"

REPORT_FILE = REPORT_DIR / "advanced_modelling_report.txt"

print("=" * 70)
print("KENYA INFLATION INTELLIGENCE SYSTEM")
print("PHASE 6: ADVANCED STATISTICAL MODELLING")
print("=" * 70)

# ---------------------------------------------------------
# 2. CHECK AND LOAD DATA
# ---------------------------------------------------------

print("\n[1] LOADING DATASETS")

for file in [HEADLINE_FILE, CORE_FILE]:
    if not file.exists():
        raise FileNotFoundError(
            f"Required dataset not found: {file}"
        )

headline = pd.read_csv(HEADLINE_FILE)
core = pd.read_csv(CORE_FILE)

required_headline = [
    "date",
    "headline_inflation_yoy_pct"
]

required_core = [
    "date",
    "core_inflation_yoy_pct",
    "non_core_inflation_yoy_pct"
]

for column in required_headline:
    if column not in headline.columns:
        raise ValueError(
            f"Missing column in headline dataset: {column}"
        )

for column in required_core:
    if column not in core.columns:
        raise ValueError(
            f"Missing column in core dataset: {column}"
        )

headline["date"] = pd.to_datetime(
    headline["date"], errors="coerce"
)

core["date"] = pd.to_datetime(
    core["date"], errors="coerce"
)

headline["headline_inflation_yoy_pct"] = pd.to_numeric(
    headline["headline_inflation_yoy_pct"],
    errors="coerce"
)

core["core_inflation_yoy_pct"] = pd.to_numeric(
    core["core_inflation_yoy_pct"],
    errors="coerce"
)

core["non_core_inflation_yoy_pct"] = pd.to_numeric(
    core["non_core_inflation_yoy_pct"],
    errors="coerce"
)

data = pd.merge(
    headline[required_headline],
    core[required_core],
    on="date",
    how="inner",
    validate="one_to_one"
)

data = data.dropna().sort_values("date").reset_index(drop=True)

if len(data) < 8:
    raise ValueError(
        "Insufficient complete observations for this exploratory model."
    )

if data.duplicated(subset=["date"]).any():
    raise ValueError("Duplicate dates detected after merging.")

data.to_csv(
    TABLE_DIR / "phase6_model_dataset.csv",
    index=False
)

print("Datasets loaded and merged successfully.")
print(f"Matched observations: {len(data)}")
print(
    f"Period: {data['date'].min().date()} "
    f"to {data['date'].max().date()}"
)

# ---------------------------------------------------------
# 3. DEFINE THE REGRESSION MODEL
# ---------------------------------------------------------

print("\n[2] MULTIPLE LINEAR REGRESSION")

y = data["headline_inflation_yoy_pct"]

X = data[
    [
        "core_inflation_yoy_pct",
        "non_core_inflation_yoy_pct"
    ]
]

X = sm.add_constant(X)

ordinary_model = sm.OLS(y, X).fit()

# HC3 robust standard errors provide a useful sensitivity
# analysis when heteroscedasticity may be present.
robust_model = ordinary_model.get_robustcov_results(
    cov_type="HC3"
)

print("\nORDINARY OLS MODEL")
print(ordinary_model.summary())

print("\nOLS MODEL WITH HC3 ROBUST STANDARD ERRORS")
print(robust_model.summary())

# ---------------------------------------------------------
# 4. MODEL PERFORMANCE
# ---------------------------------------------------------

print("\n[3] MODEL PERFORMANCE")

r_squared = ordinary_model.rsquared
adjusted_r_squared = ordinary_model.rsquared_adj
rmse = np.sqrt(np.mean(ordinary_model.resid ** 2))
mae = np.mean(np.abs(ordinary_model.resid))

performance = pd.DataFrame({
    "Metric": [
        "R-squared",
        "Adjusted R-squared",
        "RMSE",
        "MAE",
        "Observations"
    ],
    "Value": [
        r_squared,
        adjusted_r_squared,
        rmse,
        mae,
        len(data)
    ]
})

performance.to_csv(
    TABLE_DIR / "phase6_model_performance.csv",
    index=False
)

print(performance.to_string(index=False))

# ---------------------------------------------------------
# 5. REGRESSION COEFFICIENTS
# ---------------------------------------------------------

print("\n[4] REGRESSION COEFFICIENTS")

confidence_intervals = ordinary_model.conf_int()

coefficients = pd.DataFrame({
    "Variable": ordinary_model.params.index,
    "Coefficient": ordinary_model.params.values,
    "P_Value": ordinary_model.pvalues.values,
    "Lower_95_CI": confidence_intervals.iloc[:, 0].values,
    "Upper_95_CI": confidence_intervals.iloc[:, 1].values
})

coefficients.to_csv(
    TABLE_DIR / "phase6_regression_coefficients.csv",
    index=False
)

print(coefficients.to_string(index=False))

# ---------------------------------------------------------
# 6. MULTICOLLINEARITY CHECK
# ---------------------------------------------------------

print("\n[5] MULTICOLLINEARITY CHECK")

vif_data = pd.DataFrame({
    "Variable": X.columns,
    "VIF": [
        variance_inflation_factor(
            X.values, i
        )
        for i in range(X.shape[1])
    ]
})

vif_data.to_csv(
    TABLE_DIR / "phase6_vif_results.csv",
    index=False
)

print(vif_data.to_string(index=False))

# ---------------------------------------------------------
# 7. RESIDUAL ANALYSIS
# ---------------------------------------------------------

print("\n[6] RESIDUAL ANALYSIS")

residuals = ordinary_model.resid
fitted = ordinary_model.fittedvalues

shapiro_stat, shapiro_p = shapiro(residuals)

dw_stat = durbin_watson(residuals)

bp_test = het_breuschpagan(
    residuals,
    ordinary_model.model.exog
)

bp_lm_stat, bp_lm_p, bp_f_stat, bp_f_p = bp_test

# Breusch-Godfrey test for serial correlation.
# A small number of lags is appropriate for this short series.
bg_lags = min(2, max(1, len(data) // 5))

try:
    bg_test = acorr_breusch_godfrey(
        ordinary_model,
        nlags=bg_lags
    )
    bg_lm_stat, bg_lm_p = bg_test[0], bg_test[1]
except Exception:
    bg_lm_stat, bg_lm_p = np.nan, np.nan

diagnostics = pd.DataFrame({
    "Diagnostic": [
        "Shapiro-Wilk normality test",
        "Breusch-Pagan heteroscedasticity test",
        "Durbin-Watson statistic",
        "Breusch-Godfrey serial correlation test"
    ],
    "Statistic": [
        shapiro_stat,
        bp_lm_stat,
        dw_stat,
        bg_lm_stat
    ],
    "P_Value": [
        shapiro_p,
        bp_lm_p,
        np.nan,
        bg_lm_p
    ]
})

diagnostics.to_csv(
    TABLE_DIR / "phase6_model_diagnostics.csv",
    index=False
)

print(diagnostics.to_string(index=False))

# ---------------------------------------------------------
# 8. SAVE RESIDUAL DATA
# ---------------------------------------------------------

residual_table = pd.DataFrame({
    "date": data["date"],
    "actual_headline_inflation": y,
    "predicted_headline_inflation": fitted,
    "residual": residuals
})

residual_table.to_csv(
    TABLE_DIR / "phase6_residual_analysis.csv",
    index=False
)

# ---------------------------------------------------------
# 9. VISUALISATIONS
# ---------------------------------------------------------

print("\n[7] GENERATING MODEL DIAGNOSTIC CHARTS")

# Chart 1: Actual vs predicted values
plt.figure(figsize=(10, 6))

plt.scatter(
    y,
    fitted,
    alpha=0.8,
    label="Observations"
)

minimum = min(y.min(), fitted.min())
maximum = max(y.max(), fitted.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect prediction"
)

plt.xlabel("Actual Headline Inflation (%)")
plt.ylabel("Predicted Headline Inflation (%)")
plt.title("Actual vs Predicted Headline Inflation")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "08_actual_vs_predicted.png",
    dpi=300
)

plt.close()

# Chart 2: Residuals vs fitted values
plt.figure(figsize=(10, 6))

plt.scatter(
    fitted,
    residuals,
    alpha=0.8
)

plt.axhline(
    0,
    linestyle="--"
)

plt.xlabel("Fitted Values")
plt.ylabel("Residuals")
plt.title("Residuals vs Fitted Values")
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "09_residuals_vs_fitted.png",
    dpi=300
)

plt.close()

# Chart 3: Residual distribution
plt.figure(figsize=(10, 6))

plt.hist(
    residuals,
    bins=6,
    edgecolor="black"
)

plt.xlabel("Residual")
plt.ylabel("Frequency")
plt.title("Distribution of Regression Residuals")
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "10_residual_distribution.png",
    dpi=300
)

plt.close()

# Chart 4: Q-Q plot
fig = sm.qqplot(
    residuals,
    line="45",
    fit=True
)

plt.title("Normal Q-Q Plot of Regression Residuals")
plt.tight_layout()

fig.savefig(
    FIGURE_DIR / "11_residual_qq_plot.png",
    dpi=300
)

plt.close()

# Chart 5: Actual and predicted inflation over time
plt.figure(figsize=(12, 6))

plt.plot(
    data["date"],
    y,
    marker="o",
    label="Actual headline inflation"
)

plt.plot(
    data["date"],
    fitted,
    marker="s",
    linestyle="--",
    label="Model fitted values"
)

plt.xlabel("Date")
plt.ylabel("Inflation (%)")
plt.title("Actual vs Model-Fitted Headline Inflation")
plt.legend()
plt.xticks(rotation=45)
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "12_inflation_actual_vs_fitted_time.png",
    dpi=300
)

plt.close()

# ---------------------------------------------------------
# 10. INTERPRETATION
# ---------------------------------------------------------

print("\n[8] GENERATING STATISTICAL INTERPRETATION")

if r_squared >= 0.70:
    fit_description = "The model explains a relatively large share of sample variation."
elif r_squared >= 0.40:
    fit_description = "The model explains a moderate share of sample variation."
else:
    fit_description = "The model explains a relatively small share of sample variation."

if shapiro_p < 0.05:
    normality_result = (
        "The Shapiro-Wilk test rejects residual normality "
        "at the 5% level."
    )
else:
    normality_result = (
        "The Shapiro-Wilk test does not reject residual "
        "normality at the 5% level."
    )

if bp_lm_p < 0.05:
    hetero_result = (
        "The Breusch-Pagan test indicates evidence of "
        "heteroscedasticity at the 5% level."
    )
else:
    hetero_result = (
        "The Breusch-Pagan test does not identify "
        "significant heteroscedasticity at the 5% level."
    )

if np.isfinite(bg_lm_p):
    if bg_lm_p < 0.05:
        serial_result = (
            "The Breusch-Godfrey test indicates evidence "
            "of serial correlation at the 5% level."
        )
    else:
        serial_result = (
            "The Breusch-Godfrey test does not identify "
            "significant serial correlation at the 5% level."
        )
else:
    serial_result = (
        "The serial correlation test could not be calculated."
    )

interpretation = f"""
MODEL INTERPRETATION

R-squared: {r_squared:.4f}
Adjusted R-squared: {adjusted_r_squared:.4f}

{fit_description}

RMSE: {rmse:.4f}
MAE: {mae:.4f}

RESIDUAL DIAGNOSTICS

Shapiro-Wilk p-value: {shapiro_p:.4f}
{normality_result}

Breusch-Pagan p-value: {bp_lm_p:.4f}
{hetero_result}

Durbin-Watson statistic: {dw_stat:.4f}

Breusch-Godfrey p-value: {bg_lm_p:.4f}
{serial_result}

IMPORTANT INTERPRETATION LIMITATIONS

1. The dataset contains only {len(data)} observations.
2. Headline inflation is related to the CPI components
   represented by core and non-core inflation.
3. This relationship does not establish causation.
4. Multicollinearity may make individual regression
   coefficients unstable.
5. Monthly observations may not be independent.
6. Diagnostic tests have limited power with such a small
   sample.
7. This model is exploratory and is not suitable for
   dependable future inflation forecasting.
8. A longer, verified monthly KNBS dataset is required
   before developing a forecasting model.

RESEARCH CREDIT
By Sir Silvester Ochieng
"""

# ---------------------------------------------------------
# 11. SAVE FULL REPORT
# ---------------------------------------------------------

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as report:

    report.write(
        "KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM\n"
    )

    report.write(
        "PHASE 6: ADVANCED STATISTICAL MODELLING\n"
    )

    report.write("=" * 70 + "\n\n")

    report.write("RESEARCH MODEL\n")

    report.write(
        "Headline Inflation = β0 + β1(Core Inflation) "
        "+ β2(Non-core Inflation) + error\n\n"
    )

    report.write("OBSERVATIONS\n")

    report.write(
        f"Number of observations: {len(data)}\n"
    )

    report.write(
        f"Start date: {data['date'].min().date()}\n"
    )

    report.write(
        f"End date: {data['date'].max().date()}\n\n"
    )

    report.write("ORDINARY OLS MODEL SUMMARY\n")

    report.write(
        ordinary_model.summary().as_text()
    )

    report.write("\n\nHC3 ROBUST MODEL SUMMARY\n")

    report.write(
        robust_model.summary().as_text()
    )

    report.write("\n\nMODEL PERFORMANCE\n")

    report.write(
        performance.to_string(index=False)
    )

    report.write("\n\nREGRESSION COEFFICIENTS\n")

    report.write(
        coefficients.to_string(index=False)
    )

    report.write("\n\nMULTICOLLINEARITY RESULTS\n")

    report.write(
        vif_data.to_string(index=False)
    )

    report.write("\n\nMODEL DIAGNOSTICS\n")

    report.write(
        diagnostics.to_string(index=False)
    )

    report.write("\n\n")

    report.write(interpretation)

# ---------------------------------------------------------
# 12. COMPLETION
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("PHASE 6 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nGenerated tables:")
print(TABLE_DIR)

print("\nGenerated diagnostic charts:")
print(FIGURE_DIR)

print("\nStatistical report:")
print(REPORT_FILE)

print("\nBy Sir Silvester Ochieng")
