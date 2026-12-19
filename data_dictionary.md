# DATA DICTIONARY
## Kenya Cost of Living and Inflation Intelligence System
### By Sir Silvester Ochieng

## 1. Project overview

This document describes the principal datasets used in the Kenya Cost of Living and Inflation Intelligence System. The project examines Kenyan consumer price trends from February 2019 to November 2026 and provides conditional forecasts.

## 2. Historical overall CPI dataset

File: `data/processed/cleaned/historical_overall_cpi_cleaned.csv`

| Variable | Description |
|---|---|
| Period | Monthly observation date |
| Series | CPI series identifier or description |
| Value | Consumer Price Index value |
| Monthly Change (%) | Percentage change from the previous month |
| Annual Change (%) | Percentage change compared with the same month in the previous year |
| Category | Dataset category |
| Region | Geographic coverage, where supplied |
| Data Type | Type of observation |

The CPI index measures changes in the price level relative to the February 2019 base period. It is not itself an inflation percentage.

## 3. Core and non-core inflation dataset

File: `data/processed/cleaned/core_noncore_cleaned.csv`

Contains monthly core and non-core inflation observations used to examine differences between more persistent price movements and more volatile components.

Consult the source CSV headers for the exact field names and definitions. Do not interpret an absent or unreported value as zero.

## 4. CPI divisions dataset

File: `data/processed/cleaned/divisions_cleaned.csv`

Contains November 2026 inflation information for CPI expenditure divisions. It supports comparisons of annual price changes across areas of household expenditure, such as food, housing and transport.

## 5. Commodity prices dataset

File: `data/processed/cleaned/commodities_cleaned.csv`

Contains selected commodity-level price information used to identify products with notable price increases or decreases.

Commodity-level movements should not be interpreted as equivalent to the overall inflation rate.

## 6. Integrated monthly dataset

File: `data/processed/integrated/kenya_master_monthly_dataset.csv`

Combines the historical monthly CPI information with the available analytical variables. It contains 94 observed monthly records covering February 2019 to November 2026.

## 7. Forecast dataset

File: `data/processed/integrated/kenya_forecast_dataset.csv`

Contains 12 forecast months following the observed period.

| Variable | Description |
|---|---|
| Date | Forecast month |
| Baseline_CPI | Baseline forecast CPI index |
| Lower_80 | Lower 80% forecast interval for CPI |
| Upper_80 | Upper 80% forecast interval for CPI |
| Lower_95 | Lower 95% forecast interval for CPI |
| Upper_95 | Upper 95% forecast interval for CPI |
| Baseline_Monthly_Growth_pct | Forecast monthly CPI growth percentage |
| Annual_Inflation_pct | Forecast annual inflation percentage |
| Annual_Inflation_Lower_95_pct | Lower 95% interval for annual inflation |
| Annual_Inflation_Upper_95_pct | Upper 95% interval for annual inflation |

Forecasts are conditional model estimates, not official KNBS projections.

## 8. Observed and forecast timeline

File: `data/processed/integrated/kenya_observed_and_forecast_timeline.csv`

Combines observed historical information and future forecast records to support continuous visualisation. Observed values and forecast values must remain distinguishable.

## 9. Division and commodity analytical datasets

- `kenya_division_inflation_dataset.csv`: division-level inflation information.
- `kenya_commodity_price_dataset.csv`: selected commodity-level price information.

## 10. Important interpretation notes

1. CPI index values and inflation percentages are different measures.
2. Annual inflation compares prices with the same period in the previous year.
3. Monthly inflation compares prices with the preceding month.
4. CPI represents a weighted national consumption basket and may not reflect every household's individual experience.
5. Correlation does not establish causation.
6. Weighted contribution proxies calculated from published rates and weights are not substitutes for official KNBS contribution figures.
7. Published figures may differ slightly when added because of rounding.
8. Forecast intervals describe model uncertainty and should not be treated as guarantees.

## 11. Data sources

Primary source: Kenya National Bureau of Statistics (KNBS), Consumer Price Indices and Inflation Reports and the KNBS CPI data explorer.

The November 2026 KNBS report and the historical CPI export are retained in the project's `data/raw/` directory.

**Prepared by: Sir Silvester Ochieng**
