# PROJECT PROPOSAL
## KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM
### Statistical Analysis, Economic Modelling and Predictive Analytics (2019–2026)

**Researcher:** Sir Silvester Ochieng Opondo  
**Programme:** BSc Applied Statistics and Data Science  
**Institution:** The Cooperative University of Kenya

## 1. Background

Changes in consumer prices affect household purchasing power, expenditure decisions and the general cost of living. In Kenya, movements in food, housing, transport and other consumer expenditure divisions contribute differently to the overall inflation experience.

This project applies statistical analysis, economic interpretation and predictive modelling to Kenyan Consumer Price Index (CPI) data to investigate historical price movements and estimate possible future trends.

## 2. Problem statement

Households, researchers and decision-makers need accessible information about how consumer prices change over time, which expenditure divisions experience substantial price increases, and how historical inflation patterns may inform expectations about future price movements.

The project addresses this need through a reproducible analytical system combining historical CPI analysis, economic-driver comparisons, forecasting and interactive visualisation.

## 3. Main research question

How have changes in consumer prices affected the cost of living in Kenya, and can statistical and machine-learning models predict future inflation trends?

## 4. Specific objectives

1. Examine historical CPI and inflation trends in Kenya from February 2019 to November 2026.
2. Identify expenditure divisions and selected commodities experiencing notable price increases.
3. Examine relationships among food, housing, transport, core, non-core and headline inflation.
4. Analyse the contribution information published by KNBS.
5. Develop and evaluate time-series forecasting models.
6. Compare forecasting performance using chronological validation.
7. Develop an interactive dashboard for exploring historical observations, economic indicators and forecasts.

## 5. Data and sources

The study uses secondary data from the Kenya National Bureau of Statistics (KNBS), including historical CPI observations and the November 2026 Consumer Price Indices and Inflation Report.

The historical monthly dataset contains 94 observations covering February 2019 to November 2026.

Data preparation includes date validation, duplicate checks, missing-value checks, consistency checks and integration of analytical datasets.

## 6. Methodology

### 6.1 Data preparation
- Import and inspect source datasets.
- Standardise dates and variable formats.
- Check missing observations and duplicate records.
- Validate monthly and annual percentage changes where possible.
- Retain source information and document limitations.

### 6.2 Descriptive statistical analysis
- Calculate measures of central tendency and dispersion.
- Examine monthly and annual inflation trends.
- Compare expenditure divisions and selected commodities.
- Visualise historical CPI movements.

### 6.3 Statistical analysis
- Examine relationships among inflation indicators.
- Apply stationarity tests, including the Augmented Dickey-Fuller and KPSS tests.
- Investigate model residuals and possible structural changes.
- Interpret statistical findings within the limits of the available observations.

### 6.4 Forecasting
- Fit ARIMA and seasonal ARIMA models.
- Compare candidate models with naive benchmarks.
- Use chronological holdout and rolling-origin validation.
- Evaluate forecasts using MAE, RMSE and MAPE.
- Examine forecast intervals and model diagnostics.

### 6.5 Scenario analysis
Apply illustrative changes to forecast monthly growth assumptions to examine how alternative price-growth conditions could affect the projected CPI path. These scenarios are sensitivity exercises rather than official forecasts.

### 6.6 Dashboard development
Develop an interactive Streamlit dashboard containing:
- Executive overview.
- Historical inflation.
- Forecast analytics.
- Economic drivers.
- Commodity prices.
- Core versus non-core inflation.
- Data explorer.

## 7. Technologies

- Python
- Pandas and NumPy
- SciPy and Statsmodels
- Scikit-learn
- Matplotlib and Seaborn
- Plotly
- Streamlit
- R
- Git and GitHub

## 8. Expected outputs

1. Cleaned and validated analytical datasets.
2. Descriptive statistical summaries and visualisations.
3. Statistical tests and model diagnostic results.
4. Forecast evaluation and sensitivity analysis.
5. Integrated historical and forecast datasets.
6. Interactive Streamlit dashboard.
7. Reproducible source code and project documentation.
8. Final research report and presentation.

## 9. Limitations

- The analysis depends on the completeness and accuracy of available secondary data.
- Historical arithmetic validation does not independently authenticate every observation against original KNBS releases.
- CPI represents a weighted national basket and may not reflect every household's personal expenditure.
- Correlation does not establish causation.
- Forecasts are sensitive to model assumptions, parameter stability and unexpected economic developments.
- Forecasts are conditional estimates and are not official KNBS projections.
- Published contribution figures may not add exactly at the displayed precision because of rounding.

## 10. Significance

The project demonstrates how applied statistics, economic reasoning, time-series modelling and interactive data visualisation can be combined to study consumer price movements in Kenya.

It also provides a reproducible analytical resource for learning, research and informed discussion of inflation and the cost of living.

---

**Prepared by: Sir Silvester Ochieng Opondo**  
BSc Applied Statistics and Data Science  
The Cooperative University of Kenya
