
# ================================================================
# KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM
# Statistical Analysis | Economic Modelling | Predictive Analytics
# By Sir Silvester Ochieng
# ================================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# ------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------

st.set_page_config(
    page_title="Kenya Inflation Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed" / "integrated"

FILES = {
    "Historical CPI": "kenya_master_monthly_dataset.csv",
    "Forecast": "kenya_forecast_dataset.csv",
    "Observed & Forecast Timeline": "kenya_observed_and_forecast_timeline.csv",
    "Division Inflation": "kenya_division_inflation_dataset.csv",
    "Commodity Prices": "kenya_commodity_price_dataset.csv",
}

# ------------------------------------------------
# PROFESSIONAL THEME
# ------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F3F6FA;
    color: #17243A;
}

[data-testid="stHeader"] {
    background: rgba(243,246,250,0.95);
}

[data-testid="stSidebar"] {
    background: #101D35;
}

[data-testid="stSidebar"] * {
    color: #F3F7FC !important;
}

[data-testid="stSidebar"] hr {
    border-color: #34445E;
}

.main-title {
    color: #10213D;
    font-size: 2.1rem;
    font-weight: 800;
    margin-bottom: 0.1rem;
}

.subtitle {
    color: #475569;
    font-size: 0.94rem;
    margin-bottom: 1.2rem;
}

.section-title {
    color: #142947;
    font-size: 1.45rem;
    font-weight: 750;
    margin-top: 0.7rem;
    margin-bottom: 0.3rem;
}

.section-description {
    color: #475569;
    margin-bottom: 1.2rem;
}

.kpi-card {
    background: #FFFFFF;
    border: 1px solid #D5DEE9;
    border-radius: 13px;
    padding: 18px 19px;
    min-height: 118px;
    box-shadow: 0 3px 12px rgba(20,40,70,0.06);
}

.kpi-label {
    color: #475569;
    font-size: 0.78rem;
    font-weight: 650;
    text-transform: uppercase;
    letter-spacing: 0.045em;
}

.kpi-value {
    color: #10213D;
    font-size: 1.8rem;
    font-weight: 800;
    margin-top: 8px;
}

.kpi-note {
    color: #475569;
    font-size: 0.75rem;
    margin-top: 4px;
}

.info-card {
    background: #EAF3FA;
    border-left: 4px solid #087E8B;
    padding: 13px 16px;
    border-radius: 7px;
    color: #183B56;
    margin: 10px 0 16px 0;
}

.footer {
    text-align: center;
    color: #475569;
    border-top: 1px solid #DCE4ED;
    padding-top: 20px;
    margin-top: 35px;
    font-size: 0.82rem;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E1E8F0;
    border-radius: 10px;
}

.stTabs [data-baseweb="tab"] {
    font-weight: 650;
}

button[kind="primary"] {
    background: #087E8B;
}

/* Improve general text contrast */
.stMarkdown, .stText, label {
    color: #17243A;
}

/* Improve table text */
[data-testid="stDataFrame"] * {
    color: #17243A;
}

/* Improve selectbox and input text */
[data-baseweb="select"] *,
[data-baseweb="input"] * {
    color: #17243A;
}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------
# GENERAL HELPERS
# ------------------------------------------------

def find_column(df, candidates):
    """Find the first matching column, ignoring case."""
    lookup = {str(c).lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def numeric_column(df, candidates):
    col = find_column(df, candidates)
    if col is None:
        return None
    return pd.to_numeric(df[col], errors="coerce")


def format_number(value, decimals=2, suffix=""):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:,.{decimals}f}{suffix}"


def format_date(value):
    if pd.isna(value):
        return "N/A"
    return pd.Timestamp(value).strftime("%B %Y")


def add_kpi(label, value, note=""):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def section_heading(title, description):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="section-description">{description}</div>',
        unsafe_allow_html=True
    )


# ------------------------------------------------
# HIGH-CONTRAST PLOTLY CHART STYLE
# ------------------------------------------------

def style_chart(fig, height=430):
    """Apply readable high-contrast styling to every Plotly chart."""

    fig.update_layout(
        height=height,
        template="plotly_white",

        # White backgrounds
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",

        # General text
        font=dict(
            family="Arial, sans-serif",
            size=13,
            color="#17243A"
        ),

        # Chart title
        title=dict(
            font=dict(
                family="Arial, sans-serif",
                size=19,
                color="#10213D"
            ),
            x=0.02,
            xanchor="left"
        ),

        # Legend
        legend=dict(
            font=dict(
                size=12,
                color="#17243A"
            ),
            bgcolor="#FFFFFF",
            bordercolor="#CBD5E1",
            borderwidth=1,
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        ),

        # Hover information
        hoverlabel=dict(
            bgcolor="#10213D",
            font=dict(
                color="#FFFFFF",
                size=13,
                family="Arial, sans-serif"
            ),
            bordercolor="#10213D"
        ),

        # Margins
        margin=dict(
            l=55,
            r=55,
            t=85,
            b=65
        )
    )

    # X-axis
    fig.update_xaxes(
        title_font=dict(
            size=14,
            color="#17243A"
        ),
        tickfont=dict(
            size=12,
            color="#334155"
        ),
        showgrid=False,
        showline=True,
        linecolor="#94A3B8",
        linewidth=1,
        zerolinecolor="#CBD5E1",
        automargin=True
    )

    # Y-axis
    fig.update_yaxes(
        title_font=dict(
            size=14,
            color="#17243A"
        ),
        tickfont=dict(
            size=12,
            color="#334155"
        ),
        showgrid=True,
        gridcolor="#E2E8F0",
        showline=True,
        linecolor="#94A3B8",
        linewidth=1,
        zerolinecolor="#CBD5E1",
        automargin=True
    )

    # Colour-scale labels
    fig.update_coloraxes(
        colorbar=dict(
            tickfont=dict(
                color="#17243A",
                size=11
            ),
            title_font=dict(
                color="#17243A",
                size=12
            ),
            bgcolor="#FFFFFF",
            outlinecolor="#CBD5E1"
        )
    )

    return fig


def show_download(df, filename, label):
    if df is not None and not df.empty:
        st.download_button(
            label=label,
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=filename,
            mime="text/csv",
            width="content"
        )


# ------------------------------------------------
# LOAD DATA
# ------------------------------------------------

@st.cache_data(show_spinner="Loading Kenya inflation datasets...")
def load_data():
    loaded = {}
    errors = []

    for label, filename in FILES.items():
        path = DATA_DIR / filename

        if path.exists():
            try:
                loaded[label] = pd.read_csv(path)
            except Exception as exc:
                errors.append(f"{filename}: {exc}")
        else:
            errors.append(f"Missing file: {path}")

    for name, df in loaded.items():
        date_col = find_column(df, ["date", "period", "month"])

        if date_col:
            df[date_col] = pd.to_datetime(
                df[date_col],
                errors="coerce"
            )

    return loaded, errors


DATA, LOAD_ERRORS = load_data()

historical = DATA.get("Historical CPI", pd.DataFrame())
forecast = DATA.get("Forecast", pd.DataFrame())
timeline = DATA.get("Observed & Forecast Timeline", pd.DataFrame())
divisions = DATA.get("Division Inflation", pd.DataFrame())
commodities = DATA.get("Commodity Prices", pd.DataFrame())

# ------------------------------------------------
# IDENTIFY IMPORTANT COLUMNS
# ------------------------------------------------

H_DATE = find_column(historical, ["date", "period"])
H_CPI = find_column(historical, ["overall_cpi", "cpi", "cpi_index"])

H_INFLATION = find_column(
    historical,
    ["annual_inflation_pct", "annual_inflation", "inflation_yoy_pct"]
)

H_MONTHLY = find_column(
    historical,
    [
        "monthly_inflation_pct",
        "monthly_cpi_change_pct",
        "monthly_change_pct",
        "monthly_inflation"
    ]
)

H_CORE = find_column(
    historical,
    ["core_inflation_yoy_pct", "core_inflation_pct"]
)

H_NONCORE = find_column(
    historical,
    [
        "non_core_inflation_yoy_pct",
        "noncore_inflation_yoy_pct",
        "non_core_inflation_pct"
    ]
)

F_DATE = find_column(forecast, ["date", "period"])

F_CPI = find_column(
    forecast,
    ["baseline_cpi", "forecast_cpi", "cpi"]
)

F_LOWER80 = find_column(
    forecast,
    ["lower_80", "cpi_lower_80"]
)

F_UPPER80 = find_column(
    forecast,
    ["upper_80", "cpi_upper_80"]
)

F_LOWER95 = find_column(
    forecast,
    ["lower_95", "cpi_lower_95"]
)

F_UPPER95 = find_column(
    forecast,
    ["upper_95", "cpi_upper_95"]
)

F_INFLATION = find_column(
    forecast,
    ["annual_inflation_pct", "forecast_annual_inflation_pct"]
)

F_MONTHLY = find_column(
    forecast,
    [
        "baseline_monthly_growth_pct",
        "forecast_monthly_growth_pct",
        "monthly_growth_pct"
    ]
)

D_NAME = find_column(divisions, ["division", "category"])
D_WEIGHT = find_column(divisions, ["weight_pct", "weight"])

D_RATE = find_column(
    divisions,
    ["cpi_change_yoy_pct", "annual_inflation_pct", "yoy_change_pct"]
)

D_PROXY = find_column(
    divisions,
    [
        "weighted_pressure_proxy_pp",
        "weighted_inflation_pressure_pp"
    ]
)

C_NAME = find_column(commodities, ["commodity", "item"])
C_UNIT = find_column(commodities, ["unit"])

C_NOV25 = find_column(
    commodities,
    ["average_price_nov2025_ksh"]
)

C_OCT26 = find_column(
    commodities,
    ["average_price_oct2026_ksh"]
)

C_NOV26 = find_column(
    commodities,
    ["average_price_nov2026_ksh"]
)

C_YOY = find_column(
    commodities,
    ["price_change_yoy_pct", "annual_price_change_pct"]
)

C_MOM = find_column(
    commodities,
    ["price_change_mom_pct", "monthly_price_change_pct"]
)

# ------------------------------------------------
# SIDEBAR
# ------------------------------------------------

with st.sidebar:

    st.markdown("## 📊 KENYA INFLATION")
    st.markdown("### INTELLIGENCE SYSTEM")
    st.caption("Statistical analysis • Economic modelling")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Executive Overview",
            "Historical Inflation",
            "Forecast Analytics",
            "Economic Drivers",
            "Commodity Prices",
            "Core vs Non-Core",
            "Data Explorer"
        ],
        index=0
    )

    st.divider()

    st.markdown("### PROJECT INFORMATION")
    st.write("**Project:** Kenya Inflation Intelligence")
    st.write("**Source:** KNBS CPI data")
    st.write("**Historical observations:** 94 months")
    st.write("**Forecast horizon:** 12 months")
    st.write("**Historical period:** Feb 2019 – Nov 2026")
    st.write("**Forecast period:** Dec 2026 – Nov 2027")

    st.divider()

    st.caption("Developed by")
    st.markdown("**Sir Silvester Ochieng**")
    st.caption("BSc Applied Statistics and Data Science")

# ------------------------------------------------
# MAIN HEADER
# ------------------------------------------------

st.markdown(
    '<div class="main-title">KENYA INFLATION INTELLIGENCE</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Cost of Living • Consumer Prices • Economic Modelling • Predictive Analytics</div>',
    unsafe_allow_html=True
)

if LOAD_ERRORS:
    with st.expander("Dataset loading information", expanded=False):
        for error in LOAD_ERRORS:
            st.warning(error)

# ------------------------------------------------
# DATA VALIDATION FOR DASHBOARD
# ------------------------------------------------

if historical.empty:
    st.error(
        "The historical CPI dataset could not be loaded. "
        "Check the integrated CSV folder and filenames."
    )
    st.stop()

if H_DATE:
    historical = historical.dropna(
        subset=[H_DATE]
    ).sort_values(H_DATE)

if F_DATE and not forecast.empty:
    forecast = forecast.dropna(
        subset=[F_DATE]
    ).sort_values(F_DATE)

latest = historical.iloc[-1]

latest_date = latest[H_DATE] if H_DATE else pd.NaT

latest_cpi = (
    pd.to_numeric(latest[H_CPI], errors="coerce")
    if H_CPI else np.nan
)

latest_inflation = (
    pd.to_numeric(latest[H_INFLATION], errors="coerce")
    if H_INFLATION else np.nan
)

latest_monthly = (
    pd.to_numeric(latest[H_MONTHLY], errors="coerce")
    if H_MONTHLY else np.nan
)

last_forecast = (
    forecast.iloc[-1]
    if not forecast.empty else None
)

final_forecast_cpi = (
    pd.to_numeric(last_forecast[F_CPI], errors="coerce")
    if last_forecast is not None and F_CPI else np.nan
)

final_forecast_inflation = (
    pd.to_numeric(last_forecast[F_INFLATION], errors="coerce")
    if last_forecast is not None and F_INFLATION else np.nan
)

# ================================================================
# 1. EXECUTIVE OVERVIEW
# ================================================================

if page == "Executive Overview":

    section_heading(
        "Executive Overview",
        "A consolidated view of Kenya's historical consumer prices, "
        "inflation performance and model-based projections."
    )

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        add_kpi(
            "Latest CPI Index",
            format_number(latest_cpi, 3),
            format_date(latest_date)
        )

    with k2:
        add_kpi(
            "Annual Inflation",
            format_number(latest_inflation, 2, "%"),
            "Latest available historical rate"
        )

    with k3:
        add_kpi(
            "Monthly CPI Change",
            format_number(latest_monthly, 2, "%"),
            "Latest available monthly change"
        )

    with k4:
        add_kpi(
            "Nov 2027 Forecast CPI",
            format_number(final_forecast_cpi, 3),
            "Conditional model projection"
        )

    st.markdown("")

    left, right = st.columns([1.55, 1])

    with left:

        st.markdown("#### Historical CPI and Forecast")

        if not forecast.empty and F_CPI and F_DATE:

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=historical[H_DATE],
                y=historical[H_CPI],
                mode="lines",
                name="Observed CPI",
                line=dict(color="#087E8B", width=3)
            ))

            if F_LOWER95 and F_UPPER95:

                fig.add_trace(go.Scatter(
                    x=forecast[F_DATE],
                    y=forecast[F_UPPER95],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip"
                ))

                fig.add_trace(go.Scatter(
                    x=forecast[F_DATE],
                    y=forecast[F_LOWER95],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(8,126,139,0.13)",
                    name="95% forecast interval"
                ))

            fig.add_trace(go.Scatter(
                x=forecast[F_DATE],
                y=forecast[F_CPI],
                mode="lines+markers",
                name="Forecast CPI",
                line=dict(
                    color="#D97706",
                    width=3,
                    dash="dash"
                ),
                marker=dict(size=6)
            ))

            fig.add_vline(
                x=latest_date,
                line_dash="dot",
                line_color="#64748B",
                annotation_text="Forecast origin",
                annotation_font_color="#17243A"
            )

            fig.update_layout(
                title="Observed and projected consumer price index",
                xaxis_title="Month",
                yaxis_title="CPI Index"
            )

            st.plotly_chart(
                style_chart(fig, 420),
                width="stretch"
            )

        else:
            st.info("Forecast CPI series is unavailable.")

    with right:

        st.markdown("#### Latest Inflation Indicators")

        if H_INFLATION:

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=historical[H_DATE],
                y=pd.to_numeric(
                    historical[H_INFLATION],
                    errors="coerce"
                ),
                mode="lines+markers",
                name="Annual inflation",
                line=dict(color="#087E8B", width=3)
            ))

            fig.update_layout(
                title="Historical annual inflation",
                xaxis_title="Month",
                yaxis_title="Inflation (%)"
            )

            st.plotly_chart(
                style_chart(fig, 420),
                width="stretch"
            )

        else:
            st.info("Annual inflation column is unavailable.")

    st.markdown("#### Project summary")

    st.markdown("""
    <div class="info-card">
    This project studies changes in Kenya's consumer price index,
    inflation patterns, economic divisions, commodity prices and
    conditional future CPI projections. Historical observations and
    model forecasts are presented separately.
    </div>
    """, unsafe_allow_html=True)

    a, b, c = st.columns(3)

    with a:
        add_kpi(
            "Historical records",
            f"{len(historical):,}",
            "Monthly observations"
        )

    with b:
        add_kpi(
            "Forecast records",
            f"{len(forecast):,}",
            "Future monthly estimates"
        )

    with c:
        add_kpi(
            "Economic divisions",
            f"{len(divisions):,}",
            "Division-level records"
        )

# ================================================================
# 2. HISTORICAL INFLATION
# ================================================================

elif page == "Historical Inflation":

    section_heading(
        "Historical Inflation Analysis",
        "Explore the evolution of Kenya's consumer price index and "
        "inflation indicators from February 2019 to November 2026."
    )

    if H_DATE and H_CPI:

        start_date = historical[H_DATE].min().date()
        end_date = historical[H_DATE].max().date()

        selected_range = st.date_input(
            "Select historical period",
            value=(start_date, end_date),
            min_value=start_date,
            max_value=end_date
        )

        filtered = historical.copy()

        if (
            isinstance(selected_range, tuple)
            and len(selected_range) == 2
        ):

            filtered = filtered[
                (filtered[H_DATE] >= pd.Timestamp(selected_range[0]))
                &
                (filtered[H_DATE] <= pd.Timestamp(selected_range[1]))
            ]

        fig = px.line(
            filtered,
            x=H_DATE,
            y=H_CPI,
            markers=True,
            title="Monthly Overall Consumer Price Index",
            labels={
                H_DATE: "Month",
                H_CPI: "CPI Index"
            }
        )

        fig.update_traces(
            line_color="#087E8B",
            line_width=3,
            marker=dict(size=6)
        )

        st.plotly_chart(
            style_chart(fig, 450),
            width="stretch"
        )

        left, right = st.columns(2)

        if H_INFLATION:

            with left:

                fig = px.line(
                    filtered,
                    x=H_DATE,
                    y=H_INFLATION,
                    markers=True,
                    title="Historical Annual Inflation",
                    labels={
                        H_INFLATION: "Annual inflation (%)"
                    }
                )

                fig.update_traces(
                    line_color="#D97706",
                    line_width=3
                )

                st.plotly_chart(
                    style_chart(fig, 370),
                    width="stretch"
                )

        if H_MONTHLY:

            with right:

                fig = px.bar(
                    filtered,
                    x=H_DATE,
                    y=H_MONTHLY,
                    title="Monthly CPI Change",
                    labels={
                        H_MONTHLY: "Monthly change (%)"
                    }
                )

                fig.update_traces(
                    marker_color="#168B9A"
                )

                st.plotly_chart(
                    style_chart(fig, 370),
                    width="stretch"
                )

        st.markdown("#### Historical observations")

        st.dataframe(
            filtered,
            width="stretch",
            hide_index=True,
            height=360
        )

        show_download(
            filtered,
            "kenya_historical_inflation.csv",
            "Download filtered historical data"
        )

    else:
        st.warning(
            "Historical date or CPI column is unavailable."
        )

# ================================================================
# 3. FORECAST ANALYTICS
# ================================================================

elif page == "Forecast Analytics":

    section_heading(
        "Forecast Analytics",
        "Twelve-month conditional CPI and annual inflation projections "
        "from December 2026 to November 2027."
    )

    if forecast.empty:

        st.warning("Forecast dataset is unavailable.")

    else:

        f1, f2, f3 = st.columns(3)

        with f1:
            add_kpi(
                "Forecast horizon",
                f"{len(forecast)} months",
                "Monthly projections"
            )

        with f2:
            add_kpi(
                "Final forecast CPI",
                format_number(final_forecast_cpi, 3),
                "November 2027"
            )

        with f3:
            add_kpi(
                "Final annual inflation",
                format_number(final_forecast_inflation, 2, "%"),
                "November 2027"
            )

        st.markdown("#### Forecast CPI with uncertainty intervals")

        if F_DATE and F_CPI:

            fig = go.Figure()

            if F_LOWER95 and F_UPPER95:

                fig.add_trace(go.Scatter(
                    x=forecast[F_DATE],
                    y=forecast[F_UPPER95],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip"
                ))

                fig.add_trace(go.Scatter(
                    x=forecast[F_DATE],
                    y=forecast[F_LOWER95],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(8,126,139,0.12)",
                    name="95% interval"
                ))

            if F_LOWER80 and F_UPPER80:

                fig.add_trace(go.Scatter(
                    x=forecast[F_DATE],
                    y=forecast[F_UPPER80],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip"
                ))

                fig.add_trace(go.Scatter(
                    x=forecast[F_DATE],
                    y=forecast[F_LOWER80],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(8,126,139,0.24)",
                    name="80% interval"
                ))

            fig.add_trace(go.Scatter(
                x=forecast[F_DATE],
                y=forecast[F_CPI],
                mode="lines+markers",
                name="Forecast CPI",
                line=dict(color="#087E8B", width=3),
                marker=dict(size=7)
            ))

            fig.update_layout(
                title="Projected Consumer Price Index",
                xaxis_title="Forecast month",
                yaxis_title="CPI Index"
            )

            st.plotly_chart(
                style_chart(fig, 440),
                width="stretch"
            )

        left, right = st.columns(2)

        if F_INFLATION and F_DATE:

            with left:

                fig = px.line(
                    forecast,
                    x=F_DATE,
                    y=F_INFLATION,
                    markers=True,
                    title="Forecast Annual Inflation",
                    labels={
                        F_INFLATION: "Annual inflation (%)"
                    }
                )

                fig.update_traces(
                    line_color="#D97706",
                    line_width=3
                )

                st.plotly_chart(
                    style_chart(fig, 370),
                    width="stretch"
                )

        if F_MONTHLY and F_DATE:

            with right:

                fig = px.bar(
                    forecast,
                    x=F_DATE,
                    y=F_MONTHLY,
                    title="Forecast Monthly CPI Growth",
                    labels={
                        F_MONTHLY: "Monthly growth (%)"
                    }
                )

                fig.update_traces(
                    marker_color="#168B9A"
                )

                st.plotly_chart(
                    style_chart(fig, 370),
                    width="stretch"
                )

        st.markdown("#### Model validation and performance")

        model_metrics = pd.DataFrame({
            "Model": [
                "SARIMA(1,1,1)(0,0,1,12)",
                "ARIMA(1,1,1)",
                "Naive Random Walk"
            ],
            "Average rolling-fold RMSE": [
                2.056845,
                2.327789,
                4.262309
            ],
            "Average rolling-fold MAE": [
                1.701376,
                1.961240,
                np.nan
            ],
            "Evaluation": [
                "Preferred provisional model",
                "Strong alternative",
                "Benchmark"
            ]
        })

        st.dataframe(
            model_metrics,
            width="stretch",
            hide_index=True
        )

        st.markdown("""
        <div class="info-card">
        The provisional SARIMA model was selected using
        expanding-window rolling-origin validation. Its average CPI
        RMSE was approximately 2.06 index points across five folds.
        This is historical validation performance, not a guarantee
        of future accuracy.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### Monthly forecast table")

        st.dataframe(
            forecast,
            width="stretch",
            hide_index=True,
            height=360
        )

        show_download(
            forecast,
            "kenya_cpi_forecast.csv",
            "Download forecast dataset"
        )

# ================================================================
# 4. ECONOMIC DRIVERS
# ================================================================

elif page == "Economic Drivers":

    section_heading(
        "Economic Drivers of Inflation",
        "Compare annual price changes across consumer divisions and "
        "explore the simplified weighted inflation pressure proxy."
    )

    if divisions.empty or not D_NAME:

        st.warning("Division-level dataset is unavailable.")

    else:

        view = divisions.copy()

        if D_RATE:
            view[D_RATE] = pd.to_numeric(
                view[D_RATE],
                errors="coerce"
            )

        if D_PROXY:
            view[D_PROXY] = pd.to_numeric(
                view[D_PROXY],
                errors="coerce"
            )

        if D_WEIGHT:
            view[D_WEIGHT] = pd.to_numeric(
                view[D_WEIGHT],
                errors="coerce"
            )

        if D_RATE:

            view = view.sort_values(
                D_RATE,
                ascending=True
            )

            fig = px.bar(
                view,
                x=D_RATE,
                y=D_NAME,
                orientation="h",
                title="Annual Inflation by Consumer Division",
                labels={
                    D_RATE: "Annual price change (%)",
                    D_NAME: "Consumer division"
                },
                color=D_RATE,
                color_continuous_scale="Teal"
            )

            fig.update_layout(
                yaxis=dict(
                    automargin=True,
                    tickfont=dict(size=11, color="#334155")
                )
            )

            st.plotly_chart(
                style_chart(
                    fig,
                    max(500, len(view) * 36)
                ),
                width="stretch"
            )

        if D_PROXY:

            proxy_view = view.sort_values(
                D_PROXY,
                ascending=True
            )

            fig = px.bar(
                proxy_view,
                x=D_PROXY,
                y=D_NAME,
                orientation="h",
                title="Simplified Weighted Inflation Pressure",
                labels={
                    D_PROXY: "Weighted pressure proxy (percentage points)",
                    D_NAME: "Consumer division"
                },
                color=D_PROXY,
                color_continuous_scale="Blues"
            )

            fig.update_layout(
                yaxis=dict(
                    automargin=True,
                    tickfont=dict(size=11, color="#334155")
                )
            )

            st.plotly_chart(
                style_chart(
                    fig,
                    max(500, len(proxy_view) * 36)
                ),
                width="stretch"
            )

        st.markdown("""
        <div class="info-card">
        The simplified weighted pressure proxy is an analytical
        approximation based on division weights and annual price
        changes. It is not the official KNBS contribution measure.
        Do not interpret it as an exact decomposition of headline
        inflation.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### Division data")

        st.dataframe(
            view,
            width="stretch",
            hide_index=True,
            height=390
        )

        show_download(
            view,
            "kenya_division_inflation.csv",
            "Download division data"
        )

# ================================================================
# 5. COMMODITY PRICES
# ================================================================

elif page == "Commodity Prices":

    section_heading(
        "Commodity Price Analysis",
        "Compare selected commodity prices and their reported monthly "
        "and annual changes."
    )

    if commodities.empty or not C_NAME:

        st.warning("Commodity price dataset is unavailable.")

    else:

        view = commodities.copy()

        for col in [
            C_NOV25,
            C_OCT26,
            C_NOV26,
            C_YOY,
            C_MOM
        ]:

            if col:
                view[col] = pd.to_numeric(
                    view[col],
                    errors="coerce"
                )

        if C_YOY:

            positive = view.sort_values(
                C_YOY,
                ascending=True
            )

            fig = px.bar(
                positive,
                x=C_YOY,
                y=C_NAME,
                orientation="h",
                title="Year-on-Year Commodity Price Changes",
                labels={
                    C_YOY: "Annual price change (%)",
                    C_NAME: "Commodity"
                },
                color=C_YOY,
                color_continuous_scale="RdYlGn"
            )

            fig.update_layout(
                yaxis=dict(
                    automargin=True,
                    tickfont=dict(size=11, color="#334155")
                )
            )

            st.plotly_chart(
                style_chart(
                    fig,
                    max(500, len(view) * 30)
                ),
                width="stretch"
            )

        if C_MOM:

            st.markdown("#### Monthly commodity price changes")

            monthly = view.sort_values(
                C_MOM,
                ascending=True
            )

            fig = px.bar(
                monthly,
                x=C_MOM,
                y=C_NAME,
                orientation="h",
                labels={
                    C_MOM: "Monthly price change (%)",
                    C_NAME: "Commodity"
                },
                color=C_MOM,
                color_continuous_scale="RdYlGn"
            )

            fig.update_layout(
                yaxis=dict(
                    automargin=True,
                    tickfont=dict(size=11, color="#334155")
                )
            )

            st.plotly_chart(
                style_chart(
                    fig,
                    max(470, len(view) * 28)
                ),
                width="stretch"
            )

        if C_NOV25 and C_NOV26:

            st.markdown(
                "#### November 2025 vs November 2026 prices"
            )

            price_view = view.dropna(
                subset=[C_NOV25, C_NOV26]
            ).copy()

            selected_commodities = st.multiselect(
                "Choose commodities to compare",
                options=price_view[C_NAME].astype(str).tolist(),
                default=price_view[C_NAME].astype(str).tolist()[:8]
            )

            price_view = price_view[
                price_view[C_NAME].astype(str).isin(
                    selected_commodities
                )
            ]

            if not price_view.empty:

                plot_data = price_view.melt(
                    id_vars=[C_NAME],
                    value_vars=[C_NOV25, C_NOV26],
                    var_name="Reference period",
                    value_name="Average price (KSh)"
                )

                fig = px.bar(
                    plot_data,
                    x=C_NAME,
                    y="Average price (KSh)",
                    color="Reference period",
                    barmode="group",
                    title="Commodity average prices",
                    labels={
                        C_NAME: "Commodity"
                    }
                )

                fig.update_layout(
                    xaxis=dict(
                        tickangle=-30,
                        tickfont=dict(
                            size=11,
                            color="#334155"
                        )
                    )
                )

                st.plotly_chart(
                    style_chart(fig, 450),
                    width="stretch"
                )

        st.markdown("#### Commodity dataset")

        st.dataframe(
            view,
            width="stretch",
            hide_index=True,
            height=390
        )

        show_download(
            view,
            "kenya_commodity_prices.csv",
            "Download commodity data"
        )

# ================================================================
# 6. CORE VS NON-CORE
# ================================================================

elif page == "Core vs Non-Core":

    section_heading(
        "Core and Non-Core Inflation",
        "Explore the difference between core and non-core inflation "
        "and their observed relationship over time."
    )

    if H_CORE and H_NONCORE and H_DATE:

        core_values = pd.to_numeric(
            historical[H_CORE],
            errors="coerce"
        )

        noncore_values = pd.to_numeric(
            historical[H_NONCORE],
            errors="coerce"
        )

        gap = noncore_values - core_values

        k1, k2, k3 = st.columns(3)

        with k1:

            add_kpi(
                "Latest Core Inflation",
                format_number(core_values.iloc[-1], 2, "%"),
                "Latest available observation"
            )

        with k2:

            add_kpi(
                "Latest Non-Core Inflation",
                format_number(noncore_values.iloc[-1], 2, "%"),
                "Latest available observation"
            )

        with k3:

            add_kpi(
                "Non-Core minus Core",
                format_number(gap.iloc[-1], 2, " pp"),
                "Difference in percentage points"
            )

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=historical[H_DATE],
            y=core_values,
            mode="lines+markers",
            name="Core inflation",
            line=dict(
                color="#087E8B",
                width=3
            )
        ))

        fig.add_trace(go.Scatter(
            x=historical[H_DATE],
            y=noncore_values,
            mode="lines+markers",
            name="Non-core inflation",
            line=dict(
                color="#D97706",
                width=3
            )
        ))

        fig.update_layout(
            title="Core and Non-Core Annual Inflation",
            xaxis_title="Month",
            yaxis_title="Annual inflation (%)"
        )

        st.plotly_chart(
            style_chart(fig, 430),
            width="stretch"
        )

        gap_data = pd.DataFrame({
            "Date": historical[H_DATE],
            "Non-core minus Core (pp)": gap
        })

        fig = px.bar(
            gap_data,
            x="Date",
            y="Non-core minus Core (pp)",
            title="Non-Core Minus Core Inflation Difference",
            color="Non-core minus Core (pp)",
            color_continuous_scale="Teal"
        )

        st.plotly_chart(
            style_chart(fig, 390),
            width="stretch"
        )

        valid = pd.DataFrame({
            "Core": core_values,
            "Non-core": noncore_values
        }).dropna()

        if len(valid) >= 3:

            correlation = valid["Core"].corr(
                valid["Non-core"]
            )

            st.metric(
                "Descriptive correlation",
                format_number(correlation, 4),
                help=(
                    "Correlation describes co-movement; "
                    "it does not establish causation."
                )
            )

        st.markdown("""
        <div class="info-card">
        Core and non-core inflation are distinct measures. Their
        correlation describes co-movement only and does not establish
        that one causes the other.
        </div>
        """, unsafe_allow_html=True)

        core_table = pd.DataFrame({
            "Date": historical[H_DATE],
            "Core inflation (%)": core_values,
            "Non-core inflation (%)": noncore_values,
            "Difference (percentage points)": gap
        })

        st.dataframe(
            core_table,
            width="stretch",
            hide_index=True,
            height=350
        )

        show_download(
            core_table,
            "kenya_core_noncore_analysis.csv",
            "Download core and non-core data"
        )

    else:

        st.warning(
            "Core/non-core columns were not found in the historical dataset."
        )

# ================================================================
# 7. DATA EXPLORER
# ================================================================

elif page == "Data Explorer":

    section_heading(
        "Data Explorer",
        "Inspect, filter and download the integrated analytical datasets."
    )

    available = {
        name: df
        for name, df in DATA.items()
        if df is not None and not df.empty
    }

    if not available:

        st.error("No integrated datasets are available.")

    else:

        selected_name = st.selectbox(
            "Choose dataset",
            list(available.keys())
        )

        selected_df = available[selected_name].copy()

        st.markdown("#### Dataset overview")

        c1, c2, c3 = st.columns(3)

        with c1:
            add_kpi(
                "Rows",
                f"{len(selected_df):,}",
                "Records"
            )

        with c2:
            add_kpi(
                "Columns",
                f"{len(selected_df.columns):,}",
                "Variables"
            )

        with c3:

            missing_count = int(
                selected_df.isna().sum().sum()
            )

            add_kpi(
                "Missing values",
                f"{missing_count:,}",
                "Across selected dataset"
            )

        st.markdown("#### Filter records")

        search_text = st.text_input(
            "Search within displayed data",
            placeholder="Enter a word, date, category or value..."
        )

        if search_text.strip():

            mask = selected_df.astype(str).apply(
                lambda col: col.str.contains(
                    search_text,
                    case=False,
                    na=False,
                    regex=False
                )
            ).any(axis=1)

            selected_df = selected_df[mask]

        st.caption(
            f"Showing {len(selected_df):,} records "
            f"and {len(selected_df.columns):,} columns."
        )

        st.dataframe(
            selected_df,
            width="stretch",
            hide_index=True,
            height=480
        )

        show_download(
            selected_df,
            selected_name.lower().replace(" ", "_") + ".csv",
            "Download selected dataset"
        )

        with st.expander("Column information"):

            column_info = pd.DataFrame({
                "Column": available[selected_name].columns,
                "Data type": (
                    available[selected_name]
                    .dtypes.astype(str).values
                ),
                "Missing values": (
                    available[selected_name]
                    .isna().sum().values
                ),
                "Unique values": (
                    available[selected_name]
                    .nunique().values
                )
            })

            st.dataframe(
                column_info,
                width="stretch",
                hide_index=True
            )

# ================================================================
# FOOTER
# ================================================================

st.markdown("""
<div class="footer">
    <strong>KENYA COST OF LIVING & INFLATION INTELLIGENCE SYSTEM</strong><br>
    Statistical Analysis • Economic Modelling • Predictive Analytics<br><br>
    Data source: Kenya National Bureau of Statistics (KNBS) CPI data<br>
    <strong>By Sir Silvester Ochieng</strong>
</div>
""", unsafe_allow_html=True)
