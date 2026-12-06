
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Global Energy Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CUSTOM DASHBOARD DESIGN
# ==========================================

st.markdown("""
<style>
    /* Main background and default text */
    .stApp {
        background-color: #f5f7fb;
        color: #1f2937;
    }

    /* Header bar */
    header[data-testid="stHeader"] {
        background-color: #f5f7fb;
    }

    /* Headings */
    h1, h1 span {
        color: #172554 !important;
    }

    h2, h3, h2 span, h3 span {
        color: #1e3a8a !important;
    }

    /* Body text, captions, labels */
    .stApp p, .stApp li, .stApp label,
    [data-testid="stMarkdownContainer"],
    [data-testid="stWidgetLabel"] {
        color: #1f2937 !important;
    }

    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        color: #4b5563 !important;
    }

    /* KPI cards */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        color: #4b5563 !important;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        color: #172554 !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e5e7eb;
    }

    section[data-testid="stSidebar"] * {
        color: #1f2937;
    }

    /* Tabs */
    button[data-baseweb="tab"] p {
        color: #4b5563 !important;
        font-weight: 600;
    }

    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #1d4ed8 !important;
    }

    /* Dividers */
    hr {
        border-color: #e5e7eb !important;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. LOAD CLEANED DATASET
# ==========================================

from clean_data import clean_energy_data, RAW_FILE, CLEAN_FILE

DATA_DIR = Path(__file__).parent


@st.cache_data
def load_data():
    clean_path = DATA_DIR / CLEAN_FILE
    raw_path = DATA_DIR / RAW_FILE

    # Use the cleaned file if it is up to date, otherwise rebuild it
    if clean_path.exists() and (
        not raw_path.exists()
        or clean_path.stat().st_mtime >= raw_path.stat().st_mtime
    ):
        return pd.read_csv(clean_path, low_memory=False)

    raw = pd.read_csv(raw_path, low_memory=False)
    clean, _ = clean_energy_data(raw)
    clean.to_csv(clean_path, index=False)
    return clean


if not (DATA_DIR / RAW_FILE).exists() and not (DATA_DIR / CLEAN_FILE).exists():
    st.title("Global Energy Analytics Dashboard")
    st.error(
        f"{RAW_FILE} was not found. Place it in the "
        "same folder as app.py."
    )
    st.stop()

try:
    df = load_data()
except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()

energy_col = "total_energy_per_capita_kwh"
electricity_col = "electricity_demand_per_capita_kwh"

# ==========================================
# 4. SIDEBAR
# ==========================================

st.sidebar.title("⚡ Energy Analytics")

st.sidebar.write(
    "Explore global energy consumption "
    "and electricity demand."
)

st.sidebar.divider()
st.sidebar.subheader("Dashboard Filters")

min_year = int(df["year"].min())
max_year = int(df["year"].max())

year_range = st.sidebar.slider(
    "Select year range",
    min_value=min_year,
    max_value=max_year,
    value=(max(min_year, max_year - 20), max_year)
)

# Countries and regions are kept apart so that aggregates
# (e.g. "World", "Europe") are never compared with single countries.
view = st.sidebar.radio(
    "Compare",
    ["Countries", "Regions & income groups"],
    horizontal=True
)

if view == "Countries":
    pool = df[df["entity_type"] == "Country"]
else:
    pool = df[df["entity_type"].isin(["Region", "Income group"])]

options = sorted(pool["country"].unique().tolist())

selected_countries = st.sidebar.multiselect(
    "Select countries" if view == "Countries"
    else "Select regions or income groups",
    options,
    placeholder="All (leave empty)"
)

# ==========================================
# 5. FILTER DATA
# ==========================================

filtered_df = pool[
    pool["year"].between(year_range[0], year_range[1])
].copy()

if selected_countries:
    filtered_df = filtered_df[
        filtered_df["country"].isin(selected_countries)
    ]

if filtered_df.empty:
    st.warning("No data available for these filters.")
    st.stop()

# Latest year with good coverage: the newest year often has data
# for only some countries, which would skew the comparison.
coverage = filtered_df.groupby("year")[energy_col].count()
coverage = coverage[coverage > 0]

if coverage.empty:
    latest_year = int(filtered_df["year"].max())
else:
    good_years = coverage[coverage >= 0.8 * coverage.max()]
    latest_year = int(good_years.index.max())

latest_data = filtered_df[
    filtered_df["year"] == latest_year
].copy()

energy_data = latest_data.dropna(
    subset=[energy_col]
)

complete_data = latest_data.dropna(
    subset=[energy_col, electricity_col]
)

# ==========================================
# 6. DASHBOARD HEADER
# ==========================================

st.title("⚡ Global Energy Analytics Dashboard")

st.markdown(
    "An interactive dashboard for exploring global "
    "energy consumption, electricity demand, and "
    "energy trends over time."
)

st.caption(
    f"Selected period: {year_range[0]}–{year_range[1]} "
    f"| Latest comparison year: {latest_year}"
)

st.divider()

# ==========================================
# 7. KPI CARDS
# ==========================================

st.subheader("Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Countries / Regions",
    f"{energy_data['country'].nunique():,}"
)

if not energy_data.empty:

    col2.metric(
        "Median Energy Per Capita",
        f"{energy_data[energy_col].median():,.0f} kWh"
    )

    col3.metric(
        "Average Energy Per Capita",
        f"{energy_data[energy_col].mean():,.0f} kWh"
    )

else:
    col2.metric("Median Energy Per Capita", "N/A")
    col3.metric("Average Energy Per Capita", "N/A")

correlation = (
    complete_data[energy_col].corr(
        complete_data[electricity_col]
    )
    if len(complete_data) > 1
    else np.nan
)

col4.metric(
    "Energy / Electricity Correlation",
    f"{correlation:.2f}"
    if pd.notna(correlation)
    else "N/A"
)

st.divider()

# ==========================================
# 8. DASHBOARD TABS
# ==========================================

overview, comparison, trends, explorer = st.tabs([
    "📊 Overview",
    "🌍 Country Comparison",
    "📈 Trends Over Time",
    "📋 Data Explorer"
])

# ==========================================
# 9. OVERVIEW TAB
# ==========================================

with overview:

    col1, col2 = st.columns(2)

    # HISTOGRAM
    with col1:

        st.subheader(
            "Energy Consumption Distribution"
        )

        if not energy_data.empty:

            fig1 = px.histogram(
                energy_data,
                x=energy_col,
                nbins=30,
                title="Energy Consumption Per Capita",
                labels={
                    energy_col: "Energy Per Capita (kWh)"
                },
                color_discrete_sequence=["#2563eb"]
            )

            fig1.update_layout(
                template="plotly_white",
                height=400
            )

            st.plotly_chart(
                fig1,
                width="stretch"
            )

        else:
            st.info("No energy data available.")

    # SCATTER PLOT
    with col2:

        st.subheader(
            "Energy vs Electricity Demand"
        )

        if not complete_data.empty:

            fig2 = px.scatter(
                complete_data,
                x=energy_col,
                y=electricity_col,
                hover_name="country",
                trendline="ols",
                title="Energy Consumption vs Electricity Demand",
                labels={
                    energy_col: "Energy Per Capita (kWh)",
                    electricity_col:
                        "Electricity Demand Per Capita (kWh)"
                },
                color_discrete_sequence=["#0f766e"]
            )

            fig2.update_layout(
                template="plotly_white",
                height=400
            )

            st.plotly_chart(
                fig2,
                width="stretch"
            )

        else:
            st.info("Not enough complete data for this chart.")


# ==========================================
# 10. COUNTRY COMPARISON TAB
# ==========================================

with comparison:

    st.subheader(
        f"Top Countries / Regions by Energy Consumption ({latest_year})"
    )

    comparison_data = (
        energy_data
        .nlargest(20, energy_col)
        .sort_values(energy_col)
    )

    if not comparison_data.empty:

        fig3 = px.bar(
            comparison_data,
            x=energy_col,
            y="country",
            orientation="h",
            color=energy_col,
            color_continuous_scale="Blues",
            labels={
                energy_col: "Energy Per Capita (kWh)",
                "country": "Country / Region"
            }
        )

        fig3.update_layout(
            template="plotly_white",
            height=600,
            coloraxis_showscale=False
        )

        st.plotly_chart(
            fig3,
            width="stretch"
        )

    else:
        st.info("No comparison data available.")


# ==========================================
# 11. TRENDS TAB
# ==========================================

with trends:

    st.subheader("Energy Trends Over Time")

    trend_data = (
        filtered_df
        .groupby("year")[
            [energy_col, electricity_col]
        ]
        .mean()
        .reset_index()
    )

    trend_long = trend_data.melt(
        id_vars="year",
        var_name="Metric",
        value_name="Average kWh Per Capita"
    )

    trend_long["Metric"] = trend_long["Metric"].replace({
        energy_col: "Total Energy Per Capita",
        electricity_col: "Electricity Demand Per Capita"
    })

    fig4 = px.line(
        trend_long,
        x="year",
        y="Average kWh Per Capita",
        color="Metric",
        markers=True,
        title="Average Energy and Electricity Trends"
    )

    fig4.update_layout(
        template="plotly_white",
        height=500
    )

    st.plotly_chart(
        fig4,
        width="stretch"
    )

    st.caption(
        "Yearly averages use available observations. "
        "The number of countries with data may vary by year."
    )


# ==========================================
# 12. DATA EXPLORER TAB
# ==========================================

with explorer:

    st.subheader("Explore Filtered Dataset")

    preferred_columns = [
        "country",
        "entity_type",
        "year",
        "population",
        "total_energy_per_capita_kwh",
        "electricity_demand_per_capita_kwh",
        "total_energy_twh",
        "renewables_energy_share_pct",
        "fossil_fuels_energy_share_pct"
    ]

    display_columns = [
        col for col in preferred_columns
        if col in filtered_df.columns
    ]

    st.dataframe(
        filtered_df[display_columns].sort_values(
            ["year", "country"],
            ascending=[False, True]
        ),
        width="stretch",
        height=500
    )

    csv = filtered_df[
        display_columns
    ].to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇ Download Filtered Dataset",
        data=csv,
        file_name="filtered_energy_data.csv",
        mime="text/csv"
    )


# ==========================================
# 13. FOOTER
# ==========================================

st.sidebar.divider()

st.sidebar.caption(
    "Dataset: Our World in Data"
)

st.caption(
    "Global Energy Analytics | Developed using "
    "Python, Streamlit, Pandas and Plotly."
)

st.caption(
    "Data cleaning: regional duplicates from other sources "
    "(EI, Ember) removed, years before 1965 dropped, invalid "
    "values set to missing, and countries kept separate from "
    "regions. Missing values are excluded from calculations "
    "rather than treated as zero."
)
