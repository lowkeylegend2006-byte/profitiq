 
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_import import render_data_import
from src.analytics.business_intelligence import analyze_business_data
from src.analytics.recommendations import generate_recommendations
from src.analytics.insight_narratives import generate_insight_narratives
from src.analytics.performance_scorecard import generate_performance_scorecard
from src.analytics.customer_intelligence import analyze_customer_data
from src.reporting.executive_report import generate_executive_report


ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "retail_sales.csv"

BACKGROUND = "#F5F2EB"
SURFACE = "#FFFFFF"
TEXT = "#292820"
MUTED = "#77766F"
ACCENT = "#A87942"
BORDER = "#E6E0D5"
PALETTE = ["#A87942", "#6D806D", "#C69B62", "#8C9BA5", "#B77C62", "#7D7166"]


st.set_page_config(
    page_title="PROFITIQ | Business Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --background: #F5F2EB;
        --surface: #FFFFFF;
        --text: #292820;
        --muted: #77766F;
        --accent: #A87942;
        --border: #E6E0D5;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--text);
    }

    .stApp {
        background: var(--background);
    }

    [data-testid="stHeader"] {
        background: rgba(245, 242, 235, 0.95);
    }

    [data-testid="stSidebar"] {
        background: #EEE9DF;
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] * {
        color: var(--text);
    }

    [data-testid="stSidebar"] .stMarkdown p {
        color: var(--muted);
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }

    .brand-label {
        color: var(--accent);
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.17em;
        text-transform: uppercase;
        margin-bottom: 0.45rem;
    }

    .main-title {
        color: var(--text);
        font-family: 'Manrope', sans-serif;
        font-size: 2.45rem;
        font-weight: 800;
        letter-spacing: -0.065em;
        line-height: 1.15;
        margin: 0;
    }

    .sub-title {
        color: var(--muted);
        font-size: 0.98rem;
        margin-top: 0.55rem;
        margin-bottom: 1.2rem;
    }

    .demo-banner {
        background: #F1E7D5;
        border: 1px solid #E1CEAC;
        color: #72532D;
        padding: 0.85rem 1rem;
        border-radius: 8px;
        font-size: 0.84rem;
        font-weight: 600;
        margin: 1.3rem 0 1.8rem 0;
    }

    .section-heading {
        font-family: 'Manrope', sans-serif;
        color: var(--text);
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: -0.04em;
        margin-top: 0.5rem;
        margin-bottom: 0.15rem;
    }

    .section-description {
        color: var(--muted);
        font-size: 0.84rem;
        margin-bottom: 1rem;
    }

    .section-kicker {
        color: var(--accent);
        font-size: 0.68rem;
        font-weight: 800;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }

    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 1.1rem 1.15rem;
        min-height: 115px;
        box-shadow: 0 2px 8px rgba(41, 40, 32, 0.025);
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted);
        font-size: 0.78rem;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        color: var(--text);
        font-family: 'Manrope', sans-serif;
        font-size: 1.45rem;
        font-weight: 800;
        letter-spacing: -0.04em;
    }

    [data-testid="stPlotlyChart"] {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 0.5rem;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 9px;
        overflow: hidden;
    }

    .stButton button,
    .stDownloadButton button {
        border-radius: 7px;
        border: 1px solid var(--border);
        background: var(--surface);
        color: var(--text);
        font-weight: 600;
    }

    .stButton button:hover,
    .stDownloadButton button:hover {
        border-color: var(--accent);
        color: var(--accent);
    }

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        background: var(--surface);
        border-color: var(--border);
        border-radius: 7px;
    }

    hr {
        border-color: var(--border);
        margin: 2rem 0;
    }

    .footer {
        color: var(--muted);
        font-size: 0.76rem;
        border-top: 1px solid var(--border);
        padding-top: 1.2rem;
        margin-top: 2.5rem;
    }

    [data-testid="stSidebar"] [data-testid="stDateInput"] input {
        background: #FFFFFF !important;
        color: #292820 !important;
        border: 1px solid #D8D0C2 !important;
        border-radius: 7px !important;
        min-height: 42px;
    }

    [data-testid="stSidebar"] [data-testid="stDateInput"] button {
        background: #FFFFFF !important;
        color: #292820 !important;
        border: 1px solid #D8D0C2 !important;
    }

    [data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
        background: #FFFFFF !important;
        border: 1px solid #D8D0C2 !important;
        border-radius: 8px !important;
        color: #292820 !important;
    }

    [data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-baseweb="tag"] {
        background: #E9DDC9 !important;
        border: 1px solid #D8C6A9 !important;
        border-radius: 5px !important;
        color: #59442C !important;
    }

    [data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-baseweb="tag"] span {
        color: #59442C !important;
    }

    [data-testid="stSidebar"] [data-testid="stMultiSelect"] input {
        color: #292820 !important;
        background: transparent !important;
    }

    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #514E46 !important;
        font-weight: 600 !important;
    }

    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #77766F !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def money(value):
    return f"KSh {value:,.0f}"


def percentage(value):
    return f"{value:.2f}%"


def section_heading(title, description=None, kicker=None):
    if kicker:
        st.markdown(
            f'<div class="section-kicker">{kicker}</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True,
    )

    if description:
        st.markdown(
            f'<div class="section-description">{description}</div>',
            unsafe_allow_html=True,
        )


def chart_layout(chart, height=390):
    chart.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={
            "family": "DM Sans, sans-serif",
            "color": TEXT,
            "size": 12,
        },
        title={
            "font": {
                "family": "Manrope, sans-serif",
                "size": 15,
                "color": TEXT,
            },
            "x": 0.025,
            "xanchor": "left",
        },
        height=height,
        margin={"l": 25, "r": 25, "t": 65, "b": 35},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
        hoverlabel={
            "bgcolor": "#FFFFFF",
            "font": {"color": TEXT},
        },
    )

    chart.update_xaxes(
        showgrid=False,
        linecolor=BORDER,
        tickfont={"color": MUTED},
    )

    chart.update_yaxes(
        gridcolor="#EEEAE3",
        zerolinecolor=BORDER,
        tickfont={"color": MUTED},
    )

    return chart


def show_table(data, formats=None):
    if data is None or data.empty:
        st.info("No results are available for this analysis.")
        return

    if formats:
        st.dataframe(
            data.style.format(formats, na_rep="—"),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.dataframe(
            data,
            use_container_width=True,
            hide_index=True,
        )


def show_export(data, filename, label):
    if data is None or data.empty:
        return

    st.download_button(
        label=label,
        data=data.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        use_container_width=True,
        key=f"export_{filename}",
    )


@st.cache_data
def load_synthetic_data():
    if not RAW_FILE.exists():
        return None

    data = pd.read_csv(RAW_FILE)

    required = [
        "order_id",
        "order_date",
        "product",
        "category",
        "quantity",
        "unit_price",
        "discount_rate",
        "unit_cost",
        "revenue",
        "cogs",
        "gross_profit",
    ]

    missing = [
        column for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {', '.join(missing)}"
        )

    return data


st.markdown(
    '<div class="brand-label">THE RETAIL ANALYTICS PLATFORM</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-title">Business intelligence.</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="sub-title">'
    'Understand performance. Identify opportunities. '
    'Make better commercial decisions.'
    '</div>',
    unsafe_allow_html=True,
)

try:
    synthetic_data = load_synthetic_data()
except Exception as error:
    st.error(f"Could not load the synthetic dataset: {error}")
    st.stop()

if synthetic_data is None:
    st.error("The synthetic demonstration dataset was not found.")
    st.code("data/raw/retail_sales.csv")
    st.stop()


with st.expander("Import real business data", expanded=False):
    render_data_import()


uploaded_data = st.session_state.get("business_upload_data")

with st.sidebar:
    st.markdown(
        '<div style="font-family:Manrope;font-size:1.55rem;'
        'font-weight:800;letter-spacing:-0.05em;">PROFITIQ</div>',
        unsafe_allow_html=True,
    )

    st.caption("RETAIL INTELLIGENCE PLATFORM")
    st.divider()

    st.markdown("**DATA SOURCE**")

    sources = ["Synthetic demonstration"]

    if uploaded_data is not None:
        sources.append("Uploaded business data")

    selected_source = st.radio(
        "Choose dataset",
        sources,
        key="active_data_source",
    )

    if selected_source == "Uploaded business data":
        active_data = uploaded_data.copy()
        source_label = st.session_state.get(
            "business_upload_filename",
            "Uploaded business data",
        )
        source_type = "client"
    else:
        active_data = synthetic_data.copy()
        source_label = "Synthetic demonstration dataset"
        source_type = "synthetic"

    st.divider()
    st.markdown("**REPORTING PERIOD**")

    active_dates = pd.to_datetime(
        active_data["order_date"],
        errors="coerce",
    ).dropna()

    if active_dates.empty:
        st.error("The selected dataset has no valid transaction dates.")
        st.stop()

    minimum_date = active_dates.min().date()
    maximum_date = active_dates.max().date()

    selected_dates = st.date_input(
        "Select date range",
        value=(minimum_date, maximum_date),
        min_value=minimum_date,
        max_value=maximum_date,
    )

    if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
        start_date, end_date = selected_dates
    else:
        start_date = minimum_date
        end_date = maximum_date

    st.markdown("**PRODUCT FILTERS**")

    categories = sorted(
        active_data["category"].dropna().astype(str).unique().tolist()
    )

    selected_categories = st.multiselect(
        "Categories",
        categories,
        default=categories,
    )

    products = sorted(
        active_data["product"].dropna().astype(str).unique().tolist()
    )

    selected_products = st.multiselect(
        "Products",
        products,
        default=products,
    )

    st.divider()
    st.caption("ACTIVE DATASET")
    st.markdown(source_label)
    st.caption(
        f"{len(active_data):,} transactions"
    )
    st.caption(
        f"{minimum_date.strftime('%d %b %Y')} — "
        f"{maximum_date.strftime('%d %b %Y')}"
    )

    st.divider()
    st.caption("PROFITIQ · BUSINESS INTELLIGENCE")


filtered = active_data.copy()

filtered["order_date"] = pd.to_datetime(
    filtered["order_date"],
    errors="coerce",
)

filtered = filtered[
    (filtered["order_date"].dt.date >= start_date)
    & (filtered["order_date"].dt.date <= end_date)
    & (filtered["category"].astype(str).isin(selected_categories))
    & (filtered["product"].astype(str).isin(selected_products))
].copy()

if filtered.empty:
    st.warning("No transactions match the selected filters.")
    st.stop()

try:
    analysis = analyze_business_data(filtered)
    recommendations = generate_recommendations(analysis)
    insights = generate_insight_narratives(analysis)
    scorecard = generate_performance_scorecard(analysis)

    # Customer analytics use the full available history, not the selected
    # reporting date range, so first-purchase cohorts are not truncated.
    customer_history = active_data.copy()

    customer_history["order_date"] = pd.to_datetime(
        customer_history["order_date"],
        errors="coerce",
    )

    customer_history = customer_history[
        customer_history["category"].astype(str).isin(selected_categories)
        & customer_history["product"].astype(str).isin(selected_products)
    ].copy()

    if "customer_id" not in customer_history.columns:
        customer_history["customer_id"] = pd.NA

    customer_analysis = analyze_customer_data(customer_history)

except Exception as error:
    st.error(f"Business intelligence analysis failed: {error}")
    st.stop()


sales = analysis["sales"]

total_revenue = sales["revenue"].sum()
total_cogs = sales["cogs"].sum()
total_profit = sales["gross_profit"].sum()
total_quantity = sales["quantity"].sum()
transaction_count = sales["order_id"].nunique()

gross_margin = (
    total_profit / total_revenue * 100
    if total_revenue
    else 0
)

average_order_value = (
    total_revenue / transaction_count
    if transaction_count
    else 0
)


if source_type == "synthetic":
    st.markdown(
        '<div class="demo-banner">'
        'DEMO ENVIRONMENT · SYNTHETIC DATASET · '
        'Results are simulated and do not represent actual client businesses.'
        '</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="demo-banner">'
        'CLIENT DATA · UPLOADED BUSINESS RECORDS · '
        'Analysis is based on the selected uploaded dataset.'
        '</div>',
        unsafe_allow_html=True,
    )

st.caption(
    f"Active source: {source_label}"
)

st.divider()


section_heading(
    "Executive overview",
    "A consolidated view of commercial performance.",
    "01 / PERFORMANCE",
)

kpi_columns = st.columns(5)

kpi_columns[0].metric("Total revenue", money(total_revenue))
kpi_columns[1].metric("Cost of goods sold", money(total_cogs))
kpi_columns[2].metric("Gross profit", money(total_profit))
kpi_columns[3].metric("Gross margin", percentage(gross_margin))
kpi_columns[4].metric("Transactions", f"{transaction_count:,}")

secondary_columns = st.columns(3)

secondary_columns[0].metric("Units sold", f"{total_quantity:,.0f}")
secondary_columns[1].metric("Average transaction value", money(average_order_value))
secondary_columns[2].metric("Products represented", f"{sales['product'].nunique():,}")

st.caption(
    f"Reporting period: {start_date.strftime('%d %b %Y')} "
    f"to {end_date.strftime('%d %b %Y')} · "
    f"{len(sales):,} filtered records"
)

st.divider()


section_heading(
    "Revenue and profitability trends",
    "Track monthly revenue, gross profit and cost of goods sold.",
    "02 / TRENDS",
)

monthly = analysis["monthly_summary"]

trend_left, trend_right = st.columns(2)

with trend_left:
    revenue_chart = px.line(
        monthly,
        x="month",
        y="revenue",
        markers=True,
        title="Monthly revenue",
    )

    revenue_chart.update_traces(
        line={"color": ACCENT, "width": 3},
        marker={"size": 7},
    )

    revenue_chart.update_layout(
        xaxis_title="Month",
        yaxis_title="Revenue (KSh)",
        hovermode="x unified",
    )

    st.plotly_chart(
        chart_layout(revenue_chart),
        use_container_width=True,
    )

with trend_right:
    profit_chart = px.line(
        monthly,
        x="month",
        y="gross_profit",
        markers=True,
        title="Monthly gross profit",
    )

    profit_chart.update_traces(
        line={"color": "#6D806D", "width": 3},
        marker={"size": 7},
    )

    profit_chart.update_layout(
        xaxis_title="Month",
        yaxis_title="Gross profit (KSh)",
        hovermode="x unified",
    )

    st.plotly_chart(
        chart_layout(profit_chart),
        use_container_width=True,
    )

st.markdown("**Monthly performance table**")

show_table(
    monthly,
    {
        "revenue": "KSh {:,.2f}",
        "cogs": "KSh {:,.2f}",
        "gross_profit": "KSh {:,.2f}",
        "gross_margin_pct": "{:.2f}%",
        "revenue_rolling_3m": "KSh {:,.2f}",
    },
)

st.divider()


section_heading(
    "Product profitability",
    "Compare product-level contribution, margins and sales volumes.",
    "03 / PRODUCTS",
)

product_summary = analysis["product_summary"]

product_left, product_right = st.columns(2)

with product_left:
    product_chart = px.bar(
        product_summary.sort_values("gross_profit"),
        x="gross_profit",
        y="product",
        orientation="h",
        title="Gross profit by product",
    )

    product_chart.update_traces(
        marker_color=ACCENT,
        hovertemplate="%{y}<br>KSh %{x:,.0f}<extra></extra>",
    )

    product_chart.update_layout(
        xaxis_title="Gross profit (KSh)",
        yaxis_title="",
    )

    st.plotly_chart(
        chart_layout(product_chart),
        use_container_width=True,
    )

with product_right:
    margin_chart = px.bar(
        product_summary.sort_values("gross_margin_pct"),
        x="gross_margin_pct",
        y="product",
        orientation="h",
        title="Gross margin by product",
    )

    margin_chart.update_traces(
        marker_color="#6D806D",
        hovertemplate="%{y}<br>%{x:.2f}%<extra></extra>",
    )

    margin_chart.update_layout(
        xaxis_title="Gross margin (%)",
        yaxis_title="",
    )

    st.plotly_chart(
        chart_layout(margin_chart),
        use_container_width=True,
    )

show_table(
    product_summary,
    {
        "revenue": "KSh {:,.2f}",
        "cogs": "KSh {:,.2f}",
        "gross_profit": "KSh {:,.2f}",
        "gross_margin_pct": "{:.2f}%",
        "quantity": "{:,.0f}",
        "profit_contribution_pct": "{:.2f}%",
        "cumulative_profit_pct": "{:.2f}%",
    },
)

st.divider()


section_heading(
    "Category performance",
    "Understand how each product category contributes to the business.",
    "04 / CATEGORIES",
)

category_summary = analysis["category_summary"]

category_left, category_right = st.columns(2)

with category_left:
    category_chart = px.pie(
        category_summary,
        names="category",
        values="revenue",
        hole=0.62,
        title="Revenue contribution by category",
        color_discrete_sequence=PALETTE,
    )

    category_chart.update_traces(
        textposition="inside",
        textinfo="percent",
        marker={"line": {"color": "#FFFFFF", "width": 2}},
    )

    st.plotly_chart(
        chart_layout(category_chart),
        use_container_width=True,
    )

with category_right:
    category_profit_chart = px.bar(
        category_summary.sort_values("gross_profit"),
        x="gross_profit",
        y="category",
        orientation="h",
        title="Gross profit by category",
        color_discrete_sequence=[ACCENT],
    )

    category_profit_chart.update_layout(
        xaxis_title="Gross profit (KSh)",
        yaxis_title="",
    )

    st.plotly_chart(
        chart_layout(category_profit_chart),
        use_container_width=True,
    )

show_table(
    category_summary,
    {
        "revenue": "KSh {:,.2f}",
        "cogs": "KSh {:,.2f}",
        "gross_profit": "KSh {:,.2f}",
        "gross_margin_pct": "{:.2f}%",
        "quantity": "{:,.0f}",
    },
)

st.divider()


section_heading(
    "Pareto analysis",
    "Identify the products responsible for the largest share of gross profit.",
    "05 / PROFIT CONTRIBUTION",
)

pareto = analysis["pareto_analysis"].copy()

pareto_chart = go.Figure()

pareto_chart.add_trace(
    go.Bar(
        x=pareto["product"],
        y=pareto["gross_profit"],
        name="Gross profit",
        marker_color=ACCENT,
        yaxis="y",
    )
)

pareto_chart.add_trace(
    go.Scatter(
        x=pareto["product"],
        y=pareto["cumulative_profit_pct"],
        mode="lines+markers",
        name="Cumulative contribution",
        line={"color": "#6D806D", "width": 3},
        marker={"size": 7},
        yaxis="y2",
    )
)

pareto_chart.update_layout(
    title="Product contribution to gross profit",
    xaxis_title="Product",
    yaxis_title="Gross profit (KSh)",
    yaxis2={
        "title": "Cumulative contribution (%)",
        "overlaying": "y",
        "side": "right",
        "range": [0, 105],
        "showgrid": False,
    },
    hovermode="x unified",
)

st.plotly_chart(
    chart_layout(pareto_chart, 430),
    use_container_width=True,
)

show_table(
    pareto[
        [
            "product",
            "gross_profit",
            "profit_contribution_pct",
            "cumulative_profit_pct",
            "pareto_group",
        ]
    ],
    {
        "gross_profit": "KSh {:,.2f}",
        "profit_contribution_pct": "{:.2f}%",
        "cumulative_profit_pct": "{:.2f}%",
    },
)

st.divider()


section_heading(
    "Discount performance",
    "Examine the relationship between discount levels, sales and margins.",
    "06 / PRICING",
)

discount_summary = analysis["discount_summary"].copy()

discount_summary["discount_label"] = discount_summary[
    "discount_pct"
].map(lambda value: f"{value:g}%")

discount_left, discount_right = st.columns(2)

with discount_left:
    discount_revenue_chart = px.bar(
        discount_summary,
        x="discount_label",
        y="revenue",
        title="Revenue by discount level",
        color_discrete_sequence=[ACCENT],
    )

    discount_revenue_chart.update_layout(
        xaxis_title="Discount",
        yaxis_title="Revenue (KSh)",
    )

    st.plotly_chart(
        chart_layout(discount_revenue_chart),
        use_container_width=True,
    )

with discount_right:
    discount_margin_chart = px.bar(
        discount_summary,
        x="discount_label",
        y="gross_margin_pct",
        title="Gross margin by discount level",
        color_discrete_sequence=["#6D806D"],
    )

    discount_margin_chart.update_layout(
        xaxis_title="Discount",
        yaxis_title="Gross margin (%)",
    )

    st.plotly_chart(
        chart_layout(discount_margin_chart),
        use_container_width=True,
    )

show_table(
    discount_summary[
        [
            "discount_label",
            "transactions",
            "revenue",
            "gross_profit",
            "gross_margin_pct",
        ]
    ],
    {
        "transactions": "{:,.0f}",
        "revenue": "KSh {:,.2f}",
        "gross_profit": "KSh {:,.2f}",
        "gross_margin_pct": "{:.2f}%",
    },
)

st.caption(
    "Discount and margin patterns are descriptive. "
    "They do not establish that discounts alone caused profitability changes."
)

st.divider()


section_heading(
    "Margin risk screening",
    "Classify products according to their observed gross margin.",
    "07 / RISK MONITORING",
)

margin_summary = analysis["margin_summary"]

critical_count = (
    margin_summary["margin_status"] == "Critical"
).sum()

attention_count = (
    margin_summary["margin_status"] == "Needs attention"
).sum()

healthy_count = (
    margin_summary["margin_status"] == "Healthy"
).sum()

risk_columns = st.columns(3)

risk_columns[0].metric("Critical margin", f"{critical_count}")
risk_columns[1].metric("Needs attention", f"{attention_count}")
risk_columns[2].metric("Healthy margin", f"{healthy_count}")

show_table(
    margin_summary,
    {
        "revenue": "KSh {:,.2f}",
        "gross_profit": "KSh {:,.2f}",
        "gross_margin_pct": "{:.2f}%",
    },
)

st.divider()


section_heading(
    "Business performance scorecard",
    "A weighted assessment of profitability, growth, product health and business risk.",
    "08 / SCORECARD",
)

score_left, score_right = st.columns([1, 2])

with score_left:
    st.metric(
        "Overall performance score",
        f"{scorecard['overall_score']:.1f} / 100",
    )

    st.subheader(scorecard["grade"])

    st.caption(
        f"{scorecard['available_dimensions']} of "
        f"{scorecard['total_dimensions']} dimensions assessed."
    )

    st.progress(
        min(max(scorecard["overall_score"] / 100, 0.0), 1.0)
    )

with score_right:
    st.markdown("**Performance dimension breakdown**")

    st.dataframe(
        scorecard["components"][
            [
                "dimension",
                "weight_pct",
                "score",
                "weighted_contribution",
                "finding",
            ]
        ],
        use_container_width=True,
        hide_index=True,
        column_config={
            "weight_pct": st.column_config.NumberColumn(
                "Weight",
                format="%.1f%%",
            ),
            "score": st.column_config.NumberColumn(
                "Score",
                format="%.0f / 100",
            ),
            "weighted_contribution": st.column_config.NumberColumn(
                "Weighted contribution",
                format="%.2f",
            ),
        },
    )

st.caption(
    f"Weight coverage: {scorecard['weight_coverage_pct']:.1f}%. "
    "Scores use PROFITIQ's internal screening thresholds and "
    "should not be interpreted as industry benchmarks."
)

st.divider()


section_heading(
    "Customer intelligence",
    "Understand customer value, purchasing behaviour and retention.",
    "09 / CUSTOMER ANALYTICS",
)

if not customer_analysis["customer_data_available"]:
    st.info(
        customer_analysis["message"]
        + " Upload genuine customer IDs to unlock customer analytics."
    )

else:
    customer_metrics = customer_analysis["metrics"]

    customer_kpis = st.columns(5)

    customer_kpis[0].metric(
        "Total customers",
        f"{customer_metrics['total_customers']:,}",
    )

    customer_kpis[1].metric(
        "New customers",
        f"{customer_metrics['new_customers']:,}",
    )

    customer_kpis[2].metric(
        "Returning customers",
        f"{customer_metrics['returning_customers']:,}",
    )

    customer_kpis[3].metric(
        "Repeat purchase rate",
        f"{customer_metrics['repeat_purchase_rate']:.2f}%",
    )

    customer_kpis[4].metric(
        "Average orders",
        f"{customer_metrics['average_orders_per_customer']:.2f}",
    )

    value_columns = st.columns(3)

    value_columns[0].metric(
        "Average customer revenue",
        money(customer_metrics["average_customer_revenue"]),
    )

    value_columns[1].metric(
        "Total customer revenue",
        money(customer_metrics["total_customer_revenue"]),
    )

    value_columns[2].metric(
        "Observation period",
        f"{customer_metrics['observation_months']:.1f} months",
    )

    st.divider()

    st.markdown("**Cohort retention analysis**")

    st.caption(
        "Percentage of each first-purchase cohort that made another "
        "purchase in each subsequent month. Month 0 is the acquisition month."
    )

    cohort_retention = customer_analysis["cohort_retention"]

    if cohort_retention is not None and not cohort_retention.empty:
        retention_display = cohort_retention.set_index("cohort_month")

        retention_values = retention_display.drop(
            columns=["cohort_size"]
        )

        cohort_chart = px.imshow(
            retention_values,
            text_auto=".1f",
            aspect="auto",
            color_continuous_scale=[
                "#F5F2EB",
                "#DCE8D5",
                "#A9C69B",
                "#658B5C",
            ],
            zmin=0,
            zmax=100,
            labels={
                "x": "Months since first purchase",
                "y": "Customer cohort",
                "color": "Retention (%)",
            },
        )

        cohort_chart.update_layout(
            height=max(350, len(retention_values) * 55),
        )

        st.plotly_chart(
            chart_layout(cohort_chart),
            use_container_width=True,
        )

        st.markdown("**Cohort retention table**")

        show_table(cohort_retention)

        show_export(
            cohort_retention,
            "cohort_retention.csv",
            "Download cohort retention CSV",
        )

    else:
        st.info(
            "Insufficient customer purchase history for cohort analysis."
        )

    st.divider()

    st.markdown("**Customer segment performance**")

    segment_summary = customer_analysis["segment_summary"]

    if segment_summary is not None and not segment_summary.empty:
        segment_left, segment_right = st.columns(2)

        with segment_left:
            segment_chart = px.bar(
                segment_summary,
                x="segment",
                y="customers",
                title="Customers by segment",
                color_discrete_sequence=[ACCENT],
            )

            st.plotly_chart(
                chart_layout(segment_chart),
                use_container_width=True,
            )

        with segment_right:
            segment_revenue_chart = px.bar(
                segment_summary,
                x="segment",
                y="revenue",
                title="Revenue by customer segment",
                color_discrete_sequence=["#6D806D"],
            )

            segment_revenue_chart.update_layout(
                yaxis_title="Revenue (KSh)",
            )

            st.plotly_chart(
                chart_layout(segment_revenue_chart),
                use_container_width=True,
            )

        show_table(
            segment_summary,
            {
                "revenue": "KSh {:,.2f}",
                "gross_profit": "KSh {:,.2f}",
                "average_orders": "{:.2f}",
                "average_recency_days": "{:.1f}",
            },
        )

    st.markdown("**High-value customers**")

    customer_summary = customer_analysis["customer_summary"]

    if customer_summary is not None and not customer_summary.empty:
        high_value = customer_summary[
            customer_summary["segment"].isin(
                ["Champions", "Loyal Customers"]
            )
        ].sort_values(
            "total_revenue",
            ascending=False,
        )

        show_table(high_value.head(20))

        st.markdown("**At-risk and inactive customers**")

        at_risk = customer_summary[
            customer_summary["segment"].isin(
                ["At Risk", "Hibernating"]
            )
        ].sort_values(
            "recency_days",
            ascending=False,
        )

        show_table(at_risk.head(20))

    st.markdown("**RFM analysis**")

    show_table(customer_analysis["rfm_analysis"])

    st.caption(
        "RFM segmentation uses recency, frequency and monetary behaviour. "
        "The annualized customer revenue figure is a historical run-rate "
        "proxy, not a predictive customer lifetime value estimate."
    )

st.divider()


section_heading(
    "Automated business insights",
    "Understand what happened, why it matters and what management should investigate.",
    "08 / INSIGHTS",
)

insight_columns = st.columns(4)

for index, priority in enumerate(
    ["High", "Medium", "Positive", "Information"]
):
    count = (insights["priority"] == priority).sum()

    insight_columns[index].metric(
        f"{priority} insights",
        int(count),
    )

for _, insight in insights.iterrows():
    with st.container(border=True):
        st.markdown(f"**{insight['headline']}**")

        st.caption(
            f"{insight['area']} · {insight['priority']} priority"
        )

        st.write(insight["narrative"])

        st.caption(f"Evidence: {insight['evidence']}")

st.caption(
    "Automated insights are generated from the active dataset "
    "and selected filters. They are decision-support findings, "
    "not proof of causation."
)

st.divider()


section_heading(
    "Business recommendations",
    "Prioritised actions based on profitability, performance trends and statistical evidence.",
    "08 / RECOMMENDATIONS",
)

priority_columns = st.columns(3)

for index, priority in enumerate(["High", "Medium", "Low"]):
    count = (recommendations["priority"] == priority).sum()

    priority_columns[index].metric(
        f"{priority} priority",
        int(count),
    )

st.dataframe(
    recommendations[
        [
            "priority",
            "area",
            "finding",
            "recommended_action",
            "evidence",
        ]
    ],
    use_container_width=True,
    hide_index=True,
)

st.caption(
    "Recommendations are analytical decision-support signals. "
    "Review business context before implementing them."
)

st.divider()


section_heading(
    "Statistical intelligence",
    "Review statistical relationships, hypothesis tests and regression results.",
    "09 / STATISTICS",
)

stat_left, stat_right = st.columns(2)

with stat_left:
    st.markdown("**Hypothesis testing**")

    hypothesis = analysis["hypothesis_testing"]

    if not hypothesis.empty:
        show_table(
            hypothesis,
            {
                "discounted_mean_margin_pct": "{:.2f}%",
                "non_discounted_mean_margin_pct": "{:.2f}%",
                "mean_difference_percentage_points": "{:.2f}",
                "t_statistic": "{:.4f}",
                "p_value": "{:.6g}",
                "confidence_interval_lower": "{:.2f}",
                "confidence_interval_upper": "{:.2f}",
            },
        )
    else:
        st.info("Insufficient observations for the two-group hypothesis test.")

with stat_right:
    st.markdown("**Regression coefficients**")

    regression = analysis["regression_coefficients"]

    if not regression.empty:
        show_table(
            regression,
            {
                "coefficient": "{:,.4f}",
                "standard_error": "{:,.4f}",
                "t_statistic": "{:,.4f}",
                "p_value": "{:.6g}",
            },
        )
    else:
        st.info("Regression could not be estimated for this dataset.")

st.markdown("**Regression model summary**")

regression_summary = analysis["regression_summary"]

if not regression_summary.empty:
    show_table(
        regression_summary,
        {
            "r_squared": "{:.4f}",
            "adjusted_r_squared": "{:.4f}",
            "f_statistic": "{:.4f}",
            "f_p_value": "{:.6g}",
        },
    )

st.markdown("**Correlation analysis**")

correlation = analysis["correlation_analysis"]

if not correlation.empty:
    show_table(
        correlation,
        {
            "pearson_correlation": "{:.4f}",
            "p_value": "{:.6g}",
        },
    )
else:
    st.info("Insufficient variation for correlation analysis.")

st.caption(
    "Statistical significance does not establish causality. "
    "Interpret regression and correlation results in the context of "
    "the available variables and sample size."
)

st.divider()


section_heading(
    "Forecasting and model validation",
    "Compare forecasting accuracy and inspect future estimates.",
    "09 / FORECASTING",
)

forecast_left, forecast_right = st.columns(2)

comparison = analysis["forecast_model_comparison"]
forecasts = analysis["validated_forecasts"]

with forecast_left:
    st.markdown("**Forecast model comparison**")

    if not comparison.empty:
        show_table(
            comparison,
            {
                "mae": "KSh {:,.2f}",
                "rmse": "KSh {:,.2f}",
                "mape_pct": "{:.2f}%",
            },
        )
    else:
        st.info(
            "At least six monthly observations are required "
            "for the three-month forecast validation."
        )

with forecast_right:
    st.markdown("**Future forecasts**")

    if not forecasts.empty:
        forecast_chart = px.line(
            forecasts,
            x="date",
            y="forecast",
            color="metric",
            markers=True,
            title="Forecasted business performance",
            color_discrete_sequence=PALETTE,
        )

        forecast_chart.update_layout(
            xaxis_title="Forecast month",
            yaxis_title="Forecast value (KSh)",
        )

        st.plotly_chart(
            chart_layout(forecast_chart),
            use_container_width=True,
        )

        show_table(
            forecasts,
            {
                "forecast": "KSh {:,.2f}",
            },
        )
    else:
        st.info("No future forecasts could be generated.")

st.caption(
    "Forecasts are estimates, not guaranteed outcomes. "
    "A short history or volatile monthly sales can produce substantial errors."
)

st.divider()


section_heading(
    "Export centre",
    "Download analytical reports generated from the active dataset.",
    "10 / REPORTS",
)

report_pdf = generate_executive_report(
    sales=sales,
    analysis=analysis,
    recommendations=recommendations,
    source_type=source_type,
    scorecard=scorecard,
)

st.download_button(
    label="Download Executive Business Report (PDF)",
    data=report_pdf,
    file_name="PROFITIQ_Executive_Report.pdf",
    mime="application/pdf",
    use_container_width=True,
    key="executive_report_pdf",
)

exports = [
    (
        "Customer analysis",
        customer_analysis["customer_summary"],
        "customer_analysis.csv",
    ),
    (
        "Customer segmentation",
        customer_analysis["segment_summary"],
        "customer_segments.csv",
    ),
    (
        "RFM analysis",
        customer_analysis["rfm_analysis"],
        "customer_rfm_analysis.csv",
    ),
    (
        "Cohort retention",
        customer_analysis["cohort_retention"],
        "cohort_retention.csv",
    ),
    (
        "Product profitability",
        analysis["product_summary"],
        "product_profitability.csv",
    ),
    (
        "Category performance",
        analysis["category_summary"],
        "category_profitability.csv",
    ),
    (
        "Monthly performance",
        analysis["monthly_summary"],
        "monthly_performance.csv",
    ),
    (
        "Pareto analysis",
        analysis["pareto_analysis"],
        "pareto_analysis.csv",
    ),
    (
        "Discount analysis",
        analysis["discount_summary"],
        "discount_analysis.csv",
    ),
    (
        "Margin risk",
        analysis["margin_summary"],
        "margin_analysis.csv",
    ),
    (
        "Correlation analysis",
        analysis["correlation_analysis"],
        "correlation_analysis.csv",
    ),
    (
        "Hypothesis testing",
        analysis["hypothesis_testing"],
        "hypothesis_testing.csv",
    ),
    (
        "Regression coefficients",
        analysis["regression_coefficients"],
        "regression_coefficients.csv",
    ),
    (
        "Business recommendations",
        recommendations,
        "business_recommendations.csv",
    ),
    (
        "Automated business insights",
        insights,
        "automated_business_insights.csv",
    ),
    (
        "Performance scorecard",
        scorecard["components"],
        "performance_scorecard.csv",
    ),
    (
        "Regression summary",
        analysis["regression_summary"],
        "regression_summary.csv",
    ),
    (
        "Forecast comparison",
        analysis["forecast_model_comparison"],
        "forecast_model_comparison.csv",
    ),
    (
        "Future forecasts",
        analysis["validated_forecasts"],
        "validated_forecasts.csv",
    ),
]

export_columns = st.columns(3)

for index, (label, report, filename) in enumerate(exports):
    with export_columns[index % 3]:
        show_export(
            report,
            filename,
            f"↓  {label}",
        )

st.markdown(
    """
    <div class="footer">
        <strong>PROFITIQ</strong> &nbsp;·&nbsp;
        Retail profitability intelligence
        <br>
        Business intelligence generated from the active dataset.
    </div>
    """,
    unsafe_allow_html=True,
)
