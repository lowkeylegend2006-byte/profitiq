
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ingestion.upload_data import (
    DataIngestionError,
    REQUIRED_FIELDS,
    OPTIONAL_FIELDS,
    FIELD_ALIASES,
    load_uploaded_file,
    detect_column_mapping,
    prepare_business_data,
    get_data_quality_summary,
)


ROOT = Path(__file__).resolve().parents[1]

FIELD_LABELS = {
    "order_id": "Transaction ID",
    "order_date": "Transaction date",
    "product": "Product name",
    "category": "Category",
    "customer_id": "Customer ID",
    "quantity": "Quantity sold",
    "unit_price": "Unit selling price",
    "unit_cost": "Unit cost",
    "discount_rate": "Discount rate",
}

FIELD_HELP = {
    "order_id": "Optional unique identifier for each transaction.",
    "order_date": "Date the transaction occurred.",
    "product": "Name of the product sold.",
    "category": "Optional product category.",
    "quantity": "Number of units sold.",
    "customer_id": "Optional stable identifier for a customer across transactions. Do not use transaction IDs here.",
    "unit_price": "Selling price per unit before discount.",
    "unit_cost": "Cost per unit to the business.",
    "discount_rate": "Enter consistently as decimals (0.05) or percentages (5).",
}


def render_data_import():
    st.markdown(
        '<div class="section-kicker">11 / BUSINESS DATA</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-heading">Import business data</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-description">'
        'Upload a sales file, map its columns and validate the records '
        'before generating profitability results.'
        '</div>',
        unsafe_allow_html=True,
    )

    st.info(
        "Uploaded records are kept separate from the synthetic "
        "demonstration dataset. PROFITIQ does not combine the two."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        key="business_data_uploader",
        help="Upload a file containing transaction-level sales records.",
    )

    if uploaded_file is None:
        st.caption(
            "Required fields: transaction date, product, quantity, "
            "unit selling price and unit cost."
        )
        return

    try:
        source_data = load_uploaded_file(uploaded_file)
    except DataIngestionError as error:
        st.error(str(error))
        return
    except Exception as error:
        st.error(f"Unable to read the uploaded file: {error}")
        return

    if source_data.empty:
        st.warning("The uploaded file contains no records.")
        return

    st.markdown("**File overview**")

    overview_columns = st.columns(3)
    overview_columns[0].metric("Source records", f"{len(source_data):,}")
    overview_columns[1].metric("Source columns", f"{len(source_data.columns):,}")
    overview_columns[2].metric("File", uploaded_file.name)

    with st.expander("Preview uploaded source data", expanded=False):
        st.dataframe(
            source_data.head(20),
            use_container_width=True,
            hide_index=True,
        )

    detected_mapping = detect_column_mapping(source_data)

    st.markdown("**Map your columns**")
    st.caption(
        "PROFITIQ detects common column names automatically. "
        "Review the selections and change any incorrect mappings."
    )

    available_columns = ["Not mapped"] + source_data.columns.tolist()
    mapping = {}

    field_order = REQUIRED_FIELDS + OPTIONAL_FIELDS

    for start in range(0, len(field_order), 2):
        pair = field_order[start:start + 2]
        columns = st.columns(2)

        for index, field in enumerate(pair):
            detected = detected_mapping.get(field)
            default_index = (
                available_columns.index(detected)
                if detected in available_columns
                else 0
            )

            with columns[index]:
                selected = st.selectbox(
                    FIELD_LABELS.get(field, field.replace("_", " ").title()),
                    options=available_columns,
                    index=default_index,
                    key=f"import_mapping_{field}",
                    help=FIELD_HELP.get(field, ""),
                )

                mapping[field] = (
                    None if selected == "Not mapped" else selected
                )

    missing_fields = [
        field for field in REQUIRED_FIELDS
        if not mapping.get(field)
    ]

    mapped_required = [
        mapping[field]
        for field in REQUIRED_FIELDS
        if mapping.get(field)
    ]

    duplicate_sources = len(mapped_required) != len(set(mapped_required))

    if missing_fields:
        st.warning(
            "Map all required fields before processing: "
            + ", ".join(FIELD_LABELS[field] for field in missing_fields)
        )

    if duplicate_sources:
        st.warning(
            "Each required field must use a different source column."
        )

    process_disabled = bool(missing_fields or duplicate_sources)

    st.divider()

    if st.button(
        "Validate and process data",
        type="primary",
        disabled=process_disabled,
        use_container_width=True,
        key="process_business_upload",
    ):
        try:
            processed_data = prepare_business_data(
                source_data.copy(),
                mapping,
            )

            st.session_state["business_upload_data"] = processed_data
            st.session_state["business_upload_filename"] = uploaded_file.name
            st.session_state["business_upload_mapping"] = mapping

            st.success("Business data passed validation and was processed.")

        except DataIngestionError as error:
            st.session_state.pop("business_upload_data", None)
            st.error(str(error))

        except Exception as error:
            st.session_state.pop("business_upload_data", None)
            st.error(f"Processing failed: {error}")

    processed_data = st.session_state.get("business_upload_data")

    if processed_data is None:
        return

    if st.session_state.get("business_upload_filename") != uploaded_file.name:
        st.info("Process the newly uploaded file to view its results.")
        return

    st.divider()
    st.markdown("**Business data quality and profitability**")

    summary = get_data_quality_summary(processed_data)

    metric_columns = st.columns(4)

    metric_columns[0].metric(
        "Valid records",
        f"{summary['records']:,}",
    )
    metric_columns[1].metric(
        "Revenue",
        f"KSh {summary['revenue']:,.0f}",
    )
    metric_columns[2].metric(
        "Gross profit",
        f"KSh {summary['gross_profit']:,.0f}",
    )
    metric_columns[3].metric(
        "Gross margin",
        f"{summary['gross_margin_pct']:.2f}%",
    )

    detail_columns = st.columns(4)

    detail_columns[0].metric(
        "Products",
        f"{summary['products']:,}",
    )
    detail_columns[1].metric(
        "Categories",
        f"{summary['categories']:,}",
    )
    detail_columns[2].metric(
        "Missing values",
        f"{summary['missing_values']:,}",
    )
    detail_columns[3].metric(
        "Duplicate transaction IDs",
        f"{summary['duplicate_order_ids']:,}",
    )

    st.caption(
        f"Reporting period: {summary['start_date']:%d %b %Y} "
        f"to {summary['end_date']:%d %b %Y}"
    )

    st.markdown("**Processed transaction preview**")

    st.dataframe(
        processed_data.head(100),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        label="Download processed business data",
        data=processed_data.to_csv(index=False).encode("utf-8"),
        file_name="profitiq_processed_business_data.csv",
        mime="text/csv",
        use_container_width=True,
        key="download_processed_business_data",
    )

    st.download_button(
        label="Download data quality summary",
        data=pd.DataFrame([summary]).to_csv(index=False).encode("utf-8"),
        file_name="profitiq_business_data_quality.csv",
        mime="text/csv",
        use_container_width=True,
        key="download_business_data_quality",
    )

    st.caption(
        "Financial values are calculated in the same currency as the "
        "uploaded unit prices and costs. PROFITIQ currently labels "
        "dashboard financial values as KSh, so upload KSh-denominated "
        "records when using the standard dashboard."
    )
