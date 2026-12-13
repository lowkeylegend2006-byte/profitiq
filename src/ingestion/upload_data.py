
from pathlib import Path
from io import BytesIO
import re

import numpy as np
import pandas as pd


REQUIRED_FIELDS = [
    "order_date",
    "product",
    "quantity",
    "unit_price",
    "unit_cost",
]

OPTIONAL_FIELDS = [
    "order_id",
    "customer_id",
    "category",
    "discount_rate",
]

FIELD_ALIASES = {
    "order_id": [
        "order_id",
        "orderid",
        "transaction_id",
        "transactionid",
        "invoice_id",
        "invoice_number",
        "receipt_number",
        "sale_id",
    ],
    "customer_id": [
        "customer_id",
        "customerid",
        "client_id",
        "clientid",
        "buyer_id",
        "buyerid",
        "customer_number",
        "client_number",
        "account_customer_id",
    ],
    "order_date": [
        "order_date",
        "date",
        "transaction_date",
        "sales_date",
        "invoice_date",
        "created_at",
    ],
    "product": [
        "product",
        "product_name",
        "item",
        "item_name",
        "description",
        "stock_item",
    ],
    "category": [
        "category",
        "product_category",
        "item_category",
        "department",
    ],
    "quantity": [
        "quantity",
        "qty",
        "units",
        "units_sold",
        "quantity_sold",
    ],
    "unit_price": [
        "unit_price",
        "selling_price",
        "sale_price",
        "price",
        "sellingprice",
        "unit_selling_price",
    ],
    "unit_cost": [
        "unit_cost",
        "cost_price",
        "purchase_price",
        "buying_price",
        "cost",
        "unit_cost_price",
    ],
    "discount_rate": [
        "discount_rate",
        "discount",
        "discount_pct",
        "discount_percent",
        "discount_percentage",
    ],
}


class DataIngestionError(Exception):
    pass


def normalize_header(value):
    value = str(value).strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def load_uploaded_file(uploaded_file):
    filename = getattr(uploaded_file, "name", None)

    if filename is None:
        filename = str(uploaded_file)

    extension = Path(filename).suffix.lower()

    try:
        if hasattr(uploaded_file, "getvalue"):
            content = uploaded_file.getvalue()
            source = BytesIO(content)
        elif hasattr(uploaded_file, "read"):
            content = uploaded_file.read()
            source = BytesIO(content)
        else:
            source = uploaded_file

        if hasattr(source, "seek"):
            source.seek(0)

        if extension == ".csv":
            dataframe = pd.read_csv(source)
        elif extension in [".xlsx", ".xls"]:
            dataframe = pd.read_excel(source)
        else:
            raise DataIngestionError(
                "Unsupported file type. Upload a CSV or Excel file."
            )

    except DataIngestionError:
        raise
    except Exception as error:
        raise DataIngestionError(
            f"Could not read the uploaded file: {error}"
        ) from error

    if dataframe.empty:
        raise DataIngestionError("The uploaded file contains no records.")

    dataframe.columns = [
        normalize_header(column)
        for column in dataframe.columns
    ]

    if len(set(dataframe.columns)) != len(dataframe.columns):
        raise DataIngestionError(
            "The file contains duplicate column names after normalization."
        )

    return dataframe


def detect_column_mapping(dataframe):
    available_columns = set(dataframe.columns)
    mapping = {}

    for field, aliases in FIELD_ALIASES.items():
        for alias in aliases:
            normalized_alias = normalize_header(alias)

            if normalized_alias in available_columns:
                mapping[field] = normalized_alias
                break

    return mapping


def validate_column_mapping(dataframe, column_mapping):
    missing_fields = [
        field
        for field in REQUIRED_FIELDS
        if not column_mapping.get(field)
    ]

    if missing_fields:
        raise DataIngestionError(
            "Map these required fields before processing: "
            + ", ".join(missing_fields)
        )

    invalid_sources = [
        source
        for source in column_mapping.values()
        if source and source not in dataframe.columns
    ]

    if invalid_sources:
        raise DataIngestionError(
            "These mapped columns do not exist in the uploaded file: "
            + ", ".join(invalid_sources)
        )

    mapped_sources = [
        column_mapping[field]
        for field in REQUIRED_FIELDS
    ]

    if len(set(mapped_sources)) != len(mapped_sources):
        raise DataIngestionError(
            "Each required field must map to a different source column."
        )


def prepare_business_data(dataframe, column_mapping):
    validate_column_mapping(dataframe, column_mapping)

    result = pd.DataFrame(index=dataframe.index)

    for field in REQUIRED_FIELDS + OPTIONAL_FIELDS:
        source_column = column_mapping.get(field)

        if source_column:
            result[field] = dataframe[source_column]
        else:
            result[field] = np.nan

    result["order_date"] = pd.to_datetime(
        result["order_date"],
        errors="coerce",
    )

    result["product"] = (
        result["product"]
        .astype("string")
        .str.strip()
    )

    result["customer_id"] = (
        result["customer_id"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
    )

    result["quantity"] = pd.to_numeric(
        result["quantity"],
        errors="coerce",
    )

    result["unit_price"] = pd.to_numeric(
        result["unit_price"],
        errors="coerce",
    )

    result["unit_cost"] = pd.to_numeric(
        result["unit_cost"],
        errors="coerce",
    )

    if result["discount_rate"].notna().any():
        result["discount_rate"] = pd.to_numeric(
            result["discount_rate"],
            errors="coerce",
        )
    else:
        result["discount_rate"] = 0.0

    if result["order_id"].isna().all():
        result["order_id"] = [
            f"UPLOAD-{index + 1:06d}"
            for index in range(len(result))
        ]
    else:
        missing_ids = result["order_id"].isna()
        result.loc[missing_ids, "order_id"] = [
            f"UPLOAD-{index + 1:06d}"
            for index in result.index[missing_ids]
        ]

    if result["category"].isna().all():
        result["category"] = "Uncategorized"
    else:
        result["category"] = (
            result["category"]
            .fillna("Uncategorized")
            .astype("string")
            .str.strip()
        )

    invalid_dates = result["order_date"].isna()
    invalid_products = (
        result["product"].isna()
        | result["product"].eq("")
    )
    invalid_quantity = (
        result["quantity"].isna()
        | (result["quantity"] <= 0)
    )
    invalid_price = (
        result["unit_price"].isna()
        | (result["unit_price"] < 0)
    )
    invalid_cost = (
        result["unit_cost"].isna()
        | (result["unit_cost"] < 0)
    )
    invalid_discount = (
        result["discount_rate"].isna()
        | (result["discount_rate"] < 0)
        | (result["discount_rate"] > 100)
    )

    validation_errors = {
        "Invalid or missing dates": invalid_dates,
        "Missing product names": invalid_products,
        "Invalid quantities": invalid_quantity,
        "Invalid unit prices": invalid_price,
        "Invalid unit costs": invalid_cost,
        "Invalid discount values": invalid_discount,
    }

    error_summary = {
        label: int(mask.sum())
        for label, mask in validation_errors.items()
        if mask.any()
    }

    if error_summary:
        details = "; ".join(
            f"{label}: {count}"
            for label, count in error_summary.items()
        )

        raise DataIngestionError(
            f"Data validation failed. {details}. "
            "Correct the source file and upload it again."
        )

    if result["discount_rate"].max() > 1:
        result["discount_rate"] = (
            result["discount_rate"] / 100
        )

    if (result["discount_rate"] > 1).any():
        raise DataIngestionError(
            "Discount rates must be between 0 and 1, "
            "or between 0 and 100 when entered as percentages."
        )

    result["order_id"] = result["order_id"].astype("string")
    result["category"] = result["category"].replace("", "Uncategorized")
    result["quantity"] = result["quantity"].astype(float)
    result["unit_price"] = result["unit_price"].astype(float)
    result["unit_cost"] = result["unit_cost"].astype(float)

    result["gross_sales"] = (
        result["quantity"] * result["unit_price"]
    )

    result["discount_amount"] = (
        result["gross_sales"] * result["discount_rate"]
    )

    result["revenue"] = (
        result["gross_sales"] - result["discount_amount"]
    )

    result["cogs"] = (
        result["quantity"] * result["unit_cost"]
    )

    result["gross_profit"] = (
        result["revenue"] - result["cogs"]
    )

    result["gross_margin_pct"] = np.where(
        result["revenue"] > 0,
        result["gross_profit"] / result["revenue"] * 100,
        0.0,
    )

    result = result[
        [
            "order_id",
            "customer_id",
            "order_date",
            "product",
            "category",
            "quantity",
            "unit_price",
            "discount_rate",
            "unit_cost",
            "gross_sales",
            "discount_amount",
            "revenue",
            "cogs",
            "gross_profit",
            "gross_margin_pct",
        ]
    ]

    result = result.sort_values(
        "order_date"
    ).reset_index(drop=True)

    return result


def get_data_quality_summary(dataframe):
    customer_data_available = (
        "customer_id" in dataframe.columns
        and dataframe["customer_id"].notna().any()
    )

    unique_customers = (
        int(dataframe["customer_id"].nunique())
        if customer_data_available
        else 0
    )

    identified_transactions = (
        int(dataframe["customer_id"].notna().sum())
        if "customer_id" in dataframe.columns
        else 0
    )

    return {
        "records": int(len(dataframe)),
        "products": int(dataframe["product"].nunique()),
        "categories": int(dataframe["category"].nunique()),
        "revenue": float(dataframe["revenue"].sum()),
        "cogs": float(dataframe["cogs"].sum()),
        "gross_profit": float(dataframe["gross_profit"].sum()),
        "gross_margin_pct": (
            float(dataframe["gross_profit"].sum())
            / float(dataframe["revenue"].sum())
            * 100
            if dataframe["revenue"].sum() > 0
            else 0.0
        ),
        "missing_values": int(dataframe.isna().sum().sum()),
        "duplicate_order_ids": int(
            dataframe["order_id"].duplicated().sum()
        ),
        "customer_data_available": customer_data_available,
        "identified_transactions": identified_transactions,
        "unique_customers": unique_customers,
        "start_date": dataframe["order_date"].min(),
        "end_date": dataframe["order_date"].max(),
    }
