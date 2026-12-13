
from io import BytesIO
from xml.sax.saxutils import escape

import pandas as pd

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


BACKGROUND = colors.HexColor("#F5F2EB")
SURFACE = colors.white
TEXT = colors.HexColor("#292820")
MUTED = colors.HexColor("#77766F")
ACCENT = colors.HexColor("#A87942")
BORDER = colors.HexColor("#E6E0D5")
GREEN = colors.HexColor("#6D806D")


COLUMN_LABELS = {
    "product": "Product",
    "category": "Category",
    "revenue": "Revenue",
    "cogs": "Cost of goods",
    "gross_profit": "Gross profit",
    "gross_margin_pct": "Gross margin",
    "margin_status": "Margin status",
    "month": "Month",
    "priority": "Priority",
    "area": "Business area",
    "finding": "Finding",
    "recommended_action": "Recommended action",
    "date": "Forecast date",
    "metric": "Metric",
    "forecast": "Forecast",
    "model": "Forecast model",
    "dimension": "Assessment dimension",
    "weight_pct": "Weight",
    "score": "Score",
    "weighted_contribution": "Weighted points",
}


def money(value):
    return f"KSh {float(value):,.2f}"


def percentage(value):
    return f"{float(value):.2f}%"


def safe_text(value):
    if pd.isna(value):
        return "—"
    return escape(str(value))


def build_table(data, columns, widths=None):
    styles = getSampleStyleSheet()

    cell_style = ParagraphStyle(
        "ReportCell",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=10,
        textColor=TEXT,
        alignment=TA_LEFT,
    )

    header_style = ParagraphStyle(
        "ReportHeader",
        parent=cell_style,
        fontName="Helvetica-Bold",
        fontSize=7,
        leading=9,
        textColor=colors.white,
    )

    rows = [
        [
            Paragraph(
                escape(COLUMN_LABELS.get(column, column.replace("_", " ").title())),
                header_style,
            )
            for column in columns
        ]
    ]

    for _, record in data.iterrows():
        row = []

        for column in columns:
            value = record.get(column, "—")

            if pd.isna(value):
                value = "—"
            elif isinstance(value, (int, float)):
                if column in [
                    "revenue",
                    "cogs",
                    "gross_profit",
                    "forecast",
                ]:
                    value = money(value)
                elif "pct" in column or "margin" in column:
                    value = percentage(value)
                else:
                    value = (
                        f"{value:,.2f}"
                        if isinstance(value, float)
                        else f"{value:,}"
                    )

            row.append(Paragraph(safe_text(value), cell_style))

        rows.append(row)

    table = Table(
        rows,
        colWidths=widths,
        repeatRows=1,
        hAlign="LEFT",
    )

    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), TEXT),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                ("BACKGROUND", (0, 1), (-1, -1), SURFACE),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [SURFACE, BACKGROUND]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )

    return table


def generate_scorecard_interpretation(scorecard):
    components = scorecard["components"]

    if components is None or components.empty:
        return (
            "The scorecard does not contain enough dimension-level "
            "information to generate a detailed interpretation."
        )

    lowest = components.loc[components["score"].idxmin()]
    strongest = components.loc[components["score"].idxmax()]

    grade = str(scorecard["grade"])
    overall_score = float(scorecard["overall_score"])

    return (
        f"The overall performance score is {overall_score:.1f} out of 100, "
        f"with a grade of {grade}. The strongest assessed dimension is "
        f"{lowest['dimension'] if lowest['score'] == strongest['score'] else strongest['dimension']}, "
        f"scoring {float(strongest['score']):.0f} out of 100. "
        f"The lowest-scoring dimension is {lowest['dimension']}, "
        f"at {float(lowest['score']):.0f} out of 100. "
        f"Its assessment finding is: {lowest['finding']}."
    )


def generate_executive_report(
    sales,
    analysis,
    recommendations,
    source_type,
    scorecard,
):
    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=17 * mm,
        leftMargin=17 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="PROFITIQ Executive Business Report",
        author="PROFITIQ",
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=25,
        leading=30,
        textColor=TEXT,
        alignment=TA_LEFT,
        spaceAfter=8,
    )

    heading_style = ParagraphStyle(
        "ReportHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=TEXT,
        spaceBefore=13,
        spaceAfter=7,
        keepWithNext=True,
    )

    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=MUTED,
        spaceAfter=7,
    )

    small_style = ParagraphStyle(
        "ReportSmall",
        parent=body_style,
        fontSize=7.5,
        leading=10,
    )

    story = []

    total_revenue = float(sales["revenue"].sum())
    total_cogs = float(sales["cogs"].sum())
    total_profit = float(sales["gross_profit"].sum())
    total_quantity = int(sales["quantity"].sum())
    transaction_count = int(sales["order_id"].nunique())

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

    minimum_date = pd.to_datetime(sales["order_date"]).min()
    maximum_date = pd.to_datetime(sales["order_date"]).max()

    period = (
        f"{minimum_date:%d %B %Y} to "
        f"{maximum_date:%d %B %Y}"
    )

    if source_type == "synthetic":
        source_label = "SYNTHETIC DEMONSTRATION DATA"
        source_description = (
            "This report uses simulated data for demonstration. "
            "It does not represent an actual client business."
        )
    else:
        source_label = "UPLOADED BUSINESS DATA"
        source_description = (
            "This report is based on the business dataset "
            "uploaded and selected in the PROFITIQ dashboard."
        )

    story.append(Paragraph("PROFITIQ", title_style))

    story.append(
        Paragraph(
            "EXECUTIVE BUSINESS PERFORMANCE REPORT",
            heading_style,
        )
    )

    story.append(
        Paragraph(
            f"<b>Reporting period:</b> {period}",
            body_style,
        )
    )

    story.append(
        Paragraph(
            f"<b>Data source:</b> {source_label}",
            body_style,
        )
    )

    story.append(
        Paragraph(
            escape(source_description),
            small_style,
        )
    )

    story.append(Spacer(1, 8))

    story.append(
        Paragraph("1. Executive summary", heading_style)
    )

    kpi_data = [
        ["Revenue", "Cost of goods sold", "Gross profit"],
        [
            money(total_revenue),
            money(total_cogs),
            money(total_profit),
        ],
        ["Gross margin", "Transactions", "Units sold"],
        [
            percentage(gross_margin),
            f"{transaction_count:,}",
            f"{total_quantity:,}",
        ],
    ]

    kpi_table = Table(
        kpi_data,
        colWidths=[57 * mm, 57 * mm, 57 * mm],
    )

    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), TEXT),
                ("BACKGROUND", (0, 2), (-1, 2), TEXT),
                ("TEXTCOLOR", (0, 0), (-1, -1), SURFACE),
                ("BACKGROUND", (0, 1), (-1, 1), BACKGROUND),
                ("BACKGROUND", (0, 3), (-1, 3), BACKGROUND),
                ("TEXTCOLOR", (0, 1), (-1, 1), TEXT),
                ("TEXTCOLOR", (0, 3), (-1, 3), TEXT),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("FONTSIZE", (0, 1), (-1, 1), 9),
                ("FONTSIZE", (0, 3), (-1, 3), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )

    story.append(kpi_table)

    story.append(
        Paragraph(
            f"Average order value: <b>{money(average_order_value)}</b>.",
            body_style,
        )
    )

    story.append(
        Paragraph("2. Business performance scorecard", heading_style)
    )

    if scorecard is not None:
        overall_score = float(scorecard["overall_score"])
        grade = safe_text(scorecard["grade"])

        score_summary = Table(
            [
                ["OVERALL PERFORMANCE SCORE", "PERFORMANCE GRADE"],
                [
                    f"{overall_score:.1f} / 100",
                    Paragraph(grade, styles["Heading2"]),
                ],
                [
                    f"{scorecard['available_dimensions']} of "
                    f"{scorecard['total_dimensions']} dimensions assessed",
                    f"Weight coverage: "
                    f"{float(scorecard['weight_coverage_pct']):.1f}%",
                ],
            ],
            colWidths=[88 * mm, 88 * mm],
        )

        score_summary.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), TEXT),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("BACKGROUND", (0, 1), (-1, -1), BACKGROUND),
                    ("TEXTCOLOR", (0, 1), (-1, -1), TEXT),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTNAME", (0, 1), (0, 1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 8),
                    ("FONTSIZE", (0, 1), (0, 1), 18),
                    ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )

        story.append(score_summary)
        story.append(Spacer(1, 8))

        components = scorecard["components"]

        if components is not None and not components.empty:
            score_columns = [
                "dimension",
                "weight_pct",
                "score",
                "weighted_contribution",
                "finding",
            ]

            story.append(
                build_table(
                    components[score_columns].copy(),
                    score_columns,
                    [
                        34 * mm,
                        18 * mm,
                        18 * mm,
                        30 * mm,
                        76 * mm,
                    ],
                )
            )

            story.append(Spacer(1, 8))

            story.append(
                Paragraph(
                    "<b>Executive interpretation</b>",
                    body_style,
                )
            )

            story.append(
                Paragraph(
                    escape(generate_scorecard_interpretation(scorecard)),
                    body_style,
                )
            )

        story.append(
            Paragraph(
                "The score uses PROFITIQ's internal rule-based screening "
                "thresholds. Dimension weights are redistributed when "
                "some assessments are unavailable. It is not an industry "
                "benchmark, credit rating, or guarantee of business "
                "performance.",
                small_style,
            )
        )
    else:
        story.append(
            Paragraph(
                "A performance scorecard was not supplied for this report.",
                body_style,
            )
        )

    story.append(
        Paragraph("3. Product profitability", heading_style)
    )

    product_data = analysis["product_summary"].head(8)

    if not product_data.empty:
        story.append(
            build_table(
                product_data,
                [
                    "product",
                    "revenue",
                    "gross_profit",
                    "gross_margin_pct",
                    "margin_status",
                ],
                [
                    39 * mm,
                    34 * mm,
                    34 * mm,
                    31 * mm,
                    33 * mm,
                ],
            )
        )
    else:
        story.append(
            Paragraph("No product results available.", body_style)
        )

    story.append(
        Paragraph("4. Category performance", heading_style)
    )

    category_data = analysis["category_summary"]

    if not category_data.empty:
        story.append(
            build_table(
                category_data,
                [
                    "category",
                    "revenue",
                    "gross_profit",
                    "gross_margin_pct",
                ],
                [
                    45 * mm,
                    42 * mm,
                    42 * mm,
                    42 * mm,
                ],
            )
        )
    else:
        story.append(
            Paragraph("No category results available.", body_style)
        )

    story.append(
        Paragraph("5. Recent monthly performance", heading_style)
    )

    monthly_data = analysis["monthly_summary"].tail(6)

    if not monthly_data.empty:
        story.append(
            build_table(
                monthly_data,
                [
                    "month",
                    "revenue",
                    "gross_profit",
                    "gross_margin_pct",
                ],
                [
                    45 * mm,
                    42 * mm,
                    42 * mm,
                    42 * mm,
                ],
            )
        )
    else:
        story.append(
            Paragraph("No monthly results available.", body_style)
        )

    story.append(
        Paragraph("6. Business recommendations", heading_style)
    )

    if recommendations is not None and not recommendations.empty:
        story.append(
            build_table(
                recommendations.head(12),
                [
                    "priority",
                    "area",
                    "finding",
                    "recommended_action",
                ],
                [
                    20 * mm,
                    32 * mm,
                    55 * mm,
                    64 * mm,
                ],
            )
        )
    else:
        story.append(
            Paragraph("No recommendations were generated.", body_style)
        )

    story.append(
        Paragraph("7. Forecast outlook", heading_style)
    )

    forecasts = analysis["validated_forecasts"]

    if forecasts is not None and not forecasts.empty:
        forecast_columns = [
            column
            for column in [
                "date",
                "metric",
                "forecast",
                "model",
            ]
            if column in forecasts.columns
        ]

        if forecast_columns:
            story.append(
                build_table(
                    forecasts,
                    forecast_columns,
                    [
                        40 * mm,
                        40 * mm,
                        50 * mm,
                        45 * mm,
                    ][:len(forecast_columns)],
                )
            )
    else:
        story.append(
            Paragraph(
                "Forecasts are unavailable for this dataset or "
                "do not meet the minimum historical data requirement.",
                body_style,
            )
        )

    story.append(
        Paragraph("8. Interpretation and limitations", heading_style)
    )

    story.append(
        Paragraph(
            "Gross profit is calculated before operating expenses, "
            "taxes and other overheads. It should not be interpreted "
            "as net profit.",
            body_style,
        )
    )

    story.append(
        Paragraph(
            "Statistical associations do not establish causation. "
            "Forecasts are estimates and are not guaranteed outcomes. "
            "Recommendations should be reviewed against actual "
            "business conditions before implementation.",
            body_style,
        )
    )

    def add_page_details(canvas, doc):
        canvas.saveState()

        page_width, page_height = A4

        canvas.setStrokeColor(BORDER)
        canvas.line(
            17 * mm,
            14 * mm,
            page_width - 17 * mm,
            14 * mm,
        )

        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)

        canvas.drawString(
            17 * mm,
            9 * mm,
            "PROFITIQ | BUSINESS INTELLIGENCE",
        )

        canvas.drawRightString(
            page_width - 17 * mm,
            9 * mm,
            f"Page {doc.page}",
        )

        canvas.restoreState()

    document.build(
        story,
        onFirstPage=add_page_details,
        onLaterPages=add_page_details,
    )

    buffer.seek(0)

    return buffer.getvalue()
