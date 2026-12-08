
import io
import html
from datetime import datetime

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak
)


def generate_analytix_pdf(predictions_df, results, dataset_name):
    """Generate a general-purpose PDF report for Analytix AI."""

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#0F766E"),
        fontSize=24,
        spaceAfter=12
    ))

    elements = []

    task = results.get("ml_task", "Not specified")

    # Title
    elements.append(Paragraph("Analytix AI Report", styles["ReportTitle"]))
    elements.append(Paragraph(
        "Intelligent Data Analytics and Machine Learning Platform",
        styles["Normal"]
    ))
    elements.append(Spacer(1, 18))

    # Dataset information
    elements.append(Paragraph("1. Dataset Information", styles["Heading2"]))

    dataset_info = [
        ["Metric", "Value"],
        ["Dataset", str(dataset_name)],
        ["Analysis Task", str(task)],
        ["Prediction Records", str(len(predictions_df))],
        ["Prediction Columns", str(len(predictions_df.columns))],
        ["Report Generated", datetime.now().strftime("%d %B %Y, %H:%M")]
    ]

    info_table = Table(dataset_info, colWidths=[2.2 * inch, 4.2 * inch])
    info_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14243A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F0Fdfa")]),
        ("PADDING", (0, 0), (-1, -1), 7)
    ]))

    elements.append(info_table)
    elements.append(Spacer(1, 20))

    # Model performance
    elements.append(Paragraph("2. Model Performance", styles["Heading2"]))

    ml_results = results.get("ml_results") or {}

    if ml_results:
        metric_rows = [["Model", "Performance Metrics"]]

        for model_name, details in ml_results.items():
            metrics = []

            for key, value in details.items():
                if key == "model":
                    continue

                if isinstance(value, (int, float)):
                    metrics.append(f"{key.upper()}: {value:.4f}")

            metric_rows.append([
                str(model_name),
                ", ".join(metrics) if metrics else "No metrics available"
            ])

        metrics_table = Table(
            metric_rows,
            colWidths=[2 * inch, 4.4 * inch]
        )

        metrics_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 7)
        ]))

        elements.append(metrics_table)
    else:
        elements.append(Paragraph(
            "No supervised model metrics are available for this task.",
            styles["Normal"]
        ))

    elements.append(Spacer(1, 20))

    # Clustering results
    clustering = results.get("clustering_results")

    if clustering:
        elements.append(Paragraph(
            "3. Clustering Summary",
            styles["Heading2"]
        ))

        score = clustering.get("silhouette_score")

        if score is not None:
            elements.append(Paragraph(
                f"Silhouette Score: {score:.4f}",
                styles["Normal"]
            ))

        cluster_counts = clustering.get("cluster_counts")

        if isinstance(cluster_counts, pd.DataFrame):
            cluster_data = [
                [str(col) for col in cluster_counts.columns]
            ]

            for row in cluster_counts.values.tolist():
                cluster_data.append([str(value) for value in row])

            cluster_table = Table(cluster_data)
            cluster_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0),
                 colors.HexColor("#0F766E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                ("PADDING", (0, 0), (-1, -1), 7)
            ]))

            elements.append(cluster_table)

        elements.append(Spacer(1, 20))

    # Prediction preview
    elements.append(Paragraph(
        "4. Prediction Preview",
        styles["Heading2"]
    ))

    preview = predictions_df.head(20).copy()
    preview = preview.fillna("")

    # Keep the PDF readable for datasets with many columns.
    preview = preview.iloc[:, :6]

    prediction_data = [
        [str(col) for col in preview.columns]
    ]

    for row in preview.values.tolist():
        prediction_data.append([
            html.escape(str(value)[:35])
            for value in row
        ])

    prediction_table = Table(
        prediction_data,
        repeatRows=1
    )

    prediction_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14243A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 5)
    ]))

    elements.append(prediction_table)

    # Footer
    elements.append(Spacer(1, 20))
    elements.append(Paragraph(
        "Generated automatically by Analytix AI. "
        "Predictions are estimates and should be interpreted "
        "alongside appropriate domain knowledge.",
        styles["Italic"]
    ))

    doc.build(elements)

    buffer.seek(0)
    return buffer.getvalue()
