"""Render Pydantic task reports as downloadable PDF documents."""

from datetime import datetime
from html import escape
from io import BytesIO

from pydantic import BaseModel
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.doctemplate import BaseDocTemplate


def generate_pdf_report(title: str, report_data: BaseModel) -> bytes:
    """Generate a formatted PDF report from a Pydantic report object."""

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        fontSize=21,
        leading=26,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=10,
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=12,
        spaceAfter=7,
    )

    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=14,
        spaceAfter=6,
        alignment=TA_LEFT,
        splitLongWords=True,
    )

    table_header_style = ParagraphStyle(
        "RiskTableHeader",
        parent=body_style,
        fontName="Helvetica-Bold",
        textColor=colors.white,
        fontSize=9,
        leading=11,
        spaceAfter=0,
    )

    table_cell_style = ParagraphStyle(
        "RiskTableCell",
        parent=body_style,
        fontSize=8.5,
        leading=11,
        spaceAfter=0,
        textColor=colors.HexColor("#222222"),
    )

    story = []

    story.append(Paragraph("SMARTPROMPT GUARDIAN", title_style))

    story.append(Paragraph(escape(str(title)), heading_style))

    story.append(
        Paragraph(
            f"Generated on: {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
            body_style,
        )
    )

    story.append(
        HRFlowable(
            width="100%",
            thickness=1,
            color=colors.grey,
        )
    )

    story.append(Spacer(1, 12))

    data = report_data.model_dump()

    def _format_label(raw_key: str) -> str:
        custom_labels = {
            "legal_regulatory_implications": "Legal & Regulatory Implications",
            "human_supervision_requirements": "Human Supervision Requirements",
        }

        return custom_labels.get(
            raw_key,
            raw_key.replace("_", " ").title(),
        )

    def _format_score(score: object) -> str:
        """Avoid displaying 8/10 as 8/10/10."""

        score_text = str(score).strip()

        if score_text.endswith("/10"):
            return score_text

        return f"{score_text}/10"

    def add_risk_categories(categories: object) -> None:
        """Render the risk summary table and individual risk explanations."""

        if not isinstance(categories, list) or not categories:
            return

        valid_categories = [
            category for category in categories if isinstance(category, dict)
        ]

        if not valid_categories:
            return

        table_heading = Paragraph(
            "<b>Risk Category Summary:</b>",
            body_style,
        )

        table_data = [
            [
                Paragraph("Risk Category", table_header_style),
                Paragraph("Risk Level", table_header_style),
                Paragraph("Score", table_header_style),
            ]
        ]

        for category in valid_categories:
            name = escape(str(category.get("category", "N/A")))

            level = escape(str(category.get("risk_level", "N/A")))

            score = escape(_format_score(category.get("score", "N/A")))

            table_data.append(
                [
                    Paragraph(name, table_cell_style),
                    Paragraph(level, table_cell_style),
                    Paragraph(score, table_cell_style),
                ]
            )

        available_width = document.width

        column_widths = [
            available_width * 0.52,
            available_width * 0.27,
            available_width * 0.21,
        ]

        risk_table = Table(
            table_data,
            colWidths=column_widths,
            repeatRows=1,
            hAlign="LEFT",
        )

        risk_table.setStyle(
            TableStyle(
                [
                    (
                        "BACKGROUND",
                        (0, 0),
                        (-1, 0),
                        colors.HexColor("#17365D"),
                    ),
                    (
                        "TEXTCOLOR",
                        (0, 0),
                        (-1, 0),
                        colors.white,
                    ),
                    (
                        "GRID",
                        (0, 0),
                        (-1, -1),
                        0.6,
                        colors.HexColor("#A6A6A6"),
                    ),
                    (
                        "VALIGN",
                        (0, 0),
                        (-1, -1),
                        "MIDDLE",
                    ),
                    (
                        "ALIGN",
                        (0, 0),
                        (-1, -1),
                        "LEFT",
                    ),
                    (
                        "LEFTPADDING",
                        (0, 0),
                        (-1, -1),
                        8,
                    ),
                    (
                        "RIGHTPADDING",
                        (0, 0),
                        (-1, -1),
                        8,
                    ),
                    (
                        "TOPPADDING",
                        (0, 0),
                        (-1, -1),
                        7,
                    ),
                    (
                        "BOTTOMPADDING",
                        (0, 0),
                        (-1, -1),
                        7,
                    ),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -1),
                        [
                            colors.white,
                            colors.HexColor("#F2F5F9"),
                        ],
                    ),
                ]
            )
        )

        # Keep the heading and complete six-category table together.
        # If there is insufficient room, ReportLab moves the group
        # to the next page instead of splitting the table.
        story.append(
            KeepTogether(
                [
                    table_heading,
                    risk_table,
                    Spacer(1, 12),
                ]
            )
        )

        story.append(
            Paragraph(
                "<b>Individual Risk Analysis:</b>",
                body_style,
            )
        )

        for index, category in enumerate(
            valid_categories,
            start=1,
        ):
            name = escape(str(category.get("category", "Risk")))

            level = escape(str(category.get("risk_level", "N/A")))

            score = escape(_format_score(category.get("score", "N/A")))

            explanation = escape(str(category.get("explanation", "Not provided")))

            mitigation = escape(
                str(
                    category.get(
                        "recommended_mitigation",
                        "Not provided",
                    )
                )
            )

            section_heading = Paragraph(
                f"<b>{index}. {name} [{level} - {score}]</b>",
                body_style,
            )
            explanation_paragraph = Paragraph(
                f"<b>Explanation:</b> {explanation}",
                body_style,
            )
            mitigation_paragraph = Paragraph(
                f"<b>Recommended Mitigation:</b> {mitigation}",
                body_style,
            )

            story.append(
                KeepTogether(
                    [
                        section_heading,
                        explanation_paragraph,
                        mitigation_paragraph,
                        Spacer(1, 5),
                    ]
                )
            )

    def add_dict_section(
        heading: str,
        content_dict: dict[str, object],
    ) -> None:
        """Render a dictionary's entries as a labeled report section."""

        story.append(
            Paragraph(
                escape(heading),
                heading_style,
            )
        )

        for sub_key, sub_value in content_dict.items():
            if sub_value is None:
                continue

            sub_label = _format_label(sub_key)

            if sub_key == "estimated_confidence":
                disclaimer = content_dict.get("confidence_disclaimer") or ""

                text = f"<b>{escape(sub_label)}:</b> {escape(str(sub_value))}%"

                if disclaimer:
                    text += f" — {escape(str(disclaimer))}"

                story.append(Paragraph(text, body_style))

            elif sub_key == "confidence_disclaimer":
                continue

            elif sub_key == "dimensions" and isinstance(
                sub_value,
                dict,
            ):
                story.append(
                    Paragraph(
                        "<b>Criticality Dimension Assessments:</b>",
                        body_style,
                    )
                )

                for idx, (dim_key, dim_val) in enumerate(
                    sub_value.items(),
                    start=1,
                ):
                    dim_label = _format_label(dim_key)

                    if isinstance(dim_val, dict):
                        level = escape(str(dim_val.get("level", "")))

                        explanation = escape(str(dim_val.get("explanation", "")))

                        story.append(
                            Paragraph(
                                f"{idx}. "
                                f"<b>{escape(dim_label)} [{level}]:</b> "
                                f"{explanation}",
                                body_style,
                            )
                        )

                    else:
                        story.append(
                            Paragraph(
                                f"{idx}. "
                                f"<b>{escape(dim_label)}:</b> "
                                f"{escape(str(dim_val))}",
                                body_style,
                            )
                        )

            elif sub_key == "categories" and isinstance(
                sub_value,
                list,
            ):
                add_risk_categories(sub_value)

            elif isinstance(sub_value, dict):
                add_dict_section(
                    sub_label,
                    sub_value,
                )

            else:
                story.append(
                    Paragraph(
                        f"<b>{escape(sub_label)}:</b> {escape(str(sub_value))}",
                        body_style,
                    )
                )

        story.append(Spacer(1, 5))

    def add_hitl_section(content_dict: object) -> None:
        """Render serialized human-oversight and approval details."""

        if not isinstance(content_dict, dict):
            return

        heading = Paragraph(
            "<b>Human-in-the-Loop Oversight:</b>",
            heading_style,
        )
        paragraphs = [heading]

        labels = {
            "automation_mode": "Automation Mode",
            "approval_required": "Approval Required",
            "approval_status": "Approval Status",
            "approval_reason": "Approval Reason",
            "required_reviewer_role": "Required Human Reviewer Role",
            "decision_description": "Decision Description",
        }
        for key, label in labels.items():
            value = content_dict.get(key)
            if value is None:
                continue
            if isinstance(value, bool):
                display = "Yes" if value else "No"
            else:
                display = escape(str(value))
            paragraphs.append(
                Paragraph(
                    f"<b>{escape(label)}:</b> {display}",
                    body_style,
                )
            )

        list_labels = {
            "intervention_checkpoints": "Human Intervention Checkpoints",
            "ai_permitted_activities": "AI-Permitted Activities",
            "human_controlled_activities": "Human-Controlled Activities",
        }
        for key, label in list_labels.items():
            values = content_dict.get(key)
            if not isinstance(values, list) or not values:
                continue
            paragraphs.append(Paragraph(f"<b>{escape(label)}:</b>", body_style))
            for index, item in enumerate(values, start=1):
                paragraphs.append(
                    Paragraph(
                        f"{index}. {escape(str(item))}",
                        body_style,
                    )
                )

        paragraphs.append(
            Paragraph(
                "<b>Approval notice:</b> Any approval interaction is a "
                "demonstration only unless the application has authenticated "
                "reviewer verification.",
                body_style,
            )
        )
        paragraphs.append(Spacer(1, 5))
        story.append(KeepTogether(paragraphs))

    def add_section(heading: str, content: object) -> None:
        """Render a report section according to its serialized value."""

        if content is None:
            return

        if isinstance(content, dict):
            add_dict_section(
                heading,
                content,
            )

            return

        story.append(
            Paragraph(
                escape(heading),
                heading_style,
            )
        )

        if isinstance(content, list):
            for index, item in enumerate(
                content,
                start=1,
            ):
                if isinstance(item, dict):
                    text = " | ".join(
                        f"<b>{escape(str(key).replace('_', ' ').title())}:"
                        f"</b> {escape(str(value))}"
                        for key, value in item.items()
                    )

                else:
                    text = escape(str(item))

                story.append(
                    Paragraph(
                        f"{index}. {text}",
                        body_style,
                    )
                )

        else:
            story.append(
                Paragraph(
                    escape(str(content)),
                    body_style,
                )
            )

        story.append(Spacer(1, 5))

    for key, value in data.items():
        if value is None:
            continue

        if key == "hitl_assessment":
            add_hitl_section(value)
            continue

        heading = _format_label(key)

        add_section(
            heading,
            value,
        )

    def add_page_number(canvas: Canvas, doc: BaseDocTemplate) -> None:
        """Draw the page-number footer on each generated report page."""

        canvas.saveState()

        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)

        canvas.drawCentredString(
            A4[0] / 2,
            0.35 * inch,
            f"SmartPrompt Guardian | Page {doc.page}",
        )

        canvas.restoreState()

    document.build(
        story,
        onFirstPage=add_page_number,
        onLaterPages=add_page_number,
    )

    pdf_bytes = buffer.getvalue()
    buffer.close()

    return pdf_bytes
