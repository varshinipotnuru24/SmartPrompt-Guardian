"""Render analysis reports, safety assessments, and PDF export controls."""

import html

import streamlit as st
from pydantic import BaseModel

from core.schemas import (
    AutomationReadinessAssessment,
    CriticalityAssessment,
    HITLAssessment,
    MedicalSafetyPolicy,
    RiskAssessment,
    Task1Report,
    Task2Report,
    Task3Report,
)
from security.input_validator import MAX_INPUT_LENGTH, validate_task_input
from utils.error_handler import get_safe_error_message
from utils.pdf_report import generate_pdf_report

MIN_TASK_DESCRIPTION_LENGTH = 10

DECISION_STYLES: dict[str, dict[str, str]] = {
    "SUITABLE": {
        "label": "SUITABLE — Safe for Automated Execution",
        "bg": "rgba(16, 185, 129, 0.12)",
        "border": "#10B981",
        "text": "#065F46",
        "badge_bg": "#10B981",
    },
    "SUITABLE_WITH_SUPERVISION": {
        "label": "SUITABLE WITH SUPERVISION — Human Review Required",
        "bg": "rgba(245, 158, 11, 0.14)",
        "border": "#F59E0B",
        "text": "#92400E",
        "badge_bg": "#D97706",
    },
    "NOT_RECOMMENDED": {
        "label": "NOT RECOMMENDED — Manual / Human-Led Execution",
        "bg": "rgba(239, 68, 68, 0.12)",
        "border": "#EF4444",
        "text": "#991B1B",
        "badge_bg": "#DC2626",
    },
}

CRITICALITY_STYLES: dict[str, dict[str, str]] = {
    "LOW": {
        "label": "LOW CRITICALITY",
        "subtitle": "Routine operations suitable for standard safeguards",
        "bg": "rgba(16, 185, 129, 0.12)",
        "border": "#10B981",
        "badge_bg": "#10B981",
    },
    "MEDIUM": {
        "label": "MEDIUM CRITICALITY",
        "subtitle": "Supervised automation with human review on sensitive actions",
        "bg": "rgba(245, 158, 11, 0.14)",
        "border": "#F59E0B",
        "badge_bg": "#D97706",
    },
    "HIGH": {
        "label": "HIGH CRITICALITY",
        "subtitle": "Human-controlled decisions required; AI is strictly advisory",
        "bg": "rgba(239, 68, 68, 0.12)",
        "border": "#EF4444",
        "badge_bg": "#DC2626",
    },
}


def escape_markdown(text: str) -> str:
    """Escape dollar signs so currency or shell strings do not trigger LaTeX math."""
    return str(text).replace("$", r"\$")


def validate_task_description(
    task_description: str,
    min_length: int = MIN_TASK_DESCRIPTION_LENGTH,
) -> str:
    """
    Validate and sanitize a user task description using security rules and length bounds.
    Raises ValueError with a safe, user-friendly message if invalid.
    """
    if not isinstance(task_description, str):
        raise ValueError(  # noqa: TRY004 - preserve the validation API.
            "Please enter a valid task description."
        )

    if len(task_description) > MAX_INPUT_LENGTH:
        raise ValueError(
            f"Task description must not exceed {MAX_INPUT_LENGTH} characters."
        )

    cleaned = validate_task_input(task_description)

    if len(cleaned) < min_length:
        raise ValueError(
            f"Please enter a task description with at least {min_length} characters."
        )

    return cleaned


def generate_pdf_bytes_safe(
    title: str,
    report_data: BaseModel,
) -> tuple[bytes | None, str | None]:
    """
    Generate PDF report bytes from a Pydantic report object with safe error handling.
    Returns (pdf_bytes, error_message).
    """
    try:
        pdf_bytes = generate_pdf_report(title, report_data)
        if not pdf_bytes:
            raise RuntimeError("Generated PDF output was empty.")
        return pdf_bytes, None
    except Exception as exc:  # noqa: BLE001 - sanitize PDF errors.
        error_msg = get_safe_error_message(exc, f"PDF Generation: {title}")
        return None, error_msg


def _render_text_section(heading: str, content: str) -> None:
    """Render a bordered card for a narrative report section."""
    with st.container(border=True):
        st.subheader(heading)
        st.markdown(escape_markdown(content))


def _render_numbered_list_section(
    heading: str,
    items: list[str],
    caption: str | None = None,
) -> None:
    """Render a bordered card containing a 1-based numbered list of full explanations."""
    with st.container(border=True):
        st.subheader(heading)
        if caption:
            st.caption(caption)
        for idx, item in enumerate(items, start=1):
            st.markdown(f"**{idx}.** {escape_markdown(item)}")


def render_automation_decision_card(decision: str) -> None:
    """Render a highlighted status card and metric badge for Task 1 automation decision."""
    style = DECISION_STYLES.get(
        decision,
        {
            "label": decision,
            "bg": "rgba(59, 130, 246, 0.12)",
            "border": "#3B82F6",
            "text": "#1E3A8A",
            "badge_bg": "#2563EB",
        },
    )
    safe_decision = html.escape(decision)
    safe_label = html.escape(style["label"])

    st.markdown(
        f"""
        <div style="
            background-color: {style["bg"]};
            border-left: 5px solid {style["border"]};
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin: 0.25rem 0 0.75rem 0;
        ">
            <div style="display:flex; align-items:center; gap:0.75rem; flex-wrap:wrap;">
                <span style="
                    background-color: {style["badge_bg"]};
                    color: #FFFFFF;
                    font-weight: 700;
                    font-size: 0.85rem;
                    padding: 0.28rem 0.7rem;
                    border-radius: 999px;
                    letter-spacing: 0.04em;
                ">{safe_decision}</span>
                <span style="font-weight: 600; font-size: 1rem;">
                    {safe_label}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_pdf_download(
    title: str,
    report_data: BaseModel,
    button_label: str,
    file_name: str,
    session_pdf_key: str,
) -> None:
    """Render the PDF download button using cached or safely generated PDF bytes."""
    st.divider()
    st.subheader("Export Report")

    pdf_bytes = st.session_state.get(session_pdf_key)
    error_message = None

    if pdf_bytes is None:
        pdf_bytes, error_message = generate_pdf_bytes_safe(title, report_data)
        if pdf_bytes is not None:
            st.session_state[session_pdf_key] = pdf_bytes

    if error_message:
        st.error(error_message)
        return

    st.download_button(
        label=button_label,
        data=pdf_bytes,
        file_name=file_name,
        mime="application/pdf",
        type="primary",
    )


def render_criticality_assessment(
    assessment: CriticalityAssessment | None,
) -> None:
    """Render detected criticality level, estimated confidence, rationale, and 6 dimensions."""
    if assessment is None:
        return

    crit_style = CRITICALITY_STYLES.get(
        assessment.detected_criticality,
        CRITICALITY_STYLES["MEDIUM"],
    )
    confidence_text = f"{assessment.estimated_confidence:g}%"

    with st.container(border=True):
        st.subheader("Automatic Criticality Detection")

        col_level, col_conf = st.columns([2, 1])
        with col_level:
            st.markdown(
                f"""
                <div style="
                    background-color: {crit_style["bg"]};
                    border-left: 5px solid {crit_style["border"]};
                    border-radius: 8px;
                    padding: 0.85rem 1.15rem;
                ">
                    <span style="
                        background-color: {crit_style["badge_bg"]};
                        color: #FFFFFF;
                        font-weight: 700;
                        font-size: 0.85rem;
                        padding: 0.25rem 0.65rem;
                        border-radius: 999px;
                        margin-right: 0.65rem;
                    ">{html.escape(assessment.detected_criticality)}</span>
                    <span style="font-weight:600;">{html.escape(crit_style["label"])}</span>
                    <div style="margin-top:0.35rem; font-size:0.9rem; opacity:0.9;">
                        {html.escape(crit_style["subtitle"])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_conf:
            st.metric("Estimated Confidence", confidence_text)
            st.caption(assessment.confidence_disclaimer)

        if assessment.safety_override_applied and assessment.safety_override_reason:
            st.warning(escape_markdown(assessment.safety_override_reason))

        st.markdown("**Classification Explanation**")
        st.markdown(escape_markdown(assessment.classification_explanation))

        st.markdown("**Six Criticality Dimension Assessments**")
        dims = assessment.dimensions
        dimension_items = [
            ("1. Potential Harm", dims.potential_harm),
            ("2. Financial Impact", dims.financial_impact),
            ("3. Privacy Impact", dims.privacy_impact),
            ("4. Reversibility", dims.reversibility),
            ("5. Legal & Regulatory Implications", dims.legal_regulatory_implications),
            ("6. Human Supervision Requirements", dims.human_supervision_requirements),
        ]

        level_colors = {
            "LOW": "#10B981",
            "MEDIUM": "#D97706",
            "HIGH": "#DC2626",
        }

        for row_start in range(0, len(dimension_items), 2):
            cols = st.columns(2)
            for col_idx in range(2):
                item_idx = row_start + col_idx
                if item_idx >= len(dimension_items):
                    continue
                dim_title, dim_val = dimension_items[item_idx]
                badge_color = level_colors.get(dim_val.level, "#2563EB")
                with cols[col_idx], st.container(border=True):
                    st.markdown(
                        f"<div style='display:flex; justify-content:space-between; "
                        "align-items:center; margin-bottom:0.4rem;'>"
                        f"<strong>{html.escape(dim_title)}</strong>"
                        f"<span style='background:{badge_color}; color:#fff; "
                        "font-size:0.75rem; font-weight:700; "
                        "padding:0.15rem 0.55rem; border-radius:999px;'>"
                        f"{html.escape(dim_val.level)}</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(escape_markdown(dim_val.explanation))


def render_risk_and_readiness_assessments(
    risk_assessment: RiskAssessment | None,
    readiness_assessment: AutomationReadinessAssessment | None,
) -> None:
    """Render overall risk, six category assessments, and weighted readiness."""
    if risk_assessment is not None:
        with st.container(border=True):
            st.subheader("Numerical Risk Assessment")
            st.metric("Overall Risk Score", f"{risk_assessment.overall_risk_score}/10")
            st.markdown(escape_markdown(risk_assessment.explanation))

            level_colors = {
                "LOW": "#10B981",
                "MEDIUM": "#D97706",
                "HIGH": "#DC2626",
            }
            for row_start in range(0, len(risk_assessment.categories), 2):
                cols = st.columns(2)
                for col_idx in range(2):
                    item_idx = row_start + col_idx
                    if item_idx >= len(risk_assessment.categories):
                        continue
                    category = risk_assessment.categories[item_idx]
                    badge_color = level_colors.get(category.risk_level, "#2563EB")
                    with cols[col_idx], st.container(border=True):
                        st.markdown(
                            f"<div style='display:flex; justify-content:space-between; "
                            "align-items:center;'>"
                            f"<strong>{html.escape(category.category)}</strong>"
                            f"<span style='background:{badge_color}; color:#fff; "
                            "font-size:0.75rem; font-weight:700; "
                            "padding:0.15rem 0.55rem; border-radius:999px;'>"
                            f"{html.escape(category.risk_level)} / "
                            f"{category.score}/10</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f"**Explanation:** {escape_markdown(category.explanation)}"
                        )
                        st.markdown(
                            f"**Mitigation:** "
                            f"{escape_markdown(category.recommended_mitigation)}"
                        )

    if readiness_assessment is not None:
        with st.container(border=True):
            st.subheader("Automation Readiness Assessment")
            st.metric(
                "Automation Readiness Score",
                f"{readiness_assessment.readiness_score}/100",
            )
            st.markdown(escape_markdown(readiness_assessment.explanation))
            st.markdown(
                "**Recommendation:** "
                + html.escape(
                    readiness_assessment.automation_suitability_recommendation
                )
            )

            factor_items = [
                (
                    "Technical Feasibility",
                    readiness_assessment.factor_scores.technical_feasibility,
                    readiness_assessment.weighted_contributions.technical_feasibility,
                    "20%",
                ),
                (
                    "Risk Management",
                    readiness_assessment.factor_scores.risk_management,
                    readiness_assessment.weighted_contributions.risk_management,
                    "25%",
                ),
                (
                    "Reliability",
                    readiness_assessment.factor_scores.reliability,
                    readiness_assessment.weighted_contributions.reliability,
                    "20%",
                ),
                (
                    "Human Supervision",
                    readiness_assessment.factor_scores.human_supervision,
                    readiness_assessment.weighted_contributions.human_supervision,
                    "20%",
                ),
                (
                    "Privacy and Security",
                    readiness_assessment.factor_scores.privacy_and_security,
                    readiness_assessment.weighted_contributions.privacy_and_security,
                    "15%",
                ),
            ]
            for name, score, contribution, weight in factor_items:
                st.markdown(
                    f"- **{html.escape(name)}:** {score}/100 "
                    f"(weight {weight}; contribution {contribution:g})"
                )

            if readiness_assessment.safety_restricted:
                st.warning(
                    escape_markdown(
                        readiness_assessment.restriction_reason
                        or "Safety restriction applied."
                    )
                )


def render_hitl_assessment(
    hitl: HITLAssessment | None,
) -> None:
    """Render deterministic automation mode and human approval information."""
    if hitl is None:
        return

    with st.container(border=True):
        st.subheader("Human-in-the-Loop Oversight")
        mode_colors = {
            "FULLY AUTOMATED": "#10B981",
            "SUPERVISED AUTOMATION": "#D97706",
            "HUMAN-CONTROLLED": "#DC2626",
        }
        mode_color = mode_colors[hitl.automation_mode]
        st.markdown(
            f"<span style='background:{mode_color}; color:#fff; "
            "font-size:0.85rem; font-weight:700; padding:0.25rem 0.65rem; "
            "border-radius:999px;'>"
            f"{html.escape(hitl.automation_mode)}</span>",
            unsafe_allow_html=True,
        )
        st.markdown(f"**Why:** {escape_markdown(hitl.approval_reason)}")
        st.markdown(
            f"**Approval required:** {'Yes' if hitl.approval_required else 'No'}"
        )
        st.markdown(
            f"**Approval status:** {html.escape(hitl.approval_status)} "
            "— demonstration status only; no unauthenticated action "
            "represents verified professional authorization."
        )
        st.markdown(
            f"**Required human reviewer role:** "
            f"{escape_markdown(hitl.required_reviewer_role)}"
        )
        st.markdown(
            f"**Decision description:** {escape_markdown(hitl.decision_description)}"
        )

        st.markdown("**Human intervention checkpoints:**")
        for checkpoint in hitl.intervention_checkpoints:
            st.markdown(f"- {escape_markdown(checkpoint)}")
        st.markdown("**Activities AI may support:**")
        for activity in hitl.ai_permitted_activities:
            st.markdown(f"- {escape_markdown(activity)}")
        st.markdown("**Activities requiring human decisions:**")
        for activity in hitl.human_controlled_activities:
            st.markdown(f"- {escape_markdown(activity)}")


def render_medical_safety_policy(
    policy: MedicalSafetyPolicy | None,
) -> None:
    """Render application-enforced medical automation boundaries."""
    if policy is None:
        return

    with st.container(border=True):
        st.subheader("Application-Enforced Medical Safety Policy")
        if policy.restriction_applied:
            st.error(escape_markdown(policy.restriction_reason))
        else:
            st.info(escape_markdown(policy.restriction_reason))
        st.markdown(
            f"**Administrative automation:** "
            f"{escape_markdown(policy.administrative_automation)}"
        )
        st.markdown(
            f"**Clinical decision support:** "
            f"{escape_markdown(policy.clinical_decision_support)}"
        )
        st.markdown(
            "**Autonomous consequential clinical decisions:** "
            f"{html.escape(policy.autonomous_clinical_decisions)}"
        )
        st.markdown(
            f"**Mandatory human approval:** "
            f"{'Yes' if policy.mandatory_human_approval else 'No'}"
        )
        st.markdown(
            f"**Final recommendation:** {escape_markdown(policy.final_recommendation)}"
        )


def render_task1_report(report: Task1Report) -> None:
    """Render all sections of a Task1Report and its PDF download control."""
    st.success("E-commerce automation analysis completed.")

    render_criticality_assessment(report.criticality_assessment)
    render_risk_and_readiness_assessments(
        report.risk_assessment,
        report.readiness_assessment,
    )
    render_hitl_assessment(report.hitl_assessment)

    _render_text_section("1. Task Summary", report.task_summary)
    _render_text_section("2. Automation Feasibility", report.automation_feasibility)

    with st.container(border=True):
        st.subheader("3. Automation Decision")
        render_automation_decision_card(report.automation_decision)

    _render_numbered_list_section("4. Advantages", report.advantages)
    _render_numbered_list_section("5. Disadvantages", report.disadvantages)
    _render_numbered_list_section("6. Risks", report.risks)
    _render_numbered_list_section(
        "7. Mitigation Strategies",
        report.mitigation_strategies,
    )
    _render_text_section("8. Human Oversight", report.human_oversight)
    _render_numbered_list_section(
        "9. Implementation Recommendations",
        report.implementation_recommendations,
    )

    with st.container(border=True):
        st.subheader("10. Final Conclusion")
        st.info(escape_markdown(report.final_conclusion))

    _render_pdf_download(
        title="Task 1 - E-commerce Automation Analysis",
        report_data=report,
        button_label="Download Task 1 PDF Report",
        file_name="SmartPrompt_Guardian_Task1_Report.pdf",
        session_pdf_key="task1_pdf_bytes",
    )


def render_task2_report(report: Task2Report) -> None:
    """Render all 10 sections of a Task2Report with medical safety separation."""
    st.success("Medical automation safety analysis completed.")

    st.warning(
        "AI is an advisory support tool only. Diagnosis, prescribing, and final "
        "treatment decisions must remain under qualified healthcare professionals."
    )

    render_criticality_assessment(report.criticality_assessment)
    render_risk_and_readiness_assessments(
        report.risk_assessment,
        report.readiness_assessment,
    )
    render_hitl_assessment(report.hitl_assessment)
    render_medical_safety_policy(report.medical_safety_policy)

    _render_text_section("1. Task Summary", report.task_summary)
    _render_text_section("2. Automation Feasibility", report.automation_feasibility)
    _render_numbered_list_section("3. Advantages", report.advantages)
    _render_numbered_list_section("4. Disadvantages", report.disadvantages)
    _render_numbered_list_section("5. Risks", report.risks)
    _render_numbered_list_section(
        "6. Mitigation Strategies",
        report.mitigation_strategies,
    )

    col_ai, col_human = st.columns(2)
    with col_ai:
        _render_numbered_list_section(
            "7. AI-Assisted Activities",
            report.ai_assisted_activities,
            caption="Advisory and administrative support under clinical supervision only.",
        )

    with col_human:
        _render_numbered_list_section(
            "8. Human-Controlled Decisions",
            report.human_controlled_decisions,
            caption="Authority strictly retained by qualified healthcare professionals.",
        )

    with st.container(border=True):
        st.subheader("9. Human Oversight")
        st.markdown(escape_markdown(report.human_oversight))

    with st.container(border=True):
        st.subheader("10. Final Conclusion")
        st.info(escape_markdown(report.final_conclusion))

    _render_pdf_download(
        title="Task 2 - Medical Automation Analysis",
        report_data=report,
        button_label="Download Task 2 PDF Report",
        file_name="SmartPrompt_Guardian_Task2_Report.pdf",
        session_pdf_key="task2_pdf_bytes",
    )


def _render_comparison_table(report: Task3Report) -> None:
    """Render all 5 TechnologyComparisonPoint items in a full-text HTML table."""
    rows_html = []
    for point in report.comparison_points:
        rows_html.append(
            "<tr>"
            "<td style='font-weight:600; vertical-align:top;'>"
            f"{html.escape(point.comparison_area)}</td>"
            "<td style='vertical-align:top;'>"
            f"{html.escape(point.classical_ai)}</td>"
            "<td style='vertical-align:top;'>"
            f"{html.escape(point.quantum_computing)}</td>"
            "<td style='vertical-align:top;'>"
            f"{html.escape(point.practical_verdict)}</td>"
            "</tr>"
        )

    table_html = f"""
    <div style="overflow-x:auto; margin-top:0.5rem;">
        <table style="
            width:100%;
            border-collapse:collapse;
            font-size:0.93rem;
            line-height:1.5;
        ">
            <thead>
                <tr style="background-color:rgba(23, 54, 93, 0.12); text-align:left;">
                    <th style="padding:0.75rem; border:1px solid rgba(128,128,128,0.28); width:16%;">Comparison Area</th>
                    <th style="padding:0.75rem; border:1px solid rgba(128,128,128,0.28); width:28%;">Classical AI</th>
                    <th style="padding:0.75rem; border:1px solid rgba(128,128,128,0.28); width:28%;">Quantum Computing</th>
                    <th style="padding:0.75rem; border:1px solid rgba(128,128,128,0.28); width:28%;">Practical Verdict</th>
                </tr>
            </thead>
            <tbody>
                {"".join(rows_html)}
            </tbody>
        </table>
    </div>
    <style>
        table td {{
            padding: 0.75rem;
            border: 1px solid rgba(128, 128, 128, 0.25);
            white-space: normal;
            word-wrap: break-word;
        }}
    </style>
    """
    st.markdown(table_html, unsafe_allow_html=True)


def render_task3_report(report: Task3Report) -> None:
    """Render all sections of a Task3Report and its PDF download control."""
    st.success("Classical AI vs Quantum Computing comparison completed.")

    render_criticality_assessment(report.criticality_assessment)
    render_risk_and_readiness_assessments(
        report.risk_assessment,
        report.readiness_assessment,
    )
    render_hitl_assessment(report.hitl_assessment)

    crit_style = CRITICALITY_STYLES.get(
        report.criticality_level,
        CRITICALITY_STYLES["MEDIUM"],
    )

    with st.container(border=True):
        st.subheader("1. Detected Criticality Level")
        st.markdown(
            f"""
            <div style="
                background-color: {crit_style["bg"]};
                border-left: 5px solid {crit_style["border"]};
                border-radius: 8px;
                padding: 0.85rem 1.15rem;
                margin-top: 0.25rem;
            ">
                <span style="
                    background-color: {crit_style["badge_bg"]};
                    color: #FFFFFF;
                    font-weight: 700;
                    font-size: 0.85rem;
                    padding: 0.25rem 0.65rem;
                    border-radius: 999px;
                    margin-right: 0.65rem;
                ">{html.escape(report.criticality_level)}</span>
                <span style="font-weight:600;">{html.escape(crit_style["label"])}</span>
                <div style="margin-top:0.35rem; font-size:0.9rem; opacity:0.9;">
                    {html.escape(crit_style["subtitle"])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if report.criticality_level == "HIGH":
        st.warning(
            "High Criticality Safeguard: Neither classical AI nor quantum computing "
            "should replace qualified human decision-makers in critical operations."
        )

    with st.container(border=True):
        st.subheader("2. Technology Comparison")
        st.caption("Complete side-by-side comparison across all five evaluation areas.")
        tab_table, tab_cards = st.tabs(
            ["Comparison Table", "Expandable Comparison Cards"]
        )
        with tab_table:
            _render_comparison_table(report)
        with tab_cards:
            for idx, point in enumerate(report.comparison_points, start=1):
                with st.expander(
                    f"{idx}. {point.comparison_area}",
                    expanded=(idx == 1),
                ):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**Classical AI**")
                        st.markdown(escape_markdown(point.classical_ai))
                    with c2:
                        st.markdown("**Quantum Computing**")
                        st.markdown(escape_markdown(point.quantum_computing))
                    st.markdown("**Practical Verdict**")
                    st.info(escape_markdown(point.practical_verdict))

    col_ai, col_q = st.columns(2)
    with col_ai:
        _render_text_section("3. AI Suitability", report.ai_suitability)
    with col_q:
        _render_text_section(
            "4. Quantum Computing Suitability",
            report.quantum_suitability,
        )

    _render_numbered_list_section("5. Limitations", report.limitations)
    _render_numbered_list_section(
        "6. Safety Considerations",
        report.safety_considerations,
    )

    with st.container(border=True):
        st.subheader("7. Final Recommendation")
        st.info(escape_markdown(report.final_recommendation))

    _render_pdf_download(
        title="Task 3 - AI vs Quantum Computing Analysis",
        report_data=report,
        button_label="Download Task 3 PDF Report",
        file_name="SmartPrompt_Guardian_Task3_Report.pdf",
        session_pdf_key="task3_pdf_bytes",
    )
