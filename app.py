"""Streamlit interface for the three SmartPrompt Guardian workflows."""

import logging
from datetime import datetime

import streamlit as st
from pydantic import BaseModel

from core.schemas import Task1Report, Task2Report, Task3Report
from services.task1_analyzer import analyze_task1
from services.task2_analyzer import analyze_task2
from services.task3_analyzer import analyze_task3
from utils.error_handler import get_safe_error_message
from utils.logger import setup_logger
from utils.report_renderer import (
    render_task1_report,
    render_task2_report,
    render_task3_report,
    validate_task_description,
)

logger: logging.Logger = setup_logger()

NAV_OPTIONS: list[str] = [
    "About",
    "Task 1 – E-commerce Automation",
    "Task 2 – Medical Automation",
    "Task 3 – AI vs Quantum Computing",
]

NAV_LABELS: dict[str, str] = {
    "About": "ℹ️ About",
    "Task 1 – E-commerce Automation": "🛒 Task 1 – E-commerce Automation",
    "Task 2 – Medical Automation": "🩺 Task 2 – Medical Automation",
    "Task 3 – AI vs Quantum Computing": "⚛️ Task 3 – AI vs Quantum Computing",
}

SAVED_REPORT_CONFIG: tuple[tuple[str, str, str, str, type[BaseModel]], ...] = (
    (
        "task1_result",
        "task1_generated_at",
        "Task 1 (E-commerce)",
        "Task 1 – E-commerce Automation",
        Task1Report,
    ),
    (
        "task2_result",
        "task2_generated_at",
        "Task 2 (Medical)",
        "Task 2 – Medical Automation",
        Task2Report,
    ),
    (
        "task3_result",
        "task3_generated_at",
        "Task 3 (AI vs Quantum)",
        "Task 3 – AI vs Quantum Computing",
        Task3Report,
    ),
)

TASK3_PRESET_SCENARIOS: dict[str, str] = {
    "LOW": (
        "Automate internal product catalog tagging, FAQ indexing, and routine "
        "non-sensitive back-office report scheduling for an online store."
    ),
    "MEDIUM": (
        "Optimize e-commerce delivery routing, dynamic inventory forecasting, and "
        "supervised customer refund triage with human review for high-value orders."
    ),
    "HIGH": (
        "Support emergency hospital triage, diagnostic risk stratification, and "
        "critical financial fraud adjudication where errors risk severe harm or loss."
    ),
}


def init_session_state() -> None:
    """Initialize independent session-state keys and sync unmounted widget values."""
    defaults = {
        "task1_description": "",
        "task1_result": None,
        "task1_generated_at": None,
        "task1_pdf_bytes": None,
        "task2_description": "",
        "task2_result": None,
        "task2_generated_at": None,
        "task2_pdf_bytes": None,
        "task3_scenario": "",
        "task3_result": None,
        "task3_generated_at": None,
        "task3_pdf_bytes": None,
    }
    for key, default_value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_value
    if "task3_scenario_input" not in st.session_state:
        st.session_state["task3_scenario_input"] = ""

    # Persist widget edits across navigation before unmounted widget keys
    # are cleaned up.
    if "task1_description_input" in st.session_state:
        st.session_state["task1_description"] = st.session_state[
            "task1_description_input"
        ]
    if "task2_description_input" in st.session_state:
        st.session_state["task2_description"] = st.session_state[
            "task2_description_input"
        ]
    if "task3_scenario_input" in st.session_state:
        st.session_state["task3_scenario"] = st.session_state["task3_scenario_input"]


def render_header() -> None:
    """Render the consistent top application header."""
    st.title("🛡️ SMARTPROMPT GUARDIAN")
    st.subheader("Criticality-Aware AI Task Automation Framework")
    st.caption(
        "Evaluate AI automation feasibility, operational and safety risks, "
        "mitigation controls, and required human oversight."
    )
    st.divider()


def _navigate_to_saved_report(page: str) -> None:
    """Select the workflow page associated with a saved report."""
    if page in NAV_OPTIONS[1:]:
        st.session_state["navigation_page"] = page


def render_sidebar() -> str:
    """Render the sidebar navigation and framework quick-reference."""
    with st.sidebar:
        st.markdown("## 🛡️ SmartPrompt Guardian")
        st.caption("Criticality-Aware AI Governance")
        st.divider()

        selected_page = st.radio(
            "Navigation",
            options=NAV_OPTIONS,
            index=0,
            format_func=lambda option: NAV_LABELS.get(option, option),
            key="navigation_page",
        )

        st.divider()
        st.markdown("**Criticality Reference**")
        st.caption("🟢 **LOW** — Routine automation with basic safeguards")
        st.caption("🟡 **MEDIUM** — Supervised automation with human review")
        st.caption("🔴 **HIGH** — Human-controlled clinical/critical decisions")

        st.divider()
        st.markdown("**Saved Session Reports**")
        available_reports: list[tuple[str, str, str, str]] = []
        invalid_report_found = False

        for result_key, timestamp_key, label, page, report_type in SAVED_REPORT_CONFIG:
            report = st.session_state.get(result_key)
            if report is None:
                continue
            if not isinstance(report, report_type):
                logger.warning("Ignoring invalid saved report data for %s", label)
                invalid_report_found = True
                continue
            available_reports.append((result_key, timestamp_key, label, page))

        if not available_reports:
            st.info(
                "No reports generated yet.\n\n"
                "Run an analysis to view your saved reports here."
            )
        else:
            for result_key, timestamp_key, label, page in available_reports:
                with st.container(border=True):
                    st.markdown(f"**{label}**")
                    generated_at = st.session_state.get(timestamp_key)
                    if isinstance(generated_at, datetime):
                        formatted_time = generated_at.astimezone().strftime(
                            "%b %d, %Y at %I:%M %p"
                        )
                        st.caption(f"Generated {formatted_time}")
                    st.button(
                        "View report",
                        key=f"view_saved_{result_key}",
                        on_click=_navigate_to_saved_report,
                        args=(page,),
                        use_container_width=True,
                    )

        if invalid_report_found:
            st.caption(
                "Some saved reports could not be loaded. Run the analysis again."
            )

    return selected_page


def render_about_page() -> None:
    """Render the About landing page with framework overview, tasks, and safety notice."""
    st.header("About SmartPrompt Guardian")

    st.info(
        "SmartPrompt Guardian evaluates whether tasks can be automated safely using AI "
        "by considering their criticality, automation feasibility, potential risks, "
        "mitigation strategies, and required human supervision."
    )

    with st.container(border=True):
        st.subheader("A. Project Overview")
        st.write(
            "Organizations increasingly deploy generative AI into customer-facing and "
            "high-stakes workflows without structured safety evaluation. SmartPrompt Guardian "
            "addresses this gap by providing a criticality-aware assessment framework that "
            "evaluates task suitability before automation is deployed—balancing efficiency "
            "gains against operational, privacy, reliability, accountability, and clinical risks."
        )

    st.subheader("B. Three Main Tasks")
    col1, col2, col3 = st.columns(3)

    with col1, st.container(border=True):
        st.markdown("#### 🛒 Task 1 – Medium-Criticality E-commerce Automation")
        st.write(
            "Evaluates whether AI can automate e-commerce operations, including "
            "customer support, product recommendations, order tracking, and refund workflows."
        )
        st.caption(
            "Output: Feasibility, decision badge, 5-point risk/mitigation plan & PDF"
        )

    with col2, st.container(border=True):
        st.markdown("#### 🩺 Task 2 – High-Criticality Medical Automation")
        st.write(
            "Evaluates the safe use of AI in healthcare while ensuring that critical "
            "clinical decisions remain under qualified healthcare professionals."
        )
        st.caption(
            "Output: Strict separation of AI support vs human clinical decisions & PDF"
        )

    with col3, st.container(border=True):
        st.markdown("#### ⚛️ Task 3 – AI vs Quantum Computing")
        st.write(
            "Compares classical AI and quantum computing at low, medium, and high "
            "criticality levels."
        )
        st.caption("Output: 5-area comparison table, suitability, limitations & PDF")

    st.subheader("C. Criticality Levels")
    c_low, c_med, c_high = st.columns(3)

    with c_low, st.container(border=True):
        st.markdown("#### 🟢 LOW")
        st.write(
            "Routine activities that can be automated with appropriate basic safeguards."
        )

    with c_med, st.container(border=True):
        st.markdown("#### 🟡 MEDIUM")
        st.write(
            "Activities that can use supervised automation, with human review for "
            "sensitive or consequential operations."
        )

    with c_high, st.container(border=True):
        st.markdown("#### 🔴 HIGH")
        st.write(
            "Critical activities that require human-controlled decisions. AI may provide "
            "decision support but must not replace qualified human decision-makers."
        )

    with st.container(border=True):
        st.subheader("D. Workflow")
        st.markdown(
            """
            **User Input** → **Task-Specific Prompt** → **Gemini Analysis** →
            **Structured Pydantic Output** → **Analysis Display** → **PDF Report Download**
            """
        )
        st.caption(
            "Every task page validates inputs locally, enforces a structured Pydantic "
            "schema from Gemini, preserves the report across navigation, and exports "
            "the complete analysis directly to PDF without extra API calls."
        )

    with st.container(border=True):
        st.subheader("E. Safety Notice")
        st.warning(
            "AI-generated outputs are advisory only and must not be treated as guaranteed "
            "or autonomous authority. For medical applications, AI must not independently "
            "diagnose, prescribe medicines, or make final treatment decisions—qualified "
            "healthcare professionals must retain full clinical decision-making control."
        )


def render_task1_page() -> None:
    """Render Task 1: Medium-Criticality E-commerce Automation."""
    st.header("Task 1 – Medium-Criticality E-commerce Automation")
    st.write(
        "Evaluate whether AI can safely automate medium-criticality e-commerce activities."
    )

    task_description = st.text_area(
        "Describe the e-commerce task you want to automate.",
        value=st.session_state["task1_description"],
        placeholder=(
            "Example: Automate customer support, order tracking, product recommendations, "
            "and standard refund requests for an online shopping platform. Require human "
            "approval for high-value refunds and unusual complaints."
        ),
        height=160,
        max_chars=5000,
        key="task1_description_input",
    )
    st.session_state["task1_description"] = task_description
    st.caption(f"Characters: {len(task_description)} / 5000")

    rerun_after_success = False
    if st.button("Analyse Task", type="primary", key="task1_analyze_btn"):
        try:
            cleaned_input = validate_task_description(task_description)
        except ValueError as val_err:
            st.warning(str(val_err))
        else:
            with st.spinner("Analysing e-commerce automation task with Gemini..."):
                try:
                    logger.info("Starting Task 1 analysis")
                    result = analyze_task1(cleaned_input)
                    if result is None:
                        st.error("Unable to generate the report. Please try again.")
                    else:
                        st.session_state["task1_result"] = result
                        st.session_state["task1_generated_at"] = (
                            datetime.now().astimezone()
                        )
                        st.session_state["task1_pdf_bytes"] = None
                        logger.info("Task 1 analysis completed successfully")
                        rerun_after_success = True
                except Exception as exc:  # noqa: BLE001 - sanitize UI errors.
                    st.error(get_safe_error_message(exc, "Task 1 Analysis"))

    if rerun_after_success:
        st.rerun()

    if st.session_state["task1_result"] is not None:
        st.divider()
        render_task1_report(st.session_state["task1_result"])


def render_task2_page() -> None:
    """Render medical administration and clinical automation safety analysis."""
    st.header("Task 2 – Medical Automation Analysis")
    st.write(
        "Assess administrative automation, clinical decision support, and the "
        "level of professional oversight required for the described medical task."
    )

    st.error(
        "SAFETY NOTICE: For clinical decisions, AI is an advisory support tool only. "
        "Diagnosis, prescribing, treatment selection, and final treatment decisions "
        "must remain under qualified healthcare professionals. Administrative tasks "
        "may be automatable with appropriate safeguards."
    )

    task_description = st.text_area(
        "Describe the medical task you want to evaluate.",
        value=st.session_state["task2_description"],
        placeholder=(
            "Example: Develop an AI-assisted medical system that analyses patient symptoms, "
            "medical history, and diagnostic test results to support doctors in identifying "
            "possible health conditions and suggesting further examinations. AI must not "
            "independently diagnose, prescribe medicines, or make final treatment decisions."
        ),
        height=160,
        max_chars=5000,
        key="task2_description_input",
    )
    st.session_state["task2_description"] = task_description
    st.caption(f"Characters: {len(task_description)} / 5000")

    rerun_after_success = False
    if st.button("Analyse Medical Task", type="primary", key="task2_analyze_btn"):
        try:
            cleaned_input = validate_task_description(task_description)
        except ValueError as val_err:
            st.warning(str(val_err))
        else:
            with st.spinner("Analysing medical automation safety with Gemini..."):
                try:
                    logger.info("Starting Task 2 analysis")
                    result = analyze_task2(cleaned_input)
                    if result is None:
                        st.error("Unable to generate the report. Please try again.")
                    else:
                        st.session_state["task2_result"] = result
                        st.session_state["task2_generated_at"] = (
                            datetime.now().astimezone()
                        )
                        st.session_state["task2_pdf_bytes"] = None
                        logger.info("Task 2 analysis completed successfully")
                        rerun_after_success = True
                except Exception as exc:  # noqa: BLE001 - sanitize UI errors.
                    st.error(get_safe_error_message(exc, "Task 2 Analysis"))

    if rerun_after_success:
        st.rerun()

    if st.session_state["task2_result"] is not None:
        st.divider()
        render_task2_report(st.session_state["task2_result"])


def render_task3_page() -> None:
    """Render Task 3: Classical AI vs Quantum Computing with automatic criticality detection."""
    st.header("Task 3 – Classical AI vs Quantum Computing")
    st.write(
        "Describe a scenario to automatically detect its criticality level and compare "
        "classical AI and quantum computing."
    )

    st.info(
        "Quantum computing advantage is problem-specific rather than universal. "
        "Current noisy intermediate-scale quantum (NISQ) hardware remains constrained "
        "by noise, decoherence, limited error correction, cost, and hardware availability. "
        "For HIGH-criticality decisions, neither technology should replace qualified humans."
    )

    st.caption(
        "Optional quick-fill example scenarios (populates text only; criticality is always detected automatically):"
    )
    p1, p2, p3 = st.columns(3)
    with p1:
        if st.button("Fill Low-Criticality Example", key="task3_preset_low"):
            st.session_state["task3_scenario_input"] = TASK3_PRESET_SCENARIOS["LOW"]
    with p2:
        if st.button("Fill Medium-Criticality Example", key="task3_preset_medium"):
            st.session_state["task3_scenario_input"] = TASK3_PRESET_SCENARIOS["MEDIUM"]
    with p3:
        if st.button("Fill High-Criticality Example", key="task3_preset_high"):
            st.session_state["task3_scenario_input"] = TASK3_PRESET_SCENARIOS["HIGH"]

    scenario_description = st.text_area(
        "Describe the scenario for Classical AI vs Quantum Computing comparison.",
        placeholder=(
            "Example: Optimize e-commerce delivery routing, demand forecasting, and "
            "supervised refund triage across regional warehouses."
        ),
        height=150,
        max_chars=5000,
        key="task3_scenario_input",
    )
    st.session_state["task3_scenario"] = scenario_description
    st.caption(
        f"Characters: {len(scenario_description)} / 5000 — "
        "Criticality is detected automatically from the scenario description."
    )

    rerun_after_success = False
    if st.button("Compare Technologies", type="primary", key="task3_compare_btn"):
        try:
            cleaned_scenario = validate_task_description(scenario_description)
        except ValueError as val_err:
            st.warning(str(val_err))
        else:
            with st.spinner(
                "Detecting scenario criticality and comparing technologies with Gemini..."
            ):
                try:
                    logger.info("Starting Task 3 analysis")
                    result = analyze_task3(cleaned_scenario)
                    if result is None:
                        st.error("Unable to generate the report. Please try again.")
                    else:
                        st.session_state["task3_result"] = result
                        st.session_state["task3_generated_at"] = (
                            datetime.now().astimezone()
                        )
                        st.session_state["task3_pdf_bytes"] = None
                        logger.info(
                            "Task 3 analysis completed successfully. Detected criticality: %s",
                            result.criticality_level,
                        )
                        rerun_after_success = True
                except Exception as exc:  # noqa: BLE001 - sanitize UI errors.
                    st.error(get_safe_error_message(exc, "Task 3 Analysis"))

    if rerun_after_success:
        st.rerun()

    if st.session_state["task3_result"] is not None:
        st.divider()
        render_task3_report(st.session_state["task3_result"])


def main() -> None:
    """Main Streamlit application entry point."""
    st.set_page_config(
        page_title="SmartPrompt Guardian",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()
    render_header()
    page = render_sidebar()

    if page == "About":
        render_about_page()
    elif page == "Task 1 – E-commerce Automation":
        render_task1_page()
    elif page == "Task 2 – Medical Automation":
        render_task2_page()
    elif page == "Task 3 – AI vs Quantum Computing":
        render_task3_page()

    st.divider()
    st.caption(
        "SmartPrompt Guardian | Criticality-Aware AI Task Automation Framework | "
        "Advisory Assessment Only"
    )


if __name__ == "__main__":
    main()
