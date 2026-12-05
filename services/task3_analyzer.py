from langchain_core.prompts import ChatPromptTemplate

from core.llm import get_llm
from core.prompts import SYSTEM_PROMPT, TASK3_PROMPT
from core.schemas import CriticalityAssessment, Task3LLMReport, Task3Report
from services.criticality_detector import (
    detect_criticality,
    validate_analyzer_input,
)
from services.phase3_assessment import (
    calculate_readiness_assessment,
    calculate_risk_assessment,
)
from services.hitl_assessment import calculate_hitl_assessment
from security.input_validator import encode_untrusted_input


_LEGACY_SCENARIO_BY_LEVEL = {
    "LOW": (
        "Routine low-criticality internal content tagging, catalog sorting, and "
        "non-sensitive analytical scheduling with minimal financial or safety impact."
    ),
    "MEDIUM": (
        "Medium-criticality e-commerce demand forecasting, route optimization, and "
        "supervised customer support workflows involving moderate financial impact."
    ),
    "HIGH": (
        "High-criticality clinical decision support, emergency hospital triage, and "
        "safety-critical financial fraud adjudication requiring strict human control."
    ),
}


def analyze_task3(scenario_description: str) -> Task3Report:
    """
    Automatically detect scenario criticality and compare classical AI vs
    quantum computing for that scenario.

    Supports both full scenario descriptions and legacy LOW/MEDIUM/HIGH tokens.
    """
    if not isinstance(scenario_description, str):
        raise ValueError("Please enter a valid scenario description.")

    normalized = scenario_description.strip().upper()
    if normalized in _LEGACY_SCENARIO_BY_LEVEL:
        cleaned_scenario = _LEGACY_SCENARIO_BY_LEVEL[normalized]
    else:
        cleaned_scenario = validate_analyzer_input(scenario_description)

    try:
        detected_assessment = detect_criticality(
            cleaned_scenario,
            domain_hint="Classical AI vs Quantum Computing scenario",
        )
        assessment = CriticalityAssessment.model_validate(detected_assessment)
    except Exception as exc:
        raise RuntimeError(
            "Criticality detection could not be completed. Please try again."
        ) from exc

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", TASK3_PROMPT),
    ])

    llm = get_llm().with_structured_output(Task3LLMReport)
    chain = prompt | llm

    try:
        raw_report = chain.invoke({
            "scenario_description": encode_untrusted_input(cleaned_scenario),
            "criticality_level": assessment.detected_criticality,
        })
    except Exception as exc:
        raise RuntimeError(
            "The technology comparison could not be generated. Please try again."
        ) from exc

    try:
        report = Task3LLMReport.model_validate(raw_report)
    except Exception as exc:
        raise RuntimeError(
            "The analysis report could not be validated. Please try again."
        ) from exc

    try:
        risk_assessment = calculate_risk_assessment(
            cleaned_scenario,
            assessment,
            report.limitations + report.safety_considerations,
        )
        readiness_assessment = calculate_readiness_assessment(
            assessment,
            risk_assessment,
        )
        hitl_assessment = calculate_hitl_assessment(
            assessment,
            risk_assessment,
            readiness_assessment,
            task_domain="classical-ai-quantum",
            task_description=cleaned_scenario,
        )
    except Exception as exc:
        raise RuntimeError(
            "Risk and automation readiness assessment could not be completed."
        ) from exc

    recommendation_by_level = {
        "LOW": (
            "For this LOW-criticality scenario, automation may be suitable with "
            "standard safeguards and monitoring."
        ),
        "MEDIUM": (
            "For this MEDIUM-criticality scenario, use supervised automation "
            "with human review for exceptions and consequential actions."
        ),
        "HIGH": (
            "For this HIGH-criticality scenario, neither technology may replace "
            "qualified human decision-makers; consequential actions require "
            "human control and approval."
        ),
    }

    report_fields = report.model_dump()
    report_fields.update(
        {
            "criticality_level": assessment.detected_criticality,
            "criticality_assessment": assessment,
            "risk_assessment": risk_assessment,
            "readiness_assessment": readiness_assessment,
            "hitl_assessment": hitl_assessment,
        }
    )
    level = assessment.detected_criticality
    logistics_task = any(
        term in cleaned_scenario.lower()
        for term in (
            "routing",
            "route ",
            "delivery",
            "logistics",
            "driver",
            "traffic",
            "fleet",
            "warehouse",
        )
    )

    if level == "HIGH" or readiness_assessment.safety_restricted:
        report_fields["final_recommendation"] = (
            "For this safety-restricted scenario, neither technology may replace "
            "qualified human decision-makers; neither classical AI nor quantum "
            "computing should replace qualified human control. "
            "Use classical AI only as advisory support with mandatory human "
            "approval and operational safeguards; quantum computing is not "
            "recommended for production deployment."
        )
    elif level == "MEDIUM":
        logistics_review = ""
        if logistics_task:
            logistics_review = (
                " Require human review for exceptional routes, unsafe road "
                "conditions, major disruptions, consequential operational "
                "changes, and actions that depart from safety constraints."
            )
        report_fields["final_recommendation"] = (
            "Use supervised automation with classical AI for this MEDIUM-criticality "
            "scenario when validated and monitored." + logistics_review
            + " Quantum computing may be considered only for bounded "
            "experimental comparison, not as a production recommendation "
            "based on theoretical promise."
        )
    else:
        report_fields["final_recommendation"] = (
            f"{recommendation_by_level[level]} Classical AI and conventional "
            "optimization are generally the practical choice; quantum computing "
            "is for problem-specific experimentation rather than guaranteed "
            "production improvement."
        )

    try:
        return Task3Report.model_validate(report_fields)
    except Exception as exc:
        raise RuntimeError(
            "The technology comparison report could not be validated. Please try again."
        ) from exc