"""Compare AI and quantum computing for a validated scenario."""

from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError

from core.llm import get_llm
from core.prompts import SYSTEM_PROMPT, TASK3_PROMPT
from core.schemas import CriticalityAssessment, Task3LLMReport, Task3Report
from security.input_validator import encode_untrusted_input
from services.criticality_detector import (
    detect_criticality,
    validate_analyzer_input,
)
from services.hitl_assessment import calculate_hitl_assessment
from services.phase3_assessment import (
    calculate_readiness_assessment,
    calculate_risk_assessment,
)

_LEGACY_SCENARIO_BY_LEVEL: dict[str, str] = {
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
        raise ValueError(  # noqa: TRY004 - preserve the validation API contract.
            "Please enter a valid scenario description."
        )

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
    except (RuntimeError, ValidationError) as exc:
        raise RuntimeError(
            "Criticality detection could not be completed. Please try again."
        ) from exc

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", TASK3_PROMPT),
        ]
    )

    try:
        llm = get_llm().with_structured_output(
            Task3LLMReport,
            method="json_schema",
        )
        chain = prompt | llm
        raw_report = chain.invoke(
            {
                "scenario_description": encode_untrusted_input(cleaned_scenario),
                "criticality_level": assessment.detected_criticality,
            }
        )
    except (OutputParserException, ValidationError) as exc:
        raise RuntimeError(
            "The analysis report could not be validated. Please try again."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            "The technology comparison could not be generated. Please try again."
        ) from exc

    try:
        report = Task3LLMReport.model_validate(raw_report)
    except ValidationError as exc:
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
    except (ValidationError, ValueError) as exc:
        raise RuntimeError(
            "Risk and automation readiness assessment could not be completed."
        ) from exc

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
    decision_by_mode = {
        "FULLY AUTOMATED": "SUITABLE",
        "SUPERVISED AUTOMATION": "SUITABLE_WITH_SUPERVISION",
        "HUMAN-CONTROLLED": "NOT_RECOMMENDED",
    }
    readiness_assessment = readiness_assessment.model_copy(
        update={
            "automation_suitability_recommendation": decision_by_mode[
                hitl_assessment.automation_mode
            ],
        }
    )
    report_fields["readiness_assessment"] = readiness_assessment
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

    if hitl_assessment.automation_mode == "HUMAN-CONTROLLED":
        report_fields["final_recommendation"] = (
            f"For this {level}-criticality scenario, the deterministic oversight "
            "assessment requires human control; neither technology may replace "
            "qualified human decision-makers. "
            "Use classical AI only as advisory support with mandatory human "
            "approval and operational safeguards; quantum computing is not "
            "recommended for production deployment."
        )
    elif hitl_assessment.automation_mode == "SUPERVISED AUTOMATION":
        logistics_review = ""
        if logistics_task:
            logistics_review = (
                " Require human review for exceptional routes, unsafe road "
                "conditions, major disruptions, consequential operational "
                "changes, and actions that depart from safety constraints."
            )
        report_fields["final_recommendation"] = (
            f"Use supervised automation with classical AI for this {level}-criticality "
            "scenario when validated and monitored."
            + logistics_review
            + " Quantum computing may be considered only for bounded "
            "experimental comparison, not as a production recommendation "
            "based on theoretical promise."
        )
    else:
        report_fields["final_recommendation"] = (
            "Routine processing for this LOW-criticality scenario may be suitable "
            "for automation within validated limits, with monitoring and human "
            "intervention for exceptions. Classical AI and conventional optimization "
            "are generally the practical choice; quantum computing is for "
            "problem-specific experimentation rather than guaranteed production "
            "improvement."
        )

    try:
        return Task3Report.model_validate(report_fields)
    except ValidationError as exc:
        raise RuntimeError(
            "The technology comparison report could not be validated. Please try again."
        ) from exc
