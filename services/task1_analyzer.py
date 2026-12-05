"""Analyze e-commerce automation tasks and build validated reports."""

from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError

from core.llm import get_llm
from core.prompts import SYSTEM_PROMPT, TASK1_PROMPT
from core.schemas import CriticalityAssessment, Task1LLMReport, Task1Report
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


def analyze_task1(task_description: str) -> Task1Report:
    """Detect criticality and generate a structured Task 1 e-commerce report."""
    cleaned_description = validate_analyzer_input(task_description)
    try:
        detected_assessment = detect_criticality(
            cleaned_description,
            domain_hint="E-commerce automation",
        )
        assessment = CriticalityAssessment.model_validate(detected_assessment)
    except (RuntimeError, ValidationError) as exc:
        raise RuntimeError(
            "Criticality detection could not be completed. Please try again."
        ) from exc

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", TASK1_PROMPT),
        ]
    )

    try:
        llm = get_llm().with_structured_output(
            Task1LLMReport,
            method="json_schema",
        )
        chain = prompt | llm
        raw_report = chain.invoke(
            {
                "task_description": encode_untrusted_input(cleaned_description),
                "detected_criticality": assessment.detected_criticality,
            }
        )
    except (OutputParserException, ValidationError) as exc:
        raise RuntimeError(
            "The analysis report could not be validated. Please try again."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            "The analysis report could not be generated. Please try again."
        ) from exc

    try:
        report = Task1LLMReport.model_validate(raw_report)
    except ValidationError as exc:
        raise RuntimeError(
            "The analysis report could not be validated. Please try again."
        ) from exc

    try:
        risk_assessment = calculate_risk_assessment(
            cleaned_description,
            assessment,
            report.risks,
        )
        readiness_assessment = calculate_readiness_assessment(
            assessment,
            risk_assessment,
        )
        hitl_assessment = calculate_hitl_assessment(
            assessment,
            risk_assessment,
            readiness_assessment,
            task_domain="e-commerce",
            task_description=cleaned_description,
        )
        decision_by_mode = {
            "FULLY AUTOMATED": "SUITABLE",
            "SUPERVISED AUTOMATION": "SUITABLE_WITH_SUPERVISION",
            "HUMAN-CONTROLLED": "NOT_RECOMMENDED",
        }
        deterministic_decision = decision_by_mode[hitl_assessment.automation_mode]
        readiness_assessment = readiness_assessment.model_copy(
            update={
                "automation_suitability_recommendation": deterministic_decision,
            }
        )
    except (ValidationError, ValueError) as exc:
        raise RuntimeError(
            "Risk and automation readiness assessment could not be completed."
        ) from exc

    criticality_level = assessment.detected_criticality
    if hitl_assessment.automation_mode == "FULLY AUTOMATED":
        automation_feasibility = (
            "The detected LOW-criticality task is suitable for fully automated "
            "routine processing within validated limits. Monitoring and emergency "
            "intervention remain available; exceptions and consequential actions "
            "require human intervention."
        )
        human_oversight = (
            "Routine processing and reporting within validated limits do not "
            "require individual approval. Operations monitoring and emergency "
            "intervention remain available. Consequential actions, exceptions, "
            "and changes outside the approved scope require human intervention."
        )
        final_conclusion = (
            "Routine processing is suitable for fully automated operation within "
            "validated limits, with monitoring and human intervention for "
            "exceptions or consequential changes."
        )
    elif hitl_assessment.automation_mode == "SUPERVISED AUTOMATION":
        automation_feasibility = (
            f"The detected {criticality_level}-criticality task supports "
            "supervised automation. Human monitoring is mandatory, and "
            "consequential changes and exceptions require explicit approval."
        )
        human_oversight = (
            "Human monitoring is mandatory. A designated operations reviewer "
            "must approve consequential transactions, exceptions, and changes "
            "outside validated limits; routine processing may proceed only "
            "within the approved scope."
        )
        final_conclusion = (
            "Use supervised automation with mandatory review and approval "
            "checkpoints for consequential actions and exceptions."
        )
    else:
        automation_feasibility = (
            f"The detected {criticality_level}-criticality task is not suitable "
            "for autonomous consequential processing. AI may provide analysis "
            "and recommendations, but decisions remain under human control."
        )
        human_oversight = (
            "Consequential decisions remain under human control. A qualified "
            "task-domain reviewer must explicitly approve actions and exceptions; "
            "AI output is advisory only."
        )
        final_conclusion = (
            "Do not autonomously perform consequential actions. Keep the system "
            "human-controlled, with AI limited to advisory analysis."
        )

    try:
        return Task1Report.model_validate(
            {
                **report.model_dump(),
                "automation_feasibility": automation_feasibility,
                "automation_decision": deterministic_decision,
                "human_oversight": human_oversight,
                "final_conclusion": final_conclusion,
                "criticality_assessment": assessment,
                "risk_assessment": risk_assessment,
                "readiness_assessment": readiness_assessment,
                "hitl_assessment": hitl_assessment,
            }
        )
    except ValidationError as exc:
        raise RuntimeError(
            "The analysis report could not be validated. Please try again."
        ) from exc
