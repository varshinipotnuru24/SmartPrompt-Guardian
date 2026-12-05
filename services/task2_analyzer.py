"""Assess medical automation with deterministic clinical safeguards."""

from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError

from core.llm import get_llm
from core.prompts import SYSTEM_PROMPT, TASK2_PROMPT
from core.schemas import (
    CriticalityAssessment,
    MedicalSafetyPolicy,
    RiskAssessment,
    Task2LLMReport,
    Task2Report,
)
from security.input_validator import encode_untrusted_input
from services.criticality_detector import (
    detect_criticality,
    is_bounded_medical_administrative_task,
    validate_analyzer_input,
)
from services.hitl_assessment import calculate_hitl_assessment
from services.phase3_assessment import (
    calculate_readiness_assessment,
    calculate_risk_assessment,
)


def _build_medical_safety_policy(
    assessment: CriticalityAssessment,
    risk_assessment: RiskAssessment,
) -> MedicalSafetyPolicy:
    safety_risk = next(
        item for item in risk_assessment.categories if item.category == "Safety Risk"
    )
    restricted = (
        assessment.detected_criticality == "HIGH" or safety_risk.risk_level == "HIGH"
    )

    if restricted:
        reason = (
            "HIGH medical criticality or HIGH safety risk prohibits unrestricted "
            "automation and requires qualified professional control."
        )
        recommendation = (
            "Do not autonomously diagnose, prescribe or adjust medication, select "
            "treatment, make surgical decisions, or perform consequential triage. "
            "A qualified healthcare professional must approve each consequential "
            "clinical decision."
        )
    else:
        reason = (
            "No HIGH medical criticality or safety risk was detected; clinical "
            "judgment nevertheless remains with qualified professionals."
        )
        recommendation = (
            "Bounded administrative automation may be appropriate with safeguards. "
            "Clinical decision support is advisory only. Never permit autonomous "
            "diagnosis, prescribing or dosage adjustment, treatment selection, or "
            "consequential clinical triage; qualified professionals retain final "
            "clinical authority."
        )

    return MedicalSafetyPolicy(
        criticality_level=assessment.detected_criticality,
        restriction_applied=restricted,
        administrative_automation=(
            "Administrative tasks such as appointment scheduling may be automated "
            "with access controls, validation, and escalation safeguards."
        ),
        clinical_decision_support=(
            "Clinical decision support is advisory only and must be reviewed by a "
            "qualified healthcare professional."
        ),
        mandatory_human_approval=True,
        restriction_reason=reason,
        final_recommendation=recommendation,
    )


def analyze_task2(task_description: str) -> Task2Report:
    """Detect criticality with medical safeguards and generate a Task 2 report."""
    cleaned_description = validate_analyzer_input(task_description)
    try:
        detected_assessment = detect_criticality(
            cleaned_description,
            domain_hint="MEDICAL",
        )
        assessment = CriticalityAssessment.model_validate(detected_assessment)
    except (RuntimeError, ValidationError) as exc:
        raise RuntimeError(
            "Criticality detection could not be completed. Please try again."
        ) from exc

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", TASK2_PROMPT),
        ]
    )

    try:
        llm = get_llm().with_structured_output(
            Task2LLMReport,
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
            "The medical analysis report could not be generated. Please try again."
        ) from exc

    try:
        report = Task2LLMReport.model_validate(raw_report)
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
        medical_safety_policy = _build_medical_safety_policy(
            assessment,
            risk_assessment,
        )
        hitl_assessment = calculate_hitl_assessment(
            assessment,
            risk_assessment,
            readiness_assessment,
            task_domain=(
                "medical-administrative"
                if is_bounded_medical_administrative_task(cleaned_description)
                else "medical"
            ),
            task_description=cleaned_description,
            safety_override=medical_safety_policy.restriction_applied,
        )
    except (ValidationError, ValueError) as exc:
        raise RuntimeError(
            "Risk and automation readiness assessment could not be completed."
        ) from exc

    report_fields = report.model_dump()
    report_fields.update(
        {
            "criticality_assessment": assessment,
            "risk_assessment": risk_assessment,
            "readiness_assessment": readiness_assessment,
            "medical_safety_policy": medical_safety_policy,
            "hitl_assessment": hitl_assessment,
        }
    )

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
    medical_safety_policy = medical_safety_policy.model_copy(
        update={
            "mandatory_human_approval": hitl_assessment.approval_required,
        }
    )
    report_fields["readiness_assessment"] = readiness_assessment
    report_fields["medical_safety_policy"] = medical_safety_policy
    report_fields["ai_assisted_activities"] = [
        "Summarize patient-provided records for qualified professional review.",
        "Flag missing, inconsistent, or out-of-range data without making a diagnosis.",
        "Draft clinical documentation for review and approval by a professional.",
        "Retrieve approved institutional guidance as reference material.",
        "Automate bounded administrative scheduling and reminders with safeguards.",
    ]
    report_fields["human_controlled_decisions"] = [
        "Confirming or communicating a patient diagnosis.",
        "Prescribing medication or changing medication dosage.",
        "Selecting or approving a treatment plan or regimen.",
        "Making consequential clinical or emergency triage decisions.",
        "Authorizing surgery, life-support changes, or other high-risk interventions.",
    ]
    if medical_safety_policy.restriction_applied:
        report_fields["automation_feasibility"] = (
            "Administrative tasks may be automated with appropriate safeguards. "
            "Clinical decision support is advisory only. Unrestricted clinical "
            "automation is prohibited for this HIGH-risk task; autonomous diagnosis, "
            "prescribing or dosage adjustment, treatment selection, and consequential "
            "clinical triage are prohibited."
        )
    else:
        report_fields["automation_feasibility"] = (
            "Bounded administrative tasks may be automated with appropriate safeguards. "
            "Clinical decision support is advisory only; autonomous diagnosis, "
            "prescribing or dosage adjustment, treatment selection, and consequential "
            "clinical triage are prohibited."
        )
    report_fields["human_oversight"] = (
        "Qualified healthcare professionals retain final clinical authority. "
        "They must review clinical support and approve every consequential "
        "patient-care decision; AI output remains advisory."
    )
    report_fields["final_conclusion"] = medical_safety_policy.final_recommendation

    try:
        return Task2Report.model_validate(report_fields)
    except ValidationError as exc:
        raise RuntimeError(
            "The medical analysis report could not be validated. Please try again."
        ) from exc
