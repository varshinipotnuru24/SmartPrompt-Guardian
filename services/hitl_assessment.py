from typing import Optional

from core.schemas import (
    AutomationReadinessAssessment,
    CriticalityAssessment,
    HITLAssessment,
    RiskAssessment,
)


def _valid_assessments(
    criticality: Optional[CriticalityAssessment],
    risk: Optional[RiskAssessment],
    readiness: Optional[AutomationReadinessAssessment],
) -> bool:
    return (
        criticality is not None
        and risk is not None
        and readiness is not None
        and risk.overall_risk_score >= 1
        and risk.overall_risk_score <= 10
        and readiness.readiness_score >= 0
        and readiness.readiness_score <= 100
        and criticality.detected_criticality in {"LOW", "MEDIUM", "HIGH"}
    )


def calculate_hitl_assessment(
    criticality: Optional[CriticalityAssessment],
    risk: Optional[RiskAssessment],
    readiness: Optional[AutomationReadinessAssessment],
    task_domain: str,
    task_description: str = "",
    safety_override: bool = False,
) -> HITLAssessment:
    """Select an automation mode and initial approval state without using an LLM."""

    if not _valid_assessments(criticality, risk, readiness):
        return HITLAssessment(
            automation_mode="HUMAN-CONTROLLED",
            approval_required=True,
            approval_status="PENDING",
            approval_reason=(
                "The complete criticality, risk, and readiness assessment is "
                "missing or invalid; incomplete assessments must not qualify "
                "for unattended automation."
            ),
            required_reviewer_role="Authorized task-domain reviewer",
            decision_description=(
                "Review the assessment and authorize only the permitted routine "
                "activities after all required evidence is available."
            ),
            intervention_checkpoints=[
                "Verify the assessment inputs before any operational activity.",
                "Require human approval before consequential or exceptional actions.",
                "Stop and escalate on uncertainty or unexpected results.",
            ],
            ai_permitted_activities=[
                "Provide analysis and recommendations only.",
            ],
            human_controlled_activities=[
                "Authorize every consequential decision and exception.",
            ],
            safety_restricted=True,
        )

    level = criticality.detected_criticality
    safety_category = next(
        item for item in risk.categories if item.category == "Safety Risk"
    )
    high_safety_risk = safety_category.score >= 8
    active_override = (
        safety_override
        or bool(criticality.safety_override_applied)
        or readiness.safety_restricted
    )
    medical_task = task_domain.lower() == "medical"
    logistics_text = task_description.lower()
    logistics_task = any(
        term in logistics_text
        for term in (
            "route",
            "routing",
            "delivery",
            "logistics",
            "driver",
            "traffic",
            "fleet",
            "warehouse",
        )
    )

    if level == "HIGH" or high_safety_risk or active_override or medical_task:
        if medical_task:
            role = "Qualified healthcare professional"
            reason = (
                "Medical task restrictions require clinical judgment and final "
                "consequential decisions to remain under qualified professionals."
            )
            permitted = [
                "Summarize records and supporting evidence for clinician review.",
                "Prepare advisory analyses and administrative drafts with safeguards.",
            ]
            controlled = [
                "Confirm diagnosis or communicate clinical judgments.",
                "Prescribe medication or change medication dosage.",
                "Select, change, or approve treatment and consequential care.",
            ]
            checkpoints = [
                "Require clinician review of every AI-generated clinical recommendation.",
                "Require explicit professional approval before any consequential clinical action.",
                "Pause immediately on conflicting, uncertain, or out-of-scope results.",
            ]
            decision = (
                "No clinical diagnosis, prescription, dosage adjustment, treatment "
                "selection, or other consequential decision may be autonomous."
            )
        elif level == "HIGH" or high_safety_risk or active_override:
            role = "Authorized senior operations or safety reviewer"
            reason = (
                "HIGH criticality, HIGH safety risk, or an active safety override "
                "requires mandatory human control and prohibits autonomous "
                "consequential actions."
            )
            permitted = [
                "Perform analysis and provide recommendations for human review.",
            ]
            controlled = [
                "Approve consequential actions, exceptions, and safety-sensitive changes.",
                "Intervene or stop operations when safety signals are uncertain.",
            ]
            checkpoints = [
                "Require human approval before consequential or irreversible actions.",
                "Escalate safety exceptions, major disruptions, and uncertain outputs.",
                "Provide a monitored emergency-stop or manual fallback procedure.",
            ]
            decision = (
                "Consequential changes remain under explicit human authority."
            )
        else:
            role = "Authorized task-domain reviewer"
            reason = "Human control is required by the applicable safety restriction."
            permitted = ["Provide bounded analysis and recommendations."]
            controlled = ["Approve consequential changes and exceptions."]
            checkpoints = ["Human review is mandatory before consequential actions."]
            decision = "The system must remain under human authority."

        return HITLAssessment(
            automation_mode="HUMAN-CONTROLLED",
            approval_required=True,
            approval_status="PENDING",
            approval_reason=reason,
            required_reviewer_role=role,
            decision_description=decision,
            intervention_checkpoints=checkpoints,
            ai_permitted_activities=permitted,
            human_controlled_activities=controlled,
            safety_restricted=True,
        )

    suitability = readiness.automation_suitability_recommendation
    fully_automated_conditions = (
        level == "LOW"
        and risk.overall_risk_score <= 3
        and safety_category.score <= 3
        and readiness.readiness_score >= 75
        and suitability == "SUITABLE"
    )

    if fully_automated_conditions:
        return HITLAssessment(
            automation_mode="FULLY AUTOMATED",
            approval_required=False,
            approval_status="NOT_REQUIRED",
            approval_reason=(
                "LOW criticality, low overall and safety risk, and a SUITABLE "
                "readiness assessment permit routine unattended processing."
            ),
            required_reviewer_role="Operations monitor",
            decision_description=(
                "Routine, reversible processing may proceed with monitoring and "
                "emergency intervention available."
            ),
            intervention_checkpoints=[
                "Monitor outputs and operational health continuously.",
                "Escalate unexpected results or degraded quality.",
                "Require intervention for any consequential or exceptional action.",
            ],
            ai_permitted_activities=[
                "Process routine, reversible tasks within validated limits.",
            ],
            human_controlled_activities=[
                "Handle exceptions, consequential changes, and emergency intervention.",
            ],
            safety_restricted=False,
        )

    if (
        level == "MEDIUM"
        or suitability == "SUITABLE_WITH_SUPERVISION"
        or risk.overall_risk_score > 3
        or safety_category.score > 3
    ):
        if logistics_task:
            role = "Operations supervisor or delivery safety reviewer"
            permitted = [
                "Recommend routes and routine schedule adjustments for review.",
                "Surface traffic, weather, or integration exceptions.",
            ]
            controlled = [
                "Approve exceptional routes and unsafe-road overrides.",
                "Approve major disruption responses and consequential operational changes.",
            ]
            checkpoints = [
                "Review exceptional routes and safety constraints before dispatch.",
                "Require approval for major disruptions or consequential route changes.",
                "Escalate unsafe conditions, failed integrations, and missed-delivery risk.",
            ]
            decision = (
                "Supervised logistics automation is permitted only within validated "
                "routes and with human approval for exceptions."
            )
        else:
            role = "Authorized operations reviewer"
            permitted = [
                "Perform routine analysis and recommendations within approved limits.",
            ]
            controlled = [
                "Approve consequential changes, exceptions, and high-impact decisions.",
            ]
            checkpoints = [
                "Monitor routine processing and review exceptions.",
                "Require explicit approval before consequential actions.",
                "Stop or escalate on uncertainty or control failures.",
            ]
            decision = (
                "The AI may assist but consequential decisions remain supervised."
            )

        return HITLAssessment(
            automation_mode="SUPERVISED AUTOMATION",
            approval_required=True,
            approval_status="PENDING",
            approval_reason=(
                "MEDIUM criticality or a supervised-readiness recommendation "
                "requires human monitoring and approval for consequential actions."
            ),
            required_reviewer_role=role,
            decision_description=decision,
            intervention_checkpoints=checkpoints,
            ai_permitted_activities=permitted,
            human_controlled_activities=controlled,
            safety_restricted=False,
        )

    return HITLAssessment(
        automation_mode="HUMAN-CONTROLLED",
        approval_required=True,
        approval_status="PENDING",
        approval_reason=(
            "The remaining risk or readiness evidence does not support supervised "
            "or fully automated operation without explicit human authority."
        ),
        required_reviewer_role="Authorized task-domain reviewer",
        decision_description="Human authority is required for all consequential decisions.",
        intervention_checkpoints=[
            "Require human review before consequential actions.",
            "Monitor continuously and stop on uncertainty or control failures.",
        ],
        ai_permitted_activities=["Provide analysis and recommendations only."],
        human_controlled_activities=["Approve every consequential decision or exception."],
        safety_restricted=True,
    )


def apply_demo_approval(
    assessment: HITLAssessment,
    requested_status: str,
) -> HITLAssessment:
    """Apply an explicit demo approval transition; never mutate PENDING automatically."""

    if requested_status not in {"APPROVED", "REJECTED"}:
        return assessment.model_copy(deep=True)
    if assessment.approval_status != "PENDING":
        return assessment.model_copy(deep=True)
    if assessment.safety_restricted:
        return assessment.model_copy(deep=True)
    if not assessment.approval_required:
        return assessment.model_copy(deep=True)
    return assessment.model_copy(
        update={"approval_status": requested_status},
        deep=True,
    )
