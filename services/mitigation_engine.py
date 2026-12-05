"""Generate mitigation recommendations for assessed task risks."""

from core.schemas import TaskAnalysis


def generate_mitigation_plan(
    analysis: TaskAnalysis,
) -> dict[str, str | bool | list[str]]:
    """
    Generate a risk mitigation plan for the analysed task.
    """

    criticality = analysis.criticality

    common_controls = [
        "Protect sensitive user data.",
        "Validate inputs before processing.",
        "Monitor system performance.",
        "Maintain error logs and audit records.",
    ]

    criticality_controls = {
        "LOW": [
            "Perform periodic quality checks.",
            "Collect user feedback to improve results.",
        ],
        "MEDIUM": [
            "Require human approval for consequential actions.",
            "Establish clear escalation procedures.",
            "Conduct regular risk assessments.",
        ],
        "HIGH": [
            "Require qualified human oversight at all times.",
            "Never allow AI to independently execute critical decisions.",
            "Validate outputs using independent safety checks.",
            "Maintain an emergency stop mechanism.",
            "Record and audit all critical operations.",
        ],
    }

    return {
        "criticality": criticality,
        "identified_risks": analysis.risks,
        "ai_recommended_mitigations": analysis.mitigation_strategies,
        "additional_safety_controls": (
            common_controls + criticality_controls[criticality]
        ),
        "human_approval_required": (
            analysis.human_oversight_required or criticality == "HIGH"
        ),
    }
