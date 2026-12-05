"""Assess task risks and apply legacy safety restrictions."""

from core.schemas import TaskAnalysis


def analyze_risks(
    analysis: TaskAnalysis,
) -> dict[str, str | bool | list[str]]:
    """
    Evaluate task risks and determine the required safety level.

    Args:
        analysis: Structured task analysis.

    Returns:
        Risk assessment containing risk level and safety requirements.
    """

    criticality = analysis.criticality

    risk_levels = {
        "LOW": "LOW RISK",
        "MEDIUM": "MODERATE RISK",
        "HIGH": "CRITICAL RISK",
    }

    safety_requirements = {
        "LOW": [
            "Basic monitoring",
            "Data privacy protection",
            "Periodic quality checks",
        ],
        "MEDIUM": [
            "Human supervision",
            "Regular performance monitoring",
            "Error detection and recovery",
            "Clear escalation procedures",
        ],
        "HIGH": [
            "Mandatory qualified human oversight",
            "Human approval before critical actions",
            "Strict safety validation",
            "Audit logging",
            "Emergency stop mechanism",
        ],
    }

    return {
        "criticality": criticality,
        "risk_level": risk_levels[criticality],
        "identified_risks": analysis.risks,
        "mitigation_strategies": analysis.mitigation_strategies,
        "human_oversight_required": (
            analysis.human_oversight_required or criticality == "HIGH"
        ),
        "safety_requirements": safety_requirements[criticality],
    }
