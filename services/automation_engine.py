"""Select automation modes from criticality and assessed risk."""

from core.schemas import TaskAnalysis


def determine_automation_mode(
    analysis: TaskAnalysis,
) -> dict[str, str | bool]:
    """
    Determine the appropriate automation mode for a task.
    """

    criticality = analysis.criticality

    if criticality == "HIGH":
        mode = "HUMAN_CONTROLLED"
        description = (
            "AI may assist with information analysis and recommendations, "
            "but critical decisions and actions must remain under qualified "
            "human control."
        )

    elif criticality == "MEDIUM":
        mode = "SUPERVISED_AUTOMATION"
        description = (
            "AI can perform routine operations with human supervision, "
            "approval for consequential actions, and regular monitoring."
        )

    else:
        mode = "FULL_AUTOMATION"
        description = (
            "AI can automate routine operations with basic monitoring, "
            "privacy controls, and periodic quality checks."
        )

    if analysis.automation_feasibility == "NOT_RECOMMENDED":
        mode = "MANUAL_OR_RESTRICTED"
        description = (
            "Automation is not recommended for this task. "
            "Keep the process manual or restrict AI to non-critical assistance."
        )

    return {
        "criticality": criticality,
        "automation_mode": mode,
        "description": description,
        "human_oversight_required": (
            analysis.human_oversight_required
            or criticality == "HIGH"
            or mode == "SUPERVISED_AUTOMATION"
        ),
    }
