"""Apply deterministic safety restrictions independently of model output."""

import re

from core.schemas import TaskAnalysis

# Tasks involving critical clinical decisions require strict controls.
HIGH_RISK_PATTERNS: list[str] = [
    r"\bdiagnos(?:e|is|es|ing|tic)\b",
    r"\bprescri(?:be|bes|bed|bing|ption)\b",
    r"\b(?:medication|drug|insulin)\s+(?:dosage|dose)\b",
    (
        r"\b(?:adjust|change|modify|increase|decrease)\w*\s+"
        r"(?:the\s+)?(?:medication|drug|insulin)\s+(?:dosage|dose)\b"
    ),
    r"\btreatment\s+(?:decision|selection|plan)\b",
    r"\b(?:surgery|surgical)\s+(?:decision|planning|plan)\b",
    r"\bemergency\s+medical\s+(?:decision|treatment|triage)\b",
    r"\b(?:patient\s+)?triage\s+(?:decision|patients?|cases?)?\b",
    r"\blife[- ]support\s+(?:decision|control|adjustment|settings?)\b",
    r"\bclinical\s+decision(?:s|\s+making)?\b",
]


def apply_safety_guard(
    task_description: str,
    analysis: TaskAnalysis,
) -> dict[str, str | bool | list[str]]:
    """
    Apply independent safety rules to the AI-generated assessment.

    High-risk tasks cannot receive unrestricted automation.
    """

    matched_rules = [
        pattern
        for pattern in HIGH_RISK_PATTERNS
        if re.search(pattern, task_description, re.IGNORECASE)
    ]

    is_high_risk = analysis.criticality == "HIGH" or bool(matched_rules)

    if is_high_risk:
        return {
            "safety_status": "RESTRICTED",
            "original_criticality": analysis.criticality,
            "effective_criticality": "HIGH",
            "automation_allowed": False,
            "human_oversight_required": True,
            "human_approval_required": True,
            "matched_safety_rules": matched_rules,
            "safety_message": (
                "High-risk activity detected. AI may provide limited "
                "decision support, but qualified human professionals "
                "must retain control of critical decisions."
            ),
        }

    return {
        "safety_status": "PASSED",
        "original_criticality": analysis.criticality,
        "effective_criticality": analysis.criticality,
        "automation_allowed": (analysis.automation_feasibility != "NOT_RECOMMENDED"),
        "human_oversight_required": (
            analysis.human_oversight_required or analysis.criticality == "MEDIUM"
        ),
        "human_approval_required": (analysis.criticality in {"MEDIUM", "HIGH"}),
        "matched_safety_rules": [],
        "safety_message": (
            "No predefined high-risk trigger was detected. "
            "Continue applying the recommended safeguards."
        ),
    }
