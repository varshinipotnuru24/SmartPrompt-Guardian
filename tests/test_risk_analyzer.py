from core.schemas import TaskAnalysis
from security.safety_guard import apply_safety_guard
from services.risk_analyzer import analyze_risks


def _low_task_analysis() -> TaskAnalysis:
    return TaskAnalysis(
        criticality="LOW",
        automation_feasibility="SUITABLE",
        human_oversight_required=False,
        risks=["A task error could affect a user."],
        mitigation_strategies=[
            "Require qualified human review of consequential decisions."
        ],
        oversight_reason="Human review is appropriate for consequential decisions.",
    )


def test_legacy_risk_and_safety_guard_require_human_control_for_clinical_actions() -> (
    None
):
    analysis = _low_task_analysis()
    safety = apply_safety_guard("Diagnose patients and prescribe medication.", analysis)
    risk = analyze_risks(analysis.model_copy(update={"criticality": "HIGH"}))

    assert safety["safety_status"] == "RESTRICTED"
    assert safety["automation_allowed"] is False
    assert safety["human_approval_required"] is True
    assert risk["human_oversight_required"] is True
    assert "Mandatory qualified human oversight" in risk["safety_requirements"]


def test_legacy_safety_guard_detects_clinical_recommendations_and_adjustments() -> None:
    for task in (
        "Provide a diagnosis for each patient.",
        "Recommend a prescription for the patient.",
        "Adjust the medication dose based on the test result.",
        "Select the treatment plan for the patient.",
    ):
        safety = apply_safety_guard(task, _low_task_analysis())
        assert safety["safety_status"] == "RESTRICTED"
        assert safety["human_approval_required"] is True
