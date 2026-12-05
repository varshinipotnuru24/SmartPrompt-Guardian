from unittest.mock import patch

from core.schemas import TaskAnalysis
from services.automation_engine import determine_automation_mode
from services.guardian import run_guardian
from services.mitigation_engine import generate_mitigation_plan


def _analysis(level: str, feasibility: str) -> TaskAnalysis:
    return TaskAnalysis(
        criticality=level,
        automation_feasibility=feasibility,
        human_oversight_required=level != "LOW",
        risks=["A task-specific failure could affect the workflow."],
        mitigation_strategies=["Review exceptions and retain a manual fallback."],
        oversight_reason="Human review is scaled to task criticality.",
    )


def test_legacy_automation_modes_preserve_criticality_and_restrictions() -> None:
    assert (
        determine_automation_mode(_analysis("LOW", "SUITABLE"))["automation_mode"]
        == "FULL_AUTOMATION"
    )
    assert (
        determine_automation_mode(_analysis("MEDIUM", "SUITABLE_WITH_SUPERVISION"))[
            "automation_mode"
        ]
        == "SUPERVISED_AUTOMATION"
    )
    high = determine_automation_mode(_analysis("HIGH", "SUITABLE"))
    assert high["automation_mode"] == "HUMAN_CONTROLLED"
    restricted = determine_automation_mode(_analysis("LOW", "NOT_RECOMMENDED"))
    assert restricted["automation_mode"] == "MANUAL_OR_RESTRICTED"


def test_legacy_guardian_workflow_coordinates_components_without_live_model() -> None:
    analysis = _analysis("LOW", "SUITABLE")
    with patch("services.guardian.classify_task", return_value=analysis):
        result = run_guardian("Classify routine product catalog entries.")

    assert result["success"] is True
    assert result["task_description"] == "Classify routine product catalog entries."
    task_analysis = result["task_analysis"]
    safety_assessment = result["safety_assessment"]
    automation_assessment = result["automation_assessment"]
    mitigation_plan = result["mitigation_plan"]
    assert isinstance(task_analysis, dict)
    assert isinstance(safety_assessment, dict)
    assert isinstance(automation_assessment, dict)
    assert isinstance(mitigation_plan, dict)
    assert task_analysis["criticality"] == "LOW"
    assert safety_assessment["safety_status"] == "PASSED"
    assert automation_assessment["automation_mode"] == "FULL_AUTOMATION"
    assert mitigation_plan["human_approval_required"] is False


def test_legacy_guardian_workflow_sanitizes_component_errors() -> None:
    with patch(
        "services.guardian.classify_task",
        side_effect=RuntimeError("provider API key=private-test-value"),
    ):
        result = run_guardian("Classify routine product catalog entries.")

    assert result["success"] is False
    assert "private-test-value" not in result["message"]


def test_legacy_guardian_workflow_escalates_high_risk_input() -> None:
    with patch(
        "services.guardian.classify_task",
        return_value=_analysis("LOW", "SUITABLE"),
    ):
        result = run_guardian("Diagnose patients and recommend treatment.")

    task_analysis = result["task_analysis"]
    safety_assessment = result["safety_assessment"]
    automation_assessment = result["automation_assessment"]
    mitigation_plan = result["mitigation_plan"]
    assert isinstance(task_analysis, dict)
    assert isinstance(safety_assessment, dict)
    assert isinstance(automation_assessment, dict)
    assert isinstance(mitigation_plan, dict)
    assert task_analysis["criticality"] == "HIGH"
    assert safety_assessment["safety_status"] == "RESTRICTED"
    assert automation_assessment["automation_mode"] == "HUMAN_CONTROLLED"
    assert mitigation_plan["human_approval_required"] is True


def test_legacy_mitigation_plans_match_each_criticality() -> None:
    low = generate_mitigation_plan(_analysis("LOW", "SUITABLE"))
    medium = generate_mitigation_plan(_analysis("MEDIUM", "SUITABLE_WITH_SUPERVISION"))
    high = generate_mitigation_plan(_analysis("HIGH", "SUITABLE"))
    low_controls = low["additional_safety_controls"]
    high_controls = high["additional_safety_controls"]

    assert isinstance(low_controls, list)
    assert isinstance(high_controls, list)
    assert any("periodic quality" in item.lower() for item in low_controls)
    assert medium["human_approval_required"] is True
    assert any("qualified human" in item.lower() for item in high_controls)
