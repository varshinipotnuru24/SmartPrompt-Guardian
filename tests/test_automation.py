from core.schemas import TaskAnalysis
from services.automation_engine import determine_automation_mode


def _analysis(level: str, feasibility: str) -> TaskAnalysis:
    return TaskAnalysis(
        criticality=level,
        automation_feasibility=feasibility,
        human_oversight_required=level != "LOW",
        risks=["A task-specific failure could affect the workflow."],
        mitigation_strategies=["Review exceptions and retain a manual fallback."],
        oversight_reason="Human review is scaled to task criticality.",
    )


def test_legacy_automation_modes_preserve_criticality_and_restrictions():
    assert determine_automation_mode(_analysis("LOW", "SUITABLE"))["automation_mode"] == "FULL_AUTOMATION"
    assert determine_automation_mode(
        _analysis("MEDIUM", "SUITABLE_WITH_SUPERVISION")
    )["automation_mode"] == "SUPERVISED_AUTOMATION"
    high = determine_automation_mode(_analysis("HIGH", "SUITABLE"))
    assert high["automation_mode"] == "HUMAN_CONTROLLED"
    restricted = determine_automation_mode(_analysis("LOW", "NOT_RECOMMENDED"))
    assert restricted["automation_mode"] == "MANUAL_OR_RESTRICTED"