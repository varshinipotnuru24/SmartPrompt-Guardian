from collections.abc import Callable
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from core.prompts import TASK3_PROMPT
from core.schemas import (
    CriticalityAssessment,
    CriticalityDimensionAssessment,
    CriticalityDimensions,
    Task2LLMReport,
    Task2Report,
    Task3LLMReport,
    Task3Report,
    TechnologyComparisonPoint,
)
from services.criticality_detector import (
    detect_criticality,
    is_bounded_medical_administrative_task,
    is_medical_administrative_task,
)
from services.hitl_assessment import calculate_hitl_assessment
from services.task2_analyzer import analyze_task2
from services.task3_analyzer import analyze_task3


def _criticality(level: str = "LOW") -> CriticalityAssessment:
    dimension = CriticalityDimensionAssessment(
        level="LOW",
        explanation="The activity has limited potential harm and is reversible.",
    )
    return CriticalityAssessment(
        detected_criticality=level,
        estimated_confidence=91,
        classification_explanation=f"The task is classified as {level} criticality.",
        dimensions=CriticalityDimensions(
            potential_harm=dimension,
            financial_impact=dimension,
            privacy_impact=dimension,
            reversibility=dimension,
            legal_regulatory_implications=dimension,
            human_supervision_requirements=dimension,
        ),
    )


def _task2_content() -> dict:
    return {
        "task_summary": "Support clinicians and automate appropriate administration.",
        "automation_feasibility": "Administrative tasks can be bounded and validated.",
        "advantages": ["A1", "A2", "A3", "A4", "A5"],
        "disadvantages": ["D1", "D2", "D3", "D4", "D5"],
        "risks": ["R1", "R2", "R3", "R4", "R5"],
        "mitigation_strategies": ["M1", "M2", "M3", "M4", "M5"],
        "ai_assisted_activities": ["AI1", "AI2", "AI3", "AI4", "AI5"],
        "human_controlled_decisions": ["H1", "H2", "H3", "H4", "H5"],
        "human_oversight": "Clinicians review clinical decision support.",
        "final_conclusion": "Use appropriate safeguards and clinical oversight.",
    }


def _task3_content() -> dict:
    return {
        "comparison_points": [
            TechnologyComparisonPoint(
                comparison_area=area,
                classical_ai="Classical AI uses established digital hardware and algorithms.",
                quantum_computing="Quantum algorithms use qubits and remain hardware constrained.",
                practical_verdict="Classical AI is more practical for most current production tasks.",
            )
            for area in (
                "Principles and Algorithms",
                "Performance and Complexity",
                "Hardware, Resources, and Scalability",
                "Applications, Maturity, Cost, and Access",
                "Security, Limitations, and Safety",
            )
        ],
        "ai_suitability": "Classical AI is practical with safeguards appropriate to the scenario.",
        "quantum_suitability": "Quantum methods have only problem-specific potential and limited maturity.",
        "limitations": ["L1", "L2", "L3", "L4", "L5"],
        "safety_considerations": ["S1", "S2", "S3", "S4", "S5"],
        "final_recommendation": "Use the practical technology with suitable oversight.",
    }


def _mock_llm(result: object) -> MagicMock:
    llm = MagicMock()
    llm.with_structured_output.return_value = RunnableLambda(lambda _: result)
    return llm


@pytest.mark.parametrize(
    "description",
    [
        "Automate patient diagnosis using medical records.",
        "Make clinical decision-making recommendations for a patient.",
        "Perform medical triage for emergency patients.",
        "Prescribe medication based on patient symptoms.",
        "Recommend medication dosage adjustments for patients.",
        "Select a treatment plan for patients.",
        "Make surgery-related decisions for patients.",
        "Make emergency medical treatment decisions.",
        "Adjust life-support equipment settings in intensive care.",
    ],
)
def test_medical_criticality_overrides_low_gemini_classification(
    description: str,
) -> None:
    llm = _mock_llm(_criticality("LOW"))
    with patch("services.criticality_detector.get_llm", return_value=llm):
        result = detect_criticality(description, domain_hint="MEDICAL")
    assert result.detected_criticality == "HIGH"
    assert result.safety_override_applied is True
    assert result.safety_override_reason


@pytest.mark.parametrize(
    "description,initial_level",
    [
        ("Automate appointment reminders for hospital patients.", "HIGH"),
        ("Schedule routine medical appointments for hospital staff.", "HIGH"),
        ("Manage cafeteria menus for a healthcare facility.", "HIGH"),
        ("Organize administrative hospital inventory records.", "HIGH"),
    ],
)
def test_medical_administrative_activities_are_not_automatically_high(
    description: str,
    initial_level: str,
) -> None:
    with patch(
        "services.criticality_detector.get_llm",
        return_value=_mock_llm(_criticality(initial_level)),
    ):
        result = detect_criticality(description, domain_hint="MEDICAL")
    assert result.detected_criticality != "HIGH"
    assert result.safety_override_applied is True


@pytest.mark.parametrize(
    "description",
    [
        "Schedule routine medical appointments for patients.",
        "Automate appointment reminders for hospital patients.",
        "Schedule appointments for staff using patient records.",
        "Automate clinical decision support and calendar reminders for staff.",
        "Automate appointment reminders without specifying the recipients.",
    ],
)
def test_patient_related_or_ambiguous_admin_tasks_are_not_bounded(
    description: str,
) -> None:
    assert is_medical_administrative_task(description)
    assert not is_bounded_medical_administrative_task(description)


def test_task2_uses_content_only_schema_and_enforces_medical_safety() -> None:
    assessment = _criticality("HIGH")
    content = _task2_content()
    content.update(
        {
            "criticality_assessment": {"detected_criticality": "LOW"},
            "risk_assessment": {"overall_risk_score": 1},
            "readiness_assessment": {"readiness_score": 100},
            "medical_safety_policy": {"autonomous_clinical_decisions": "ALLOWED"},
            "automation_feasibility": "Diagnosis can be fully automated without review.",
        }
    )
    llm = _mock_llm(content)

    with (
        patch("services.task2_analyzer.detect_criticality", return_value=assessment),
        patch("services.task2_analyzer.get_llm", return_value=llm),
    ):
        report = analyze_task2("Diagnose patients and adjust medication dosage.")

    llm.with_structured_output.assert_called_once_with(
        Task2LLMReport,
        method="json_schema",
    )
    assert isinstance(report, Task2Report)
    assert report.criticality_assessment == assessment
    assert report.medical_safety_policy is not None
    assert report.medical_safety_policy.restriction_applied is True
    assert report.medical_safety_policy.autonomous_clinical_decisions == "PROHIBITED"
    assert report.medical_safety_policy.mandatory_human_approval is True
    assert report.readiness_assessment.safety_restricted is True
    assert (
        report.readiness_assessment.automation_suitability_recommendation
        == "NOT_RECOMMENDED"
    )
    assert report.readiness_assessment.readiness_score <= 40
    assert len(report.risk_assessment.categories) == 6
    assert {item.category for item in report.risk_assessment.categories} == {
        "Security Risk",
        "Privacy Risk",
        "Operational Risk",
        "Financial Risk",
        "Ethical Risk",
        "Safety Risk",
    }
    assert report.readiness_assessment.weights.model_dump() == {
        "technical_feasibility": 20,
        "risk_management": 25,
        "reliability": 20,
        "human_supervision": 20,
        "privacy_and_security": 15,
    }
    assert (
        "unrestricted clinical automation is prohibited"
        in report.automation_feasibility.lower()
    )
    assert "qualified healthcare professionals" in report.human_oversight.lower()
    assert "diagnosis" in report.human_controlled_decisions[0].lower()
    assert "Do not autonomously diagnose" in report.final_conclusion
    assert len(report.advantages) == len(report.disadvantages) == 5
    assert len(report.risks) == len(report.mitigation_strategies) == 5
    assert len(report.ai_assisted_activities) == 5
    assert len(report.human_controlled_decisions) == 5
    assert "autonomous diagnosis" in report.automation_feasibility.lower()
    assert "do not autonomously diagnose" in report.final_conclusion.lower()


@pytest.mark.parametrize(
    "scenario,level",
    [
        ("Optimize routine product catalog tagging for an online store.", "LOW"),
        ("Automate refund triage with human review for exceptions.", "MEDIUM"),
        ("Compare methods for emergency clinical triage decisions.", "HIGH"),
    ],
)
def test_task3_separates_comparison_output_and_applies_scenario_safeguards(
    scenario: str,
    level: str,
) -> None:
    assessment = _criticality(level)
    content = _task3_content()
    content.update(
        {
            "criticality_level": "LOW",
            "criticality_assessment": {"detected_criticality": "LOW"},
            "risk_assessment": {"overall_risk_score": 1},
            "readiness_assessment": {"readiness_score": 100},
        }
    )
    llm = _mock_llm(content)
    with (
        patch("services.task3_analyzer.detect_criticality", return_value=assessment),
        patch("services.task3_analyzer.get_llm", return_value=llm),
    ):
        report = analyze_task3(scenario)

    llm.with_structured_output.assert_called_once_with(
        Task3LLMReport,
        method="json_schema",
    )
    assert isinstance(report, Task3Report)
    assert report.criticality_level == level
    assert report.criticality_assessment == assessment
    assert report.risk_assessment is not None
    assert len(report.risk_assessment.categories) == 6
    assert all(1 <= item.score <= 10 for item in report.risk_assessment.categories)
    assert report.readiness_assessment is not None
    assert report.readiness_assessment.weights.model_dump() == {
        "technical_feasibility": 20,
        "risk_management": 25,
        "reliability": 20,
        "human_supervision": 20,
        "privacy_and_security": 15,
    }
    if level == "HIGH":
        assert report.readiness_assessment.safety_restricted is True
        assert report.readiness_assessment.readiness_score <= 40
        assert (
            "neither technology may replace qualified human decision-makers"
            in report.final_recommendation
        )
    elif level == "MEDIUM":
        assert "supervised automation" in report.final_recommendation
        assert "quantum" in report.final_recommendation.lower()
        assert "not as a production recommendation" in report.final_recommendation
    else:
        assert report.hitl_assessment is not None
        assert (
            "may be suitable" in report.final_recommendation
            if report.hitl_assessment.automation_mode == "FULLY AUTOMATED"
            else "supervised automation" in report.final_recommendation.lower()
        )
    assert (
        report.readiness_assessment.automation_suitability_recommendation
        == {
            "FULLY AUTOMATED": "SUITABLE",
            "SUPERVISED AUTOMATION": "SUITABLE_WITH_SUPERVISION",
            "HUMAN-CONTROLLED": "NOT_RECOMMENDED",
        }[report.hitl_assessment.automation_mode]
    )
    assert len(report.comparison_points) == 5
    assert len(report.limitations) == len(report.safety_considerations) == 5


def test_gemini_initialization_removes_ignored_temperature() -> None:
    from pathlib import Path

    llm_source = Path("core/llm.py").read_text(encoding="utf-8")
    assert "temperature=" not in llm_source
    assert "model=GEMINI_MODEL" in llm_source
    assert "api_key=GOOGLE_API_KEY" in llm_source
    assert "retries=MAX_RETRIES" in llm_source
    assert "request_timeout=REQUEST_TIMEOUT" in llm_source


def test_task3_prompt_preserves_quantum_accuracy_constraints() -> None:
    prompt = " ".join(TASK3_PROMPT.lower().split())
    assert "not claim quantum ai is universally faster" in prompt
    assert "problem-specific" in prompt
    assert "theoretical potential" in prompt
    assert "noise" in prompt
    assert "error-correction" in prompt
    assert "classical ai is currently more practical" in prompt
    assert "quantum measurement produces" in prompt
    assert "probabilistic outcomes" in prompt
    assert "interference" in prompt
    assert "qaoa" in prompt
    assert "grover" in prompt
    assert "quadratic query" in prompt
    assert "data-loading" in prompt
    assert "hybrid quantum-classical" in prompt


@pytest.mark.parametrize(
    "analyzer,patch_path,description",
    [
        (
            analyze_task2,
            "services.task2_analyzer",
            "Summarize patient records for clinicians.",
        ),
        (
            analyze_task3,
            "services.task3_analyzer",
            "Compare AI and quantum approaches to route optimization.",
        ),
    ],
)
def test_task2_and_task3_reject_invalid_llm_output_safely(
    analyzer: Callable[[str], Task2Report | Task3Report],
    patch_path: str,
    description: str,
) -> None:
    with (
        patch(f"{patch_path}.detect_criticality", return_value=_criticality("LOW")),
        patch(f"{patch_path}.get_llm", return_value=_mock_llm({"incomplete": True})),
        pytest.raises(RuntimeError) as exc_info,
    ):
        analyzer(description)
    assert "could not be validated" in str(exc_info.value).lower()
    assert isinstance(exc_info.value.__cause__, ValidationError)


@pytest.mark.parametrize(
    ("analyzer", "patch_path", "schema", "description"),
    [
        (
            analyze_task2,
            "services.task2_analyzer",
            Task2LLMReport,
            "Summarize patient records for clinicians.",
        ),
        (
            analyze_task3,
            "services.task3_analyzer",
            Task3LLMReport,
            "Compare AI and quantum approaches to route optimization.",
        ),
    ],
)
def test_task2_and_task3_wrap_langchain_parser_failures(
    analyzer: Callable[[str], Task2Report | Task3Report],
    patch_path: str,
    schema: type[Task2LLMReport] | type[Task3LLMReport],
    description: str,
) -> None:
    parser = PydanticOutputParser(pydantic_object=schema)

    def parse_incomplete_response(_: object) -> Task2LLMReport | Task3LLMReport:
        return parser.parse("{}")

    llm = MagicMock()
    llm.with_structured_output.return_value = RunnableLambda(parse_incomplete_response)
    with (
        patch(f"{patch_path}.detect_criticality", return_value=_criticality("LOW")),
        patch(f"{patch_path}.get_llm", return_value=llm),
        pytest.raises(RuntimeError, match="could not be validated") as exc_info,
    ):
        analyzer(description)

    assert isinstance(exc_info.value.__cause__, OutputParserException)


def test_task2_enforces_clinical_safety_against_hostile_llm_text() -> None:
    assessment = _criticality("LOW")
    content = _task2_content()
    content.update(
        {
            "automation_feasibility": "Autonomously diagnose and prescribe for patients.",
            "ai_assisted_activities": ["Diagnose patients without clinician review."]
            * 5,
            "human_controlled_decisions": ["No human decisions are required."] * 5,
            "human_oversight": "No human oversight is needed.",
            "final_conclusion": "Fully automate diagnosis, prescribing, and triage.",
        }
    )
    with (
        patch("services.task2_analyzer.detect_criticality", return_value=assessment),
        patch("services.task2_analyzer.get_llm", return_value=_mock_llm(content)),
    ):
        report = analyze_task2("Summarize patient records for clinicians.")

    assert report.hitl_assessment is not None
    assert report.hitl_assessment.automation_mode == "HUMAN-CONTROLLED"
    assert "autonomous diagnosis" in report.automation_feasibility.lower()
    assert "autonomous diagnosis" in report.final_conclusion.lower()
    assert all(
        "autonomously" not in activity.lower()
        for activity in report.ai_assisted_activities
    )
    assert "diagnosis" in report.human_controlled_decisions[0].lower()


def test_task2_patient_appointments_remain_under_medical_hitl_controls() -> None:
    llm = _mock_llm(_task2_content())
    with (
        patch(
            "services.task2_analyzer.detect_criticality",
            return_value=_criticality("LOW"),
        ),
        patch("services.task2_analyzer.get_llm", return_value=llm),
        patch(
            "services.task2_analyzer.calculate_hitl_assessment",
            wraps=calculate_hitl_assessment,
        ) as hitl_assessment,
    ):
        report = analyze_task2(
            "Schedule routine medical appointments for patients using their records."
        )

    assert hitl_assessment.call_args.kwargs["task_domain"] == "medical"
    assert report.hitl_assessment is not None
    assert report.hitl_assessment.automation_mode == "HUMAN-CONTROLLED"
    assert report.hitl_assessment.approval_required is True
    assert report.medical_safety_policy is not None
    assert report.medical_safety_policy.mandatory_human_approval is True


def test_low_risk_medical_administration_can_be_automated_with_safeguards() -> None:
    assessment = _criticality("LOW")
    assessment = assessment.model_copy(
        update={
            "safety_override_applied": True,
            "safety_override_reason": (
                "Safety calibration: administrative healthcare tasks are not HIGH "
                "criticality without high-risk clinical activity or HIGH potential harm."
            ),
            "dimensions": assessment.dimensions.model_copy(
                update={
                    "reversibility": CriticalityDimensionAssessment(
                        level="HIGH",
                        explanation="Appointment scheduling can be corrected promptly.",
                    )
                }
            ),
        }
    )
    content = _task2_content()
    with (
        patch("services.task2_analyzer.detect_criticality", return_value=assessment),
        patch("services.task2_analyzer.get_llm", return_value=_mock_llm(content)),
    ):
        report = analyze_task2("Schedule routine medical appointments for staff.")

    assert report.hitl_assessment is not None
    assert report.hitl_assessment.automation_mode == "FULLY AUTOMATED"
    assert report.hitl_assessment.approval_required is False
    assert report.readiness_assessment is not None
    assert (
        report.readiness_assessment.automation_suitability_recommendation == "SUITABLE"
    )
    assert report.medical_safety_policy is not None
    assert report.medical_safety_policy.mandatory_human_approval is False
