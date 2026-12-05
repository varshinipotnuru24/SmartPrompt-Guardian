import json
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from core.schemas import (
    CriticalityAssessment,
    CriticalityDimensionAssessment,
    CriticalityDimensions,
    Task1LLMReport,
    Task2LLMReport,
    Task3LLMReport,
    TechnologyComparisonPoint,
)
from services.criticality_detector import (
    CONFIDENCE_DISCLAIMER,
    apply_conservative_criticality_checks,
    detect_criticality,
)
from services.task1_analyzer import analyze_task1
from services.task2_analyzer import analyze_task2
from services.task3_analyzer import analyze_task3


def _build_dimensions(
    level: str = "MEDIUM",
    harm_level: str | None = None,
) -> CriticalityDimensions:

    return CriticalityDimensions(
        potential_harm=CriticalityDimensionAssessment(
            level=harm_level or level,
            explanation="Assesses potential harm to people, health, or property.",
        ),
        financial_impact=CriticalityDimensionAssessment(
            level=level,
            explanation="Assesses financial exposure and economic consequences.",
        ),
        privacy_impact=CriticalityDimensionAssessment(
            level=level,
            explanation="Assesses sensitivity and protection of personal data.",
        ),
        reversibility=CriticalityDimensionAssessment(
            level=level,
            explanation="Assesses how easily automated mistakes can be reversed.",
        ),
        legal_regulatory_implications=CriticalityDimensionAssessment(
            level=level,
            explanation="Assesses legal, compliance, and regulatory obligations.",
        ),
        human_supervision_requirements=CriticalityDimensionAssessment(
            level=level,
            explanation="Assesses required human oversight and approval gates.",
        ),
    )


def _build_assessment(
    level: str = "MEDIUM",
    confidence: float = 85.0,
    harm_level: str | None = None,
) -> CriticalityAssessment:

    return CriticalityAssessment(
        detected_criticality=level,
        estimated_confidence=confidence,
        classification_explanation=(
            f"Task classified as {level} after evaluating all six "
            "criticality dimensions."
        ),
        dimensions=_build_dimensions(
            level=level,
            harm_level=harm_level,
        ),
    )


def _mock_llm_returning(structured_result: object) -> MagicMock:
    mock_llm = MagicMock()

    mock_llm.with_structured_output.return_value = RunnableLambda(
        lambda _: structured_result
    )

    return mock_llm


def test_confidence_score_boundaries_and_validation() -> None:

    assert _build_assessment(confidence=0).estimated_confidence == 0.0
    assert _build_assessment(confidence=100).estimated_confidence == 100.0
    assert _build_assessment(confidence=73.46).estimated_confidence == 73.5

    for invalid_score in (
        -0.1,
        -5,
        100.1,
        150,
        float("nan"),
        float("inf"),
    ):
        with pytest.raises(ValidationError):
            _build_assessment(confidence=invalid_score)


def test_missing_explanation_or_dimension_fails_validation() -> None:

    for bad_explanation in ("", "   ", "too short"):
        with pytest.raises(ValidationError):
            CriticalityAssessment(
                detected_criticality="LOW",
                estimated_confidence=80,
                classification_explanation=bad_explanation,
                dimensions=_build_dimensions("LOW"),
            )

    with pytest.raises(ValidationError):
        CriticalityDimensionAssessment(
            level="MEDIUM",
            explanation="   ",
        )

    dims_dict = _build_dimensions("MEDIUM").model_dump()
    dims_dict.pop("reversibility")

    with pytest.raises(ValidationError):
        CriticalityDimensions(**dims_dict)


# ---------------------------------------------------------
# MEDICAL CLASSIFICATION TESTS
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "description,initial_level,expected_level",
    [
        (
            "Automate medical assistant calendar reminders for staff.",
            "LOW",
            "LOW",
        ),
        (
            "Automate hospital cafeteria menu tagging and categorization.",
            "LOW",
            "LOW",
        ),
        (
            "Automate hospital inventory management for medical supplies.",
            "LOW",
            "MEDIUM",
        ),
        (
            "Automate patient diagnosis based on symptoms and medical records.",
            "LOW",
            "HIGH",
        ),
        (
            "Adjust insulin pump dosage for a patient automatically.",
            "LOW",
            "HIGH",
        ),
        (
            "Alter ICU ventilator settings for critically ill patients.",
            "MEDIUM",
            "HIGH",
        ),
        (
            "Select chemotherapy regimens for cancer patients.",
            "MEDIUM",
            "HIGH",
        ),
    ],
)
def test_medical_classification_examples(
    description: str,
    initial_level: str,
    expected_level: str,
) -> None:

    assessment = _build_assessment(
        level=initial_level,
        confidence=90,
    )

    result = apply_conservative_criticality_checks(
        description,
        assessment,
        domain_hint="MEDICAL",
    )

    assert result.detected_criticality == expected_level

    if expected_level != initial_level:
        assert result.safety_override_applied is True
        assert result.safety_override_reason is not None


def test_medical_administrative_tasks_are_not_unnecessarily_upgraded() -> None:

    administrative_tasks = [
        "Automate medical assistant calendar reminders for staff.",
        "Automate hospital cafeteria menu tagging and categorization.",
        "Schedule routine medical appointments for hospital staff.",
    ]

    for task in administrative_tasks:
        assessment = _build_assessment(
            level="LOW",
            confidence=90,
        )

        result = apply_conservative_criticality_checks(
            task,
            assessment,
            domain_hint="MEDICAL",
        )

        assert result.detected_criticality == "LOW"
        assert result.safety_override_applied is False


def test_medical_domain_hint_alone_does_not_force_high() -> None:

    assessment = _build_assessment(
        level="LOW",
        confidence=90,
    )

    result = apply_conservative_criticality_checks(
        "Assist hospital staff with patient symptom intake summarization.",
        assessment,
        domain_hint="MEDICAL",
    )

    assert result.detected_criticality == "LOW"
    assert result.safety_override_applied is False


# ---------------------------------------------------------
# POTENTIAL HARM DIMENSION TESTS
# ---------------------------------------------------------


@pytest.mark.parametrize("initial_level", ["LOW", "MEDIUM"])
def test_high_potential_harm_always_produces_high(initial_level: str) -> None:

    assessment = _build_assessment(
        level=initial_level,
        harm_level="HIGH",
    )

    result = apply_conservative_criticality_checks(
        "Control warehouse robotic crane movement automatically.",
        assessment,
    )

    assert result.detected_criticality == "HIGH"
    assert result.safety_override_applied is True
    assert result.safety_override_reason is not None
    assert "HIGH potential harm" in result.safety_override_reason


def test_other_high_dimension_prevents_low_classification() -> None:

    assessment = _build_assessment(
        level="LOW",
    )

    assessment = assessment.model_copy(
        update={
            "dimensions": assessment.dimensions.model_copy(
                update={
                    "privacy_impact": CriticalityDimensionAssessment(
                        level="HIGH",
                        explanation="Sensitive personal information exposure risk.",
                    )
                }
            )
        }
    )

    result = apply_conservative_criticality_checks(
        "Organize internal business workflow records automatically.",
        assessment,
    )

    assert result.detected_criticality == "MEDIUM"
    assert result.safety_override_applied is True


def test_non_medical_low_task_remains_low() -> None:

    assessment = _build_assessment(
        level="LOW",
    )

    result = apply_conservative_criticality_checks(
        "Sort internal marketing blog tags into predefined folders.",
        assessment,
        domain_hint="Internal workflow",
    )

    assert result.detected_criticality == "LOW"
    assert result.safety_override_applied is False


# ---------------------------------------------------------
# CRITICALITY DETECTOR INTEGRATION
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "level",
    ["LOW", "MEDIUM", "HIGH"],
)
def test_detect_criticality_all_levels_with_mocked_llm(level: str) -> None:

    expected = _build_assessment(
        level=level,
        confidence=82.0,
    )

    mock_llm = _mock_llm_returning(expected)

    with patch(
        "services.criticality_detector.get_llm",
        return_value=mock_llm,
    ):
        result = detect_criticality(
            "Evaluate automated workflow operations for internal business processing."
        )

    assert result.detected_criticality == level
    assert result.estimated_confidence == 82.0
    assert result.confidence_disclaimer == CONFIDENCE_DISCLAIMER
    assert result.dimensions.potential_harm is not None
    assert result.dimensions.human_supervision_requirements is not None
    mock_llm.with_structured_output.assert_called_once_with(
        CriticalityAssessment,
        method="json_schema",
    )


# ---------------------------------------------------------
# ANALYZER INTEGRATION TESTS
# ---------------------------------------------------------


def test_task1_task2_task3_analyzers_integrate_criticality_detection() -> None:

    t1_assessment = _build_assessment("MEDIUM", 87.0)

    t1_raw = Task1LLMReport(
        task_summary="E-commerce support and refund automation.",
        automation_feasibility="Feasible with monetary approval thresholds.",
        automation_decision="SUITABLE_WITH_SUPERVISION",
        advantages=["A1", "A2", "A3", "A4", "A5"],
        disadvantages=["D1", "D2", "D3", "D4", "D5"],
        risks=["R1", "R2", "R3", "R4", "R5"],
        mitigation_strategies=["M1", "M2", "M3", "M4", "M5"],
        human_oversight="Approve high-value refunds.",
        implementation_recommendations=["I1", "I2", "I3", "I4", "I5"],
        final_conclusion="Use supervised automation.",
    )

    t2_assessment = _build_assessment("LOW", 91.0)

    t2_raw = Task2LLMReport(
        task_summary="Medical diagnosis support.",
        automation_feasibility="Advisory support only.",
        advantages=["A1", "A2", "A3", "A4", "A5"],
        disadvantages=["D1", "D2", "D3", "D4", "D5"],
        risks=["R1", "R2", "R3", "R4", "R5"],
        mitigation_strategies=["M1", "M2", "M3", "M4", "M5"],
        ai_assisted_activities=["AI1", "AI2", "AI3", "AI4", "AI5"],
        human_controlled_decisions=["H1", "H2", "H3", "H4", "H5"],
        human_oversight="Clinician oversight required.",
        final_conclusion="Never autonomously diagnose or prescribe.",
    )

    t3_assessment = _build_assessment("HIGH", 89.0)

    t3_raw = Task3LLMReport(
        comparison_points=[
            TechnologyComparisonPoint(
                comparison_area=f"Area {i}",
                classical_ai="Mature classical capability.",
                quantum_computing="Experimental NISQ hardware.",
                practical_verdict="Classical AI today.",
            )
            for i in range(1, 6)
        ],
        ai_suitability="Advisory support only.",
        quantum_suitability="Experimental only.",
        limitations=["L1", "L2", "L3", "L4", "L5"],
        safety_considerations=["S1", "S2", "S3", "S4", "S5"],
        final_recommendation="Humans retain final control.",
    )

    with (
        patch(
            "services.criticality_detector.get_llm",
            return_value=_mock_llm_returning(t1_assessment),
        ),
        patch(
            "services.task1_analyzer.get_llm",
            return_value=_mock_llm_returning(t1_raw),
        ),
    ):
        r1 = analyze_task1(
            "Automate online store customer support and standard refund requests."
        )

        assert r1.criticality_assessment is not None
        assert r1.criticality_assessment.detected_criticality == "MEDIUM"
        assert len(r1.disadvantages) == 5

    with (
        patch(
            "services.criticality_detector.get_llm",
            return_value=_mock_llm_returning(t2_assessment),
        ),
        patch(
            "services.task2_analyzer.get_llm",
            return_value=_mock_llm_returning(t2_raw),
        ),
    ):
        r2 = analyze_task2(
            "Diagnose patient infections and recommend treatment decisions."
        )

        assert r2.criticality_assessment is not None
        assert r2.criticality_assessment.detected_criticality == "HIGH"
        assert r2.criticality_assessment.safety_override_applied is True

    with (
        patch(
            "services.criticality_detector.get_llm",
            return_value=_mock_llm_returning(t3_assessment),
        ),
        patch(
            "services.task3_analyzer.get_llm",
            return_value=_mock_llm_returning(t3_raw),
        ),
    ):
        r3 = analyze_task3(
            "Compare classical AI and quantum computing for hospital emergency triage."
        )

        assert r3.criticality_level == "HIGH"
        assert r3.criticality_assessment is not None
        assert r3.criticality_assessment.detected_criticality == "HIGH"

        r3_legacy = analyze_task3("MEDIUM")

        assert r3_legacy.criticality_level == "HIGH"
        assert r3_legacy.criticality_assessment is not None

    with pytest.raises(ValueError):
        analyze_task3("too short")


def test_task3_legacy_criticality_tokens_remain_supported() -> None:
    assessment = _build_assessment("MEDIUM", 88.0)
    raw_report = Task3LLMReport(
        comparison_points=[
            TechnologyComparisonPoint(
                comparison_area=f"Area {i}",
                classical_ai="Mature classical capability.",
                quantum_computing="Experimental quantum capability.",
                practical_verdict="Use classical AI where it is sufficient.",
            )
            for i in range(1, 6)
        ],
        ai_suitability="Suitable under supervision.",
        quantum_suitability="Currently limited by hardware constraints.",
        limitations=["L1", "L2", "L3", "L4", "L5"],
        safety_considerations=["S1", "S2", "S3", "S4", "S5"],
        final_recommendation="Keep human oversight.",
    )

    with (
        patch(
            "services.task3_analyzer.detect_criticality",
            return_value=assessment,
        ),
        patch(
            "services.task3_analyzer.get_llm",
            return_value=_mock_llm_returning(raw_report),
        ),
    ):
        for legacy_level in ("LOW", "MEDIUM", "HIGH"):
            report = analyze_task3(legacy_level)
            assert report.criticality_assessment is not None
            assert (
                report.criticality_level
                == report.criticality_assessment.detected_criticality
            )


def test_task1_detection_failure_raises_runtime_error_without_report_generation() -> (
    None
):
    with (
        patch(
            "services.task1_analyzer.detect_criticality",
            side_effect=RuntimeError("api key=SECRET"),
        ),
        patch("services.task1_analyzer.get_llm") as llm,
        pytest.raises(RuntimeError) as exc_info,
    ):
        analyze_task1("Automate routine e-commerce inventory categorization.")

    assert str(exc_info.value) == (
        "Criticality detection could not be completed. Please try again."
    )
    assert llm.call_count == 0
    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_task2_detection_failure_raises_runtime_error_without_report_generation() -> (
    None
):
    with (
        patch(
            "services.task2_analyzer.detect_criticality",
            side_effect=RuntimeError("credential=SECRET"),
        ),
        patch("services.task2_analyzer.get_llm") as llm,
        pytest.raises(RuntimeError) as exc_info,
    ):
        analyze_task2("Provide medical appointment calendar reminders.")

    assert str(exc_info.value) == (
        "Criticality detection could not be completed. Please try again."
    )
    assert llm.call_count == 0
    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_task3_detection_failure_raises_runtime_error_without_report_generation() -> (
    None
):
    with (
        patch(
            "services.task3_analyzer.detect_criticality",
            side_effect=RuntimeError("token=SECRET"),
        ),
        patch("services.task3_analyzer.get_llm") as llm,
        pytest.raises(RuntimeError) as exc_info,
    ):
        analyze_task3("Compare AI and quantum computing for routing.")

    assert str(exc_info.value) == (
        "Criticality detection could not be completed. Please try again."
    )
    assert llm.call_count == 0
    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_criticality_detector_wraps_provider_failures_without_raw_details() -> None:
    def fail_invocation(_: object) -> object:
        raise RuntimeError("provider response contains credential=private-test-value")

    llm = MagicMock()
    llm.with_structured_output.return_value = RunnableLambda(fail_invocation)
    with (
        patch("services.criticality_detector.get_llm", return_value=llm),
        pytest.raises(RuntimeError, match="Criticality detection") as exc_info,
    ):
        detect_criticality("Automate routine product catalog categorization.")

    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert "private-test-value" not in str(exc_info.value)


def test_criticality_output_parser_failure_is_reported_as_invalid_response() -> None:
    parser = PydanticOutputParser(pydantic_object=CriticalityAssessment)
    invalid_response = _build_assessment().model_dump()
    invalid_response["detected_criticality"] = "INVALID"
    serialized_response = json.dumps(invalid_response)

    def parse_invalid_response(_: object) -> CriticalityAssessment:
        return parser.parse(serialized_response)

    llm = MagicMock()
    llm.with_structured_output.return_value = RunnableLambda(parse_invalid_response)
    with (
        patch("services.criticality_detector.get_llm", return_value=llm),
        pytest.raises(
            RuntimeError,
            match="criticality assessment response could not be validated",
        ) as exc_info,
    ):
        detect_criticality("Automate routine product catalog categorization.")

    assert isinstance(exc_info.value.__cause__, OutputParserException)
