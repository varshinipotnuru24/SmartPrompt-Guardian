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
    ReadinessWeights,
    Task1LLMReport,
    Task1Report,
)
from services.phase3_assessment import (
    calculate_readiness_assessment,
    calculate_risk_assessment,
)
from services.task1_analyzer import analyze_task1
from utils.error_handler import get_safe_error_message


def _criticality_assessment() -> CriticalityAssessment:
    dimension = CriticalityDimensionAssessment(
        level="LOW",
        explanation="The task has limited impact and is readily reversible.",
    )
    return CriticalityAssessment(
        detected_criticality="LOW",
        estimated_confidence=90,
        classification_explanation=(
            "The task is routine, reversible, and has limited potential impact."
        ),
        dimensions=CriticalityDimensions(
            potential_harm=dimension,
            financial_impact=dimension,
            privacy_impact=dimension,
            reversibility=dimension,
            legal_regulatory_implications=dimension,
            human_supervision_requirements=dimension,
        ),
    )


def _task1_content() -> dict:
    return {
        "task_summary": "Automate routine product catalog categorization.",
        "automation_feasibility": "The workflow is suitable for bounded automation.",
        "automation_decision": "SUITABLE_WITH_SUPERVISION",
        "advantages": [
            "Advantage one",
            "Advantage two",
            "Advantage three",
            "Advantage four",
            "Advantage five",
        ],
        "disadvantages": [
            "Disadvantage one",
            "Disadvantage two",
            "Disadvantage three",
            "Disadvantage four",
            "Disadvantage five",
        ],
        "risks": ["Risk one", "Risk two", "Risk three", "Risk four", "Risk five"],
        "mitigation_strategies": [
            "Mitigation one",
            "Mitigation two",
            "Mitigation three",
            "Mitigation four",
            "Mitigation five",
        ],
        "human_oversight": "Review low-confidence categorization results.",
        "implementation_recommendations": [
            "Step one",
            "Step two",
            "Step three",
            "Step four",
            "Step five",
        ],
        "final_conclusion": "Use bounded automation with routine quality checks.",
    }


def _mock_llm(result: object) -> MagicMock:
    llm = MagicMock()
    llm.with_structured_output.return_value = RunnableLambda(lambda _: result)
    return llm


def test_task1_llm_report_accepts_task_content_only() -> None:
    llm_report = Task1LLMReport.model_validate(_task1_content())
    assert llm_report.automation_decision == "SUITABLE_WITH_SUPERVISION"
    assert len(llm_report.advantages) == 5


def test_task1_analyzer_separates_llm_content_from_calculated_assessments() -> None:
    criticality = _criticality_assessment()
    content = _task1_content()
    # Extra assessment values simulate an LLM response attempting to supply them.
    content.update(
        {
            "criticality_assessment": {"detected_criticality": "HIGH"},
            "risk_assessment": {"overall_risk_score": 10},
            "readiness_assessment": {"readiness_score": 100},
        }
    )

    llm = _mock_llm(content)
    with (
        patch("services.task1_analyzer.detect_criticality", return_value=criticality),
        patch("services.task1_analyzer.get_llm", return_value=llm),
    ):
        report = analyze_task1("Automate routine product catalog categorization.")

    llm.with_structured_output.assert_called_once_with(
        Task1LLMReport,
        method="json_schema",
    )
    assert isinstance(report, Task1Report)
    assert report.criticality_assessment == criticality
    assert report.risk_assessment == calculate_risk_assessment(
        "Automate routine product catalog categorization.",
        criticality,
        report.risks,
    )
    expected_readiness = calculate_readiness_assessment(
        criticality,
        report.risk_assessment,
    )
    assert (
        report.readiness_assessment.readiness_score
        == expected_readiness.readiness_score
    )
    assert report.readiness_assessment.factor_scores == expected_readiness.factor_scores
    assert (
        report.readiness_assessment.weighted_contributions
        == expected_readiness.weighted_contributions
    )
    assert (
        report.readiness_assessment.automation_suitability_recommendation
        == report.automation_decision
    )
    assert report.risk_assessment.overall_risk_score != 10
    assert report.readiness_assessment.readiness_score != 100

    for field in (
        "task_summary",
        "automation_feasibility",
        "automation_decision",
        "advantages",
        "disadvantages",
        "risks",
        "mitigation_strategies",
        "human_oversight",
        "implementation_recommendations",
        "final_conclusion",
    ):
        assert getattr(report, field) is not None


def test_task1_low_risk_report_is_deterministic_and_narratives_agree() -> None:
    criticality = _criticality_assessment()
    criticality = criticality.model_copy(
        update={
            "dimensions": criticality.dimensions.model_copy(
                update={
                    "reversibility": CriticalityDimensionAssessment(
                        level="HIGH",
                        explanation="Routine outputs can be reversed or corrected promptly.",
                    )
                }
            )
        }
    )
    content = _task1_content()
    content.update(
        {
            "automation_feasibility": (
                "This medium-criticality activity requires supervised automation."
            ),
            "automation_decision": "SUITABLE_WITH_SUPERVISION",
            "human_oversight": (
                "Merchandising leads must approve final daily summary reports before distribution."
            ),
        }
    )

    with (
        patch("services.task1_analyzer.detect_criticality", return_value=criticality),
        patch("services.task1_analyzer.get_llm", return_value=_mock_llm(content)),
    ):
        report = analyze_task1(
            "Automate routine product catalog tagging and internal summaries."
        )

    assert report.criticality_assessment.detected_criticality == "LOW"
    assert report.readiness_assessment.readiness_score >= 75
    assert (
        report.readiness_assessment.automation_suitability_recommendation == "SUITABLE"
    )
    assert report.hitl_assessment.automation_mode == "FULLY AUTOMATED"
    assert report.hitl_assessment.approval_required is False
    assert report.hitl_assessment.approval_status == "NOT_REQUIRED"
    assert report.automation_decision == "SUITABLE"
    assert (
        report.automation_decision
        == report.readiness_assessment.automation_suitability_recommendation
    )

    strongest_category_score = max(
        item.score for item in report.risk_assessment.categories
    )
    assert report.risk_assessment.overall_risk_score == strongest_category_score
    assert (
        f"highest category-specific score ({strongest_category_score}/10)"
        in report.risk_assessment.explanation
    )
    assert "do not require individual approval" in report.human_oversight.lower()
    assert "must approve final daily summary" not in report.human_oversight.lower()
    assert "detected low-criticality" in report.automation_feasibility.lower()
    assert "medium-criticality" not in report.automation_feasibility.lower()


def test_required_readiness_weights_remain_unchanged() -> None:
    weights = ReadinessWeights()
    assert weights.model_dump() == {
        "technical_feasibility": 20,
        "risk_management": 25,
        "reliability": 20,
        "human_supervision": 20,
        "privacy_and_security": 15,
    }


def test_invalid_gemini_task1_response_is_wrapped_safely() -> None:
    invalid_response = {"task_summary": "Incomplete response"}
    with (
        patch(
            "services.task1_analyzer.detect_criticality",
            return_value=_criticality_assessment(),
        ),
        patch(
            "services.task1_analyzer.get_llm",
            return_value=_mock_llm(invalid_response),
        ),
        pytest.raises(RuntimeError) as exc_info,
    ):
        analyze_task1("Automate routine product catalog categorization.")

    assert str(exc_info.value) == (
        "The analysis report could not be validated. Please try again."
    )
    assert isinstance(exc_info.value.__cause__, ValidationError)


def test_task1_output_parser_failure_is_reported_as_invalid_response() -> None:
    parser = PydanticOutputParser(pydantic_object=Task1LLMReport)
    invalid_response = _task1_content()
    invalid_response["task_summary"] = "API key=private-test-value 429"
    invalid_response["automation_decision"] = "INVALID"
    serialized_response = json.dumps(invalid_response)

    def parse_invalid_response(_: object) -> Task1LLMReport:
        return parser.parse(serialized_response)

    llm = MagicMock()
    llm.with_structured_output.return_value = RunnableLambda(parse_invalid_response)
    with (
        patch(
            "services.task1_analyzer.detect_criticality",
            return_value=_criticality_assessment(),
        ),
        patch("services.task1_analyzer.get_llm", return_value=llm),
        pytest.raises(RuntimeError, match="could not be validated") as exc_info,
    ):
        analyze_task1("Automate routine product catalog categorization.")

    assert isinstance(exc_info.value.__cause__, OutputParserException)
    with patch("utils.error_handler.logger.error") as log_error:
        message = get_safe_error_message(exc_info.value, "Task 1 Analysis")
    assert "unexpected response format" in message.lower()
    assert "private-test-value" not in message
    assert "private-test-value" not in repr(log_error.call_args)


@pytest.mark.parametrize(
    ("provider_error", "expected_message"),
    [
        (
            RuntimeError("Gemini API key is not configured."),
            "Gemini API key is not configured.",
        ),
        (ValueError("API key is not valid: private-test-value"), "authenticate"),
        (RuntimeError("429 RESOURCE_EXHAUSTED quota"), "quota or rate limit"),
        (TimeoutError("provider timed out"), "network or timeout"),
        (ConnectionError("provider connection failed"), "network or timeout"),
        (RuntimeError("503 service unavailable"), "temporarily unavailable"),
    ],
)
def test_task1_provider_failures_are_wrapped_and_sanitized(
    provider_error: Exception,
    expected_message: str,
) -> None:
    def fail_invocation(_: object) -> object:
        raise provider_error

    llm = MagicMock()
    llm.with_structured_output.return_value = RunnableLambda(fail_invocation)
    with (
        patch(
            "services.task1_analyzer.detect_criticality",
            return_value=_criticality_assessment(),
        ),
        patch("services.task1_analyzer.get_llm", return_value=llm),
        pytest.raises(RuntimeError) as exc_info,
    ):
        analyze_task1("Automate routine product catalog categorization.")

    message = get_safe_error_message(exc_info.value, "Task 1 Analysis")
    assert expected_message.lower() in message.lower()
    assert "private-test-value" not in message
