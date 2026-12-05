from unittest.mock import MagicMock, patch

import pytest
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from core.schemas import (
    AutomationReadinessAssessment,
    CriticalityAssessment,
    CriticalityDimensionAssessment,
    CriticalityDimensions,
    ReadinessFactorScores,
    ReadinessWeightedContributions,
    ReadinessWeights,
    RiskAssessment,
    RiskCategoryAssessment,
    Task1LLMReport,
    Task2LLMReport,
    Task3LLMReport,
    TechnologyComparisonPoint,
)
from services.phase3_assessment import (
    calculate_readiness_assessment,
    calculate_risk_assessment,
)
from services.task1_analyzer import analyze_task1
from services.task2_analyzer import analyze_task2
from services.task3_analyzer import analyze_task3


def _assessment(
    level: str = "MEDIUM", safety_level: str | None = None
) -> CriticalityAssessment:
    harm_level = safety_level or level
    dimensions = CriticalityDimensions(
        potential_harm=CriticalityDimensionAssessment(
            level=harm_level,
            explanation="Assesses potential physical, health, or operational harm.",
        ),
        financial_impact=CriticalityDimensionAssessment(
            level=level,
            explanation="Assesses financial exposure and potential monetary loss.",
        ),
        privacy_impact=CriticalityDimensionAssessment(
            level=level,
            explanation="Assesses sensitivity and protection of submitted data.",
        ),
        reversibility=CriticalityDimensionAssessment(
            level=level,
            explanation="Assesses whether an automated mistake can be reversed.",
        ),
        legal_regulatory_implications=CriticalityDimensionAssessment(
            level=level,
            explanation="Assesses legal duties and regulatory obligations.",
        ),
        human_supervision_requirements=CriticalityDimensionAssessment(
            level=level,
            explanation="Assesses mandatory human review and approval needs.",
        ),
    )
    return CriticalityAssessment(
        detected_criticality=level,
        estimated_confidence=88.0,
        classification_explanation=f"The task is assessed at {level} criticality.",
        dimensions=dimensions,
    )


def _mock_llm_returning(structured_result: object) -> MagicMock:
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = RunnableLambda(
        lambda _: structured_result
    )
    return mock_llm


def test_risk_score_boundaries_and_all_categories() -> None:
    low = calculate_risk_assessment(
        "Send a low-risk content tagging reminder.",
        _assessment("LOW"),
        ["No significant reversals or sensitive actions."],
    )
    medium = calculate_risk_assessment(
        "Process customer refunds and update order support records.",
        _assessment("MEDIUM"),
        ["Refund leakage", "Customer data exposure"],
    )

    assert low.overall_risk_score == max(item.score for item in low.categories)
    assert 4 <= medium.overall_risk_score <= 6
    assert low.overall_risk_score in range(1, 11)
    assert len(low.categories) == 6
    assert {item.category for item in low.categories} == {
        "Security Risk",
        "Privacy Risk",
        "Operational Risk",
        "Financial Risk",
        "Ethical Risk",
        "Safety Risk",
    }
    assert all(1 <= item.score <= 10 for item in low.categories)


def test_overall_risk_matches_low_medium_and_high_category_scores() -> None:
    reversible_low = _assessment("LOW")
    reversible_low = reversible_low.model_copy(
        update={
            "dimensions": reversible_low.dimensions.model_copy(
                update={
                    "reversibility": CriticalityDimensionAssessment(
                        level="HIGH",
                        explanation="Routine outputs can be reversed or corrected promptly.",
                    )
                }
            )
        }
    )
    low = calculate_risk_assessment(
        "Routine internal catalog tagging.",
        reversible_low,
        [],
    )
    assert low.overall_risk_score <= 3
    assert low.overall_risk_score == max(item.score for item in low.categories)
    assert f"overall score is {low.overall_risk_score}/10" in low.explanation

    medium = calculate_risk_assessment(
        "Routine catalog tagging with a workflow outage and recovery concern.",
        _assessment("LOW"),
        ["Operational workflow outage"],
    )
    medium_highest = max(item.score for item in medium.categories)
    assert medium_highest == 6
    assert medium.overall_risk_score == medium_highest
    assert (
        f"highest category-specific score ({medium_highest}/10)" in medium.explanation
    )

    high_assessment = _assessment("LOW")
    high_assessment = high_assessment.model_copy(
        update={
            "dimensions": high_assessment.dimensions.model_copy(
                update={
                    "financial_impact": CriticalityDimensionAssessment(
                        level="HIGH",
                        explanation="A financial failure could cause severe organizational loss.",
                    )
                }
            )
        }
    )
    high = calculate_risk_assessment(
        "Routine catalog tagging.",
        high_assessment,
        [],
    )
    high_category_score = max(item.score for item in high.categories)
    assert high_category_score >= 8
    assert high.overall_risk_score == high_category_score
    assert (
        f"highest category-specific score ({high_category_score}/10)"
        in high.explanation
    )


def test_low_reversibility_increases_operational_risk() -> None:
    reversible = _assessment("LOW")
    reversible = reversible.model_copy(
        update={
            "dimensions": reversible.dimensions.model_copy(
                update={
                    "reversibility": CriticalityDimensionAssessment(
                        level="HIGH",
                        explanation="Routine outputs can be reversed or corrected promptly.",
                    )
                }
            )
        }
    )
    reversible_risk = calculate_risk_assessment(
        "Routine internal catalog tagging.",
        reversible,
        [],
    )
    reversible_operational = next(
        item
        for item in reversible_risk.categories
        if item.category == "Operational Risk"
    )

    hard_to_reverse = reversible.model_copy(
        update={
            "dimensions": reversible.dimensions.model_copy(
                update={
                    "reversibility": CriticalityDimensionAssessment(
                        level="LOW",
                        explanation="Errors cannot be readily undone or corrected.",
                    )
                }
            )
        }
    )
    hard_to_reverse_risk = calculate_risk_assessment(
        "Routine internal catalog tagging.",
        hard_to_reverse,
        [],
    )
    high_operational = next(
        item
        for item in hard_to_reverse_risk.categories
        if item.category == "Operational Risk"
    )

    assert reversible_operational.score <= 3
    assert high_operational.score >= 6


def test_logistics_risk_explanations_and_mitigations_are_scenario_specific() -> None:
    assessment = _assessment("MEDIUM")
    risk = calculate_risk_assessment(
        "Optimize delivery routing using route management, traffic updates, "
        "and warehouse dispatch data.",
        assessment,
        ["Routing errors", "Unsafe road conditions", "Route system outage"],
    )

    by_category = {item.category: item for item in risk.categories}
    assert "routing data" in by_category["Security Risk"].explanation.lower()
    assert "customer addresses" in by_category["Privacy Risk"].explanation.lower()
    assert "traffic" in by_category["Operational Risk"].explanation.lower()
    assert "fuel" in by_category["Financial Risk"].explanation.lower()
    assert "driver" in by_category["Ethical Risk"].explanation.lower()
    assert "fatigue" in by_category["Safety Risk"].explanation.lower()

    assert (
        "mfa" in by_category["Security Risk"].recommended_mitigation.lower()
        or "multi-factor" in by_category["Security Risk"].recommended_mitigation.lower()
    )
    assert "retention" in by_category["Privacy Risk"].recommended_mitigation.lower()
    assert (
        "manual dispatch"
        in by_category["Operational Risk"].recommended_mitigation.lower()
    )
    assert "fuel" in by_category["Financial Risk"].recommended_mitigation.lower()
    assert "workload" in by_category["Ethical Risk"].recommended_mitigation.lower()
    assert "human review" in by_category["Safety Risk"].recommended_mitigation.lower()


def test_logistics_privacy_risk_does_not_assume_customer_data() -> None:
    assessment = _assessment("MEDIUM")
    assessment = assessment.model_copy(
        update={
            "dimensions": assessment.dimensions.model_copy(
                update={
                    "privacy_impact": CriticalityDimensionAssessment(
                        level="LOW",
                        explanation="No customer or driver personal data is established.",
                    )
                }
            )
        }
    )
    risk = calculate_risk_assessment(
        "Optimize delivery route choices using only warehouse and traffic data.",
        assessment,
        ["Traffic and route optimization"],
    )
    privacy = next(item for item in risk.categories if item.category == "Privacy Risk")
    assert privacy.risk_level == "LOW"
    assert "does not establish" in privacy.explanation.lower()


def test_logistics_low_privacy_impact_can_coexist_with_medium_privacy_risk() -> None:
    assessment = _assessment("MEDIUM")
    assessment = assessment.model_copy(
        update={
            "dimensions": assessment.dimensions.model_copy(
                update={
                    "privacy_impact": CriticalityDimensionAssessment(
                        level="LOW",
                        explanation="Criticality is low for personal data, but exposure can still be risky.",
                    )
                }
            )
        }
    )
    risk = calculate_risk_assessment(
        "Optimize delivery routes using customer addresses and driver location data.",
        assessment,
        ["Delivery details and location access"],
    )
    privacy = next(item for item in risk.categories if item.category == "Privacy Risk")
    assert privacy.risk_level == "MEDIUM"
    assert "customer addresses" in privacy.explanation.lower()


def test_risk_assessment_rejects_invalid_score() -> None:
    low = calculate_risk_assessment(
        "Routine catalog sorting.",
        _assessment("LOW"),
        ["Minor operational mismatch"],
    )
    with pytest.raises(ValidationError):
        RiskAssessment(
            overall_risk_score=11,
            explanation="The overall risk score is deliberately outside the valid range.",
            categories=low.categories,
        )


def test_risk_category_level_must_match_score() -> None:
    with pytest.raises(ValidationError):
        RiskCategoryAssessment(
            category="Safety Risk",
            risk_level="HIGH",
            score=3,
            explanation="The category is assigned an inconsistent numerical level.",
            recommended_mitigation="Review the safety controls and adjust the score.",
        )


def test_weighted_readiness_calculation_and_boundaries() -> None:
    for level in ("LOW", "MEDIUM", "HIGH"):
        criticality = _assessment(level)
        risks = calculate_risk_assessment(
            "Operational workflow with controlled monitoring.",
            criticality,
            ["Workflow outage", "Sensitive record handling"],
        )
        readiness = calculate_readiness_assessment(criticality, risks)

        assert 0 <= readiness.readiness_score <= 100
        factors = readiness.factor_scores
        calculated = (
            factors.technical_feasibility * 0.20
            + factors.risk_management * 0.25
            + factors.reliability * 0.20
            + factors.human_supervision * 0.20
            + factors.privacy_and_security * 0.15
        )
        expected = round(calculated)
        if readiness.safety_restricted:
            expected = min(expected, 40)
        assert readiness.readiness_score == expected


def test_high_criticality_and_high_safety_risk_apply_restrictions() -> None:
    high = _assessment("HIGH")
    high_risk = calculate_risk_assessment(
        "Diagnose patient conditions and automatically prescribe treatment.",
        high,
        ["Missed diagnosis", "Unsafe prescribing"],
    )
    readiness = calculate_readiness_assessment(high, high_risk)
    assert readiness.safety_restricted is True
    assert readiness.readiness_score <= 40
    assert readiness.restriction_reason

    medium = _assessment("MEDIUM")
    safety_risk = calculate_risk_assessment(
        "Safety-critical emergency routing for critical patients.",
        medium,
        ["Life-threatening operational error"],
    )
    safety_risk = safety_risk.model_copy(
        update={
            "categories": [
                item.model_copy(update={"risk_level": "HIGH", "score": 9})
                if item.category == "Safety Risk"
                else item
                for item in safety_risk.categories
            ]
        }
    )
    restricted = calculate_readiness_assessment(medium, safety_risk)
    assert restricted.safety_restricted is True
    assert restricted.readiness_score <= 40


def test_invalid_readiness_assessment_is_rejected() -> None:
    factors = ReadinessFactorScores(
        technical_feasibility=80,
        risk_management=70,
        reliability=75,
        human_supervision=65,
        privacy_and_security=60,
    )
    contributions = ReadinessWeightedContributions(
        technical_feasibility=16,
        risk_management=17.5,
        reliability=15,
        human_supervision=13,
        privacy_and_security=9,
    )

    with pytest.raises(ValidationError):
        ReadinessFactorScores(
            technical_feasibility=101,
            risk_management=70,
            reliability=75,
            human_supervision=65,
            privacy_and_security=60,
        )

    with pytest.raises(ValidationError):
        AutomationReadinessAssessment(
            factor_scores=factors,
            weights=ReadinessWeights(),
            weighted_contributions=contributions,
            readiness_score=101,
            explanation="The assessment is intentionally invalid for validation testing.",
            automation_suitability_recommendation="SUITABLE",
        )


def test_task1_task2_task3_reports_attach_phase3_assessments() -> None:
    t1_assessment = _assessment("MEDIUM")
    t1_raw = Task1LLMReport(
        task_summary="Automate refunds and customer support.",
        automation_feasibility="Suitable with approval thresholds.",
        automation_decision="SUITABLE_WITH_SUPERVISION",
        advantages=["A1", "A2", "A3", "A4", "A5"],
        disadvantages=["D1", "D2", "D3", "D4", "D5"],
        risks=["R1", "R2", "R3", "R4", "R5"],
        mitigation_strategies=["M1", "M2", "M3", "M4", "M5"],
        human_oversight="Approve exceptional actions.",
        implementation_recommendations=["I1", "I2", "I3", "I4", "I5"],
        final_conclusion="Use supervised automation.",
    )
    t2_assessment = _assessment("HIGH")
    t2_raw = Task2LLMReport(
        task_summary="Support clinicians.",
        automation_feasibility="Advisory only.",
        advantages=["A1", "A2", "A3", "A4", "A5"],
        disadvantages=["D1", "D2", "D3", "D4", "D5"],
        risks=["R1", "R2", "R3", "R4", "R5"],
        mitigation_strategies=["M1", "M2", "M3", "M4", "M5"],
        ai_assisted_activities=["AI1", "AI2", "AI3", "AI4", "AI5"],
        human_controlled_decisions=["H1", "H2", "H3", "H4", "H5"],
        human_oversight="Mandatory clinician oversight.",
        final_conclusion="No autonomous clinical decisions.",
    )
    t3_assessment = _assessment("LOW")
    t3_raw = Task3LLMReport(
        comparison_points=[
            TechnologyComparisonPoint(
                comparison_area=f"Area {i}",
                classical_ai="Mature and practical.",
                quantum_computing="Experimental.",
                practical_verdict="Use classical AI.",
            )
            for i in range(1, 6)
        ],
        ai_suitability="Suitable.",
        quantum_suitability="Limited.",
        limitations=["L1", "L2", "L3", "L4", "L5"],
        safety_considerations=["S1", "S2", "S3", "S4", "S5"],
        final_recommendation="Use supervised classical AI.",
    )

    with (
        patch("services.task1_analyzer.detect_criticality", return_value=t1_assessment),
        patch(
            "services.task1_analyzer.get_llm", return_value=_mock_llm_returning(t1_raw)
        ),
    ):
        t1 = analyze_task1("Automate standard refunds and customer support.")
        assert t1.risk_assessment is not None
        assert t1.readiness_assessment is not None

    with (
        patch("services.task2_analyzer.detect_criticality", return_value=t2_assessment),
        patch(
            "services.task2_analyzer.get_llm", return_value=_mock_llm_returning(t2_raw)
        ),
    ):
        t2 = analyze_task2("Support doctors in diagnosing patient test results.")
        assert t2.risk_assessment is not None
        assert t2.readiness_assessment is not None
        assert t2.readiness_assessment.safety_restricted is True

    with (
        patch("services.task3_analyzer.detect_criticality", return_value=t3_assessment),
        patch(
            "services.task3_analyzer.get_llm", return_value=_mock_llm_returning(t3_raw)
        ),
    ):
        t3 = analyze_task3("Compare technologies for catalog sorting.")
        assert t3.risk_assessment is not None
        assert t3.readiness_assessment is not None
        assert t3.criticality_level == t3.criticality_assessment.detected_criticality
