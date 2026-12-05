from unittest.mock import MagicMock, patch

from langchain_core.runnables import RunnableLambda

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
)
from services.hitl_assessment import (
    apply_demo_approval,
    calculate_hitl_assessment,
)
from services.task1_analyzer import analyze_task1
from services.task2_analyzer import analyze_task2
from services.task3_analyzer import analyze_task3


def _assessment(level: str, privacy_level: str = "LOW") -> CriticalityAssessment:
    dimensions = CriticalityDimensions(
        potential_harm=CriticalityDimensionAssessment(
            level=level,
            explanation="Assesses potential harm in the submitted operational task.",
        ),
        financial_impact=CriticalityDimensionAssessment(
            level=level,
            explanation="Assesses the potential financial consequences of errors.",
        ),
        privacy_impact=CriticalityDimensionAssessment(
            level=privacy_level,
            explanation="Assesses the sensitivity of information described by the task.",
        ),
        reversibility=CriticalityDimensionAssessment(
            level=level,
            explanation="Assesses whether routine actions can be reversed safely.",
        ),
        legal_regulatory_implications=CriticalityDimensionAssessment(
            level=level,
            explanation="Assesses applicable legal and regulatory obligations.",
        ),
        human_supervision_requirements=CriticalityDimensionAssessment(
            level=level,
            explanation="Assesses the required degree of human oversight.",
        ),
    )
    return CriticalityAssessment(
        detected_criticality=level,
        estimated_confidence=90,
        classification_explanation=f"The task is assessed at {level} criticality.",
        dimensions=dimensions,
    )


def _risks(level: str, safety_level: str = "LOW") -> RiskAssessment:
    scores = {"LOW": 2, "MEDIUM": 5, "HIGH": 8}
    categories = []
    for category in (
        "Security Risk",
        "Privacy Risk",
        "Operational Risk",
        "Financial Risk",
        "Ethical Risk",
        "Safety Risk",
    ):
        category_level = safety_level if category == "Safety Risk" else level
        categories.append(
            RiskCategoryAssessment(
                category=category,
                risk_level=category_level,
                score=scores[category_level],
                explanation=f"{category} is assessed from observable task evidence.",
                recommended_mitigation=(
                    f"Apply proportionate {category.lower()} controls."
                ),
            )
        )
    return RiskAssessment(
        overall_risk_score=scores[level],
        explanation="The overall assessment reflects category-specific task evidence.",
        categories=categories,
    )


def _readiness(
    score: int, suitability: str = "SUITABLE"
) -> AutomationReadinessAssessment:
    factor_scores = ReadinessFactorScores(
        technical_feasibility=score,
        risk_management=score,
        reliability=score,
        human_supervision=score,
        privacy_and_security=score,
    )
    contributions = ReadinessWeightedContributions(
        technical_feasibility=round(score * 0.20, 2),
        risk_management=round(score * 0.25, 2),
        reliability=round(score * 0.20, 2),
        human_supervision=round(score * 0.20, 2),
        privacy_and_security=round(score * 0.15, 2),
    )
    return AutomationReadinessAssessment(
        factor_scores=factor_scores,
        weights=ReadinessWeights(),
        weighted_contributions=contributions,
        readiness_score=score,
        explanation="The readiness result reflects weighted deterministic factors.",
        automation_suitability_recommendation=suitability,
        safety_restricted=False,
    )


def test_low_risk_can_be_fully_automated() -> None:
    hitl = calculate_hitl_assessment(
        _assessment("LOW"),
        _risks("LOW"),
        _readiness(85),
        task_domain="e-commerce",
    )
    assert hitl.automation_mode == "FULLY AUTOMATED"
    assert hitl.approval_required is False
    assert hitl.approval_status == "NOT_REQUIRED"


def test_medium_logistics_is_supervised() -> None:
    hitl = calculate_hitl_assessment(
        _assessment("MEDIUM"),
        _risks("MEDIUM"),
        _readiness(70, "SUITABLE_WITH_SUPERVISION"),
        task_domain="classical-ai-quantum",
        task_description="Optimize delivery routes and traffic changes.",
    )
    assert hitl.automation_mode == "SUPERVISED AUTOMATION"
    assert hitl.approval_required is True
    assert hitl.approval_status == "PENDING"
    assert any("unsafe" in item.lower() for item in hitl.intervention_checkpoints)


def test_high_criticality_high_safety_and_override_are_human_controlled() -> None:
    high = _assessment("HIGH")
    hitl_high = calculate_hitl_assessment(
        high,
        _risks("HIGH"),
        _readiness(40, "NOT_RECOMMENDED"),
        task_domain="e-commerce",
    )
    assert hitl_high.automation_mode == "HUMAN-CONTROLLED"

    hitl_safety = calculate_hitl_assessment(
        _assessment("MEDIUM"),
        _risks("MEDIUM", "HIGH"),
        _readiness(50, "SUITABLE_WITH_SUPERVISION"),
        task_domain="e-commerce",
    )
    assert hitl_safety.automation_mode == "HUMAN-CONTROLLED"

    hitl_override = calculate_hitl_assessment(
        _assessment("MEDIUM"),
        _risks("MEDIUM"),
        _readiness(50, "SUITABLE_WITH_SUPERVISION"),
        task_domain="e-commerce",
        safety_override=True,
    )
    assert hitl_override.automation_mode == "HUMAN-CONTROLLED"


def test_missing_assessment_never_defaults_to_full_automation() -> None:
    hitl = calculate_hitl_assessment(None, None, None, "e-commerce")
    assert hitl.automation_mode == "HUMAN-CONTROLLED"
    assert hitl.approval_status == "PENDING"
    assert hitl.safety_restricted is True


def test_task2_remains_human_controlled_and_prohibits_clinical_autonomy() -> None:
    hitl = calculate_hitl_assessment(
        _assessment("LOW"),
        _risks("LOW"),
        _readiness(85),
        task_domain="medical",
        task_description="Diagnose patients and adjust medication.",
    )
    assert hitl.automation_mode == "HUMAN-CONTROLLED"
    assert hitl.approval_required is True
    assert any(
        "prescrib" in item.lower() or "diagnos" in item.lower()
        for item in hitl.human_controlled_activities
    )


def test_low_risk_with_not_recommended_readiness_is_human_controlled() -> None:
    hitl = calculate_hitl_assessment(
        _assessment("LOW"),
        _risks("LOW"),
        _readiness(85, "NOT_RECOMMENDED"),
        task_domain="e-commerce",
    )

    assert hitl.automation_mode == "HUMAN-CONTROLLED"
    assert hitl.approval_required is True
    assert hitl.approval_status == "PENDING"
    assert hitl.safety_restricted is True


def test_demo_approval_transitions_and_safety_bypass_rules() -> None:
    hitl = calculate_hitl_assessment(
        _assessment("MEDIUM"),
        _risks("MEDIUM"),
        _readiness(70, "SUITABLE_WITH_SUPERVISION"),
        task_domain="e-commerce",
    )
    approved = apply_demo_approval(hitl, "APPROVED")
    assert approved.approval_status == "APPROVED"
    assert apply_demo_approval(approved, "REJECTED").approval_status == "APPROVED"

    rejected = apply_demo_approval(hitl, "REJECTED")
    assert rejected.approval_status == "REJECTED"
    assert apply_demo_approval(rejected, "APPROVED").approval_status == "REJECTED"

    restricted = hitl.model_copy(update={"safety_restricted": True})
    assert apply_demo_approval(restricted, "APPROVED").approval_status == "PENDING"

    fully_automated = calculate_hitl_assessment(
        _assessment("LOW"),
        _risks("LOW"),
        _readiness(85),
        task_domain="e-commerce",
    )
    ignored = apply_demo_approval(fully_automated, "APPROVED")
    assert ignored.approval_status == "NOT_REQUIRED"
    assert ignored is not fully_automated

    invalid_transition = apply_demo_approval(hitl, "UNKNOWN")
    assert invalid_transition.approval_status == "PENDING"
    assert invalid_transition is not hitl


def test_all_three_analyzers_attach_hitl_assessment() -> None:
    assessments = {
        "t1": _assessment("LOW"),
        "t2": _assessment("HIGH"),
        "t3": _assessment("MEDIUM"),
    }

    t1_llm = MagicMock()
    t1_llm.with_structured_output.return_value = RunnableLambda(
        lambda _: {
            "task_summary": "Summarize routine refunds.",
            "automation_feasibility": "Suitable with limits.",
            "automation_decision": "SUITABLE_WITH_SUPERVISION",
            "advantages": ["A"] * 5,
            "disadvantages": ["D"] * 5,
            "risks": ["R"] * 5,
            "mitigation_strategies": ["M"] * 5,
            "human_oversight": "Operations review is required.",
            "implementation_recommendations": ["I"] * 5,
            "final_conclusion": "Use routine supervision.",
        }
    )
    with (
        patch(
            "services.task1_analyzer.detect_criticality", return_value=assessments["t1"]
        ),
        patch("services.task1_analyzer.get_llm", return_value=t1_llm),
    ):
        t1 = analyze_task1("Automate routine e-commerce catalog refunds.")
    assert t1.hitl_assessment is not None

    t2_llm = MagicMock()
    t2_llm.with_structured_output.return_value = RunnableLambda(
        lambda _: {
            "task_summary": "Provide advisory clinical support.",
            "automation_feasibility": "Advisory only.",
            "advantages": ["A"] * 5,
            "disadvantages": ["D"] * 5,
            "risks": ["R"] * 5,
            "mitigation_strategies": ["M"] * 5,
            "ai_assisted_activities": ["AI"] * 5,
            "human_controlled_decisions": ["Human"] * 5,
            "human_oversight": "Professional review is mandatory.",
            "final_conclusion": "No autonomous clinical decisions.",
        }
    )
    with (
        patch(
            "services.task2_analyzer.detect_criticality", return_value=assessments["t2"]
        ),
        patch("services.task2_analyzer.get_llm", return_value=t2_llm),
    ):
        t2 = analyze_task2("Diagnose patient symptoms and recommend treatment.")
    assert t2.hitl_assessment is not None
    assert t2.hitl_assessment.automation_mode == "HUMAN-CONTROLLED"

    t3_llm = MagicMock()
    t3_llm.with_structured_output.return_value = RunnableLambda(
        lambda _: {
            "comparison_points": [
                {
                    "comparison_area": area,
                    "classical_ai": "Established methods.",
                    "quantum_computing": "Experimental methods.",
                    "practical_verdict": "Classical AI is more practical.",
                }
                for area in (
                    "Fundamental principles",
                    "Speed and complexity",
                    "Hardware and errors",
                    "Applications and maturity",
                    "Security and limitations",
                )
            ],
            "ai_suitability": "Suitable with supervision.",
            "quantum_suitability": "Experimental only.",
            "limitations": ["L"] * 5,
            "safety_considerations": ["S"] * 5,
            "final_recommendation": "Use classical AI with human review.",
        }
    )
    with (
        patch(
            "services.task3_analyzer.detect_criticality", return_value=assessments["t3"]
        ),
        patch("services.task3_analyzer.get_llm", return_value=t3_llm),
    ):
        t3 = analyze_task3("Optimize supervised delivery routing.")
    assert t3.hitl_assessment is not None
