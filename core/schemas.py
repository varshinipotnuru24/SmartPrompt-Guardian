import math
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


class CriticalityDimensionAssessment(BaseModel):
    """Assessment and explanation for one criticality evaluation dimension."""

    level: Literal["LOW", "MEDIUM", "HIGH"]
    explanation: str = Field(min_length=10)

    @field_validator("explanation")
    @classmethod
    def _validate_explanation_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 10:
            raise ValueError("Dimension explanation must be at least 10 non-whitespace characters.")
        return cleaned


class CriticalityDimensions(BaseModel):
    """All six required criticality evaluation dimensions."""

    potential_harm: CriticalityDimensionAssessment
    financial_impact: CriticalityDimensionAssessment
    privacy_impact: CriticalityDimensionAssessment
    reversibility: CriticalityDimensionAssessment
    legal_regulatory_implications: CriticalityDimensionAssessment
    human_supervision_requirements: CriticalityDimensionAssessment


class CriticalityAssessment(BaseModel):
    """Structured automatic criticality detection output."""

    detected_criticality: Literal["LOW", "MEDIUM", "HIGH"]
    estimated_confidence: float = Field(ge=0.0, le=100.0)
    confidence_disclaimer: str = Field(
        default="Estimated confidence score (not statistically calibrated confidence).",
        min_length=10,
    )
    classification_explanation: str = Field(min_length=10)
    dimensions: CriticalityDimensions
    safety_override_applied: bool = False
    safety_override_reason: Optional[str] = None

    @field_validator("estimated_confidence")
    @classmethod
    def _validate_finite_confidence(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Estimated confidence must be a finite number between 0 and 100.")
        return round(float(value), 1)

    @field_validator("classification_explanation")
    @classmethod
    def _validate_classification_explanation_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 10:
            raise ValueError("Classification explanation must be at least 10 non-whitespace characters.")
        return cleaned


class TaskAnalysis(BaseModel):
    """Structured output used by the retained legacy guardian workflow."""

    criticality: Literal["LOW", "MEDIUM", "HIGH"]
    automation_feasibility: Literal[
        "SUITABLE",
        "SUITABLE_WITH_SUPERVISION",
        "NOT_RECOMMENDED",
    ]
    human_oversight_required: bool
    risks: list[str] = Field(min_length=1)
    mitigation_strategies: list[str] = Field(min_length=1)
    oversight_reason: str = Field(min_length=10)


class QuantumComparison(BaseModel):
    """Structured output used by the retained standalone comparison helper."""

    classical_ai_summary: str = Field(min_length=10)
    quantum_computing_summary: str = Field(min_length=10)
    practical_recommendation: str = Field(min_length=10)
    limitations: list[str] = Field(min_length=1)


class RiskCategoryAssessment(BaseModel):
    """Numerical and narrative assessment for one risk category."""

    category: Literal[
        "Security Risk",
        "Privacy Risk",
        "Operational Risk",
        "Financial Risk",
        "Ethical Risk",
        "Safety Risk",
    ]
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    score: int = Field(ge=1, le=10)
    explanation: str = Field(min_length=10)
    recommended_mitigation: str = Field(min_length=10)

    @field_validator("explanation", "recommended_mitigation")
    @classmethod
    def _validate_risk_text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Risk assessment text must not be empty.")
        return value.strip()

    @model_validator(mode="after")
    def validate_level_matches_score(self) -> "RiskCategoryAssessment":
        expected_level = (
            "LOW" if self.score <= 3 else
            "MEDIUM" if self.score <= 6 else
            "HIGH"
        )
        if self.risk_level != expected_level:
            raise ValueError("Risk level must match its numerical score.")
        return self


class RiskAssessment(BaseModel):
    """Overall and category-level numerical risk assessment."""

    overall_risk_score: int = Field(ge=1, le=10)
    explanation: str = Field(min_length=10)
    categories: list[RiskCategoryAssessment] = Field(min_length=6, max_length=6)

    @model_validator(mode="after")
    def validate_categories(self) -> "RiskAssessment":
        required_categories = {
            "Security Risk",
            "Privacy Risk",
            "Operational Risk",
            "Financial Risk",
            "Ethical Risk",
            "Safety Risk",
        }
        provided_categories = {item.category for item in self.categories}
        if provided_categories != required_categories:
            raise ValueError("Risk assessment must contain exactly all six risk categories.")
        return self


class ReadinessFactorScores(BaseModel):
    """Individual readiness factor scores on a 0-100 scale."""

    technical_feasibility: int = Field(ge=0, le=100)
    risk_management: int = Field(ge=0, le=100)
    reliability: int = Field(ge=0, le=100)
    human_supervision: int = Field(ge=0, le=100)
    privacy_and_security: int = Field(ge=0, le=100)


class ReadinessWeightedContributions(BaseModel):
    """Weighted contribution of each readiness factor."""

    technical_feasibility: float
    risk_management: float
    reliability: float
    human_supervision: float
    privacy_and_security: float


class ReadinessWeights(BaseModel):
    """Exact weights used to calculate the automation readiness score."""

    technical_feasibility: Literal[20] = 20
    risk_management: Literal[25] = 25
    reliability: Literal[20] = 20
    human_supervision: Literal[20] = 20
    privacy_and_security: Literal[15] = 15

    @model_validator(mode="after")
    def validate_total(self) -> "ReadinessWeights":
        total = (
            self.technical_feasibility
            + self.risk_management
            + self.reliability
            + self.human_supervision
            + self.privacy_and_security
        )
        if total != 100:
            raise ValueError("Readiness weights must total exactly 100 percent.")
        return self


class AutomationReadinessAssessment(BaseModel):
    """Weighted automation readiness and safety restriction assessment."""

    factor_scores: ReadinessFactorScores
    weights: ReadinessWeights = Field(default_factory=ReadinessWeights)
    weighted_contributions: ReadinessWeightedContributions
    readiness_score: int = Field(ge=0, le=100)
    explanation: str = Field(min_length=10)
    automation_suitability_recommendation: Literal[
        "SUITABLE",
        "SUITABLE_WITH_SUPERVISION",
        "NOT_RECOMMENDED",
    ]
    safety_restricted: bool = False
    restriction_reason: Optional[str] = None

    @model_validator(mode="after")
    def validate_calculation(self) -> "AutomationReadinessAssessment":
        factors = self.factor_scores
        raw_score = (
            factors.technical_feasibility * 0.20
            + factors.risk_management * 0.25
            + factors.reliability * 0.20
            + factors.human_supervision * 0.20
            + factors.privacy_and_security * 0.15
        )
        expected_score = int(round(raw_score))
        if self.safety_restricted:
            expected_score = min(expected_score, 40)
        if self.readiness_score != expected_score:
            raise ValueError(
                "Final readiness score does not match the weighted factor calculation."
            )

        expected_contributions = ReadinessWeightedContributions(
            technical_feasibility=round(factors.technical_feasibility * 0.20, 2),
            risk_management=round(factors.risk_management * 0.25, 2),
            reliability=round(factors.reliability * 0.20, 2),
            human_supervision=round(factors.human_supervision * 0.20, 2),
            privacy_and_security=round(factors.privacy_and_security * 0.15, 2),
        )
        if self.weighted_contributions.model_dump() != expected_contributions.model_dump():
            raise ValueError(
                "Weighted contributions do not match the configured readiness weights."
            )
        return self


class HITLAssessment(BaseModel):
    """Deterministic human-in-the-loop automation mode and approval assessment."""

    automation_mode: Literal[
        "FULLY AUTOMATED",
        "SUPERVISED AUTOMATION",
        "HUMAN-CONTROLLED",
    ]
    approval_required: bool
    approval_status: Literal["NOT_REQUIRED", "PENDING", "APPROVED", "REJECTED"]
    approval_reason: str = Field(min_length=10)
    required_reviewer_role: str = Field(min_length=10)
    decision_description: str = Field(min_length=10)
    intervention_checkpoints: list[str] = Field(min_length=1)
    ai_permitted_activities: list[str] = Field(min_length=1)
    human_controlled_activities: list[str] = Field(min_length=1)
    safety_restricted: bool = False

    @model_validator(mode="after")
    def validate_approval_consistency(self) -> "HITLAssessment":
        if self.approval_required:
            if self.approval_status != "PENDING":
                raise ValueError(
                    "Mandatory approval must initially use PENDING status."
                )
        elif self.approval_status != "NOT_REQUIRED":
            raise ValueError(
                "Approval status must be NOT_REQUIRED when approval is not mandatory."
            )
        if self.safety_restricted and self.approval_status == "APPROVED":
            raise ValueError(
                "An active safety restriction cannot be bypassed by approval."
            )
        return self


class Task1Report(BaseModel):
    """Structured report for e-commerce automation."""

    criticality_assessment: Optional[CriticalityAssessment] = None
    risk_assessment: Optional[RiskAssessment] = None
    readiness_assessment: Optional[AutomationReadinessAssessment] = None
    hitl_assessment: Optional[HITLAssessment] = None

    task_summary: str

    automation_feasibility: str

    automation_decision: Literal[
        "SUITABLE",
        "SUITABLE_WITH_SUPERVISION",
        "NOT_RECOMMENDED"
    ]

    advantages: list[str] = Field(min_length=5, max_length=5)

    disadvantages: list[str] = Field(min_length=5, max_length=5)

    risks: list[str] = Field(min_length=5, max_length=5)

    mitigation_strategies: list[str] = Field(
        min_length=5,
        max_length=5
    )

    human_oversight: str

    implementation_recommendations: list[str] = Field(
        min_length=5,
        max_length=5
    )

    final_conclusion: str
class Task1LLMReport(BaseModel):
    """Schema for Gemini-generated e-commerce report content."""

    task_summary: str

    automation_feasibility: str

    automation_decision: Literal[
        "SUITABLE",
        "SUITABLE_WITH_SUPERVISION",
        "NOT_RECOMMENDED"
    ]

    advantages: list[str] = Field(min_length=5, max_length=5)

    disadvantages: list[str] = Field(min_length=5, max_length=5)

    risks: list[str] = Field(min_length=5, max_length=5)

    mitigation_strategies: list[str] = Field(
        min_length=5,
        max_length=5
    )

    human_oversight: str

    implementation_recommendations: list[str] = Field(
        min_length=5,
        max_length=5
    )

    final_conclusion: str


class MedicalSafetyPolicy(BaseModel):
    """Application-enforced distinctions between medical admin and clinical AI."""

    criticality_level: Literal["LOW", "MEDIUM", "HIGH"]
    restriction_applied: bool
    administrative_automation: str = Field(min_length=10)
    clinical_decision_support: str = Field(min_length=10)
    autonomous_clinical_decisions: Literal["PROHIBITED"] = "PROHIBITED"
    mandatory_human_approval: bool
    restriction_reason: str = Field(min_length=10)
    final_recommendation: str = Field(min_length=10)


class Task2Report(BaseModel):
    """Structured report for medical automation."""

    criticality_assessment: Optional[CriticalityAssessment] = None
    risk_assessment: Optional[RiskAssessment] = None
    readiness_assessment: Optional[AutomationReadinessAssessment] = None
    medical_safety_policy: Optional[MedicalSafetyPolicy] = None
    hitl_assessment: Optional[HITLAssessment] = None

    task_summary: str

    automation_feasibility: str

    advantages: list[str] = Field(min_length=5, max_length=5)

    disadvantages: list[str] = Field(min_length=5, max_length=5)

    risks: list[str] = Field(min_length=5, max_length=5)

    mitigation_strategies: list[str] = Field(
        min_length=5,
        max_length=5
    )

    ai_assisted_activities: list[str] = Field(
        min_length=5,
        max_length=5
    )

    human_controlled_decisions: list[str] = Field(
        min_length=5,
        max_length=5
    )

    human_oversight: str

    final_conclusion: str


class Task2LLMReport(BaseModel):
    """Schema for Gemini-generated medical analysis content only."""

    task_summary: str
    automation_feasibility: str
    advantages: list[str] = Field(min_length=5, max_length=5)
    disadvantages: list[str] = Field(min_length=5, max_length=5)
    risks: list[str] = Field(min_length=5, max_length=5)
    mitigation_strategies: list[str] = Field(min_length=5, max_length=5)
    ai_assisted_activities: list[str] = Field(min_length=5, max_length=5)
    human_controlled_decisions: list[str] = Field(min_length=5, max_length=5)
    human_oversight: str
    final_conclusion: str


class TechnologyComparisonPoint(BaseModel):
    """One comparison between classical AI and quantum computing."""

    comparison_area: str

    classical_ai: str

    quantum_computing: str

    practical_verdict: str


class Task3Report(BaseModel):
    """Structured AI versus quantum computing comparison."""

    criticality_assessment: Optional[CriticalityAssessment] = None
    risk_assessment: Optional[RiskAssessment] = None
    readiness_assessment: Optional[AutomationReadinessAssessment] = None
    hitl_assessment: Optional[HITLAssessment] = None

    criticality_level: Literal["LOW", "MEDIUM", "HIGH"]

    comparison_points: list[TechnologyComparisonPoint] = Field(
        min_length=5,
        max_length=5
    )

    ai_suitability: str

    quantum_suitability: str

    limitations: list[str] = Field(min_length=5, max_length=5)

    safety_considerations: list[str] = Field(
        min_length=5,
        max_length=5
    )

    final_recommendation: str


class Task3LLMReport(BaseModel):
    """Schema for Gemini-generated technology comparison content only."""

    comparison_points: list[TechnologyComparisonPoint] = Field(
        min_length=5,
        max_length=5,
    )
    ai_suitability: str
    quantum_suitability: str
    limitations: list[str] = Field(min_length=5, max_length=5)
    safety_considerations: list[str] = Field(min_length=5, max_length=5)
    final_recommendation: str