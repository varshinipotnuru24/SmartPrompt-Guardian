import re
from typing import Iterable

from core.schemas import (
    AutomationReadinessAssessment,
    CriticalityAssessment,
    ReadinessFactorScores,
    ReadinessWeightedContributions,
    ReadinessWeights,
    RiskAssessment,
    RiskCategoryAssessment,
)


def _contains(text: str, patterns: Iterable[str]) -> bool:
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in patterns)


def _risk_level(score: int) -> str:
    if score <= 3:
        return "LOW"
    if score <= 6:
        return "MEDIUM"
    return "HIGH"


def _is_medical_task(text: str) -> bool:
    """Identify tasks involving healthcare or clinical activities."""

    medical_patterns = [
        r"\bmedical\b",
        r"\bhospital\b",
        r"\bpatient\b",
        r"\bclinical\b",
        r"\bdiagnos\w*\b",
        r"\bprescrib\w*\b",
        r"\bmedication\b",
        r"\bdosage\b",
        r"\btreatment\b",
        r"\bhealthcare\b",
        r"\bhealth record\b",
        r"\bmedical record\b",
        r"\btriage\b",
        r"\bsurgery\b",
        r"\bradiology\b",
        r"\bpharmaceutical\b",
    ]

    return _contains(text, medical_patterns)


def _is_logistics_task(text: str) -> bool:
    """Identify route, delivery, fleet, and logistics operations."""

    logistics_patterns = [
        r"\blogistics\b",
        r"\broute\b",
        r"\brouting\b",
        r"\bdelivery\b",
        r"\bdeliveries\b",
        r"\bdriver\b",
        r"\bfleet\b",
        r"\bwarehouse\b",
        r"\btraffic\b",
    ]
    return _contains(text, logistics_patterns)


def _logistics_privacy_is_relevant(text: str) -> bool:
    """Return true only when the logistics description establishes sensitive data."""

    privacy_patterns = [
        r"\bcustomer address\w*\b",
        r"\baddresses\b",
        r"\bpersonal (?:data|information)\b",
        r"\bpii\b",
        r"\bdriver (?:data|information|details|location)\b",
        r"\bdriver record\w*\b",
        r"\blocation (?:data|information|history|tracking)\b",
        r"\bgps\b",
        r"\bphone (?:number|data)\b",
        r"\bcontact details\b",
        r"\bdelivery details\b",
    ]
    return _contains(text, privacy_patterns)


def _get_risk_explanation(
    category: str,
    level: str,
    task_description: str,
    medical_task: bool,
) -> str:
    """Generate meaningful explanations for individual risk categories."""

    logistics_task = _is_logistics_task(task_description)
    logistics_privacy_relevant = _logistics_privacy_is_relevant(task_description)

    explanations = {
        "Security Risk": (
            "Unauthorized access to hospital systems, compromised user "
            "credentials, or manipulation of clinical records could expose "
            "sensitive information and compromise the integrity of "
            "AI-generated clinical recommendations."
            if medical_task else (
            "Unauthorized modification of routing data or access to route "
            "management systems could allow compromised credentials or "
            "malicious actors to alter delivery assignments and destination "
            "information."
            if logistics_task else
            "Unauthorized access, compromised credentials, malicious "
            "activity, or manipulation of system data could affect the "
            "confidentiality and integrity of the automated workflow."
            )
        ),

        "Privacy Risk": (
            "The system processes sensitive patient information, including "
            "medical histories, symptoms, diagnoses, and medication records. "
            "Unauthorized disclosure or excessive collection of this "
            "information could seriously violate patient privacy."
            if medical_task else (
            "The described logistics task does not establish that customer "
            "addresses, driver locations, or other personal delivery data "
            "are processed; therefore privacy impact should remain limited "
            "unless such data is introduced. If they are used, exposure of "
            "customer addresses or driver and delivery information could "
            "enable tracking or misuse."
            if logistics_task and not logistics_privacy_relevant else
            "The task establishes or describes processing of customer addresses, "
            "delivery details, or driver/location information. Exposure could "
            "reveal routes and identities and enable tracking or misuse."
            if logistics_task else
            "The task may involve personal, confidential, or sensitive "
            "information. Unauthorized disclosure, excessive collection, "
            "or improper retention could expose individuals or organizations "
            "to privacy violations."
            )
        ),

        "Operational Risk": (
            "Software failures, incorrect clinical data processing, "
            "integration problems, or system downtime could disrupt hospital "
            "workflows and delay access to important patient information."
            if medical_task else (
            "Incorrect routes, traffic or weather data changes, failed "
            "navigation integrations, system outages, or poor recovery "
            "procedures could cause missed deliveries and operational "
            "disruption."
            if logistics_task else
            "Software failures, incorrect processing, integration problems, "
            "or system downtime could interrupt the intended workflow, "
            "delay operations, and require manual recovery."
            )
        ),

        "Financial Risk": (
            "Incorrect clinical recommendations or medication calculations "
            "could result in additional treatment costs, malpractice claims, "
            "regulatory penalties, and financial liability for the healthcare "
            "institution."
            if medical_task else (
            "Inefficient routes can increase fuel use, labor and operating "
            "costs, cause delivery delays, trigger penalties or rework, and "
            "create financial losses."
            if logistics_task else
            "Incorrect automated decisions, unauthorized transactions, "
            "operational failures, or unexpected recovery costs could cause "
            "financial losses and additional organizational expenses."
            )
        ),

        "Ethical Risk": (
            "Biased training data or unequal model performance across "
            "different patient populations could produce unfair clinical "
            "recommendations, reduce trust, and contribute to disparities "
            "in healthcare outcomes."
            if medical_task else (
            "Route allocation that consistently disadvantages some drivers "
            "or creates unreasonable schedules may be unfair and can obscure "
            "accountability for consequential assignment decisions."
            if logistics_task else
            "Biased data, unfair automated decisions, insufficient "
            "transparency, or unclear accountability could negatively "
            "affect individuals and undermine trust in the system."
            )
        ),

        "Safety Risk": (
            "Incorrect symptom analysis, inaccurate diagnostic suggestions, "
            "or inappropriate medication dosage recommendations could cause "
            "adverse drug events, severe patient injury, or loss of life. "
            "All consequential clinical decisions require qualified "
            "healthcare professional review and approval."
            if medical_task else (
            "Unsafe routes, dangerous road conditions, severe weather, "
            "vehicle or integration failures, and driver fatigue can create "
            "operational safety hazards when route systems ignore or fail "
            "to respect safety constraints."
            if logistics_task else
            "Incorrect automated outputs or failure to identify dangerous "
            "conditions could cause harm. Appropriate validation, safeguards, "
            "and human intervention are necessary before consequential "
            "actions are taken."
            )
        ),
    }

    # The risk level is already displayed in the category heading.
    # Avoid repeating the full task description in every explanation.
    return explanations.get(
        category,
        "Potential failures or unintended consequences may affect the "
        "reliability and safe operation of this task.",
    )


def _get_risk_mitigation(
    category: str,
    medical_task: bool,
    task_description: str = "",
) -> str:
    """Return category-specific mitigation recommendations."""

    if medical_task:

        medical_mitigations = {
            "Security Risk": (
                "Enforce role-based access controls, multi-factor "
                "authentication, secure credential management, encryption, "
                "audit logging, vulnerability testing, and monitoring of "
                "unauthorized access to hospital systems."
            ),

            "Privacy Risk": (
                "Collect only necessary patient information, apply "
                "role-based access, encrypt patient records during storage "
                "and transfer, redact sensitive information where possible, "
                "and enforce retention and deletion policies. Follow "
                "applicable Indian data-protection requirements, including "
                "the DPDP Act, 2023, where applicable, and HIPAA where "
                "applicable."
            ),

            "Operational Risk": (
                "Use staged deployment, validate integrations with hospital "
                "systems, maintain secure backups, implement downtime and "
                "recovery procedures, monitor system performance, and "
                "provide manual fallback workflows."
            ),

            "Financial Risk": (
                "Establish institutional approval procedures for "
                "consequential financial actions, maintain transaction "
                "records, conduct regular audits, and assess potential "
                "malpractice, regulatory, and recovery costs."
            ),

            "Ethical Risk": (
                "Evaluate model performance across diverse patient "
                "populations, conduct regular bias audits, document model "
                "limitations, provide transparent explanations, and "
                "preserve professional accountability for clinical decisions."
            ),

            "Safety Risk": (
                "Keep qualified healthcare professionals in control of "
                "all consequential clinical decisions. Require independent "
                "clinical validation, prohibit autonomous diagnosis and "
                "prescribing, test dosage-related safeguards, and provide "
                "immediate human escalation and emergency fallback procedures."
            ),
        }

        return medical_mitigations.get(category, "")

    logistics_task = _is_logistics_task(task_description)

    general_mitigations = {
        "Security Risk": (
            (
                "Protect route-management APIs and routing data with strong "
                "authentication, multi-factor access, least-privilege controls, "
                "change approval, signed configuration updates, audit logs, "
                "and monitoring for unauthorized route modifications."
                if logistics_task else
                "Apply input validation, strong authentication, least-privilege "
                "access, secure secrets handling, regular security testing, "
                "and continuous security monitoring."
            )
        ),

        "Privacy Risk": (
            (
                "Only collect customer addresses, delivery details, and "
                "driver-location data when explicitly required; minimize and "
                "tokenize them, restrict access, encrypt data in transit and "
                "at rest, and apply retention and deletion controls."
                if logistics_task and _logistics_privacy_is_relevant(task_description)
                else
                (
                    "The scenario does not establish that sensitive personal "
                    "data is processed. Do not add unnecessary data collection; "
                    "still use minimal routing fields and standard access, "
                    "encryption, retention, and deletion controls."
                    if logistics_task else
                    "Minimize personal data collection, restrict access to "
                    "authorized users, encrypt sensitive information, apply "
                    "retention limits, and establish secure deletion procedures."
                )
            )
        ),

        "Operational Risk": (
            (
                "Validate routes and traffic feeds, test integrations, monitor "
                "outages and route completion, maintain a manual dispatch "
                "fallback, retain recoverable route history, and escalate "
                "exceptions and major disruptions to operations staff."
                if logistics_task else
                "Use staged deployment, system monitoring, backup procedures, "
                "recovery mechanisms, audit logs, and clear human escalation paths."
            )
        ),

        "Financial Risk": (
            (
                "Compare routes against fuel, labor, mileage, delay, and "
                "operating-cost thresholds; require approval for costly or "
                "consequential changes; reconcile outcomes; and maintain "
                "cancellation and recovery procedures."
                if logistics_task else
                "Establish financial limits, require approval for consequential "
                "transactions, maintain audit records, and regularly reconcile "
                "financial outcomes."
            )
        ),

        "Ethical Risk": (
            (
                "Audit route assignment for unfair workload or schedule bias, "
                "set fatigue and operating-hour limits, document assignment "
                "rules, preserve accountable dispatch decisions, and provide "
                "a review or appeal process."
                if logistics_task else
                "Test for biased outcomes, preserve accountability, document "
                "system limitations, provide transparent explanations, and "
                "establish appropriate appeal procedures."
            )
        ),

        "Safety Risk": (
            (
                "Validate roads, traffic, weather, vehicle restrictions, and "
                "driver-fatigue constraints before dispatch; block unsafe "
                "routes; monitor conditions; and require human review for "
                "exceptional routes or major disruptions."
                if logistics_task else
                "Conduct safety validation, establish preventive controls, "
                "monitor automated outputs, provide human intervention "
                "mechanisms, and prohibit unsafe consequential actions."
            )
        ),
    }

    return general_mitigations.get(
        category,
        "Apply appropriate safeguards, continuous monitoring, and human review.",
    )


def calculate_risk_assessment(
    task_description: str,
    criticality: CriticalityAssessment,
    identified_risks: Iterable[str],
) -> RiskAssessment:
    """Build a deterministic numerical risk assessment from task evidence."""

    text = task_description.lower()
    risk_text = " ".join(identified_risks).lower()
    evidence = f"{text} {risk_text}"

    detected = criticality.detected_criticality
    base = {"LOW": 2, "MEDIUM": 5, "HIGH": 8}[detected]

    medical_task = _is_medical_task(evidence)

    category_specs = [
        (
            "Security Risk",
            r"\b(security|authentication|authorization|prompt injection|cyber|api|vulnerab|malicious)\b",
        ),
        (
            "Privacy Risk",
            r"\b(privacy|personal data|personal information|pii|patient|customer address|address\w*|location data|delivery details|driver information|medical record|health record|confidential)\b",
        ),
        (
            "Operational Risk",
            r"\b(operational|workflow|inventory|outage|reliability|escalation|error|monitor|routing|support)\b",
        ),
        (
            "Financial Risk",
            r"\b(financial|refund|payment|fraud|loss|cost|billing|revenue|economic|budget)\b",
        ),
        (
            "Ethical Risk",
            r"\b(ethical|bias|fairness|discrimination|diagnos|patient|clinical|accountability|decision)\b",
        ),
        (
            "Safety Risk",
            r"\b(safety|diagnos|patient|medical|clinical|triage|treatment|insulin|ventilator|life-support|emergency|harm)\b",
        ),
    ]

    dimensions = criticality.dimensions
    category_assessments: list[RiskCategoryAssessment] = []

    for category, pattern in category_specs:

        relevant = _contains(evidence, [pattern])
        score = base

        if detected == "LOW":
            score = 2 if relevant else 1

        elif detected == "MEDIUM":
            score = 5 if relevant else 3

        else:
            score = 8 if relevant else 6

        if category == "Safety Risk":

            if (
                dimensions.potential_harm.level == "HIGH"
                or detected == "HIGH"
            ):
                score = max(score, 8)

            elif dimensions.potential_harm.level == "MEDIUM":
                score = max(score, 5)

        if (
            category == "Privacy Risk"
            and dimensions.privacy_impact.level == "HIGH"
        ):
            score = max(score, 8)

        if (
            category == "Financial Risk"
            and dimensions.financial_impact.level == "HIGH"
        ):
            score = max(score, 8)

        if category == "Operational Risk" and (
            dimensions.reversibility.level == "LOW"
            or dimensions.human_supervision_requirements.level == "HIGH"
        ):
            score = max(score, 6)

        score = max(1, min(10, score))
        level = _risk_level(score)

        explanation = _get_risk_explanation(
            category=category,
            level=level,
            task_description=task_description,
            medical_task=medical_task,
        )

        mitigation = _get_risk_mitigation(
            category=category,
            medical_task=medical_task,
            task_description=task_description,
        )

        category_assessments.append(
            RiskCategoryAssessment(
                category=category,
                risk_level=level,
                score=score,
                explanation=explanation,
                recommended_mitigation=mitigation,
            )
        )

    max_score = max(
        item.score for item in category_assessments
    )

    overall = max_score

    return RiskAssessment(
        overall_risk_score=overall,
        explanation=(
            f"The overall score is {overall}/10, equal to the highest "
            f"category-specific score ({max_score}/10). Criticality "
            f"({detected}) provides context but does not reduce a category score."
        ),
        categories=category_assessments,
    )


def calculate_readiness_assessment(
    criticality: CriticalityAssessment,
    risk_assessment: RiskAssessment,
) -> AutomationReadinessAssessment:
    """Calculate readiness using the fixed Phase 3 weighted formula."""

    detected = criticality.detected_criticality

    category_scores = {
        item.category: item.score
        for item in risk_assessment.categories
    }

    safety_score = category_scores["Safety Risk"]
    privacy_score = category_scores["Privacy Risk"]
    operational_score = category_scores["Operational Risk"]
    financial_score = category_scores["Financial Risk"]

    bases = {
        "LOW": (88, 82, 86, 82, 88),
        "MEDIUM": (72, 64, 68, 62, 68),
        "HIGH": (48, 42, 52, 48, 42),
    }

    (
        technical,
        risk_management,
        reliability,
        human_supervision,
        privacy_security,
    ) = bases[detected]

    risk_management -= max(
        0,
        (category_scores["Security Risk"] - 3) * 3,
    )

    risk_management -= max(
        0,
        (operational_score - 3) * 2,
    )

    reliability -= max(
        0,
        (operational_score - 3) * 3,
    )

    human_supervision -= max(
        0,
        (detected == "HIGH") * 8,
    )

    privacy_security -= max(
        0,
        (privacy_score - 3) * 4,
    )

    if financial_score >= 8:
        risk_management -= 5

    factors = ReadinessFactorScores(
        technical_feasibility=max(0, min(100, technical)),
        risk_management=max(0, min(100, risk_management)),
        reliability=max(0, min(100, reliability)),
        human_supervision=max(0, min(100, human_supervision)),
        privacy_and_security=max(0, min(100, privacy_security)),
    )

    contributions = ReadinessWeightedContributions(
        technical_feasibility=round(
            factors.technical_feasibility * 0.20, 2
        ),
        risk_management=round(
            factors.risk_management * 0.25, 2
        ),
        reliability=round(
            factors.reliability * 0.20, 2
        ),
        human_supervision=round(
            factors.human_supervision * 0.20, 2
        ),
        privacy_and_security=round(
            factors.privacy_and_security * 0.15, 2
        ),
    )

    raw_score = (
        factors.technical_feasibility * 0.20
        + factors.risk_management * 0.25
        + factors.reliability * 0.20
        + factors.human_supervision * 0.20
        + factors.privacy_and_security * 0.15
    )

    final_score = int(round(raw_score))

    safety_restricted = (
        detected == "HIGH"
        or safety_score >= 8
        or risk_assessment.overall_risk_score >= 8
    )

    if safety_restricted:

        final_score = min(final_score, 40)

        restriction_reason = (
            "Safety restriction applied: HIGH criticality or a HIGH "
            "safety risk requires conservative handling and mandatory "
            "human control."
        )

    else:
        restriction_reason = None

    if final_score < 50:
        recommendation = "NOT_RECOMMENDED"

    elif final_score < 75:
        recommendation = "SUITABLE_WITH_SUPERVISION"

    else:
        recommendation = "SUITABLE"

    explanation = (
        f"The readiness score is {final_score}/100 from the five weighted "
        f"factor scores and conservative safety restrictions."
    )

    return AutomationReadinessAssessment(
        factor_scores=factors,
        weights=ReadinessWeights(),
        weighted_contributions=contributions,
        readiness_score=final_score,
        explanation=explanation,
        automation_suitability_recommendation=recommendation,
        safety_restricted=safety_restricted,
        restriction_reason=restriction_reason,
    )