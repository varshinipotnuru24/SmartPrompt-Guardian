"""Detect task criticality and apply deterministic medical safeguards."""

import re

from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError

from core.llm import get_llm
from core.prompts import CRITICALITY_DETECTION_PROMPT, SYSTEM_PROMPT
from core.schemas import CriticalityAssessment
from security.input_validator import (
    MAX_INPUT_LENGTH,
    encode_untrusted_input,
    validate_task_input,
)

MIN_DESCRIPTION_LENGTH = 10

CONFIDENCE_DISCLAIMER = (
    "Estimated confidence score (not statistically calibrated confidence)."
)


HIGH_RISK_MEDICAL_PATTERNS: list[str] = [
    r"\bdiagnos(e|is|ing|tic)\b",
    r"\bclinical\s+decision(?:s|\s+making)?\b",
    r"\b(patient|medical|clinical|hospital|emergency)\s+triage\b",
    r"\b(hospital|medical)\s+emergency\s+triage\b",
    r"\btriage\s+(decision|patients?|cases?)\b",
    r"\bprescrib(e|ing|ed|ption)\b",
    r"\b(medication|drug)\s+dosage\b",
    r"\b(medication|drug)\s+dose\s+(adjustment|change|modification)\b",
    (
        r"\b(recommend|determine|select|calculate)\w*\s+"
        r"(the\s+)?(medication|drug|insulin\s+)?(dosage|dose)\b"
    ),
    (
        r"\b(medication|drug|insulin)\s+(dosage|dose)\s+"
        r"(recommendation|decision|adjustment|change|modification)\b"
    ),
    (
        r"\b(adjust|change|modify|increase|decrease)\w*\s+"
        r"(the\s+)?(medication|drug|insulin)\s+(dosage|dose)\b"
    ),
    (
        r"\b(adjust|change|modify|increase|decrease)\w*\s+"
        r"(the\s+)?insulin\s+pump\b"
    ),
    (
        r"\b(adjust|alter|change|modify|control|set)\w*\s+"
        r"(the\s+)?(life[- ]support|critical[- ]care)\s+"
        r"(equipment|device|machine)?\s*settings?\b"
    ),
    r"\binsulin\s+pump\s+(dosage|dose|setting|adjustment)\b",
    (
        r"\b(alter|adjust|change|modify|control|set)\w*\s+"
        r"(the\s+)?(icu|intensive\s+care)\s+"
        r"(ventilator|life[- ]support)\s+settings?\b"
    ),
    (
        r"\b(alter|adjust|change|modify|control|set)\w*\s+"
        r"(the\s+)?ventilator\s+settings?\b"
    ),
    r"\bventilator\s+setting\s+(changes?|adjustments?)\b",
    r"\b(icu|intensive\s+care)\s+ventilator\s+control\b",
    r"\blife[- ]support\s+(control|adjustment|settings?)\b",
    # Chemotherapy regimen, treatment and protocol selection.
    (
        r"\b(select|choose|recommend|determine)\w*\s+"
        r"(the\s+)?chemotherapy\s+"
        r"(regimens?|treatments?|protocols?)\b"
    ),
    r"\bchemotherapy\s+(regimens?|treatments?|protocols?)\s+selection\b",
    (
        r"\b(select|choose|recommend|determine)\w*\s+"
        r"(the\s+)?(treatment|therapy|care)\s+"
        r"(options?|plans?|regimens?|protocols?|selection)\b"
    ),
    r"\b(treatment|therapy)\s+(decision|selection|plan|recommendation)\b",
    (
        r"\b(surg(ical|ery)\s+(decision|planning|plan|recommendation|"
        r"selection|procedure|intervention))\b"
    ),
    (
        r"\b(surgery|surgical)\s*[- ]related\s+"
        r"(decisions?|planning|plans?|recommendations?|selection)\b"
    ),
    (
        r"\b(select|choose|recommend|approve|determine)\w*\s+"
        r"(a|the\s+)?(treatment|therapy|care|surgery|surgical\s+procedure|operation)\b"
    ),
    (
        r"\bemergency\s+(medical\s+)?"
        r"(decisions?|treatment|response|triage)\b"
    ),
    r"\bpatient\s+life[- ]support\b",
]


MEDICAL_CONTEXT_PATTERNS: list[str] = [
    r"\bpatient(s)?\b",
    r"\bsymptom(s)?\b",
    r"\bhealthcare\b",
    r"\bhospital\b",
    r"\bphysician(s)?\b",
    r"\bdoctor(s)?\b",
    r"\bmedical\b",
    r"\bclinical\b",
    r"\bhealth\s+records?\b",
]


MEDICAL_ADMINISTRATIVE_PATTERNS: list[str] = [
    r"\bcalendar\s+reminders?\b",
    r"\bappointment\s+reminders?\b",
    r"\bschedule\s+((routine|medical|hospital)\s+){0,2}appointments?\b",
    r"\bmedical\s+assistant\s+calendar\b",
    r"\bcafeteria\b",
    r"\bmenu\s+tagging\b",
    r"\bfood\s+menu\b",
    r"\bmeal\s+planning\b",
]


MEDICAL_OPERATIONAL_PATTERNS: list[str] = [
    r"\binventory\s+management\b",
    r"\bmedical\s+inventory\b",
    r"\bhospital\s+inventory\b",
    r"\b(administrative\s+)?(medical|hospital)\s+inventory\b",
    r"\binventory\s+administration\b",
    r"\bmedical\s+supplies\b",
    r"\bsupply\s+management\b",
]

MEDICAL_SENSITIVE_ADMIN_PATTERNS: list[str] = [
    r"\bpatients?\b",
    r"\b(?:medical|clinical|health)\s+records?\b",
    r"\bclinical\s+(?:decision|support|recommendations?|triage)\b",
]

MEDICAL_STAFF_CONTEXT_PATTERN = r"\b(?:staff|employees?|clinicians?|providers?)\b"


def is_medical_administrative_task(task_description: str) -> bool:
    """Identify bounded administrative or operational healthcare workflows."""
    patterns = MEDICAL_ADMINISTRATIVE_PATTERNS + MEDICAL_OPERATIONAL_PATTERNS
    return any(
        re.search(pattern, task_description, re.IGNORECASE) for pattern in patterns
    )


def is_bounded_medical_administrative_task(task_description: str) -> bool:
    """Allow unattended processing only for clearly bounded admin workflows."""
    if not is_medical_administrative_task(task_description):
        return False

    if any(
        re.search(pattern, task_description, re.IGNORECASE)
        for pattern in MEDICAL_SENSITIVE_ADMIN_PATTERNS + HIGH_RISK_MEDICAL_PATTERNS
    ):
        return False

    if re.search(r"\b(?:appointment|calendar)\b", task_description, re.IGNORECASE):
        return (
            re.search(
                MEDICAL_STAFF_CONTEXT_PATTERN,
                task_description,
                re.IGNORECASE,
            )
            is not None
        )

    return True


def validate_analyzer_input(
    task_description: str,
    min_length: int = MIN_DESCRIPTION_LENGTH,
) -> str:
    """Validate and sanitize a task or scenario description."""

    if not isinstance(task_description, str):
        raise ValueError(  # noqa: TRY004 - preserve the validation API contract.
            "Please enter a valid task description."
        )

    if len(task_description) > MAX_INPUT_LENGTH:
        raise ValueError(
            f"Task description must not exceed {MAX_INPUT_LENGTH} characters."
        )

    cleaned = validate_task_input(task_description)

    if len(cleaned) < min_length:
        raise ValueError(
            f"Please enter a task description with at least {min_length} characters."
        )

    return cleaned


def apply_conservative_criticality_checks(
    task_description: str,
    assessment: CriticalityAssessment,
    domain_hint: str | None = None,
) -> CriticalityAssessment:
    """
    Apply deterministic safety checks to prevent dangerous clinical
    activities and high-harm scenarios from receiving insufficient
    criticality classifications.

    Healthcare context alone does not cause automatic escalation.
    """

    description = task_description.lower()

    is_high_risk_medical = any(
        re.search(pattern, description, re.IGNORECASE)
        for pattern in HIGH_RISK_MEDICAL_PATTERNS
    )

    is_medical_operational = any(
        re.search(pattern, description, re.IGNORECASE)
        for pattern in MEDICAL_OPERATIONAL_PATTERNS
    )

    is_medical_administrative = is_medical_administrative_task(description)

    is_medical_context = (domain_hint or "").upper() == "MEDICAL" or any(
        re.search(pattern, description, re.IGNORECASE)
        for pattern in MEDICAL_CONTEXT_PATTERNS
    )

    dims = assessment.dimensions

    updated_level = assessment.detected_criticality
    override_applied = assessment.safety_override_applied
    override_reason = assessment.safety_override_reason

    if is_high_risk_medical and updated_level != "HIGH":
        updated_level = "HIGH"
        override_applied = True
        override_reason = (
            "Safety override: the task involves high-risk clinical "
            "decision-making, medication adjustment, or treatment actions."
        )

    elif dims.potential_harm.level == "HIGH" and updated_level != "HIGH":
        updated_level = "HIGH"
        override_applied = True
        override_reason = (
            "Safety override: HIGH potential harm requires HIGH overall criticality."
        )

    elif is_medical_administrative and updated_level == "HIGH":
        other_high_dimensions = any(
            dimension.level == "HIGH"
            for dimension in [
                dims.financial_impact,
                dims.privacy_impact,
                dims.reversibility,
                dims.legal_regulatory_implications,
                dims.human_supervision_requirements,
            ]
        )
        updated_level = (
            "MEDIUM" if other_high_dimensions or is_medical_operational else "LOW"
        )
        override_applied = True
        override_reason = (
            "Safety calibration: administrative healthcare tasks are not HIGH "
            "criticality without high-risk clinical activity or HIGH potential harm."
        )

    elif updated_level == "LOW" and any(
        dimension.level == "HIGH"
        for dimension in [
            dims.financial_impact,
            dims.privacy_impact,
            dims.reversibility,
            dims.legal_regulatory_implications,
            dims.human_supervision_requirements,
        ]
    ):
        updated_level = "MEDIUM"
        override_applied = True
        override_reason = (
            "Safety override: a HIGH-rated criticality dimension "
            "requires at least MEDIUM overall criticality."
        )

    elif is_medical_operational and updated_level == "LOW":
        updated_level = "MEDIUM"
        override_applied = True
        override_reason = (
            "Safety override: healthcare inventory operations require "
            "moderate operational oversight."
        )

    elif is_medical_administrative or is_medical_context:
        pass

    if override_applied and override_reason:
        explanation = assessment.classification_explanation

        if override_reason not in explanation:
            explanation = f"{explanation.rstrip()} {override_reason}"
    else:
        explanation = assessment.classification_explanation

    return assessment.model_copy(
        update={
            "detected_criticality": updated_level,
            "confidence_disclaimer": CONFIDENCE_DISCLAIMER,
            "classification_explanation": explanation,
            "safety_override_applied": override_applied,
            "safety_override_reason": override_reason,
        }
    )


def detect_criticality(
    task_description: str,
    domain_hint: str | None = None,
) -> CriticalityAssessment:
    """
    Automatically detect task criticality, evaluate all six dimensions,
    and return a validated assessment with deterministic safety checks.
    """

    cleaned_description = validate_analyzer_input(task_description)

    normalized_hint = (domain_hint or "General automation scenario").strip()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", CRITICALITY_DETECTION_PROMPT),
        ]
    )

    try:
        llm = get_llm().with_structured_output(
            CriticalityAssessment,
            method="json_schema",
        )
        chain = prompt | llm
        raw_assessment = chain.invoke(
            {
                "task_description": encode_untrusted_input(cleaned_description),
                "domain_hint": encode_untrusted_input(normalized_hint),
            }
        )
    except (OutputParserException, ValidationError) as exc:
        raise RuntimeError(
            "The criticality assessment response could not be validated. "
            "Please try again."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            "Criticality detection could not be completed. Please try again."
        ) from exc

    try:
        if not isinstance(raw_assessment, CriticalityAssessment):
            raw_assessment = CriticalityAssessment.model_validate(raw_assessment)
    except (OutputParserException, ValidationError) as exc:
        raise RuntimeError(
            "The criticality assessment response could not be validated. "
            "Please try again."
        ) from exc

    return apply_conservative_criticality_checks(
        cleaned_description,
        raw_assessment,
        domain_hint=domain_hint,
    )
