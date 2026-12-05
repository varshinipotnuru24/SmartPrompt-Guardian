"""Coordinate the legacy Guardian workflow with centralized error handling."""

import logging

from security.input_validator import validate_task_input
from security.safety_guard import apply_safety_guard
from services.automation_engine import determine_automation_mode
from services.classifier import classify_task
from services.mitigation_engine import generate_mitigation_plan
from services.risk_analyzer import analyze_risks
from utils.error_handler import handle_error
from utils.logger import setup_logger

logger: logging.Logger = setup_logger()


def run_guardian(task_description: str) -> dict[str, object]:
    """
    Execute the complete SmartPrompt Guardian workflow
    with centralized error handling and logging.
    """

    try:
        logger.info("Starting task analysis")

        # Step 1: Validate input
        task_description = validate_task_input(task_description)

        # Step 2: Classify task
        analysis = classify_task(task_description)

        # Step 3: Apply independent safety checks
        safety_result = apply_safety_guard(task_description, analysis)

        # Step 4: Enforce safety overrides
        if safety_result["effective_criticality"] == "HIGH":
            analysis = analysis.model_copy(
                update={
                    "criticality": "HIGH",
                    "human_oversight_required": True,
                    "oversight_reason": safety_result["safety_message"],
                }
            )

        # Step 5: Analyse risks
        risk_result = analyze_risks(analysis)

        # Step 6: Determine automation mode
        automation_result = determine_automation_mode(analysis)

        # Step 7: Generate mitigation plan
        mitigation_result = generate_mitigation_plan(analysis)

        logger.info("Task analysis completed. Criticality: %s", analysis.criticality)

        return {
            "success": True,
            "task_description": task_description,
            "task_analysis": analysis.model_dump(),
            "safety_assessment": safety_result,
            "risk_assessment": risk_result,
            "automation_assessment": automation_result,
            "mitigation_plan": mitigation_result,
        }

    except Exception as error:  # noqa: BLE001 - sanitize workflow errors.
        return handle_error(error, "Guardian Workflow")
