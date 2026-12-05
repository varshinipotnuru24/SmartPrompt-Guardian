"""Validate and safely encode untrusted task descriptions."""

import json
import re

MAX_INPUT_LENGTH = 5000


def validate_task_input(task_description: str) -> str:
    """
    Validate and sanitize user-provided task descriptions.
    """

    if not isinstance(task_description, str):
        raise TypeError("Task description must be a string.")

    task_description = task_description.strip()

    if not task_description:
        raise ValueError("Task description cannot be empty.")

    if len(task_description) > MAX_INPUT_LENGTH:
        raise ValueError(
            f"Task description cannot exceed {MAX_INPUT_LENGTH} characters."
        )

    # Remove null bytes and unwanted control characters
    task_description = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", task_description)

    if not task_description:
        raise ValueError("Task description contains no valid text.")

    return task_description


def encode_untrusted_input(value: str) -> str:
    """Encode validated user text as JSON data before prompt interpolation."""
    if not isinstance(value, str):
        raise TypeError("Prompt input must be a string.")
    return json.dumps(value, ensure_ascii=True)
