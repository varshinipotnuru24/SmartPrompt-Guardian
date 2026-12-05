"""Classify application failures and return sanitized user messages."""

import logging
import re

from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from utils.logger import setup_logger

logger: logging.Logger = setup_logger()


_SAFE_VALIDATION_MESSAGES: set[str] = {
    "Task description must be a string.",
    "Prompt input must be a string.",
    "Task description cannot be empty.",
    "Task description contains no valid text.",
    "Please enter a valid task description.",
    "Please enter a valid scenario description.",
    "Please enter a task description with at least 10 characters.",
    "Task description must not exceed 5000 characters.",
    "Task description cannot exceed 5000 characters.",
    "Invalid criticality level.",
    "Criticality must be LOW, MEDIUM, or HIGH.",
    "Criticality level must be LOW, MEDIUM, or HIGH.",
}


def _safe_input_message(error: Exception) -> str | None:
    """Return a known-safe validation message from an exception chain."""
    current: Exception | None = error
    seen: set[int] = set()

    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (ValueError, TypeError)):
            message = str(current).strip()
            if message in _SAFE_VALIDATION_MESSAGES or re.fullmatch(
                r"Please enter a task description with at least \d+ characters\.",
                message,
            ):
                return message
            if re.fullmatch(
                r"Task description (?:must not|cannot) exceed \d+ characters\.",
                message,
            ):
                return message
        current = current.__cause__ or current.__context__

    return None


def _exception_type_chain(error: Exception) -> str:
    """Describe exception classes without logging potentially sensitive messages."""
    names: list[str] = []
    current: Exception | None = error
    seen: set[int] = set()

    while current is not None and id(current) not in seen and len(names) < 5:
        seen.add(id(current))
        names.append(type(current).__name__)
        current = current.__cause__ or current.__context__

    return " -> ".join(names)


def _classify_error_category(error: Exception) -> str:
    """Classify an exception into a safe, non-sensitive error category."""
    current: Exception | None = error
    seen: set[int] = set()
    fallback_category = "unexpected"

    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (OutputParserException, ValidationError)):
            fallback_category = "validation_error"
            current = current.__cause__ or current.__context__
            continue

        error_type = type(current).__name__.lower()
        raw_msg = str(current).lower()
        if (
            "missingapikeyerror" in error_type
            or "gemini api key is not configured" in raw_msg
        ):
            return "missing_api_key"
        if (
            "429" in raw_msg
            or "quota" in raw_msg
            or "resource_exhausted" in raw_msg
            or "resourceexhausted" in error_type
            or "rate limit" in raw_msg
            or "ratelimit" in error_type
            or "toomanyrequests" in error_type
            or "quotaexceeded" in error_type
        ):
            return "quota_exceeded"
        if any(
            token in raw_msg
            for token in (
                "401",
                "403",
                "unauthenticated",
                "permission_denied",
                "api key",
                "api_key",
            )
        ) or any(
            token in error_type
            for token in (
                "invalidapikey",
                "unauthenticated",
                "permissiondenied",
                "authenticationerror",
                "unauthorized",
            )
        ):
            return "auth_error"
        if (
            "503" in raw_msg
            or "unavailable" in raw_msg
            or "overloaded" in raw_msg
            or any(
                token in error_type
                for token in (
                    "serviceunavailable",
                    "internalservererror",
                    "badgateway",
                )
            )
        ):
            return "service_unavailable"
        if (
            isinstance(current, TimeoutError)
            or any(token in error_type for token in ("timeout", "deadlineexceeded"))
            or any(
                token in raw_msg
                for token in ("timed out", "timeout", "deadline exceeded")
            )
        ):
            return "timeout"
        if isinstance(current, ConnectionError):
            return "network"
        if any(
            token in error_type for token in ("connect", "network", "http", "socket")
        ) or any(
            token in raw_msg
            for token in (
                "connection",
                "network",
                "name resolution",
                "ssl",
            )
        ):
            return "network"

        if (
            fallback_category == "unexpected"
            and _safe_input_message(current) is not None
        ):
            fallback_category = "input_error"

        current = current.__cause__ or current.__context__

    return fallback_category


def get_safe_error_message(error: Exception, operation: str) -> str:
    """
    Log non-sensitive failure metadata and return a user-friendly error message.

    Never exposes raw exception details, API keys, stack traces, or user inputs.
    """
    category = _classify_error_category(error)

    logger.error(
        "Operation failed: %s | Error chain: %s | Category: %s",
        operation,
        _exception_type_chain(error),
        category,
    )

    if category == "missing_api_key":
        return (
            "Gemini API key is not configured. Set GOOGLE_API_KEY in the "
            "environment or Streamlit secrets."
        )

    if category == "auth_error":
        return (
            "Unable to authenticate with the AI service. "
            "Please verify your configuration."
        )

    if category == "service_unavailable":
        return "Gemini is temporarily unavailable. Please wait and try again."

    if category == "quota_exceeded":
        return (
            "The Gemini API quota or rate limit was exceeded. "
            "Please wait a moment and try again."
        )

    if category in {"network", "timeout"}:
        return (
            "Unable to connect to the AI service due to a network or timeout error. "
            "Please try again."
        )

    if "pdf" in operation.lower():
        return "Unable to generate the PDF report. Please try again."

    if category == "input_error":
        message = _safe_input_message(error)
        if message is not None:
            return message
        return "Please enter a valid task description."

    if category == "validation_error":
        return (
            "Unable to generate the report due to an unexpected response format. "
            "Please try again."
        )

    return "Unable to generate the report. Please try again."


def handle_error(error: Exception, operation: str) -> dict[str, bool | str]:
    """
    Handle application errors and return a safe error response.
    """

    message = get_safe_error_message(error, operation)

    return {
        "success": False,
        "operation": operation,
        "error_type": type(error).__name__,
        "message": message,
    }
