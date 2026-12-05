from pydantic import ValidationError

from utils.logger import setup_logger


logger = setup_logger()


_SAFE_VALIDATION_MESSAGES = {
    "Task description cannot be empty.",
    "Task description contains no valid text.",
    "Please enter a task description with at least 10 characters.",
    "Task description must not exceed 5000 characters.",
    "Task description cannot exceed 5000 characters.",
    "Invalid criticality level.",
    "Criticality must be LOW, MEDIUM, or HIGH.",
}


def _classify_error_category(error: Exception) -> str:
    """Classify an exception into a safe, non-sensitive error category."""
    current: Exception | None = error
    seen: set[int] = set()
    category = "unexpected"

    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ValidationError):
            return "validation_error"
        if isinstance(current, (ValueError, TypeError)):
            return "input_error"
        if isinstance(current, TimeoutError):
            return "timeout"
        if isinstance(current, ConnectionError):
            return "network"

        error_type = type(current).__name__.lower()
        raw_msg = str(current).lower()
        if "missingapikeyerror" in error_type or "gemini api key is not configured" in raw_msg:
            return "missing_api_key"
        if (
            "503" in raw_msg
            or "unavailable" in raw_msg
            or "overloaded" in raw_msg
            or "serviceunavailable" in error_type
        ):
            return "service_unavailable"
        if (
            "429" in raw_msg
            or "quota" in raw_msg
            or "resource_exhausted" in raw_msg
            or "resourceexhausted" in error_type
            or "rate limit" in raw_msg
        ):
            return "quota_exceeded"
        if any(
            token in raw_msg
            for token in ("401", "403", "unauthenticated", "permission_denied", "api key", "api_key")
        ):
            return "auth_error"
        if any(
            token in error_type
            for token in ("timeout", "connect", "network", "http", "socket")
        ) or any(
            token in raw_msg
            for token in ("timed out", "timeout", "connection", "network", "name resolution", "ssl")
        ):
            return "network"

        current = current.__cause__ or current.__context__

    return category


def get_safe_error_message(error: Exception, operation: str) -> str:
    """
    Log non-sensitive failure metadata and return a user-friendly error message.

    Never exposes raw exception details, API keys, stack traces, or user inputs.
    """
    category = _classify_error_category(error)

    logger.error(
        "Operation failed: %s | Error type: %s | Category: %s",
        operation,
        type(error).__name__,
        category,
    )

    if category == "input_error":
        msg = str(error).strip()
        if msg in _SAFE_VALIDATION_MESSAGES:
            return msg
        return "Please enter a valid task description."

    if category == "validation_error":
        return "Unable to generate the report due to an unexpected response format. Please try again."

    if category == "service_unavailable":
        return "Gemini is temporarily unavailable. Please wait and try again."

    if category == "quota_exceeded":
        return "The Gemini API quota or rate limit was exceeded. Please wait a moment and try again."

    if category in {"network", "timeout"}:
        return "Unable to connect to the AI service due to a network or timeout error. Please try again."

    if category == "auth_error":
        return "Unable to authenticate with the AI service. Please verify your configuration."

    if category == "missing_api_key":
        return (
            "Gemini API key is not configured. Set GOOGLE_API_KEY in the "
            "environment or Streamlit secrets."
        )

    if "pdf" in operation.lower():
        return "Unable to generate the PDF report. Please try again."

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