"""Configure and cache the Gemini client used for structured analyses."""

from functools import lru_cache

from langchain_google_genai import ChatGoogleGenerativeAI

from config import (
    GEMINI_MODEL,
    GOOGLE_API_KEY,
    MAX_RETRIES,
)

REQUEST_TIMEOUT = 60


class MissingAPIKeyError(RuntimeError):
    """Raised when a Gemini client is requested without configured credentials."""


@lru_cache(maxsize=1)
def get_llm() -> ChatGoogleGenerativeAI:
    """
    Create and cache one configured Gemini client.

    Reuses the client across analysis requests while ensuring
    individual analysis results are never cached.
    """

    if not GOOGLE_API_KEY:
        raise MissingAPIKeyError(
            "Gemini API key is not configured. Set GOOGLE_API_KEY in the "
            "environment or Streamlit secrets."
        )

    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        api_key=GOOGLE_API_KEY,
        retries=MAX_RETRIES,
        request_timeout=REQUEST_TIMEOUT,
    )
