from pathlib import Path
import os

from dotenv import load_dotenv


# Locate the project root directory
BASE_DIR = Path(__file__).resolve().parent

# Load environment variables from the project's .env file
load_dotenv(BASE_DIR / ".env")


def _streamlit_secret(name: str) -> str:
    """Read an optional Streamlit secret without failing outside Streamlit."""
    try:
        import streamlit as st
        from streamlit.errors import StreamlitSecretNotFoundError
    except ImportError:
        return ""

    try:
        value = st.secrets.get(name, "")
    except StreamlitSecretNotFoundError:
        return ""
    return str(value).strip() if value else ""


# Gemini configuration
GOOGLE_API_KEY = (
    os.getenv("GOOGLE_API_KEY", "").strip()
    or _streamlit_secret("GOOGLE_API_KEY")
)
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
).strip()


# Application configuration
try:
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.1"))
    MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
except ValueError as exc:
    raise RuntimeError(
        "TEMPERATURE must be a number and MAX_RETRIES must be an integer."
    ) from exc


# Validate non-secret configuration at import time.
if not 0.0 <= TEMPERATURE <= 2.0:
    raise RuntimeError("TEMPERATURE must be between 0.0 and 2.0.")

if MAX_RETRIES < 0:
    raise RuntimeError("MAX_RETRIES cannot be negative.")