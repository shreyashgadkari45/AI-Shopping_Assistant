import os
import streamlit as st


def get_api_key() -> str:
    """Read the Groq API key from Streamlit secrets first, then fall back to environment variable."""
    try:
        key = st.secrets.get("GROQ_API_KEY", "").strip()
        if key and key != "paste-your-api-key-here":
            return key
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "").strip()


__all__ = ["get_api_key"]
