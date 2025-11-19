"""
Demonstrates how to load the Gemini API key without hardcoding it.

Run with:
    streamlit run secure_key_example.py

Ensure either:
1. `.streamlit/secrets.toml` contains:
       [general]
       GOOGLE_API_KEY = "your-real-key"
2. Or an environment variable GOOGLE_API_KEY is exported before running.
"""

from __future__ import annotations

import os
from typing import Tuple

import streamlit as st

try:
    import google.generativeai as genai
except ImportError as exc:
    raise SystemExit(
        "google-generativeai is required. Install with `pip install google-generativeai`."
    ) from exc


def load_api_key() -> str:
    """Return the API key from Streamlit secrets or environment variables."""
    secret_value = st.secrets.get("GOOGLE_API_KEY") if "GOOGLE_API_KEY" in st.secrets else None

    if secret_value:
        return secret_value

    env_value = os.environ.get("GOOGLE_API_KEY")
    if env_value:
        return env_value

    raise RuntimeError(
        "Missing GOOGLE_API_KEY. Add it to .streamlit/secrets.toml or export the env var."
    )


def configure_ai() -> Tuple[genai.GenerativeModel, bool]:
    """Configure Gemini with the securely loaded key."""
    api_key = load_api_key()
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("models/gemini-2.5-flash")
        # Optional: lightweight health check
        model.generate_content("ping")
        return model, True
    except Exception as err:  # noqa: BLE001
        st.error(f"Failed to configure Gemini: {err}")
        return None, False


def main() -> None:
    """Minimal Streamlit UI to prove the setup works."""
    st.set_page_config(page_title="Secure Gemini Key Demo", page_icon="🔐")
    st.title("🔐 Secure Gemini Key Demo")
    st.write(
        "This page reads `GOOGLE_API_KEY` from `st.secrets` or the environment and "
        "instantiates the Gemini client without ever hardcoding the key."
    )

    with st.spinner("Configuring Gemini..."):
        model, ok = configure_ai()

    if not ok:
        st.stop()

    prompt = st.text_input("Try a quick prompt", value="Summarize why safe key storage matters.")
    if st.button("Ask Gemini", type="primary"):
        with st.spinner("Calling Gemini securely..."):
            response = model.generate_content(prompt)
        st.success("Response received:")
        st.write(response.text.strip())


if __name__ == "__main__":
    main()


