"""Streamlit UI for local AI Call Center Assistant."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path


def _load_local_secrets_into_env() -> None:
    """Read .streamlit/secrets.toml without triggering Streamlit when the file is absent."""
    for secrets_path in (
        Path(__file__).resolve().parent / ".streamlit" / "secrets.toml",
        Path.home() / ".streamlit" / "secrets.toml",
    ):
        if not secrets_path.is_file():
            continue
        with secrets_path.open("rb") as handle:
            data = tomllib.load(handle)
        if "GOOGLE_API_KEY" in data and not os.environ.get("GOOGLE_API_KEY"):
            os.environ["GOOGLE_API_KEY"] = str(data["GOOGLE_API_KEY"])
        if "GEMINI_API_KEY" in data and not os.environ.get("GEMINI_API_KEY"):
            os.environ["GEMINI_API_KEY"] = str(data["GEMINI_API_KEY"])
        if "GEMINI_MODEL" in data and not os.environ.get("GEMINI_MODEL"):
            os.environ["GEMINI_MODEL"] = str(data["GEMINI_MODEL"])
        break


_load_local_secrets_into_env()

import streamlit as st

from config import GEMINI_MODEL
from main import bootstrap, run_pipeline

st.set_page_config(page_title="AI Call Center Assistant", page_icon="phone", layout="wide")


@st.cache_resource
def initialize_app() -> bool:
    bootstrap()
    return True


def _extract_suffix(file_name: str | None) -> str:
    if not file_name:
        return ".wav"
    suffix = Path(file_name).suffix.strip()
    return suffix if suffix else ".wav"


def _render_retrieved_items(retrieved: list[dict]) -> None:
    if not retrieved:
        st.warning("No relevant solutions found.")
        return

    for idx, item in enumerate(retrieved, start=1):
        record = item["record"]
        with st.expander(
            f"Match {idx} | {record.get('category', 'General')} | confidence {item['confidence']:.2f}",
            expanded=(idx == 1),
        ):
            st.markdown(f"**Problem:** {record.get('problem', '')}")
            steps = record.get("steps", [])
            if steps:
                st.markdown("**Steps:**")
                for step in steps:
                    st.markdown(f"- {step}")
            if record.get("solution"):
                st.markdown(f"**Solution:** {record['solution']}")
            st.markdown(f"**Agent response hint:** {record.get('agent_response', '')}")


def main() -> None:
    initialize_app()
    st.title("AI Call Center Assistant (Local Prototype)")
    st.caption(f"Whisper + FAISS + LangChain + Google Gemini ({GEMINI_MODEL})")

    if "history" not in st.session_state:
        st.session_state.history = []

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1) Audio / Text Input")
        mic_audio = st.audio_input("Record customer call snippet")
        uploaded_audio = st.file_uploader("Or upload audio file", type=["wav", "mp3", "m4a", "ogg"])
        typed_issue = st.text_area(
            "Or write the issue manually",
            placeholder="مثال: العميل بيقول النت بطيء جدا من امبارح",
            height=120,
        )
        submit = st.button("Analyze Issue", type="primary", use_container_width=True)

    with col2:
        st.subheader("Conversation History")
        if st.session_state.history:
            for turn in st.session_state.history[-8:]:
                st.markdown(f"- **{turn['role']}**: {turn['content']}")
        else:
            st.info("No history yet.")
        if st.button("Clear History", use_container_width=True):
            st.session_state.history = []
            st.rerun()

    if submit:
        audio_bytes = None
        suffix = ".wav"

        if mic_audio is not None:
            audio_bytes = mic_audio.read()
            suffix = ".wav"
        elif uploaded_audio is not None:
            audio_bytes = uploaded_audio.read()
            suffix = _extract_suffix(uploaded_audio.name)

        if not audio_bytes and not typed_issue.strip():
            st.error("Please record/upload audio or type an issue.")
            return

        try:
            with st.spinner("Running STT + RAG + LLM..."):
                result = run_pipeline(
                    audio_bytes=audio_bytes,
                    text_issue=typed_issue.strip() or None,
                    audio_suffix=suffix,
                    history=st.session_state.history[-8:],
                )
        except Exception as exc:
            st.error(f"Pipeline error: {exc}")
            error_text = str(exc).lower()
            if "google_api_key" in error_text or "gemini_api_key" in error_text or "set google" in error_text:
                st.info(
                    "Set your API key in the environment before running Streamlit, e.g. "
                    "`$env:GOOGLE_API_KEY = '...'` in PowerShell (use a new key; never commit it)."
                )
            elif "404" in error_text and "model" in error_text:
                st.info(
                    "That model name is not available for your API key. Set `GEMINI_MODEL` in the environment "
                    "or in `.streamlit/secrets.toml` (e.g. `gemini-2.0-flash` or `gemini-2.5-flash`), then restart the app."
                )
            elif "429" in str(exc) or "quota" in error_text or "exceeded" in error_text:
                st.info(
                    "Gemini free-tier limit was hit (requests or tokens per minute/day). "
                    "Wait a minute and try again, use the app less often, shorten the text/audio, or enable "
                    "billing in Google AI / Cloud for higher limits. See: https://ai.google.dev/gemini-api/docs/rate-limits"
                )
            elif "ffmpeg" in error_text:
                st.info(
                    "If this error mentions FFmpeg, install FFmpeg and add it to PATH, then restart PowerShell."
                )
            return

        st.subheader("2) Transcription")
        st.write(result["issue_text"])
        st.caption(
            f"Detected language: {result['stt'].get('language', 'ar')} | "
            f"STT confidence: {result['stt'].get('confidence', 'n/a')}"
        )

        st.subheader("3) Retrieved Internal Solutions")
        _render_retrieved_items(result["retrieved"])

        st.subheader("4) Final AI Suggestion")
        st.markdown(result["suggestion"])

        st.session_state.history.append({"role": "customer_issue", "content": result["issue_text"]})
        st.session_state.history.append({"role": "assistant", "content": result["suggestion"][:400]})


if __name__ == "__main__":
    main()
