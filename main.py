"""Main orchestration pipeline for STT + RAG + LLM."""

from __future__ import annotations

from typing import Any

from llm.gemini_llm import generate_agent_suggestion
from rag.ingest import ingest_knowledge_base
from rag.retrieve import retrieve_solutions
from stt.whisper_stt import transcribe_audio
from utils.helpers import log_event, setup_logging, utc_timestamp


def bootstrap() -> None:
    """Initialize logging and KB index."""
    setup_logging()
    ingest_knowledge_base(force_rebuild=False)


def _format_retrieved_context(results: list[dict[str, Any]]) -> str:
    context_blocks: list[str] = []
    for idx, item in enumerate(results, start=1):
        record = item["record"]
        steps = record.get("steps", [])
        steps_text = "\n".join(f"- {step}" for step in steps)
        context_blocks.append(
            (
                f"[Solution {idx}] (score={item['score']:.3f}, confidence={item['confidence']:.2f})\n"
                f"Problem: {record.get('problem', '')}\n"
                f"Category: {record.get('category', '')}\n"
                f"Steps:\n{steps_text}\n"
                f"Suggested response: {record.get('agent_response', '')}"
            )
        )
    return "\n\n".join(context_blocks)


def run_pipeline(
    audio_bytes: bytes | None = None,
    text_issue: str | None = None,
    audio_suffix: str = ".wav",
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """
    Execute full flow:
    1) STT (if audio is provided)
    2) Retrieval
    3) LLM generation
    """
    if not audio_bytes and not text_issue:
        raise ValueError("Provide either audio_bytes or text_issue.")

    stt_result = {"text": text_issue or "", "language": "ar", "confidence": None}
    if audio_bytes:
        stt_result = transcribe_audio(audio_bytes, suffix=audio_suffix)

    final_issue_text = (text_issue or stt_result["text"]).strip()
    retrieved = retrieve_solutions(final_issue_text)
    context = _format_retrieved_context(retrieved)
    suggestion = generate_agent_suggestion(final_issue_text, context, chat_history=history)

    payload = {
        "timestamp": utc_timestamp(),
        "issue_text": final_issue_text,
        "stt": stt_result,
        "retrieved": retrieved,
        "suggestion": suggestion,
    }
    log_event("pipeline_completed", {"issue": final_issue_text[:120], "results": len(retrieved)})
    return payload
