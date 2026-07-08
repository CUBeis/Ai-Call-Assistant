"""Tests for the KB retrieval processor and its context-note formatter."""

import pytest

from pipecat.processors.aggregators.llm_context import LLMContext

from pipecat_ext import kb_processor
from pipecat_ext.kb_processor import KBRetrievalProcessor, build_context_note

_FAKE_MATCHES = [
    {
        "score": 0.9,
        "confidence": 0.95,
        "record": {
            "problem": "النت بطيء جدا",
            "category": "Internet",
            "steps": ["اعمل restart للراوتر", "راجع الباقة"],
            "agent_response": "خلينا نجرب restart للراوتر",
        },
        "text": "...",
    }
]


def test_build_context_note_with_matches_includes_problem_and_header():
    note = build_context_note(_FAKE_MATCHES)
    assert "حلول داخلية" in note
    assert "النت بطيء جدا" in note
    assert "restart للراوتر" in note


def test_build_context_note_empty_returns_fallback():
    note = build_context_note([])
    assert "لا توجد حلول داخلية" in note


async def test_handle_transcription_injects_system_message(monkeypatch):
    monkeypatch.setattr(kb_processor, "retrieve_solutions", lambda text, top_k: _FAKE_MATCHES)
    context = LLMContext(messages=[{"role": "system", "content": "persona"}])
    processor = KBRetrievalProcessor(context, top_k=3)

    matches = await processor._handle_transcription("النت بطيء")

    assert matches == _FAKE_MATCHES
    assert processor.last_matches == _FAKE_MATCHES
    msgs = context.messages
    assert msgs[-1]["role"] == "system"
    assert "النت بطيء جدا" in msgs[-1]["content"]
