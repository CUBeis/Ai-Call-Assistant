"""Tests for the KB retrieval processor and its context-note formatter."""

from pipecat.frames.frames import TranscriptionFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import run_test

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
    assert "مفيش حلول داخلية" in note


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


_SECOND_MATCHES = [
    {
        "score": 0.8,
        "confidence": 0.85,
        "record": {
            "problem": "الفاتورة غلط",
            "category": "Billing",
            "steps": ["راجع تفاصيل الفاتورة"],
            "agent_response": "هنراجع الفاتورة ونرد عليك",
        },
        "text": "...",
    }
]


async def test_handle_transcription_prunes_previous_kb_note(monkeypatch):
    call_results = [_FAKE_MATCHES, _SECOND_MATCHES]
    monkeypatch.setattr(
        kb_processor, "retrieve_solutions", lambda text, top_k: call_results.pop(0)
    )
    context = LLMContext(messages=[{"role": "system", "content": "persona"}])
    processor = KBRetrievalProcessor(context, top_k=3)

    await processor._handle_transcription("النت بطيء")
    await processor._handle_transcription("مشكلة في الفاتورة")

    system_notes = [
        m
        for m in context.get_messages()
        if m["role"] == "system" and m["content"] != "persona"
    ]
    assert len(system_notes) == 1
    assert "الفاتورة غلط" in system_notes[0]["content"]
    assert "النت بطيء جدا" not in system_notes[0]["content"]


def _kb_notes(context: LLMContext) -> list[dict]:
    return [m for m in context.get_messages() if m["role"] == "system" and m["content"] != "persona"]


async def test_process_frame_pushes_and_injects_kb_note_for_real_transcription(monkeypatch):
    monkeypatch.setattr(kb_processor, "retrieve_solutions", lambda text, top_k: _FAKE_MATCHES)
    context = LLMContext(messages=[{"role": "system", "content": "persona"}])
    processor = KBRetrievalProcessor(context, top_k=3)
    frame = TranscriptionFrame(text="النت بطيء", user_id="user-1", timestamp="2026-07-09T00:00:00Z")

    down, _up = await run_test(processor, frames_to_send=[frame])

    assert any(isinstance(f, TranscriptionFrame) and f.text == "النت بطيء" for f in down)
    notes = _kb_notes(context)
    assert len(notes) == 1
    assert "النت بطيء جدا" in notes[0]["content"]


async def test_process_frame_skips_retrieval_for_blank_transcription(monkeypatch):
    called = {"value": False}

    def _fake_retrieve(text, top_k):
        called["value"] = True
        return _FAKE_MATCHES

    monkeypatch.setattr(kb_processor, "retrieve_solutions", _fake_retrieve)
    context = LLMContext(messages=[{"role": "system", "content": "persona"}])
    processor = KBRetrievalProcessor(context, top_k=3)
    frame = TranscriptionFrame(text="   ", user_id="user-1", timestamp="2026-07-09T00:00:00Z")

    down, _up = await run_test(processor, frames_to_send=[frame])

    assert any(isinstance(f, TranscriptionFrame) and f.text == "   " for f in down)
    assert called["value"] is False
    assert _kb_notes(context) == []


async def test_process_frame_swallows_retrieval_error_and_still_pushes_frame(monkeypatch):
    def _raise(text, top_k):
        raise RuntimeError("boom")

    monkeypatch.setattr(kb_processor, "retrieve_solutions", _raise)
    context = LLMContext(messages=[{"role": "system", "content": "persona"}])
    processor = KBRetrievalProcessor(context, top_k=3)
    frame = TranscriptionFrame(text="النت بطيء", user_id="user-1", timestamp="2026-07-09T00:00:00Z")

    down, _up = await run_test(processor, frames_to_send=[frame])

    assert any(isinstance(f, TranscriptionFrame) and f.text == "النت بطيء" for f in down)
    assert _kb_notes(context) == []
