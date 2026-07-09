"""Deterministic FAISS RAG injected into the Pipecat LLM context each turn."""

from __future__ import annotations

import asyncio

from loguru import logger

from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from config import TOP_K_RESULTS
from rag.retrieve import retrieve_solutions
from utils.helpers import log_event


def build_context_note(matches: list[dict]) -> str:
    """Format retrieved KB solutions into an Arabic system note for the LLM."""
    if not matches:
        return "مفيش حلول داخلية مطابقة للمشكلة دي. اطلب من الموظف يوضّح تفاصيل أكتر قبل ما يدّي حل للعميل."
    lines = ["دي حلول داخلية ليها علاقة بالمشكلة، اعتمد عليها كأساس:"]
    for idx, match in enumerate(matches, start=1):
        record = match.get("record", {})
        steps = " | ".join(record.get("steps", []) or [])
        lines.append(
            f"[{idx}] المشكلة: {record.get('problem', '')} | "
            f"التصنيف: {record.get('category', '')} | "
            f"الخطوات: {steps} | "
            f"رد مقترح للعميل: {record.get('agent_response', '')}"
        )
    return "\n".join(lines)


class KBRetrievalProcessor(FrameProcessor):
    """On each final transcription, retrieve KB solutions and inject them into the context."""

    def __init__(self, context: LLMContext, top_k: int = TOP_K_RESULTS, **kwargs):
        super().__init__(**kwargs)
        self._context = context
        self._top_k = top_k
        self.last_matches: list[dict] = []
        self._kb_message: dict | None = None

    async def _handle_transcription(self, text: str) -> list[dict]:
        # retrieve_solutions is blocking (FAISS + embedding), so run it off the event loop.
        matches = await asyncio.to_thread(retrieve_solutions, text, self._top_k)
        self.last_matches = matches
        note = build_context_note(matches)
        # Keep only ONE KB note in the context (the latest), placed as the last
        # message so it sits right before the incoming user turn — otherwise a
        # new system note would be appended every turn, growing the context
        # unboundedly over a multi-turn call.
        messages = [m for m in self._context.get_messages() if m is not self._kb_message]
        self._kb_message = {"role": "system", "content": note}
        messages.append(self._kb_message)
        self._context.set_messages(messages)
        log_event("kb_retrieved", {"query": text[:120], "matches": len(matches)})
        return matches

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame) and frame.text and frame.text.strip():
            try:
                await self._handle_transcription(frame.text.strip())
            except Exception as exc:  # never break the audio pipeline on a retrieval error
                logger.error(f"KB retrieval failed: {exc}")
        await self.push_frame(frame, direction)
