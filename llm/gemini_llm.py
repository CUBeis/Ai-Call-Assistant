"""LangChain + Google Gemini for call center assistance (API key from env)."""

from __future__ import annotations

import os
import re
import time
from functools import lru_cache
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from config import GEMINI_MODEL


SYSTEM_PROMPT = """
You are a Vodafone call center assistant helping agents.
Given the customer's issue and internal solutions, provide:
1. Best solution
2. Step-by-step fix
3. What the agent should say in Egyptian Arabic

Rules:
- Use only the provided context when possible.
- Keep tone professional and practical.
- If confidence is low, ask the agent to verify details.
- Output in Arabic, with clear bullet points.
""".strip()


def _api_key() -> str:
    key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        raise RuntimeError(
            "Set GOOGLE_API_KEY or GEMINI_API_KEY in the environment to use Gemini. "
            "Example (PowerShell): $env:GOOGLE_API_KEY='your_key_here'"
        )
    return key


@lru_cache(maxsize=1)
def get_gemini_chat_model() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=_api_key(),
        temperature=0.2,
        max_output_tokens=512,
    )


def _retry_delay_seconds(error: BaseException) -> float | None:
    text = str(error)
    m = re.search(r"retry in ([0-9.]+)s", text, re.IGNORECASE)
    if m:
        return min(float(m.group(1)) + 1.0, 120.0)
    if "429" in text or "quota" in text.lower() or "Resource exhausted" in text:
        return 35.0
    return None


def _trim_context_for_quota(text: str, max_chars: int = 6000) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 20] + "\n...(trimmed for API size)"


def generate_agent_suggestion(
    issue_text: str,
    retrieved_context: str,
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    history_text = ""
    if chat_history:
        history_lines = []
        for turn in chat_history[-4:]:
            role = turn.get("role", "agent")
            content = turn.get("content", "")
            history_lines.append(f"{role}: {content}")
        history_text = "\n".join(history_lines)

    retrieved_context = _trim_context_for_quota(retrieved_context)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                (
                    "Customer issue:\n{issue}\n\n"
                    "Retrieved internal context:\n{context}\n\n"
                    "Recent call history:\n{history}\n\n"
                    "Respond with:\n"
                    "- Best solution\n"
                    "- Step-by-step fix\n"
                    "- What the agent should say in Egyptian Arabic"
                ),
            ),
        ]
    )

    chain = prompt | get_gemini_chat_model() | StrOutputParser()
    for attempt in range(4):
        try:
            return chain.invoke({"issue": issue_text, "context": retrieved_context, "history": history_text})
        except Exception as err:
            wait = _retry_delay_seconds(err)
            if wait is None or attempt == 3:
                raise
            time.sleep(wait)
