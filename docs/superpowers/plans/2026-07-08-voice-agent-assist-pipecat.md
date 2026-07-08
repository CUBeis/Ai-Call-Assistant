# Real-time Voice Agent-Assist (Pipecat + NVIDIA GLM-5.2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Streamlit UI and Google Gemini LLM with a free, browser-based real-time voice agent-assist bot built on Pipecat, using local Whisper STT, FAISS RAG, NVIDIA NIM `z-ai/glm-5.2`, and an Egyptian-Arabic edge-tts voice.

**Architecture:** A Pipecat pipeline (`transport.input() → Whisper STT → KBRetrievalProcessor → user aggregator → NvidiaLLMService → EdgeTTSService → transport.output() → assistant aggregator`) runs behind Pipecat's SmallWebRTC transport. The agent talks in the browser; the bot transcribes locally, retrieves internal solutions from the existing FAISS index, injects them into the LLM context deterministically every turn, and speaks concise Egyptian-Arabic coaching back. The existing `rag/`, `config.py`, and `utils/helpers.py` are reused; the old request/response UI/LLM code is deleted.

**Tech Stack:** Python 3.13, `pipecat-ai==1.5.0` (extras: `webrtc,silero,whisper,runner`), `faster-whisper` (via whisper extra), `edge-tts`, `av` (PyAV, MP3→PCM decode), FAISS + sentence-transformers (existing), `pytest` + `pytest-asyncio`.

## Global Constraints

- **Pin `pipecat-ai==1.5.0`.** All imports/APIs in this plan are verified against this exact version; a different version may move symbols.
- **Python 3.13** (project venv is CPython 3.13).
- **All output spoken to the agent must be Egyptian Arabic (عامية مصرية)**, concise (2–4 short sentences), no markdown/emoji/bullets (it is read aloud).
- **Product framing is agent-assist:** the bot coaches the human agent (best fix + the exact phrase to say to the customer). It does NOT address the customer directly.
- **Free/local only:** local Whisper (faster-whisper), free edge-tts (no key), local FAISS, SmallWebRTC (no account). Only NVIDIA NIM (LLM) and edge-tts use the network, both free.
- **No system FFmpeg required:** faster-whisper and PyAV bundle their own decoders. Do not re-introduce an ffmpeg dependency.
- **Never commit secrets.** `NVIDIA_API_KEY` lives in `.env` (git-ignored). The key pasted in chat is compromised — the user must rotate it.
- **RAG is deterministic:** retrieve on every user turn and inject; do not use LLM tool-calling for retrieval.

---

## File Structure

**Created:**
- `bot.py` — Pipecat pipeline + SmallWebRTC runner entrypoint
- `pipecat_ext/__init__.py` — package marker
- `pipecat_ext/kb_processor.py` — `KBRetrievalProcessor` + `build_context_note()`
- `pipecat_ext/edge_tts.py` — `EdgeTTSService` + `decode_audio_to_pcm()`
- `.env.example` — documents required env vars
- `pytest.ini` — enables asyncio test mode
- `tests/__init__.py`
- `tests/test_env.py` — pinned-API + config smoke test
- `tests/test_kb_processor.py`
- `tests/test_edge_tts.py`

**Modified:**
- `config.py` — replace Gemini settings with NVIDIA/TTS/Whisper settings
- `requirements.txt` — swap dependency set
- `.gitignore` — ignore `.env`
- `README.md` — new run instructions

**Removed (clean repo):**
- `app.py` (Streamlit UI)
- `main.py` (old request/response orchestrator)
- `llm/gemini_llm.py` and the `llm/` package
- `stt/whisper_stt.py` and the `stt/` package

**Reused unchanged:** `rag/ingest.py`, `rag/retrieve.py`, `rag/vector_store.py`, `data/knowledge_base.json`, `utils/helpers.py`.

---

### Task 1: Project setup — dependencies, config, cleanup

**Files:**
- Modify: `requirements.txt`
- Modify: `config.py`
- Modify: `.gitignore`
- Create: `.env.example`
- Create: `pytest.ini`
- Create: `tests/__init__.py`
- Create: `tests/test_env.py`
- Delete: `app.py`, `main.py`, `llm/`, `stt/`

**Interfaces:**
- Produces (from `config.py`): `NVIDIA_API_KEY: str`, `NVIDIA_MODEL: str`, `TTS_VOICE: str`, `WHISPER_MODEL_SIZE: str`, and existing `TOP_K_RESULTS: int`, `EMBEDDING_MODEL_NAME`, `KNOWLEDGE_BASE_PATH`, `FAISS_INDEX_PATH`, `FAISS_METADATA_PATH`, `INDEX_DIR`, `LOG_FILE_PATH`.

- [ ] **Step 1: Replace `requirements.txt` with the new dependency set**

```text
pipecat-ai[webrtc,silero,whisper,runner]==1.5.0
edge-tts
av
faiss-cpu
sentence-transformers==3.0.1
numpy
pytest
pytest-asyncio
```

- [ ] **Step 2: Install dependencies**

Run: `pip install -r requirements.txt`
Expected: completes successfully. (First run also downloads model weights later; that's fine.)

- [ ] **Step 3: Rewrite `config.py`** (replace the Gemini block; keep paths/RAG settings)

```python
"""Central configuration for the AI Call Assistant (voice edition)."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"
INDEX_DIR = BASE_DIR / "data" / "faiss_index"

KNOWLEDGE_BASE_PATH = DATA_DIR / "knowledge_base.json"
FAISS_INDEX_PATH = INDEX_DIR / "kb.index"
FAISS_METADATA_PATH = INDEX_DIR / "kb_meta.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Speech-to-text: local faster-whisper via Pipecat. One of:
# tiny | base | small | medium | large | large_v3_turbo | distil_large_v2
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")

# LLM: NVIDIA NIM (OpenAI-compatible). Do not commit the key.
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "z-ai/glm-5.2")

# Text-to-speech: free Microsoft edge-tts. Egyptian-Arabic voices:
# ar-EG-SalmaNeural (female) | ar-EG-ShakirNeural (male)
TTS_VOICE = os.getenv("TTS_VOICE", "ar-EG-SalmaNeural")

TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "3"))
MAX_HISTORY_TURNS = 4
LOG_FILE_PATH = LOG_DIR / "assistant.log"
```

- [ ] **Step 4: Create `.env.example`**

```text
# NVIDIA NIM API key (required). Get one at https://build.nvidia.com/ . Never commit the real key.
NVIDIA_API_KEY=nvapi-your-key-here
# Optional overrides:
NVIDIA_MODEL=z-ai/glm-5.2
TTS_VOICE=ar-EG-SalmaNeural
WHISPER_MODEL_SIZE=base
```

- [ ] **Step 5: Add `.env` to `.gitignore`**

Append this line to `.gitignore`:

```text
.env
```

- [ ] **Step 6: Delete the old UI/LLM/STT code**

Run:
```bash
git rm app.py main.py llm/gemini_llm.py stt/whisper_stt.py
```
Then remove the now-empty package dirs if any files remain (e.g. `__pycache__`):
```bash
rm -rf llm stt
```
Expected: `llm/` and `stt/` no longer exist; `app.py` and `main.py` gone.

- [ ] **Step 7: Create `pytest.ini`** (auto async mode so tests need no per-test decorator)

```ini
[pytest]
asyncio_mode = auto
```

- [ ] **Step 8: Create `tests/__init__.py`** (empty file)

```python
```

- [ ] **Step 9: Write `tests/test_env.py`** — verifies the pinned Pipecat API surface and config

```python
"""Smoke test: the pinned pipecat 1.5.0 API surface resolves and config is sane."""


def test_pipecat_imports_resolve():
    # These imports must all succeed on pipecat-ai==1.5.0.
    from pipecat.pipeline.pipeline import Pipeline  # noqa: F401
    from pipecat.pipeline.worker import PipelineParams, PipelineWorker  # noqa: F401
    from pipecat.workers.runner import WorkerRunner  # noqa: F401
    from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: F401
    from pipecat.processors.aggregators.llm_response_universal import (  # noqa: F401
        LLMContextAggregatorPair,
        LLMUserAggregatorParams,
    )
    from pipecat.processors.frame_processor import (  # noqa: F401
        FrameDirection,
        FrameProcessor,
    )
    from pipecat.frames.frames import TranscriptionFrame  # noqa: F401
    from pipecat.services.nvidia.llm import NvidiaLLMService  # noqa: F401
    from pipecat.services.whisper.stt import Model, WhisperSTTService  # noqa: F401
    from pipecat.services.tts_service import TTSService  # noqa: F401
    from pipecat.audio.vad.silero import SileroVADAnalyzer  # noqa: F401


def test_config_defaults():
    import config

    assert config.NVIDIA_MODEL == "z-ai/glm-5.2"
    assert config.TTS_VOICE.startswith("ar-EG-")
    assert config.WHISPER_MODEL_SIZE in {
        "tiny", "base", "small", "medium", "large", "large_v3_turbo", "distil_large_v2",
    }
    assert config.TOP_K_RESULTS >= 1
```

- [ ] **Step 10: Run the smoke test**

Run: `pytest tests/test_env.py -v`
Expected: 2 passed. (If an import fails, the installed Pipecat version differs from 1.5.0 — reinstall the pinned version before continuing.)

- [ ] **Step 11: Commit**

```bash
git add requirements.txt config.py .env.example pytest.ini tests/__init__.py tests/test_env.py .gitignore
git commit -m "chore: swap deps to pipecat 1.5.0, rework config, remove Streamlit/Gemini/STT code"
```

---

### Task 2: KB retrieval processor

Deterministic RAG: on each final transcription, retrieve top-K KB solutions and inject them into the LLM context as a system message.

**Files:**
- Create: `pipecat_ext/__init__.py`
- Create: `pipecat_ext/kb_processor.py`
- Create: `tests/test_kb_processor.py`

**Interfaces:**
- Consumes: `rag.retrieve.retrieve_solutions(issue_text: str, top_k: int) -> list[dict]` where each dict has keys `score`, `confidence`, `record` (with `problem`, `category`, `steps`, `agent_response`), `text`. `config.TOP_K_RESULTS`. `utils.helpers.log_event`.
- Produces:
  - `build_context_note(matches: list[dict]) -> str`
  - `class KBRetrievalProcessor(FrameProcessor)` with `__init__(self, context: LLMContext, top_k: int = TOP_K_RESULTS, **kwargs)`, attribute `last_matches: list[dict]`, and coroutine `_handle_transcription(self, text: str) -> list[dict]`.

- [ ] **Step 1: Create `pipecat_ext/__init__.py`** (empty file)

```python
```

- [ ] **Step 2: Write the failing test `tests/test_kb_processor.py`**

```python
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
```

- [ ] **Step 3: Run the test to verify it fails**

Run: `pytest tests/test_kb_processor.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'pipecat_ext.kb_processor'`.

- [ ] **Step 4: Implement `pipecat_ext/kb_processor.py`**

```python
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
        return (
            "لا توجد حلول داخلية مطابقة لهذه المشكلة. "
            "اطلب من الموظف يوضّح تفاصيل أكتر قبل ما يدّي حل للعميل."
        )
    lines = ["حلول داخلية ذات صلة (اعتمد عليها كمصدر أساسي):"]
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

    async def _handle_transcription(self, text: str) -> list[dict]:
        # retrieve_solutions is blocking (FAISS + embedding), so run it off the event loop.
        matches = await asyncio.to_thread(retrieve_solutions, text, self._top_k)
        self.last_matches = matches
        self._context.add_message({"role": "system", "content": build_context_note(matches)})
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
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `pytest tests/test_kb_processor.py -v`
Expected: 3 passed. (The retrieval test is monkeypatched, so no FAISS index is required.)

- [ ] **Step 6: Commit**

```bash
git add pipecat_ext/__init__.py pipecat_ext/kb_processor.py tests/test_kb_processor.py
git commit -m "feat: add deterministic KB retrieval processor for the voice pipeline"
```

---

### Task 3: edge-tts voice service

Custom Pipecat `TTSService` that synthesizes Egyptian-Arabic speech with edge-tts and decodes the MP3 to PCM for the pipeline.

**Files:**
- Create: `pipecat_ext/edge_tts.py`
- Create: `tests/test_edge_tts.py`

**Interfaces:**
- Consumes: `config.TTS_VOICE`; Pipecat `TTSService`, `TTSSettings`; `av`; `edge_tts`.
- Produces:
  - `decode_audio_to_pcm(data: bytes, out_rate: int = 24000) -> tuple[bytes, int]` — decodes any container (MP3/WAV) to signed-16-bit mono PCM at `out_rate`.
  - `class EdgeTTSService(TTSService)` with `__init__(self, *, voice: str = "ar-EG-SalmaNeural", settings=None, **kwargs)` and async generator `run_tts(self, text: str, context_id: str)`.

- [ ] **Step 1: Write the failing test `tests/test_edge_tts.py`**

The decode test builds a WAV in-memory with the stdlib `wave` module (no network, no MP3 encoder needed) and asserts our PyAV decoder resamples it to mono/16-bit at the target rate. It exercises the exact `av.open` + resample path used for edge-tts MP3.

```python
"""Tests for the edge-tts service's audio decoder."""

import io
import math
import struct
import wave

from pipecat_ext.edge_tts import EdgeTTSService, decode_audio_to_pcm


def _make_wav(rate: int = 16000, seconds: float = 0.2, freq: int = 440) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        frames = b"".join(
            struct.pack("<h", int(3000 * math.sin(2 * math.pi * freq * i / rate)))
            for i in range(int(rate * seconds))
        )
        writer.writeframes(frames)
    return buf.getvalue()


def test_decode_audio_to_pcm_resamples_to_target_rate():
    wav = _make_wav(rate=16000, seconds=0.2)
    pcm, rate = decode_audio_to_pcm(wav, out_rate=24000)

    assert rate == 24000
    assert isinstance(pcm, bytes)
    # ~0.2s of 24 kHz mono s16 ≈ 0.2 * 24000 * 2 bytes; allow generous resampler slack.
    expected = int(0.2 * 24000 * 2)
    assert expected * 0.5 < len(pcm) < expected * 1.5


def test_edge_tts_service_constructs_with_arabic_voice():
    service = EdgeTTSService(voice="ar-EG-SalmaNeural")
    assert service._settings.voice == "ar-EG-SalmaNeural"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_edge_tts.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'pipecat_ext.edge_tts'`.

- [ ] **Step 3: Implement `pipecat_ext/edge_tts.py`**

```python
"""Free Egyptian-Arabic TTS for Pipecat using Microsoft edge-tts."""

from __future__ import annotations

import asyncio
import io
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import av
import edge_tts
from loguru import logger

from pipecat.frames.frames import ErrorFrame, Frame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.utils.tracing.service_decorators import traced_tts

_OUT_RATE = 24000  # edge-tts neural voices emit 24 kHz mono; keep decode output aligned.


def decode_audio_to_pcm(data: bytes, out_rate: int = _OUT_RATE) -> tuple[bytes, int]:
    """Decode encoded audio bytes (MP3/WAV/...) to signed-16-bit mono PCM at out_rate."""
    container = av.open(io.BytesIO(data))
    resampler = av.AudioResampler(format="s16", layout="mono", rate=out_rate)
    pcm = bytearray()
    try:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                pcm.extend(resampled.to_ndarray().tobytes())
        for resampled in resampler.resample(None):  # flush
            pcm.extend(resampled.to_ndarray().tobytes())
    finally:
        container.close()
    return bytes(pcm), out_rate


@dataclass
class EdgeTTSSettings(TTSSettings):
    """Settings for EdgeTTSService."""

    pass


class EdgeTTSService(TTSService):
    """Text-to-speech via edge-tts. Free, no API key, natural Egyptian-Arabic voices."""

    Settings = EdgeTTSSettings
    _settings: Settings

    def __init__(self, *, voice: str = "ar-EG-SalmaNeural", settings: Settings | None = None, **kwargs):
        default_settings = self.Settings(model=None, voice=voice, language=None)
        if settings is not None:
            default_settings.apply_update(settings)
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )

    def can_generate_metrics(self) -> bool:
        return True

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        logger.debug(f"{self}: Generating TTS [{text}]")
        try:
            await self.start_tts_usage_metrics(text)

            communicate = edge_tts.Communicate(text, voice=self._settings.voice)
            mp3 = bytearray()
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    mp3.extend(chunk["data"])

            if not mp3:
                yield ErrorFrame(error="edge-tts returned no audio")
                return

            pcm, rate = await asyncio.to_thread(decode_audio_to_pcm, bytes(mp3), _OUT_RATE)

            async def _pcm_iter():
                yield pcm

            async for frame in self._stream_audio_frames_from_iterator(
                _pcm_iter(),
                in_sample_rate=rate,
                context_id=context_id,
            ):
                await self.stop_ttfb_metrics()
                yield frame
        except Exception as exc:
            logger.error(f"{self} exception: {exc}")
            yield ErrorFrame(error=f"edge-tts error: {exc}")
        finally:
            await self.stop_ttfb_metrics()
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_edge_tts.py -v`
Expected: 2 passed.

- [ ] **Step 5: (Optional, network) Manually confirm real synthesis**

Run:
```bash
python -c "import asyncio, edge_tts; from pipecat_ext.edge_tts import decode_audio_to_pcm;
async def go():
    c = edge_tts.Communicate('تمام يا فندم، خلينا نعمل ريستارت للراوتر', voice='ar-EG-SalmaNeural')
    b = bytearray()
    async for ch in c.stream():
        if ch['type']=='audio': b.extend(ch['data'])
    pcm, r = decode_audio_to_pcm(bytes(b)); print('pcm bytes:', len(pcm), 'rate:', r)
asyncio.run(go())"
```
Expected: prints a non-zero `pcm bytes` count and `rate: 24000`. (Requires internet; skip if offline.)

- [ ] **Step 6: Commit**

```bash
git add pipecat_ext/edge_tts.py tests/test_edge_tts.py
git commit -m "feat: add free Egyptian-Arabic edge-tts service for the voice pipeline"
```

---

### Task 4: Bot pipeline + WebRTC runner

Assemble the full pipeline and expose the SmallWebRTC entrypoint. Heavy services (Whisper model load, live NVIDIA/edge-tts calls, browser mic) are validated manually in Task 5; automated tests here cover the pure helpers only.

**Files:**
- Create: `bot.py`
- Create: `tests/test_bot_helpers.py`

**Interfaces:**
- Consumes: `config` values; `pipecat_ext.kb_processor.KBRetrievalProcessor`; `pipecat_ext.edge_tts.EdgeTTSService`; `rag.ingest.ingest_knowledge_base`; `utils.helpers.setup_logging`; Pipecat 1.5.0 APIs verified in Task 1.
- Produces: `SYSTEM_PROMPT: str`, `map_whisper_model(size: str) -> Model`, `transport_params: dict`, `async def run_bot(transport, runner_args)`, `async def bot(runner_args)`.

- [ ] **Step 1: Write the failing test `tests/test_bot_helpers.py`**

```python
"""Tests for bot.py pure helpers (no model load, no network)."""

from pipecat.services.whisper.stt import Model

import bot


def test_map_whisper_model_known_sizes():
    assert bot.map_whisper_model("base") == Model.BASE
    assert bot.map_whisper_model("tiny") == Model.TINY
    assert bot.map_whisper_model("large_v3_turbo") == Model.LARGE_V3_TURBO


def test_map_whisper_model_unknown_falls_back_to_base():
    assert bot.map_whisper_model("does-not-exist") == Model.BASE


def test_system_prompt_is_arabic_and_agent_facing():
    assert bot.SYSTEM_PROMPT.strip()
    assert "الموظف" in bot.SYSTEM_PROMPT  # coaches the agent, not the customer


def test_transport_params_has_webrtc():
    assert "webrtc" in bot.transport_params
    params = bot.transport_params["webrtc"]()
    assert params.audio_in_enabled and params.audio_out_enabled
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_bot_helpers.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'bot'`.

- [ ] **Step 3: Implement `bot.py`**

```python
"""Real-time voice agent-assist bot (Pipecat + NVIDIA GLM-5.2 + edge-tts)."""

from __future__ import annotations

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.nvidia.llm import NvidiaLLMService
from pipecat.services.whisper.stt import Model, WhisperSTTService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

from config import (
    NVIDIA_API_KEY,
    NVIDIA_MODEL,
    TOP_K_RESULTS,
    TTS_VOICE,
    WHISPER_MODEL_SIZE,
)
from pipecat_ext.edge_tts import EdgeTTSService
from pipecat_ext.kb_processor import KBRetrievalProcessor
from rag.ingest import ingest_knowledge_base
from utils.helpers import setup_logging

load_dotenv(override=True)

SYSTEM_PROMPT = """
أنت مساعد صوتي لموظف كول سنتر في فودافون مصر. الموظف بيقولك مشكلة العميل وانت بتساعده.
كلامك هيتقري بصوت عالي، فخليه مختصر وطبيعي وبالعامية المصرية: من جملتين لأربع جمل قصيرة بس،
من غير رموز ولا نقط ولا ترقيم.
في كل رد:
- قول أهم خطوة أو خطوتين لحل المشكلة.
- بعدها قول بالظبط الجملة اللي الموظف يقولها للعميل.
اعتمد على "الحلول الداخلية" المرفقة كمصدر أساسي. لو مفيش حل مطابق أو المعلومة ناقصة،
اطلب من الموظف يوضّح تفاصيل أكتر بدل ما تخمّن.
""".strip()


def map_whisper_model(size: str) -> Model:
    """Map a config string like 'base' to the Pipecat Whisper Model enum."""
    try:
        return Model[size.upper()]
    except KeyError:
        logger.warning(f"Unknown WHISPER_MODEL_SIZE '{size}', falling back to BASE")
        return Model.BASE


# Deferred so transport params are built only when the transport is selected at runtime.
transport_params = {
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        vad_analyzer=SileroVADAnalyzer(),  # segments audio for Whisper + turn-taking
    ),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting voice agent-assist bot")

    if not NVIDIA_API_KEY:
        raise RuntimeError("Set NVIDIA_API_KEY in your environment or .env before running.")

    stt = WhisperSTTService(
        settings=WhisperSTTService.Settings(
            model=map_whisper_model(WHISPER_MODEL_SIZE),
            language=Language.AR,
        ),
    )

    llm = NvidiaLLMService(
        api_key=NVIDIA_API_KEY,
        settings=NvidiaLLMService.Settings(model=NVIDIA_MODEL, temperature=0.3),
    )

    tts = EdgeTTSService(voice=TTS_VOICE)

    context = LLMContext(messages=[{"role": "system", "content": SYSTEM_PROMPT}])
    kb = KBRetrievalProcessor(context, top_k=TOP_K_RESULTS)
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            kb,               # retrieve + inject KB context on each transcription
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        context.add_message(
            {"role": "developer", "content": "رحّب بالموظف بجملة قصيرة واطلب منه يقولك مشكلة العميل."}
        )
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)
    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Entry point discovered by `pipecat.runner.run:main`."""
    setup_logging()
    ingest_knowledge_base(force_rebuild=False)  # builds the FAISS index on first run
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_bot_helpers.py -v`
Expected: 4 passed.

- [ ] **Step 5: Run the full test suite**

Run: `pytest -v`
Expected: all tests from Tasks 1–4 pass (11 total).

- [ ] **Step 6: Commit**

```bash
git add bot.py tests/test_bot_helpers.py
git commit -m "feat: assemble Pipecat voice pipeline with WebRTC runner entrypoint"
```

---

### Task 5: README, manual end-to-end verification

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: everything built in Tasks 1–4.

- [ ] **Step 1: Rewrite `README.md`**

```markdown
# AI Call Center Assistant — Voice Edition 🎧🗣️

A free, local, real-time **voice** agent-assist for call-center agents (Egyptian Arabic).
An agent speaks the customer's issue in the browser; the assistant transcribes it locally,
retrieves internal solutions from a FAISS knowledge base, and **speaks back** concise coaching
— the fix plus the exact phrase to say to the customer.

## Stack
- **UI/transport:** Pipecat SmallWebRTC (browser, no accounts)
- **STT:** local Whisper (`faster-whisper`, CPU) — Arabic
- **RAG:** FAISS + `all-MiniLM-L6-v2` over `data/knowledge_base.json`
- **LLM:** NVIDIA NIM `z-ai/glm-5.2` (OpenAI-compatible, free credits)
- **TTS:** Microsoft `edge-tts` — `ar-EG-SalmaNeural` (free, no key)

## Prerequisites
- Python 3.13
- An NVIDIA NIM API key from https://build.nvidia.com/ (free). No system FFmpeg needed.

## Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env   # then edit .env and paste your NVIDIA_API_KEY
```

## Run
```bash
python bot.py
```
Open the URL the runner prints (default http://localhost:7860), click **Connect**, allow the
microphone, and start talking. Say a customer's issue in Egyptian Arabic (e.g. «العميل بيقول النت بطيء
جدا») and the assistant will coach you back by voice.

## Configuration (`.env`)
| Variable | Default | Notes |
|---|---|---|
| `NVIDIA_API_KEY` | — | required |
| `NVIDIA_MODEL` | `z-ai/glm-5.2` | any NIM model id |
| `TTS_VOICE` | `ar-EG-SalmaNeural` | or `ar-EG-ShakirNeural` (male) |
| `WHISPER_MODEL_SIZE` | `base` | `tiny` is faster, `small`+ more accurate |

## Notes
- First run downloads the Whisper and embedding models (one-time).
- STT runs on CPU, so expect ~2–4s per turn on `tiny`/`base`. A GPU or a smaller model is snappier.
- Logs: `logs/assistant.log`.

## Tests
```bash
pytest -v
```

## License
MIT.
```

- [ ] **Step 2: Verify env + tests pass**

Run: `pytest -v`
Expected: all green.

- [ ] **Step 3: Manual end-to-end browser smoke test**

1. Ensure `.env` has a valid `NVIDIA_API_KEY`.
2. Run `python bot.py`.
3. Open the printed URL, click **Connect**, allow the mic.
4. Confirm you hear a short Arabic greeting.
5. Say: «العميل بيقول النت بطيء جدا من امبارح».
6. Verify: within a few seconds the bot **speaks** an Egyptian-Arabic reply that (a) names a fix
   (e.g. restart the router) and (b) gives a phrase to say to the customer.
7. Check `logs/assistant.log` contains `kb_retrieved` events with match counts.
8. Confirm no `<think>`/reasoning text is spoken aloud (NvidiaLLMService filters it).

Expected: coherent spoken Egyptian-Arabic coaching grounded in the KB. If the reply is too long or
reads like bullet points, tighten `SYSTEM_PROMPT` in `bot.py`. If GLM reasoning leaks into speech,
confirm `NvidiaLLMService` is the LLM (it strips `<think>`/`reasoning_content`).

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: rewrite README for the voice edition"
```

---

### Task 6 (OPTIONAL): Surface KB matches in the browser panel

The prebuilt SmallWebRTC client (from the `runner` extra) already shows the live transcript and an
event log. This optional task pushes the retrieved KB matches to the client as RTVI server messages
so they appear in that event log — no custom frontend build required. Skip if the voice loop alone is
enough.

**Files:**
- Modify: `bot.py` (add an `RTVIProcessor` and emit matches)
- Modify: `pipecat_ext/kb_processor.py` (accept an optional callback)

**Interfaces:**
- Consumes: `pipecat.processors.frameworks.rtvi.RTVIProcessor`, `RTVIServerMessageFrame` (verify exact import against installed 1.5.0 with `python -c "import pipecat.processors.frameworks.rtvi as r; print([n for n in dir(r) if 'Server' in n or n=='RTVIProcessor'])"`).
- Produces: KB matches delivered to the client as `{"type": "kb-matches", "data": [...]}` server messages.

- [ ] **Step 1: Verify the RTVI symbols available in the installed version**

Run: `python -c "import pipecat.processors.frameworks.rtvi as r; print([n for n in dir(r) if 'Server' in n or n=='RTVIProcessor'])"`
Expected: prints `RTVIProcessor` and a server-message frame/helper name. Use the exact names printed in the next steps (the class is `RTVIProcessor`; the server-message frame is typically `RTVIServerMessageFrame`).

- [ ] **Step 2: Add an optional `on_matches` callback to `KBRetrievalProcessor.__init__`**

In `pipecat_ext/kb_processor.py`, change `__init__` and `_handle_transcription`:

```python
    def __init__(self, context: LLMContext, top_k: int = TOP_K_RESULTS, on_matches=None, **kwargs):
        super().__init__(**kwargs)
        self._context = context
        self._top_k = top_k
        self._on_matches = on_matches
        self.last_matches: list[dict] = []

    async def _handle_transcription(self, text: str) -> list[dict]:
        matches = await asyncio.to_thread(retrieve_solutions, text, self._top_k)
        self.last_matches = matches
        self._context.add_message({"role": "system", "content": build_context_note(matches)})
        log_event("kb_retrieved", {"query": text[:120], "matches": len(matches)})
        if self._on_matches is not None:
            await self._on_matches(matches)
        return matches
```

(The existing tests still pass because `on_matches` defaults to `None`.)

- [ ] **Step 3: Wire the RTVI processor in `bot.py`**

Add the import and place the RTVI processor right after `transport.input()`; define the callback and
pass it to the KB processor. Use the exact symbol names confirmed in Step 1:

```python
from pipecat.processors.frameworks.rtvi import RTVIProcessor, RTVIServerMessageFrame

    rtvi = RTVIProcessor()

    async def _emit_matches(matches):
        summary = [
            {
                "problem": m.get("record", {}).get("problem", ""),
                "category": m.get("record", {}).get("category", ""),
                "confidence": m.get("confidence"),
            }
            for m in matches
        ]
        await rtvi.push_frame(RTVIServerMessageFrame(data={"type": "kb-matches", "data": summary}))

    kb = KBRetrievalProcessor(context, top_k=TOP_K_RESULTS, on_matches=_emit_matches)

    pipeline = Pipeline(
        [
            transport.input(),
            rtvi,
            stt,
            kb,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )
```

- [ ] **Step 4: Run the existing tests (must still pass)**

Run: `pytest -v`
Expected: all previously passing tests still pass (the callback is optional).

- [ ] **Step 5: Manual check**

Run `python bot.py`, connect, speak an issue, and confirm a `kb-matches` server message appears in the
prebuilt client's event/debug panel with the retrieved problems.

- [ ] **Step 6: Commit**

```bash
git add bot.py pipecat_ext/kb_processor.py
git commit -m "feat: emit retrieved KB matches to the client via RTVI"
```

---

## Self-Review Notes

- **Spec coverage:** UI replacement (Tasks 4–5, SmallWebRTC), NVIDIA GLM-5.2 (Task 4, `NvidiaLLMService`),
  local Whisper (Task 4), deterministic FAISS RAG (Task 2), edge-tts Egyptian voice (Task 3),
  voice-tuned prompt (Task 4 `SYSTEM_PROMPT`), delete old files (Task 1), free stack (global constraints),
  KB-matches-to-UI (Task 6, optional). Latency/reasoning-leak risks handled in Task 5 verification +
  `NvidiaLLMService`'s built-in `<think>` filtering.
- **No placeholders:** every code and test step is complete.
- **Type consistency:** `build_context_note(list[dict]) -> str`, `KBRetrievalProcessor(context, top_k, [on_matches])`,
  `decode_audio_to_pcm(bytes, int) -> tuple[bytes, int]`, `EdgeTTSService(voice=...)`, `map_whisper_model(str) -> Model`
  are used consistently across tasks.
```
