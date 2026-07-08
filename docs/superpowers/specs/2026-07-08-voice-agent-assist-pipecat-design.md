# Design: Real-time Voice Agent-Assist (Pipecat + NVIDIA GLM-5.2)

**Date:** 2026-07-08
**Status:** Approved (pending spec review)
**Author:** Zeyad Abdo (with Claude)

## 1. Summary

Replace the Streamlit UI and the Google Gemini LLM with a **real-time, browser-based voice
assistant** built on [Pipecat](https://github.com/pipecat-ai/pipecat).

A call-center agent opens a web page, clicks "Start Call", and **speaks** the customer's issue in
Egyptian Arabic. The assistant transcribes it locally (Whisper), looks up the internal FAISS
knowledge base, and **speaks back** concise coaching in an Egyptian-Arabic voice (edge-tts): the key
fix plus the exact phrase to say to the customer. A lightweight on-screen panel shows the live
transcript and the knowledge-base matches used.

The product framing is unchanged from today's app — it **coaches the agent** (it does not talk to
the customer directly). What changes is the interface (Streamlit → real-time voice in the browser)
and the LLM provider (Gemini → NVIDIA NIM GLM-5.2).

### Goals
- Fast, lightweight UI (no Streamlit); low-friction "click and talk" in the browser.
- 100% free stack (NVIDIA NIM free credits, local Whisper, free edge-tts, local FAISS, free WebRTC).
- Reuse the existing RAG pipeline and knowledge base unchanged.
- Keep the agent-assist behavior: output the best solution, the steps, and the exact Egyptian-Arabic
  phrasing for the agent to say.

### Non-goals
- Not a customer-facing bot (it coaches the agent, not the caller).
- Not telephony (no Twilio/PSTN); browser mic/speakers only.
- No always-on GPU requirement; must run on CPU (with an honest latency trade-off).

## 2. Architecture

Pipecat models a voice bot as a **pipeline of frame processors**. Audio and text flow through the
pipeline as frames; each stage transforms them.

```
Browser (mic / speakers, WebRTC)
        │
   SmallWebRTCTransport  ◀───────────────────────── audio out
        │  audio in
   ┌────▼───────┐   ┌────────────────┐   ┌─────────────────────┐   ┌───────────────┐   ┌──────────────┐
   │ Whisper    │──▶│ KBRetrieval    │──▶│ NvidiaLLMService     │──▶│ EdgeTTSService │──▶│ Transport    │
   │ STT (+VAD) │   │ Processor      │   │ (GLM-5.2, streaming) │   │ (ar-EG voice)  │   │ (audio out)  │
   └────────────┘   └────────────────┘   └─────────────────────┘   └───────────────┘   └──────────────┘
```

- **Turn-taking** is handled by Silero VAD (bundled with Pipecat): the pipeline waits until the agent
  stops speaking, then transcribes that utterance.
- **Interruptions** (barge-in) are supported by Pipecat out of the box.
- The **LLM context** (message history + system prompt) is managed by Pipecat's context aggregators
  wrapping `NvidiaLLMService`.

## 3. Components

Each component has one responsibility, a clear interface, and can be tested independently.

| Component | Location | Responsibility | Depends on |
|---|---|---|---|
| Bot pipeline / server | `bot.py` | Build the Pipecat pipeline; run the SmallWebRTC server; serve the web client | pipecat, all below |
| KB retrieval processor | `pipecat_ext/kb_processor.py` | On each final transcription, run FAISS retrieval, inject top-K solutions into the LLM context, emit matches to the UI | `rag/retrieve.py` |
| edge-tts service | `pipecat_ext/edge_tts.py` | Custom `TTSService`: sentence → edge-tts → decode MP3→PCM → audio frames | `edge-tts`, MP3 decode (PyAV or ffmpeg) |
| Config | `config.py` (extended) | Central settings from env: provider, model, voice, whisper size, top-K | `python-dotenv` |
| Web client | `client/index.html` + prebuilt JS | "Start Call" page; live transcript + KB-matches panel | Pipecat prebuilt WebRTC client |
| RAG (reused, unchanged) | `rag/ingest.py`, `rag/retrieve.py`, `rag/vector_store.py` | Build/load FAISS index; semantic retrieval | faiss, sentence-transformers |
| Knowledge base (reused) | `data/knowledge_base.json` | Egyptian-Arabic Vodafone solutions | — |
| Logging (reused) | `utils/helpers.py` | File logging of events | — |

### 3.1 `KBRetrievalProcessor` (custom `FrameProcessor`)
- Sits between the STT service and the LLM context aggregator.
- On a **final** user `TranscriptionFrame`:
  1. Call `retrieve_solutions(text, top_k=TOP_K_RESULTS)` (existing function).
  2. Format the top-K solutions into a system note and inject it into the LLM context so the model
     answers grounded in the KB (deterministic RAG — retrieval happens on **every** turn).
  3. Push the matches to the browser panel (via the transport's app/data-channel message).
  4. Pass the transcription frame through unchanged.
- Interface: `push_frame(frame, direction)` per Pipecat's processor contract. Pure function core
  (`build_context_note(matches) -> str`) is unit-testable without the pipeline.

### 3.2 `EdgeTTSService` (custom `TTSService`)
- Subclass Pipecat's `TTSService`; implement `run_tts(text) -> AsyncGenerator[Frame]`.
- Uses `edge_tts.Communicate(text, voice=TTS_VOICE)` (default `ar-EG-SalmaNeural`; `ar-EG-ShakirNeural`
  as a male alternative).
- edge-tts streams **MP3** (24 kHz mono). Decode to 16-bit PCM at the pipeline's output sample rate
  and yield `TTSAudioRawFrame`s, wrapped with `TTSStartedFrame` / `TTSStoppedFrame`.
- Decode approach: **PyAV (`av`)** preferred (robust, cross-platform wheels); ffmpeg-subprocess is the
  fallback (ffmpeg already required by the project). To be finalized in the implementation plan.
- Aggregation: Pipecat's `TTSService` base splits the LLM stream into sentences, so `run_tts` receives
  one sentence at a time → low time-to-first-audio.

### 3.3 `NvidiaLLMService` (Pipecat built-in)
```python
from pipecat.services.nvidia import NvidiaLLMService
llm = NvidiaLLMService(api_key=os.getenv("NVIDIA_API_KEY"), model="z-ai/glm-5.2")
```
- Inherits `OpenAILLMService`; `base_url` defaults to `https://integrate.api.nvidia.com/v1`.
- Streaming responses; handles NVIDIA's incremental token accounting.
- API key from env / `.env` (via `python-dotenv`), never committed.

### 3.4 Web client
- Reuse Pipecat's prebuilt SmallWebRTC client (served by `bot.py`) for the WebRTC handshake and the
  Start/Stop-call controls, mic, and speaker playback.
- Add a minimal panel that renders (a) the running transcript and (b) the KB matches emitted by
  `KBRetrievalProcessor`. Vanilla HTML/JS/CSS — no framework, instant load.

## 4. Data flow (one turn)
1. Agent speaks → WebRTC → Silero VAD detects end of turn.
2. `WhisperSTTService` transcribes (Arabic) → final `TranscriptionFrame`.
3. `KBRetrievalProcessor` runs FAISS retrieval, injects top-3 solutions into the LLM context, pushes
   matches to the browser panel.
4. `NvidiaLLMService` (GLM-5.2) streams a concise, spoken-friendly Egyptian-Arabic coaching reply.
5. `EdgeTTSService` synthesizes each sentence → audio streamed back to the agent's speakers; the reply
   text appears in the panel.

## 5. Voice-tuned prompting
Today's prompt yields long bulleted output — good for a screen, poor for speech. The voice system
prompt asks for a **short spoken reply** (2–4 sentences): the key fix + the exact Egyptian-Arabic
phrase the agent should say. Full KB detail (steps, categories, scores) is shown in the on-screen
panel, so no information is lost. The system prompt lives in `config.py` / `bot.py`.

## 6. Configuration (env / `.env`)
| Variable | Purpose | Default |
|---|---|---|
| `NVIDIA_API_KEY` | NVIDIA NIM key (required) | — |
| `NVIDIA_MODEL` | LLM model id | `z-ai/glm-5.2` |
| `TTS_VOICE` | edge-tts voice | `ar-EG-SalmaNeural` |
| `WHISPER_MODEL_SIZE` | local STT model | `base` (from `tiny`; better accuracy, still CPU-OK) |
| `TOP_K_RESULTS` | KB matches per turn | `3` (existing) |

A `.env.example` documents these; `.env` is git-ignored. The exposed NVIDIA key pasted in chat must
be rotated in the NVIDIA account before use.

## 7. Files: added / changed / removed
**Added**
- `bot.py` — pipeline + SmallWebRTC server
- `pipecat_ext/__init__.py`
- `pipecat_ext/kb_processor.py`
- `pipecat_ext/edge_tts.py`
- `client/index.html` (+ any prebuilt client assets)
- `.env.example`

**Changed**
- `config.py` — replace Gemini settings with NVIDIA/TTS/Whisper settings
- `requirements.txt` — remove `streamlit`, `langchain*`, `google-generativeai`, `openai-whisper`;
  add `pipecat-ai[webrtc,silero,whisper]`, `edge-tts`, `python-dotenv`, MP3-decode dep (`av`)
- `README.md` — new run instructions

**Removed (clean repo)**
- `app.py` (Streamlit UI)
- `main.py` (old request/response orchestrator)
- `llm/` (Gemini/LangChain integration)
- `stt/` (batch Whisper wrapper — replaced by Pipecat's streaming `WhisperSTTService`)

## 8. Cost & performance (honest)
- **Free:** NVIDIA NIM free credits (LLM), local Whisper (STT), edge-tts (free, no key), local FAISS,
  SmallWebRTC (no account).
- **Latency:** Whisper runs on **CPU** and transcribes after the agent stops talking (VAD-gated), so
  expect ~2–4 s per turn on `tiny`/`base`. A GPU or faster-whisper tuning improves this. LLM (cloud,
  streaming) and edge-tts are fast.
- **Internet required** for the NVIDIA LLM and edge-tts (both free).

## 9. Testing
- **Unit**
  - `build_context_note(matches)` returns a well-formed system note for known matches.
  - `KBRetrievalProcessor` calls retrieval and injects context for a synthetic `TranscriptionFrame`.
  - `EdgeTTSService.run_tts("مرحبا")` yields non-empty PCM frames at the expected sample rate.
- **Integration**
  - Scripted pipeline run: feed a sample transcription → assert an audio reply is produced.
- **Manual**
  - Browser smoke test: speak an Arabic issue → hear Egyptian-Arabic coaching; verify the panel shows
    transcript + KB matches.

## 10. Risks & mitigations
| Risk | Mitigation |
|---|---|
| Exact Pipecat import paths / API differ by version | Pin a Pipecat version in `requirements.txt`; verify imports against the installed version during implementation |
| edge-tts MP3→PCM decode/resample fiddliness | Isolate in `EdgeTTSService`; unit-test the decode; PyAV primary, ffmpeg-subprocess fallback |
| CPU STT latency feels slow | Default to `base`; document faster-whisper / GPU path; VAD keeps turns bounded |
| `z-ai/glm-5.2` availability / Egyptian-Arabic quality on NIM | Verify the model responds during implementation; `NVIDIA_MODEL` is configurable to swap models |
| GLM reasoning tokens leaking into spoken text | Handle/strip reasoning output in the LLM stream if present (GLM can emit reasoning) |

## 11. Open items to resolve during implementation planning
- Confirm exact Pipecat import paths and `SmallWebRTCTransport` server/runner setup for the installed
  version.
- Finalize the MP3-decode dependency (`av` vs ffmpeg subprocess).
- Confirm how to push custom app messages (KB matches) to the prebuilt client over the data channel.
