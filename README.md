

<h1 align="center">🎧 AI Call-Center Assistant — Voice Edition</h1>

<p align="center">
  <b>Real-time, Egyptian-Arabic voice agent-assist for call centers.</b><br/>
  An agent speaks a customer's problem out loud — the assistant transcribes it, searches the
  internal knowledge base, and <b>speaks back</b> the fix plus the exact phrase to say to the customer.
</p>

<p align="center">
  <a href="https://github.com/CUBeis/Ai-Call-Assistant/actions/workflows/ci.yml">
    <img src="https://github.com/CUBeis/Ai-Call-Assistant/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.13-blue.svg" alt="Python 3.13">
  <img src="https://img.shields.io/badge/Pipecat-1.5.0-6f42c1" alt="Pipecat 1.5.0">
  <img src="https://img.shields.io/badge/LLM-NVIDIA%20NIM-76b900" alt="NVIDIA NIM">
  <img src="https://img.shields.io/badge/STT-Deepgram%20nova--3-13ef93" alt="Deepgram">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

---

Built on [**Pipecat**](https://github.com/pipecat-ai/pipecat), this is a fully real-time voice pipeline —
**speech-in, speech-out** — that runs in the browser with no telephony account. It combines accurate
Egyptian-Arabic speech recognition, semantic retrieval over a company knowledge base, and a fast LLM
grounded in that knowledge, so the reply is relevant and in natural عامية مصرية.

## 🎬 Demo

<p align="center">
  <a href="https://github.com/user-attachments/assets/9b13229c-672e-465e-b95c-25c366dd79c1" title="Watch the demo video">
    <img src="docs/assets/screenshot-call.png" alt="Watch the demo — speak an Arabic issue, get coached back by voice" width="820">
  </a>
</p>

<p align="center"><b>▶️ <a href="https://github.com/user-attachments/assets/9b13229c-672e-465e-b95c-25c366dd79c1">Watch the demo video</a></b> — the agent speaks a customer's issue in Egyptian Arabic; the assistant transcribes it, searches the knowledge base, and speaks back the fix.</p>

> **Example turn** — the agent says «العميل بيقول النت بطيء جدا من امبارح», and ~2–3s later the
> assistant speaks back: «تأكد إن الراوتر شغال كويس، وخلينا نجرب نعمل restart للراوتر الأول ونشوف
> السرعة هتتحسن ولا لأ.»

## ✨ Features

- 🎙️ **Real-time voice** — talk in the browser (WebRTC); barge-in and turn-taking handled by Pipecat.
- 🇪🇬 **Accurate Egyptian Arabic STT** — Deepgram `nova-3` (`ar-EG`), ~instant, with a local Whisper fallback.
- 🧠 **Knowledge-grounded answers** — FAISS + **multilingual e5** embeddings retrieve the right solution even from paraphrased Arabic.
- 💬 **Fast, grounded LLM** — NVIDIA NIM `llama-3.1-8b` replies in concise spoken Egyptian Arabic, no hallucinated scenarios.
- 🔊 **Natural voice** — free **edge-tts** (`ar-EG-SalmaNeural`), or plug in **Hamsa** for a premium Egyptian voice.
- 📚 **125-entry knowledge base** across 18 telecom categories — easy to extend (plain JSON).
- 🆓 **Free & self-hostable** — no paid telephony; Deepgram & NVIDIA both offer free tiers.
- ✅ **Tested & CI-checked** — unit tests for the RAG processor, TTS decoder, and provider switches.

## 🏗️ Architecture

```mermaid
flowchart LR
    A["🧑 Agent<br/>(browser mic/speaker)"] -->|WebRTC| B(SmallWebRTC<br/>transport)
    B --> C["Deepgram STT<br/>nova-3 · ar-EG"]
    C --> D["KB Retrieval<br/>FAISS + e5"]
    D --> E["NVIDIA NIM<br/>Llama-3.1-8B"]
    E --> F["TTS<br/>edge-tts / Hamsa"]
    F --> B
    B --> A
    D -.reads.-> G[("knowledge_base.json<br/>125 entries")]
```

Everything is a **provider switch**: set `DEEPGRAM_API_KEY` → Deepgram STT (else local Whisper);
set `HAMSA_API_KEY` → Hamsa TTS (else edge-tts). No code changes needed.

## 🔁 How one turn works

```mermaid
sequenceDiagram
    actor Agent
    participant Browser as Browser (WebRTC)
    participant STT as Deepgram STT
    participant KB as FAISS + e5
    participant LLM as Llama-3.1-8B
    participant TTS as edge-tts / Hamsa
    Agent->>Browser: speaks the customer's issue (عربي)
    Browser->>STT: audio stream
    STT-->>KB: transcript (ar-EG)
    KB-->>LLM: top-3 matching KB solutions (injected as context)
    LLM-->>TTS: concise Egyptian-Arabic coaching
    TTS-->>Browser: spoken reply
    Browser-->>Agent: 🔊 "خلينا نعمل restart للراوتر…"
```

## 🚀 Quickstart

### Prerequisites
- **Python 3.13**
- A free **NVIDIA NIM** API key — https://build.nvidia.com/ (the LLM)
- Recommended: a free **Deepgram** API key — https://console.deepgram.com/ (accurate Arabic STT; without it, the bot falls back to local Whisper)
- No system FFmpeg needed.

### Setup
```bash
git clone https://github.com/CUBeis/Ai-Call-Assistant.git
cd Ai-Call-Assistant

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env      # then edit .env and add your keys
```

### Run
```bash
python bot.py
```
Wait for **`🚀 Bot ready!`**, open **http://localhost:7860**, click **Connect**, allow the microphone,
and describe a customer's issue in Egyptian Arabic. The first run downloads the STT/embedding models
once (a minute or so).

> Prefer containers? `docker build -t call-assistant . && docker run --rm --network host --env-file .env call-assistant`
> (WebRTC media needs host networking on Linux.)

## ⚙️ Configuration

All via `.env` (see [`.env.example`](.env.example)):

| Variable | Default | Notes |
|---|---|---|
| `NVIDIA_API_KEY` | — | **Required** — the LLM |
| `NVIDIA_MODEL` | `meta/llama-3.1-8b-instruct` | Any NIM model; big models are too slow for live voice on the free tier |
| `DEEPGRAM_API_KEY` | — | Recommended — enables accurate Arabic STT (else local Whisper) |
| `DEEPGRAM_MODEL` / `STT_LANGUAGE` | `nova-3-general` / `ar-EG` | Egyptian Arabic streaming |
| `WHISPER_MODEL_SIZE` | `base` | Local STT fallback size |
| `HAMSA_API_KEY` | — | Optional — premium Egyptian TTS voice (else edge-tts) |
| `TTS_VOICE` | `ar-EG-SalmaNeural` | edge-tts voice (`ar-EG-ShakirNeural` for male) |
| `EMBEDDING_MODEL_NAME` | `intfloat/multilingual-e5-small` | Multilingual retriever for the KB (`e5-base` is more accurate but ~1.1 GB) |

## 📚 Knowledge base

The bot answers from [`data/knowledge_base.json`](data/knowledge_base.json) — **125 Egyptian-Arabic
entries** across Internet, Data, Billing, Packages, Calls, Roaming, SMS, Network, SIM, Portability,
Account, App, Complaints, Security, and more. Each entry is:

```json
{
  "problem": "النت بطيء جدا من امبارح",
  "category": "Internet",
  "steps": ["اتأكد إن الراوتر شغال", "اعمل restart للراوتر", "راجع استهلاك الباقة"],
  "agent_response": "تمام يا فندم، خلينا نجرب نعمل restart للراوتر ونشوف السرعة اتحسنت ولا لسه"
}
```

Edit the JSON, then rebuild the search index:
```bash
make index        # or: python -c "from rag.ingest import ingest_knowledge_base as f; f(force_rebuild=True)"
```

## 🧪 Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Covers: the pinned Pipecat API surface, config defaults, the deterministic **KB retrieval processor**
(injection, pruning, frame routing), the **edge-tts audio decoder**, `bot.py` helpers, and the
**STT/TTS provider switches**. Runs on every push via [GitHub Actions](.github/workflows/ci.yml).

## 🗂️ Project structure

```
bot.py                     # Pipecat pipeline + WebRTC runner (entry point)
config.py                  # Central config (env-driven)
pipecat_ext/
  kb_processor.py          # Deterministic FAISS RAG injected each turn
  edge_tts.py              # edge-tts service (+ MP3→PCM decode)
  hamsa_tts.py             # Hamsa TTS service (Egyptian voice)
rag/                       # FAISS index build + retrieval (e5 embeddings)
data/knowledge_base.json   # 125 Egyptian-Arabic support entries
tests/                     # pytest suite
```

## 🖼️ Screenshots

| Live call | Backend log |
|---|---|
| <img src="docs/assets/screenshot-call.png" alt="Pipecat Playground live call" width="420"> | <img src="docs/assets/screenshot-terminal.png" alt="Server log of one turn" width="420"> |

<sub>Add these at <code>docs/assets/</code> — see the [capture guide](docs/assets/README.md).</sub>

## 🛣️ Roadmap

- [ ] Premium **Hamsa** Egyptian voice (integration done; pending Hamsa account API access)
- [ ] Surface retrieved KB matches live in the browser panel (RTVI)
- [ ] Optional GPU Whisper path for fully-local accurate STT
- [ ] Multi-turn context memory & conversation summaries
- [ ] Admin UI to edit the knowledge base

## 🧩 Tech stack

[Pipecat](https://github.com/pipecat-ai/pipecat) · [NVIDIA NIM](https://build.nvidia.com/) ·
[Deepgram](https://deepgram.com/) · [edge-tts](https://github.com/rany2/edge-tts) ·
[Hamsa](https://tryhamsa.com/) · [FAISS](https://github.com/facebookresearch/faiss) ·
[sentence-transformers (e5)](https://huggingface.co/intfloat/multilingual-e5-small) · Python 3.13

## 🙏 Acknowledgements

Thanks to the Pipecat team for the real-time framework, and to NVIDIA, Deepgram, and Microsoft
edge-tts for generous free tiers that make a fully working prototype possible.

## 📝 License

[MIT](LICENSE) © 2026 Zeyad Abdo
